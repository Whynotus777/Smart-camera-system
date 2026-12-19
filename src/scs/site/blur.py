"""Optional face blur for exported training clips, using face locations only and never identity, so
clips can leave the box without exposing who was in them.

OpenCV's YuNet (a 230 KB face detector, MIT) finds face boxes on the CPU with no identity features,
run at a low confidence floor because a stray box costs a little extra pixelation and a miss leaks a face;
dark and grayscale (IR) frames, where scores sag, get a lower floor still. Boxes are padded and held for a
few frames after the last hit, so one missed detection doesn't flash an unblurred face, and pixelation
(not a light Gaussian) makes the region unrecoverable. Failing closed: if
the detector raises on a frame the whole frame is pixelated, and a clip with too many such frames, or
with frames the decoder dropped, is rejected instead of exported. Recall is measured in blur_eval.py.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import subprocess
import threading
import urllib.request
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import IO

import numpy as np

from scs.app.source import FFMPEG, FFPROBE, die_with_parent
from scs.site.hwdetect import CPU as CPU_DETECTOR
from scs.site.hwdetect import Detect, DetectorBackend
from scs.site.hwvideo import CPU, VideoPath

Box = tuple[int, int, int, int]  # x, y, w, h in frame pixels
Scored = tuple[Box, float]  # a detection and its confidence
Detector = Callable[[np.ndarray], list[Box]]
People = Callable[[np.ndarray], list[tuple[Box, np.ndarray | None]]]  # person boxes with optional keypoints
MODEL_URL = ("https://github.com/opencv/opencv_zoo/raw/f12e12798e8314f7c074a6656816c048dcc95b7a/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
MODEL_PATH = Path(os.environ.get("SCS_FACE_MODEL", Path(__file__).resolve().parents[3] / "models" / "yunet"
                                  / "face_detection_yunet_2023mar.onnx"))
PAD = 0.2  # box growth per side; measured in blur_eval against every store-condition variant
DARK_LUMA, GRAY_SAT = 60, 4  # a frame below this mean luma or mean HSV saturation uses the lower floor
HEAD_ASPECT = (1.0, 1.4, 2.0, 2.6)  # person box height over width: crouching, bust, seated, standing
HEAD_FRACTION = (0.34, 0.27, 0.20, 0.155)  # head height over person height at those aspects
KEYPOINT_CONF = 0.3  # a nose, eye or ear keypoint below this does not place a head
MAX_BLANK_FRAC = 0.25  # a clip with more detector failures than this is dropped, not exported


def fetch_pinned(path: Path, url: str, sha256: str) -> Path:
    """Download a pinned model (never committed) unless already present and intact; refuses a wrong hash."""
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return path
    with urllib.request.urlopen(url, timeout=300) as r:  # noqa: S310 (pinned https URL)
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise OSError(f"{url} does not match the pinned sha256")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def fetch_model(path: Path = MODEL_PATH) -> Path:
    """Download the pinned YuNet weights (230 KB, not committed) unless already present and intact."""
    return fetch_pinned(path, MODEL_URL, MODEL_SHA256)


def is_dark_or_gray(bgr: np.ndarray) -> bool:
    """True for night frames and IR (grayscale) frames, judged on a 256 px thumbnail."""
    import cv2

    thumb = cv2.resize(bgr, None, fx=256 / max(bgr.shape[:2]), fy=256 / max(bgr.shape[:2]),
                       interpolation=cv2.INTER_AREA)
    luma = cv2.mean(cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY))[0]
    sat = cv2.mean(cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV))[1]
    return luma < DARK_LUMA or sat < GRAY_SAT


class YuNetFaces:
    """Face *detector* (boxes only; its landmark output is discarded) running YuNet on `backend` (the CPU's
    OpenCV unless hwdetect chose a GPU one, which this drops back from to the CPU on any failure).

    The confidence floor is deliberately low: a stray box only pixelates a little extra, a miss leaks a face.
    Dark or grayscale frames (night, IR) score every face lower, so they use the lower `dark_conf` floor.
    Frames larger than `work_side` are downscaled for detection and the boxes scaled back."""

    def __init__(self, min_conf: float = 0.2, work_side: int = 1280, dark_conf: float = 0.1,
                 model: Path = MODEL_PATH, backend: DetectorBackend = CPU_DETECTOR,
                 on_fallback: Callable[[DetectorBackend, str], None] | None = None) -> None:
        if not model.is_file():
            raise FileNotFoundError(f"{model} missing: run python -m scs.site fetch-models")
        self.min_conf, self.dark_conf, self.work_side = min_conf, dark_conf, work_side
        self.model, self.on_fallback = model, on_fallback
        self.backend = backend
        self.run: Detect
        try:
            self.run = backend.make(model, min(min_conf, dark_conf))
        except Exception as ex:  # noqa: BLE001 - a GPU backend that will not open costs nothing
            if not backend.gpu:
                raise
            self._fall_back(ex)

    def _fall_back(self, ex: Exception) -> None:
        if self.on_fallback:
            self.on_fallback(self.backend, f"{type(ex).__name__}: {ex}")
        self.backend = CPU_DETECTOR
        self.run = CPU_DETECTOR.make(self.model, min(self.min_conf, self.dark_conf))

    def detect(self, bgr: np.ndarray) -> tuple[list[Scored], bool]:
        """Every detection above the lower floor with its confidence, and whether the frame is dark/gray."""
        import cv2

        s = min(1.0, self.work_side / max(bgr.shape[:2]))
        small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr
        try:
            faces = self.run(small)
        except Exception as ex:  # noqa: BLE001
            if not self.backend.gpu:
                raise  # the CPU detector failing is the blurrer's fail-closed case
            self._fall_back(ex)
            faces = self.run(small)
        dark = is_dark_or_gray(small)
        if faces is None:
            return [], dark
        return [((int(x / s), int(y / s), int(w / s), int(h / s)), float(c))
                for x, y, w, h, c in faces], dark

    def __call__(self, bgr: np.ndarray) -> list[Box]:
        """Boxes for one frame: every detection above this frame's floor."""
        dets, dark = self.detect(bgr)
        floor = self.dark_conf if dark else self.min_conf
        return [b for b, c in dets if c >= floor]


def head_box(person: Box, keypoints: np.ndarray | None = None) -> Box:
    """The head of a person: around the face keypoints (COCO17 rows of x, y, confidence; 0-4 are nose, eyes,
    ears) when two or more are confident, else the top of the person box, sized by the box's aspect ratio:
    a head is 15% of a standing person's height, 20% of a seated one's and over 30% of a crouching or
    bust-framed one's, and never wider than the person or 0.8 of its own height."""
    x, y, w, h = person
    if keypoints is not None:
        pts = keypoints[:5][keypoints[:5, 2] >= KEYPOINT_CONF]
        if len(pts) >= 2:
            side = max(np.ptp(pts[:, 0]) * 1.8, np.ptp(pts[:, 1]) * 2.4, 0.12 * w)
            cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
            return int(cx - side / 2), int(cy - side * 0.55), int(side), int(side * 1.2)
    frac = float(np.interp(h / max(w, 1), HEAD_ASPECT, HEAD_FRACTION))
    hh = int(frac * h)
    hw = int(min(0.55 * w, 0.8 * hh))
    return x + (w - hw) // 2, y, hw, hh


def padded(box: Box, pad: float, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """The (x0, y0, x1, y1) a detection is pixelated over: the box grown by `pad` and clipped to the frame."""
    x, y, w, h = box
    return (max(0, x - int(w * pad)), max(0, y - int(h * pad)),
            min(shape[1], x + w + int(w * pad)), min(shape[0], y + h + int(h * pad)))


def pixelate(img: np.ndarray, box: Box, pad: float, cells: int = 8) -> None:
    """Replace a padded box with a mosaic `cells` blocks wide, in place."""
    import cv2

    x0, y0, x1, y1 = padded(box, pad, img.shape)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    roi = img[y0:y1, x0:x1]
    rows = max(1, cells * roi.shape[0] // roi.shape[1])
    small = cv2.resize(roi, (cells, rows), interpolation=cv2.INTER_AREA)
    img[y0:y1, x0:x1] = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)


def inside(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """Whether (x0, y0, x1, y1) region a lies within region b."""
    return b[0] <= a[0] and b[1] <= a[1] and a[2] <= b[2] and a[3] <= b[3]


def has_face(head: Box, faces: list[Box]) -> bool:
    """Whether a detected face fills this head region: its centre in the head box grown by half and at least
    40% of its area, so a sliver found on a half-hidden face does not stand in for the whole head."""
    x, y, w, h = head
    return any(x - w // 2 <= fx + fw / 2 <= x + w + w // 2 and y - h // 2 <= fy + fh / 2 <= y + h + h // 2
               and fw * fh >= 0.4 * w * h for fx, fy, fw, fh in faces)


def overlap(a: Box, b: Box) -> float:
    """Share of box a that box b covers."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h) / max(1, a[2] * a[3])


def plan_heads(people: list[tuple[Box, np.ndarray | None]], faces: list[Box]) -> tuple[list[Box], list[Box]]:
    """What to pixelate besides the detected faces: each face accounts for one person (the nearest whose head
    it fills); a person left without a face gets an estimated head, unless that head mostly lies on another
    head already accounted for and no spare face sits in the person's top (one hidden behind someone), when
    the person's whole box is pixelated."""
    heads = [head_box(b, kp) for b, kp in people]
    free, claimed, owns = list(faces), [], [False] * len(people)
    for i, head in enumerate(heads):
        if fits := [f for f in free if has_face(head, [f])]:
            face = min(fits, key=lambda f: abs(f[0] + f[2] / 2 - head[0] - head[2] / 2))
            free.remove(face)
            claimed.append(face)
            owns[i] = True
    extra, whole = [], []
    for i, head in enumerate(heads):
        if owns[i]:
            continue
        px, py, pw, ph = people[i][0]
        has_own = any(px <= f[0] + f[2] / 2 <= px + pw and py <= f[1] + f[3] / 2 <= py + ph * 0.35
                      for f in free)
        if not has_own and any(max(overlap(head, c), overlap(c, head)) > 0.5 for c in claimed):
            whole.append(people[i][0])
        else:
            extra.append(head)
            claimed.append(head)
    return extra, whole


SAME_PERSON_IOU = 0.7  # two person boxes this alike are one detection reported twice
MAX_PERSON_ASPECT = 4.0  # no standing person is taller than this many widths: a taller box is two merged


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    both = max(0, w) * max(0, h)
    return both / max(1, a[2] * a[3] + b[2] * b[3] - both)


def dedup_people(people: list[tuple[Box, np.ndarray | None]]) -> list[tuple[Box, np.ndarray | None]]:
    """Merge person boxes that are one detection reported twice (IoU >= 0.7), and drop a box over four
    times taller than wide that wholly contains a smaller one (two people merged). Containment alone never
    drops a box: a person behind another sits mostly inside the front person's box and stays, to be pixelated
    whole if their head cannot be placed. Boxes of the two sources (D-FINE, the live detector) never meet in
    a frame: StoredPeople answers from one or the other."""
    kept: list[tuple[Box, np.ndarray | None]] = []
    for person in people:
        if not any(iou(k[0], person[0]) >= SAME_PERSON_IOU for k in kept):
            kept.append(person)
    return [p for p in kept if not (p[0][3] > MAX_PERSON_ASPECT * p[0][2]
                                    and any(k is not p and overlap(k[0], p[0]) >= 0.95 for k in kept))]


class FaceBlurrer:
    """Stateful per clip: pixelates this frame's detections and keeps each box blurred for hold_frames
    frames after its last detection, so a missed frame doesn't flash an unblurred face. With a people
    detector, every person whose head has no detected face gets its estimated head pixelated instead (a mask,
    a hand, motion blur or a tiny face defeat the face detector, not the person detector); that runs every
    people_every frames and is held like a face; a person whose head cannot be placed (it lies on another
    person's) is pixelated whole. A detector error pixelates the whole frame and counts in blanked (fail
    closed)."""

    def __init__(self, detect: Detector | None = None, hold_frames: int = 6, pad: float = PAD,
                 people: People | None = None, people_every: int = 1) -> None:
        self.detect = detect or YuNetFaces()
        self.hold_frames, self.pad = hold_frames, pad
        self.people, self.people_every = people, max(1, people_every)
        self.active: list[tuple[Box, int]] = []
        self.trail: list[list[tuple[int, int, int, int]]] = []  # pixelated regions per frame, for the audit
        self.faces_seen = self.blanked = self.frames = self.head_fallbacks = self.whole_person_blurs = 0

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        try:
            found = self.detect(bgr)
            if self.people and self.frames % self.people_every == 0:
                extra, whole = plan_heads(dedup_people(self.people(bgr)), found)
                self.head_fallbacks += len(extra)
                self.whole_person_blurs += len(whole)
                found = found + extra + whole
            self.frames += 1
        except Exception:  # noqa: BLE001 (whatever broke, no unblurred frame may leave)
            self.blanked += 1
            pixelate(bgr, (0, 0, bgr.shape[1], bgr.shape[0]), 0.0)
            self.trail.append([(0, 0, bgr.shape[1], bgr.shape[0])])
            return bgr
        self.faces_seen += len(found)
        fresh = [padded(b, self.pad, bgr.shape) for b in found]
        # a held box whose pixelated area a fresh box already covers adds nothing (a face seen every frame
        # would otherwise be pixelated hold_frames + 1 times over)
        kept = [(b, ttl - 1) for b, ttl in self.active
                if ttl > 1 and not any(inside(padded(b, self.pad, bgr.shape), f) for f in fresh)]
        self.active = kept + [(b, self.hold_frames + 1) for b in found]
        for b, _ in self.active:
            pixelate(bgr, b, self.pad)
        self.trail.append([(x0, y0, x1 - x0, y1 - y0) for x0, y0, x1, y1 in map(
            lambda a: padded(a[0], self.pad, bgr.shape), self.active)])
        return bgr


def video_stream(path: Path) -> dict:
    """First video stream's codec_name, width, height and avg_frame_rate, plus the container duration."""
    fields = "stream=codec_name,width,height,avg_frame_rate:format=duration"
    out = subprocess.run([FFPROBE, *"-v error -select_streams v:0 -of json".split(),  # noqa: S603
                          "-show_entries", fields, str(path)],
                         capture_output=True, text=True, check=True, timeout=60)
    j = json.loads(out.stdout)
    return {**j["streams"][0], "duration": float(j.get("format", {}).get("duration") or 0)}


def read_ahead(stream: IO[bytes], size: int, stop: threading.Event, depth: int = 4) -> Iterator[bytes]:
    """Whole frames of `size` bytes from a pipe, read on a thread so decoding overlaps the caller's work."""
    ready: queue.Queue[bytes | None] = queue.Queue(depth)

    def put(item: bytes | None) -> bool:
        while not stop.is_set():
            try:
                ready.put(item, timeout=0.5)
                return True
            except queue.Full:
                pass
        return False

    def pump() -> None:
        while len(buf := stream.read(size)) == size and put(buf):
            pass
        put(None)

    threading.Thread(target=pump, daemon=True).start()
    while (buf := ready.get()) is not None:
        yield buf


class HwVideoError(RuntimeError):
    """A hardware decoder or encoder failed on a clip; the same clip may still export on the CPU path."""


def blur_video(src: Path, dst: Path, blurrer: FaceBlurrer, video: VideoPath = CPU) -> int:
    """Decode `src`, blur every frame, write browser-playable H.264 to `dst` atomically; returns frames.
    A failing hardware stage raises HwVideoError (the blur itself runs on the CPU either way)."""
    info = video_stream(src)
    w, h = int(info["width"]), int(info["height"])
    num, den = (info.get("avg_frame_rate") or "15/1").split("/")
    fps = (float(num) / float(den)) if float(den or 0) else 15.0
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.blur.mp4")
    dec = subprocess.Popen([FFMPEG, *"-v error -nostdin".split(), *video.decode, "-i", str(src),  # noqa: S603
                            *"-map 0:v:0 -f rawvideo -pix_fmt bgr24 -".split()],
                           stdout=subprocess.PIPE, preexec_fn=die_with_parent)
    dims = f"{w}x{h}"
    out = subprocess.Popen([FFMPEG, *"-v error -y".split(), *video.encode_pre,  # noqa: S603
                            *"-f rawvideo -pix_fmt bgr24 -s".split(), dims,
                            "-r", f"{fps:.3f}", "-i", "-", "-an", *video.encode,
                            *"-movflags +faststart".split(), str(tmp)],
                           stdin=subprocess.PIPE, preexec_fn=die_with_parent)
    assert dec.stdout is not None and out.stdin is not None
    n, size = 0, w * h * 3
    stop, sent = threading.Event(), deque[Future]()
    broken = HwVideoError if video.hardware else RuntimeError
    writer = ThreadPoolExecutor(1)  # pipe writes overlap detection too; their errors surface below
    try:
        for buf in read_ahead(dec.stdout, size, stop):
            frame = blurrer(np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy())
            sent.append(writer.submit(out.stdin.write, frame.reshape(-1).data))
            n += 1
            while len(sent) > 3:
                sent.popleft().result()
        while sent:
            sent.popleft().result()
        out.stdin.close()
        if dec.wait(60) or out.wait(300) or n == 0:
            raise broken(f"blur re-encode failed for {src.name} after {n} frames ({video.name} path)")
        if n < 0.9 * info["duration"] * fps:
            raise broken(f"{src.name}: decoder dropped frames ({n} of ~{info['duration'] * fps:.0f})")
        written = video_stream(tmp)["duration"]  # an encoder can quit early and still exit 0
        if abs(written - n / fps) > max(0.5, 0.1 * n / fps):
            raise broken(f"{src.name}: output is {written:.1f} s, not {n / fps:.1f} s ({video.name} path)")
        if blurrer.blanked > MAX_BLANK_FRAC * n:
            raise RuntimeError(f"{src.name}: face detector failed on {blurrer.blanked} of {n} frames")
        os.replace(tmp, dst)
    except (OSError, ValueError) as ex:  # a hardware stage that died mid-clip closes its pipe
        if video.hardware:
            raise HwVideoError(f"{src.name} after {n} frames ({video.name} path): {ex}") from ex
        raise
    finally:
        stop.set()
        writer.shutdown(wait=False, cancel_futures=True)
        dec.kill()
        out.kill()
        tmp.unlink(missing_ok=True)
    return n
