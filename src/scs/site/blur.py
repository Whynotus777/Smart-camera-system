"""Optional face blur for exported training clips, using face locations only and never identity, so
clips can leave the box without exposing who was in them.

OpenCV's bundled Haar cascades (frontal + profile) find face boxes on the CPU with no downloaded
weights and no identity features. Boxes are padded and held for a few frames after the last hit,
so one missed detection doesn't flash an unblurred face, and pixelation (not a light Gaussian)
makes the region unrecoverable. This is a baseline: overhead views show few frontal faces, and a
stronger detection-only model with measured recall is a handoff ticket.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np

from scs.app.source import FFMPEG, FFPROBE, die_with_parent

Box = tuple[int, int, int, int]  # x, y, w, h in frame pixels
Detector = Callable[[np.ndarray], list[Box]]


class HaarFaces:
    """Face *detector* (boxes only) from OpenCV's bundled cascades, run on a downscaled grey frame."""

    def __init__(self, work_width: int = 960, min_face_frac: float = 0.012) -> None:
        import cv2

        root = Path(cv2.data.haarcascades)  # type: ignore[attr-defined]
        self.cascades = [cv2.CascadeClassifier(str(root / n))  # type: ignore[attr-defined]
                         for n in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml")]
        self.work_width, self.min_face_frac = work_width, min_face_frac

    def __call__(self, bgr: np.ndarray) -> list[Box]:
        import cv2

        s = min(1.0, self.work_width / bgr.shape[1])
        grey = cv2.equalizeHist(cv2.cvtColor(cv2.resize(bgr, None, fx=s, fy=s), cv2.COLOR_BGR2GRAY))
        side = max(12, int(self.min_face_frac * grey.shape[1]))
        boxes: list[Box] = []
        for flip in (False, True):  # the profile cascade only sees one side; mirror for the other
            img = np.ascontiguousarray(grey[:, ::-1]) if flip else grey
            for c in self.cascades:
                for x, y, w, h in c.detectMultiScale(img, 1.1, 4, minSize=(side, side)):
                    x = img.shape[1] - x - w if flip else x
                    boxes.append((int(x / s), int(y / s), int(w / s), int(h / s)))
        return boxes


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


class FaceBlurrer:
    """Stateful per clip: blurs this frame's detections plus any seen in the last `hold_frames` frames."""

    def __init__(self, detect: Detector | None = None, hold_frames: int = 8, pad: float = 0.35) -> None:
        self.detect = detect or HaarFaces()
        self.hold_frames, self.pad = hold_frames, pad
        self.active: list[tuple[Box, int]] = []
        self.faces_seen = 0

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        found = self.detect(bgr)
        self.faces_seen += len(found)
        held = [(b, ttl - 1) for b, ttl in self.active if ttl > 1]
        self.active = held + [(b, self.hold_frames) for b in found]
        for b, _ in self.active:
            pixelate(bgr, b, self.pad)
        return bgr


def video_stream(path: Path) -> dict:
    """First video stream's codec_name, width, height and avg_frame_rate, plus the container duration."""
    fields = "stream=codec_name,width,height,avg_frame_rate:format=duration"
    out = subprocess.run([FFPROBE, *"-v error -select_streams v:0 -of json".split(),  # noqa: S603
                          "-show_entries", fields, str(path)],
                         capture_output=True, text=True, check=True, timeout=60)
    j = json.loads(out.stdout)
    return {**j["streams"][0], "duration": float(j.get("format", {}).get("duration") or 0)}


def blur_video(src: Path, dst: Path, blurrer: FaceBlurrer) -> int:
    """Decode `src`, blur every frame, write browser-playable H.264 to `dst` atomically; returns frames."""
    info = video_stream(src)
    w, h = int(info["width"]), int(info["height"])
    num, den = (info.get("avg_frame_rate") or "15/1").split("/")
    fps = (float(num) / float(den)) if float(den or 0) else 15.0
    enc = os.environ.get("SCS_ENCODER", "libx264")
    preset = "p4" if enc.endswith("nvenc") else "veryfast"
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.blur.mp4")
    dec = subprocess.Popen([FFMPEG, *"-v error -nostdin -i".split(), str(src),  # noqa: S603
                            *"-map 0:v:0 -f rawvideo -pix_fmt bgr24 -".split()],
                           stdout=subprocess.PIPE, preexec_fn=die_with_parent)
    dims = f"{w}x{h}"
    out = subprocess.Popen([FFMPEG, *"-v error -y -f rawvideo -pix_fmt bgr24 -s".split(), dims,  # noqa: S603
                            "-r", f"{fps:.3f}", "-i", "-", "-an", "-c:v", enc, "-preset", preset,
                            *"-pix_fmt yuv420p -movflags +faststart".split(), str(tmp)],
                           stdin=subprocess.PIPE, preexec_fn=die_with_parent)
    assert dec.stdout is not None and out.stdin is not None
    n, size = 0, w * h * 3
    try:
        while len(buf := dec.stdout.read(size)) == size:
            out.stdin.write(blurrer(np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()).tobytes())
            n += 1
        out.stdin.close()
        if dec.wait(60) or out.wait(300) or n == 0:
            raise RuntimeError(f"blur re-encode failed for {src.name} after {n} frames")
        os.replace(tmp, dst)
    finally:
        dec.kill()
        out.kill()
        tmp.unlink(missing_ok=True)
    return n
