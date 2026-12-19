"""Scores face blur on real video, where a face missed on one frame is still covered by neighbouring frames'
boxes, so what temporal blur saves and costs is measured on clips and not assumed from still photos.

The set is AVA ActiveSpeaker (Google/CVDF; labels CC BY 4.0, YouTube movie clips): per-frame face boxes on
15 minutes of dense labels per video. `fetch` cuts 6 s, 15 fps clips over HTTP range requests into
data/face_video (git-ignored), audio dropped at the cut. Frames are scored under the store-condition variants
(IR, low light, motion; blur_variants) three ways: each frame alone, with the fixed-box hold the blurrer
ships, and with the IoU tracker of blur_track.py (measured, not shipped). A face is hidden on a frame
when at least `COVER` of its labeled box is blurred; whole-box coverage is reported too, but the labels
include hair and ears that no detector box covers. Faces under `MIN_FACE_PX` are not scored.

    python -m scs.site.blur_video_eval fetch [--n 12]
    python -m scs.site.blur_video_eval score [--config configs/stores/store-zero.yaml]
"""

from __future__ import annotations

import argparse
import bz2
import csv
import io
import json
import os
import random
import subprocess
import sys
import tarfile
import time
import urllib.request
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scs.app.source import FFMPEG
from scs.site.blur import PAD, Box, Scored, YuNetFaces, padded
from scs.site.blur_eval import COVER, MIN_FACE_PX, TRUTH_PAD
from scs.site.blur_track import FaceTracker
from scs.site.blur_variants import VARIANTS
from scs.site.config import Privacy, StoreConfig

REPO = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("SCS_FACE_VIDEO_DIR", REPO / "data" / "face_video"))
S3 = "https://s3.amazonaws.com/ava-dataset"
ANNOTATIONS = f"{S3}/annotations/ava_activespeaker_val_v1.0.tar.bz2"
FILE_NAMES = f"{S3}/annotations/ava_speech_file_names_v1.txt"
VIDEO_VARIANTS = ("clean", "ir", "low_light", "motion")
MODES = ("frame", "hold", "track")
FPS, SECONDS = 15, 6
LABELED_FROM, LABELED_TO = 905, 1790  # AVA labels seconds 900-1800 of each video; stay clear of the edges
Row = tuple[float, str, tuple[float, float, float, float]]  # time, entity id, normalised x0 y0 x1 y1


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (fixed https URLs)
        return r.read()


def label_rows() -> dict[str, list[Row]]:
    """Video id -> label rows of the AVA ActiveSpeaker val split."""
    rows: dict[str, list[Row]] = defaultdict(list)
    with tarfile.open(fileobj=io.BytesIO(bz2.decompress(_get(ANNOTATIONS)))) as tar:
        for m in tar.getmembers():
            if m.isfile() and (f := tar.extractfile(m)):
                for r in csv.reader(io.TextIOWrapper(f, "utf-8")):
                    x0, y0, x1, y1 = (float(v) for v in r[2:6])
                    rows[r[0]].append((float(r[1]), r[7], (x0, y0, x1, y1)))
    return rows


def labeled(times: list[float], t: float, tol: float = 0.05) -> bool:
    """True if some label lies within `tol` seconds of `t` (`times` is sorted)."""
    i = bisect_left(times, t)
    return any(abs(times[j] - t) <= tol for j in (i - 1, i) if 0 <= j < len(times))


def window_starts(rows: list[Row]) -> list[int]:
    """Start seconds whose clip has a labeled face on at least 90 % of its frames."""
    times = sorted({t for t, _, _ in rows})
    return [s for s in range(LABELED_FROM, LABELED_TO - SECONDS)
            if sum(labeled(times, s + i / FPS) for i in range(SECONDS * FPS)) >= 0.9 * SECONDS * FPS]


def faces_per_frame(rows: list[Row], start: int, count: int, w: int, h: int) -> list[list[list[int]]]:
    """For each frame, every labeled face (x, y, w, h in pixels) whose track has a label within 50 ms."""
    tracks: dict[str, list[tuple[float, tuple[float, float, float, float]]]] = defaultdict(list)
    for t, entity, box in rows:
        if start - 1 <= t <= start + SECONDS + 1:
            tracks[entity].append((t, box))
    out = []
    for i in range(count):
        t, here = start + i / FPS, []
        for track in tracks.values():
            tt, (x0, y0, x1, y1) = min(track, key=lambda r: abs(r[0] - t))
            if abs(tt - t) <= 0.05:
                here.append([round(x0 * w), round(y0 * h), round((x1 - x0) * w), round((y1 - y0) * h)])
        out.append(here)
    return out


def fetch(n: int = 12, seed: int = 0, dest: Path = DATA_DIR) -> int:
    """Cut n clips with their per-frame face boxes and attribution; returns how many were saved."""
    import cv2

    names = {Path(f).stem: f for f in _get(FILE_NAMES).decode().split()}
    labels = label_rows()
    rng = random.Random(seed)  # noqa: S311 (a reproducible sample, not security)
    ids = sorted(v for v in labels if v in names)
    rng.shuffle(ids)
    dest.mkdir(parents=True, exist_ok=True)
    index: dict[str, dict] = {}
    for vid in ids:
        if len(index) >= n:
            break
        if not (starts := window_starts(labels[vid])):
            continue
        start = rng.choice(starts)
        path = dest / f"{vid}_{start}.mp4"
        if not path.exists():  # a cached clip is reused; a failed cut leaves no half-written file behind
            part = path.with_suffix(".part.mp4")
            try:
                subprocess.run([FFMPEG, *"-v error -y -nostdin -ss".split(), str(start),  # noqa: S603
                                "-i", f"{S3}/trainval/{names[vid]}", "-t", str(SECONDS), "-r", str(FPS),
                                *"-an -c:v libx264 -crf 14 -preset veryfast".split(), str(part)],
                               check=True, timeout=300)
            except (subprocess.SubprocessError, OSError):
                part.unlink(missing_ok=True)
                continue
            part.replace(path)
        cap = cv2.VideoCapture(str(path))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        index[path.name] = {"video": vid, "start": start, "width": w, "height": h,
                            "faces": faces_per_frame(labels[vid], start, count, w, h),
                            "license": "AVA ActiveSpeaker labels CC BY 4.0; YouTube source via CVDF mirror"}
    (dest / "index.json").write_text(json.dumps(index))
    return len(index)


@dataclass
class Clip:
    path: Path
    faces: list[list[Box]]  # labeled faces per frame


def load(dest: Path = DATA_DIR) -> list[Clip]:
    index = json.loads((dest / "index.json").read_text())
    return [Clip(dest / name, [[(x, y, w, h) for x, y, w, h in f] for f in v["faces"]])
            for name, v in sorted(index.items())]


def frames(clip: Clip, variant: str) -> Iterator[np.ndarray]:
    """The clip's frames under a store-condition variant, each degraded independently (seeded per clip)."""
    import cv2

    rng, apply = np.random.default_rng(0), VARIANTS[variant]
    cap = cv2.VideoCapture(str(clip.path))
    try:
        for _ in clip.faces:
            ok, img = cap.read()
            if not ok:
                return
            yield apply(img, [], rng)[0]
    finally:
        cap.release()


Scan = list[tuple[list[Scored], bool]]  # per frame: every detection above the floor, and whether it is dark


def detect_clip(detector: YuNetFaces, clip: Clip, variant: str) -> tuple[Scan, tuple[int, int]]:
    out, shape = [], (0, 0)
    for f in frames(clip, variant):
        out.append(detector.detect(f))
        shape = (f.shape[0], f.shape[1])
    return out, shape


@dataclass
class VideoRecall:
    faces: int = 0  # labeled faces >= MIN_FACE_PX, summed over frames
    covered: int = 0  # at least COVER of the face box blurred
    whole: int = 0  # every pixel of the face box blurred
    frames: int = 0  # frames with a gated face
    clean_frames: int = 0  # ... where every gated face is covered
    spare_pct: float = 0.0  # summed share of each frame blurred outside labeled faces
    n: int = 0
    mode_us: float = 0.0  # CPU per frame of turning detections into blur boxes

    @property
    def recall(self) -> float:
        return self.covered / self.faces if self.faces else 0.0

    @property
    def recall_whole(self) -> float:
        return self.whole / self.faces if self.faces else 0.0

    @property
    def frame_recall(self) -> float:
        return self.clean_frames / self.frames if self.frames else 0.0

    @property
    def false_blur_pct(self) -> float:
        return self.spare_pct / self.n if self.n else 0.0


def blurred_boxes(mode: str, dets: Scan, p: Privacy) -> Iterator[list[Box]]:
    """Per-frame blur boxes for `mode`: each frame alone, the fixed hold of `p.blur_hold_frames`, or the
    tracker (any detection above the detector's floor may extend a track; `p.blur_min_conf` starts one)."""
    tracker = FaceTracker(p.blur_hold_frames)
    held: list[list[Box]] = []
    for found, dark in dets:
        alone = [b for b, c in found if c >= (p.blur_dark_conf if dark else p.blur_min_conf)]
        if mode == "frame":
            yield alone
        elif mode == "hold":
            held = [*held[-p.blur_hold_frames:], alone] if p.blur_hold_frames else [alone]
            yield [b for boxes in held for b in boxes]
        else:
            yield tracker.update(found, p.blur_min_conf)


def score(boxes: Iterator[list[Box]], clip: Clip, shape: tuple[int, int], into: VideoRecall,
          pad: float = PAD) -> VideoRecall:
    """Add one clip's frames to `into`: faces hidden, frames fully hidden, false blur outside the faces."""
    for found, truth in zip(boxes, clip.faces, strict=False):
        mask = np.zeros(shape, bool)
        for b in found:
            x0, y0, x1, y1 = padded(b, pad, shape)
            mask[y0:y1, x0:x1] = True
        legit = np.zeros(shape, bool)
        for b in truth:
            x0, y0, x1, y1 = padded(b, TRUTH_PAD, shape)
            legit[y0:y1, x0:x1] = True
        into.spare_pct += 100 * (mask & ~legit).mean()
        into.n += 1
        gated = [(x, y, w, h) for x, y, w, h in truth if min(w, h) >= MIN_FACE_PX]
        into.frames += bool(gated)
        every = True
        for x, y, w, h in gated:
            area = max(1, min(h, shape[0] - y) * min(w, shape[1] - x))
            seen = int(mask[y: y + h, x: x + w].sum())
            into.faces += 1
            into.covered += seen >= COVER * area
            into.whole += seen >= area
            every &= seen >= COVER * area
        into.clean_frames += bool(gated) and every
    return into


def score_all(detector: YuNetFaces, clips: list[Clip], p: Privacy) -> dict[str, dict[str, VideoRecall]]:
    """variant -> mode -> VideoRecall; the detector runs once per frame and every mode reuses its output."""
    out = {v: {m: VideoRecall() for m in MODES} for v in VIDEO_VARIANTS}
    for v in VIDEO_VARIANTS:
        for clip in clips:
            dets, shape = detect_clip(detector, clip, v)
            for m in MODES:
                t0 = time.process_time()
                boxes = list(blurred_boxes(m, dets, p))
                out[v][m].mode_us += 1e6 * (time.process_time() - t0) / max(1, len(dets))
                score(iter(boxes), clip, shape, out[v][m])
    return out


def gates(p: Privacy) -> dict[str, float]:
    floors = dict(p.blur_min_video_recall_by_variant)
    if set(floors) != set(VIDEO_VARIANTS):
        raise ValueError(f"video gates must cover exactly {sorted(VIDEO_VARIANTS)}, got {sorted(floors)}")
    return floors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scs.site.blur_video_eval",
                                 description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch").add_argument("--n", type=int, default=12)
    sub.add_parser("score").add_argument("--config", default=str(REPO / "configs/stores/store-zero.yaml"))
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        print(f"{fetch(a.n)} clips -> {DATA_DIR}")
        return 0
    p = StoreConfig.load(a.config).privacy
    floors = gates(p)
    detector = YuNetFaces(p.blur_min_conf, p.blur_work_side, p.blur_dark_conf)
    results = score_all(detector, load(), p)
    print(f"{'variant':10} {'mode':6} {'recall':>7} {'whole box':>9} {'frames ok':>9} {'false blur':>10} "
          f"{'us/frame':>8} {'gate':>5}")
    bad = False
    for v, modes in results.items():
        for m, r in modes.items():
            ok = m != "hold" or r.recall >= floors[v]
            bad |= not ok
            print(f"{v:10} {m:6} {r.recall:>7.3f} {r.recall_whole:>9.3f} {r.frame_recall:>9.3f} "
                  f"{r.false_blur_pct:>9.1f}% {r.mode_us:>8.0f} {floors[v] if m == 'hold' else '':>5} "
                  f"{'' if ok else 'FAIL'}")
    first = results[VIDEO_VARIANTS[0]]["hold"]
    print(f"{first.faces} labeled faces >= {MIN_FACE_PX}px in {first.n} frames per variant")
    return int(bad)


if __name__ == "__main__":
    sys.exit(main())
