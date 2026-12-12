"""Measures the face-blur stage's recall on a labeled public image set and gates it on a config threshold, so
a detector change that lets faces through fails CI instead of shipping unblurred faces in exported clips.

A face counts as recalled when at least half its area falls inside the regions the blur stage would pixelate:
the detector's boxes grown by the blurrer's own padding (blur.padded), so this scores what actually leaves
the box and not raw detector IoU. Faces under `MIN_FACE_PX` on the short side are reported separately and
not gated: below that no cheap detector is reliable and overhead faces are rarely larger.

The set is Open Images validation: Human-face boxes (CC BY 4.0) on images the Open Images index lists as
CC BY 2.0, minus images with group-of or depiction boxes. `fetch` downloads it into data/face_eval
(git-ignored, ~25 MB) with per-image attribution; nothing here computes embeddings or identifies anyone.

    python -m scs.site.blur_eval fetch [--n 200]
    python -m scs.site.blur_eval score [--config configs/stores/store-zero.yaml]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scs.site.blur import Box, Detector, YuNetFaces, padded
from scs.site.config import StoreConfig

REPO = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("SCS_FACE_EVAL_DIR", REPO / "data" / "face_eval"))
BASE = "https://storage.googleapis.com/openimages"
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"
FACE = "/m/0dzct"  # Open Images "Human face"
CC_BY_2 = "https://creativecommons.org/licenses/by/2.0/"
MIN_FACE_PX = 32
COVER = 0.5  # share of a face's area the blur must cover to count it as hidden


def _rows(url: str):
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (fixed https URLs)
        yield from csv.DictReader(io.TextIOWrapper(r, encoding="utf-8"))


def candidates() -> tuple[dict[str, list[tuple[float, float, float, float]]], dict[str, dict]]:
    """Image id -> normalised face boxes, and image id -> index row, for clean CC BY 2.0 images."""
    meta = {r["ImageID"]: r for r in _rows(f"{BASE}/2018_04/validation/validation-images-with-rotation.csv")
            if r["License"] == CC_BY_2 and r["Rotation"] in ("", "0.0")}
    boxes: dict[str, list[tuple[float, float, float, float]]] = {}
    unclean: set[str] = set()
    for r in _rows(f"{BASE}/v5/validation-annotations-bbox.csv"):
        if r["LabelName"] != FACE or r["ImageID"] not in meta:
            continue
        if r["IsGroupOf"] == "1" or r["IsDepiction"] == "1":
            unclean.add(r["ImageID"])  # unlabeled crowd or a drawn face: not a fair denominator
        x0, y0, x1, y1 = (float(r[k]) for k in ("XMin", "YMin", "XMax", "YMax"))
        boxes.setdefault(r["ImageID"], []).append((x0, y0, x1, y1))
    return {i: b for i, b in boxes.items() if i not in unclean}, meta


def fetch(n: int = 200, seed: int = 0, dest: Path = DATA_DIR) -> int:
    """Download n images with their face boxes (pixels) and attribution; returns how many were saved."""
    import cv2

    boxes, meta = candidates()
    ids = sorted(boxes)
    random.Random(seed).shuffle(ids)  # noqa: S311 (a reproducible sample, not security)
    (dest / "images").mkdir(parents=True, exist_ok=True)

    def get(i: str) -> tuple[str, list[list[int]], str] | None:
        path = dest / "images" / f"{i}.jpg"
        try:
            if not path.exists():
                with urllib.request.urlopen(IMAGE_URL.format(i), timeout=60) as r:  # noqa: S310
                    path.write_bytes(r.read())
            img = cv2.imread(str(path))
        except OSError:
            return None
        if img is None:
            return None
        h, w = img.shape[:2]
        px = [[round(x0 * w), round(y0 * h), round((x1 - x0) * w), round((y1 - y0) * h)]
              for x0, y0, x1, y1 in boxes[i]]
        return i, px, hashlib.sha256(path.read_bytes()).hexdigest()

    got: list[tuple[str, list[list[int]], str]] = []
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(ids), n):  # a batch at a time, so only dead links cost extra downloads
            got += [g for g in pool.map(get, ids[start: start + n - len(got)]) if g]
            if len(got) >= n:
                break
    index = {i: {"faces": px, "sha256": digest, "license": CC_BY_2, "author": meta[i]["Author"],
                 "source": meta[i]["OriginalLandingURL"]} for i, px, digest in got}
    (dest / "index.json").write_text(json.dumps(index, indent=1))
    return len(index)


def load(dest: Path = DATA_DIR) -> list[tuple[Path, list[Box]]]:
    index = json.loads((dest / "index.json").read_text())
    return [(dest / "images" / f"{i}.jpg", [(x, y, w, h) for x, y, w, h in v["faces"]])
            for i, v in sorted(index.items())]


@dataclass
class Recall:
    images: int
    faces: int
    recalled: int
    gated_faces: int  # faces with a short side >= MIN_FACE_PX
    gated_recalled: int
    stray_boxes_per_image: float  # detections that touch no face, a cost in pointless pixelation
    false_blur_pct: float  # mean share of each image pixelated although no labeled face is there
    detect_ms: float  # mean detector time per image

    @property
    def recall(self) -> float:
        return self.gated_recalled / self.gated_faces if self.gated_faces else 0.0

    @property
    def recall_all_sizes(self) -> float:
        return self.recalled / self.faces if self.faces else 0.0


def score(detect: Detector, items: list[tuple[Path, list[Box]]], pad: float = 0.35) -> Recall:
    """Run the blur stage's detector on every image and count the faces its padded boxes would hide."""
    import cv2

    faces = hidden = gated = gated_hidden = stray = 0
    spare = spent = 0.0
    for path, truth in items:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(path)
        mask = np.zeros(img.shape[:2], bool)
        t0 = time.perf_counter()
        found = detect(img)
        spent += time.perf_counter() - t0
        for b in found:
            x0, y0, x1, y1 = padded(b, pad, img.shape)
            mask[y0:y1, x0:x1] = True
        face_area = np.zeros_like(mask)
        for b in truth:
            x0, y0, x1, y1 = padded(b, pad, img.shape)
            face_area[y0:y1, x0:x1] = True
        spare += (mask & ~face_area).mean()
        for x, y, w, h in truth:
            ok = bool(mask[max(0, y): y + h, max(0, x): x + w].sum() >= COVER * w * h)
            faces += 1
            hidden += ok
            if min(w, h) >= MIN_FACE_PX:
                gated += 1
                gated_hidden += ok
        stray += sum(not any(_touch(b, t) for t in truth) for b in found)
    n = max(1, len(items))
    return Recall(len(items), faces, hidden, gated, gated_hidden, stray / n, 100 * spare / n,
                  1000 * spent / n)


def frame_ms(detect: Detector, threads: int, runs: int = 10) -> float:
    """Detector time on one 3840x2160 frame (the store's cameras) with OpenCV limited to `threads`."""
    import cv2

    frame = np.random.default_rng(0).integers(0, 255, (2160, 3840, 3), dtype=np.uint8)
    cv2.setNumThreads(threads)
    detect(frame)
    t0 = time.perf_counter()
    for _ in range(runs):
        detect(frame)
    return 1000 * (time.perf_counter() - t0) / runs


def _touch(a: Box, b: Box) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def passes(result: Recall, min_recall: float) -> bool:
    return result.gated_faces > 0 and result.recall >= min_recall


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scs.site.blur_eval", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--n", type=int, default=200)
    s = sub.add_parser("score")
    s.add_argument("--config", default=str(REPO / "configs/stores/store-zero.yaml"))
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        print(f"{fetch(a.n)} images -> {DATA_DIR}")
        return 0
    cfg = StoreConfig.load(a.config)
    p = cfg.privacy
    detect = YuNetFaces(p.blur_min_conf, p.blur_work_side)
    result = score(detect, load())
    ok = passes(result, p.blur_min_recall)
    print(f"{result.images} images, {result.faces} faces; recall of faces >= {MIN_FACE_PX}px: "
          f"{result.recall:.3f} ({result.gated_recalled}/{result.gated_faces}), all sizes: "
          f"{result.recall_all_sizes:.3f}; stray boxes/image {result.stray_boxes_per_image:.2f}, false blur "
          f"{result.false_blur_pct:.1f} % of the frame; {result.detect_ms:.0f} ms/image, 4K frame "
          f"{frame_ms(detect, 1):.0f} ms (1 thread) / {frame_ms(detect, os.cpu_count() or 1):.0f} ms "
          f"({os.cpu_count()} threads); gate {p.blur_min_recall}: {'PASS' if ok else 'FAIL'}")
    return int(not ok)


if __name__ == "__main__":
    sys.exit(main())
