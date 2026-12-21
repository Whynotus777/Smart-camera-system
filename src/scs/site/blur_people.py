"""Person boxes for the face blur's fail-safe, so a person whose face the face detector misses (mask, hand,
motion blur, tiny far face) still has a head to pixelate: the live path's stored detections when the clip has
them, else a pinned D-FINE-S run on the CPU. Boxes only, no identity."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from scs.site.blur import Box, fetch_pinned

Person = tuple[Box, np.ndarray | None]  # a person box and, when a pose model ran, its COCO17 keypoints
PeopleSource = Callable[[np.ndarray], list[tuple[Box, np.ndarray | None]]]
Stored = tuple[float, int, int, list[tuple[float, float, float, float]]]  # ts, frame w, h, x1 y1 x2 y2 boxes
ROOT = Path(__file__).resolve().parents[3]
PERSON_MODEL = Path(os.environ.get("SCS_PERSON_MODEL", ROOT / "models" / "dfine-s" / "dfine_s_coco.onnx"))
REPO = "onnx-community/dfine_s_coco-ONNX"  # COCO-only D-FINE-S weights, ONNX export
PERSON_REVISION = "a3cf03147a9b86c78475139115c8ac142577352d"
PERSON_URL = f"https://huggingface.co/{REPO}/resolve/{PERSON_REVISION}/onnx/model.onnx"
PERSON_SHA256 = "cd8a49a945feda6d28c6304ae8ae85c2759ba1d78a5a83a22c5ce8db82ef7238"
INPUT_SIDE = 640  # D-FINE is trained on stretched 640x640 inputs
STORED_TOLERANCE_S = 0.4  # a stored detection older or newer than this is not this frame's


def fetch_person_model(path: Path = PERSON_MODEL) -> Path:
    """Download the pinned D-FINE-S ONNX (41 MB, not committed) unless already present and intact."""
    return fetch_pinned(path, PERSON_URL, PERSON_SHA256)


class PersonBoxes:
    """D-FINE-S person boxes on the CPU through onnxruntime. The confidence is low on purpose: a stray box
    only pixelates a little extra head-sized area, a miss leaks a face. A missing model raises at once, so a
    store without it refuses to export clips instead of blurring faces alone."""

    def __init__(self, conf: float = 0.25, model: Path = PERSON_MODEL) -> None:
        if not model.is_file():
            raise FileNotFoundError(f"{model} missing: run python -m scs.site fetch-models")
        self.conf, self.model = conf, model
        self.session: Any = None

    def __call__(self, bgr: np.ndarray) -> list[Person]:
        import cv2

        if self.session is None:
            import onnxruntime as ort

            self.session = ort.InferenceSession(str(self.model), providers=["CPUExecutionProvider"])
        h, w = bgr.shape[:2]
        x = cv2.resize(bgr, (INPUT_SIDE, INPUT_SIDE), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], np.float32) / 255.0
        logits, boxes = self.session.run(["logits", "pred_boxes"], {"pixel_values": x})
        scores = 1 / (1 + np.exp(-logits[0, :, 0]))  # COCO class 0 is person
        return [((int((cx - bw / 2) * w), int((cy - bh / 2) * h), int(bw * w), int(bh * h)), None)
                for (cx, cy, bw, bh), s in zip(boxes[0], scores, strict=True) if s >= self.conf]


class StoredPeople:
    """Person boxes the live path already detected, looked up by frame time (clip start plus frame count over
    fps); a frame with no stored detection near its time falls back to 'fallback' (D-FINE), so a gap in the
    live data never leaves a head unchecked."""

    def __init__(self, rows: Sequence[Stored], t0: float, fps: float, fallback: PeopleSource) -> None:
        self.rows, self.t0, self.fps, self.fallback = sorted(rows, key=lambda r: r[0]), t0, fps, fallback
        self.frame = self.stored_frames = self.fallback_frames = 0

    def __call__(self, bgr: np.ndarray) -> list[Person]:
        t = self.t0 + self.frame / self.fps
        self.frame += 1
        near = min(self.rows, key=lambda r: abs(r[0] - t), default=None)
        if near is None or abs(near[0] - t) > STORED_TOLERANCE_S:
            self.fallback_frames += 1
            return self.fallback(bgr)
        self.stored_frames += 1
        h, w = bgr.shape[:2]
        sx, sy = w / near[1], h / near[2]
        return [((int(x1 * sx), int(y1 * sy), int((x2 - x1) * sx), int((y2 - y1) * sy)), None)
                for x1, y1, x2, y2 in near[3]]
