"""CPU D-FINE-S person boxes for the face blur's fail-safe: a person whose face the face detector misses
(mask, hand, motion blur, tiny far face) still has a head to pixelate. Boxes only, no identity."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from scs.site.blur import Box

Person = tuple[Box, np.ndarray | None]  # a person box and, when a pose model ran, its COCO17 keypoints
ROOT = Path(__file__).resolve().parents[3]
PERSON_MODEL = Path(os.environ.get("SCS_PERSON_MODEL", ROOT / "models" / "dfine-s" / "dfine.onnx"))
INPUT_SIDE = 640  # D-FINE's fixed square input


class PersonBoxes:
    """D-FINE-S person boxes on the CPU through onnxruntime. The confidence is low on purpose: a stray box
    only pixelates a little extra head-sized area, a miss leaks a face."""

    def __init__(self, conf: float = 0.25, model: Path = PERSON_MODEL) -> None:
        import onnxruntime as ort

        if not model.is_file():
            raise FileNotFoundError(f"{model} missing: python -m scs.perception.detect_export dfine")
        self.conf = conf
        self.session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])

    def __call__(self, bgr: np.ndarray) -> list[Person]:
        import cv2

        h, w = bgr.shape[:2]
        x = cv2.resize(bgr, (INPUT_SIDE, INPUT_SIDE), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], np.float32) / 255.0
        scores, boxes = self.session.run(["scores", "boxes"], {"pixel_values": x})
        sx, sy = w / INPUT_SIDE, h / INPUT_SIDE
        return [((int(x0 * sx), int(y0 * sy), int((x1 - x0) * sx), int((y1 - y0) * sy)), None)
                for (x0, y0, x1, y1), s in zip(boxes[0], scores[0], strict=True) if s >= self.conf]
