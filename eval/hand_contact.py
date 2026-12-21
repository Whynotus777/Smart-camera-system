"""Hand-window SVM fitted on eye-judged MERL hand boxes; its best in-zone score is an event contact signal."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BOX = 48
_HOG = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)


def padded(gray: np.ndarray) -> np.ndarray:
    """The frame edge-padded by BOX px so every window fits."""
    return cv2.copyMakeBorder(gray, BOX, BOX, BOX, BOX, cv2.BORDER_REPLICATE)


def window(pad: np.ndarray, cx: float, cy: float) -> np.ndarray:
    """HOG of the BOX px square centred on (cx, cy) of a padded frame."""
    x, y = int(cx) + BOX - BOX // 2, int(cy) + BOX - BOX // 2
    return np.asarray(_HOG.compute(cv2.resize(pad[y : y + BOX, x : x + BOX], (32, 32)))).ravel()


def fit(feats: Sequence[np.ndarray], hand: Sequence[bool]) -> Any:
    """Linear SVM, class-balanced; the signed distance to its margin is the hand score."""
    y = np.array([1 if h else -1 for h in hand], np.int32)
    svm = cv2.ml.SVM_create()  # type: ignore[attr-defined]
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(0.1)
    svm.setClassWeights(np.array([len(y) / (2 * (y == c).sum()) for c in (-1, 1)], np.float32))
    svm.train(np.array(feats, np.float32), cv2.ml.ROW_SAMPLE, y)
    return svm


def score(svm: Any, feats: np.ndarray) -> np.ndarray:
    """Hand score per row of feats; positive means hand."""
    return -svm.predict(np.asarray(feats, np.float32), flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)[1].ravel()


def zone_windows(
    zone_px: tuple[float, float, float, float], people: Sequence[Sequence[float]], stride: int = 16
) -> list[tuple[float, float]]:
    """Window centres on a stride grid over the zone that fall inside a person box."""
    x0, y0, x1, y1 = zone_px
    return [
        (float(x), float(y))
        for x in np.arange(x0, x1, stride)
        for y in np.arange(y0, y1, stride)
        if any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in people)
    ]


def read_boxes(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]
