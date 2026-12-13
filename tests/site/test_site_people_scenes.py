"""Head coverage and over-blur of the face blur on generated crowd, seated, crouching, far, back scenes."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from scs.site.blur import MODEL_PATH, Box, FaceBlurrer, YuNetFaces
from scs.site.blur_people import PERSON_MODEL, PersonBoxes
from scs.site.config import Privacy

DATA = Path(__file__).parent.parent / "data" / "people"
SCENES = json.loads((DATA / "scenes.json").read_text())
pytestmark = pytest.mark.skipif(  # CI sets SCS_REQUIRE_FACE_EVAL: a missing model fails there
    not (MODEL_PATH.is_file() and PERSON_MODEL.is_file()) and not os.environ.get("SCS_REQUIRE_FACE_EVAL"),
    reason="run python -m scs.site fetch-models",
)
# Head coverage the fallback must reach, and the most pixelated area outside heads (times head area)
GATES = {"crowd1": 1.0, "crowd2": 1.0, "sitting": 1.0, "crouching": 1.0, "distant": 1.0, "back": 1.0}
# Most area pixelated outside heads (times head area); crowd1 pays for whole-person blurs of merged detections
MAX_OUTSIDE = {"crowd1": 6.5, "crouching": 4.5, "distant": 4.5, "back": 4.5, "crowd2": 4.5, "sitting": 4.5}


def measure(scene: str, fallback: bool) -> tuple[float, float]:
    """Share of the scene heads under a pixelated box, and the area pixelated outside them over head area."""
    p = Privacy()
    img = cv2.imread(str(DATA / SCENES[scene]["file"]))
    heads: list[Box] = [tuple(h) for h in SCENES[scene]["heads"]]  # type: ignore[misc]
    b = FaceBlurrer(
        YuNetFaces(p.blur_min_conf, p.blur_work_side, p.blur_dark_conf),
        p.blur_hold_frames,
        people=PersonBoxes(p.blur_people_conf) if fallback else None,
    )
    b(img.copy())
    mask = np.zeros(img.shape[:2], np.uint8)
    for (x, y, w, h), _ in b.active:
        px, py = int(w * b.pad), int(h * b.pad)
        cv2.rectangle(mask, (x - px, y - py), (x + w + px, y + h + py), 1, -1)
    truth = np.zeros_like(mask)
    hit = 0
    for x, y, w, h in heads:
        hit += mask[y : y + h, x : x + w].mean() >= 0.8
        truth[y : y + h, x : x + w] = 1
    return hit / len(heads), float((mask & ~truth).sum()) / float(truth.sum())


@pytest.mark.parametrize("scene", SCENES)
def test_fallback_covers_heads_without_over_blurring(scene: str) -> None:
    face_cov, face_out = measure(scene, fallback=False)
    cov, out = measure(scene, fallback=True)
    print(
        f"SCENE {scene} faces cov={face_cov:.2f} out={face_out:.1f}x, fallback cov={cov:.2f} out={out:.1f}x"
    )
    if scene == "back":
        assert face_cov < 0.5, "a back-facing scene is only covered by the fallback"
    assert cov >= GATES[scene], f"{scene}: {cov:.2f} of heads blurred, gate {GATES[scene]:.2f}"
    assert out <= MAX_OUTSIDE[scene], f"{scene}: {out:.1f}x the head area pixelated outside heads"
