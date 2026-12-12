"""Blur recall harness: the scoring counts what the blur stage would actually pixelate, the gate fails below
the config threshold, and the store's detector must meet the threshold on the public Open Images face set."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError
from site_helpers import STORE_ZERO, store_dict

from scs.site import blur_eval
from scs.site.blur import MODEL_PATH, Box, YuNetFaces
from scs.site.config import StoreConfig


def image(tmp_path: Path) -> Path:
    p = tmp_path / "img.jpg"
    cv2.imwrite(str(p), np.full((300, 300, 3), 128, np.uint8))
    return p


def run(tmp_path: Path, found: list[Box], truth: list[Box]) -> blur_eval.Recall:
    return blur_eval.score(lambda _: found, [(image(tmp_path), truth)])


def test_a_face_the_detector_boxes_is_recalled_and_a_miss_is_not(tmp_path: Path):
    face = (100, 100, 60, 60)
    assert run(tmp_path, [face], [face]).recall == 1.0
    assert run(tmp_path, [], [face]).recall == 0.0
    assert run(tmp_path, [(300 - 40, 0, 40, 40)], [face]).recall == 0.0  # box elsewhere in the frame


def test_padding_counts_because_the_blur_stage_grows_every_box(tmp_path: Path):
    face = (100, 100, 60, 60)
    half = (100, 100, 30, 60)  # alone it covers half the face; the blurrer's 35 % padding covers 2/3
    assert run(tmp_path, [half], [face]).recall == 1.0
    sliver = (100, 100, 10, 60)
    assert run(tmp_path, [sliver], [face]).recall == 0.0


def test_small_faces_are_reported_but_not_gated(tmp_path: Path):
    big, small = (100, 100, 60, 60), (10, 10, 20, 20)
    r = run(tmp_path, [big], [big, small])
    assert (r.faces, r.recalled, r.gated_faces) == (2, 1, 1) and r.recall == 1.0 and r.recall_all_sizes == 0.5


def test_stray_boxes_are_counted(tmp_path: Path):
    face = (100, 100, 60, 60)
    assert run(tmp_path, [face, (0, 0, 20, 20), (250, 250, 20, 20)], [face]).stray_boxes_per_image == 2.0


def test_gate_fails_below_the_threshold_and_with_nothing_to_measure(tmp_path: Path):
    face = (100, 100, 60, 60)
    hit, miss = run(tmp_path, [face], [face, (200, 200, 60, 60)]), run(tmp_path, [], [face])
    assert hit.recall == 0.5 and blur_eval.passes(hit, 0.5) and not blur_eval.passes(hit, 0.51)
    assert miss.recall == 0.0 and not blur_eval.passes(miss, 0.1)
    assert not blur_eval.passes(run(tmp_path, [], []), 0.0)  # an empty eval set must not pass silently


def test_threshold_is_validated_config(tmp_path: Path):
    with pytest.raises(ValidationError):
        StoreConfig.model_validate(store_dict(tmp_path, privacy={"blur_min_recall": 1.2}))
    assert StoreConfig.load(STORE_ZERO).privacy.blur_min_recall >= 0.95  # a real gate, not the 0 default


def test_detector_recall_on_open_images_meets_the_store_threshold():
    if not ((blur_eval.DATA_DIR / "index.json").is_file() and MODEL_PATH.is_file()):
        if os.environ.get("SCS_REQUIRE_FACE_EVAL"):
            pytest.fail("face eval set or model missing: blur_eval fetch, then scs.site fetch-models")
        pytest.skip("not fetched: python -m scs.site.blur_eval fetch; python -m scs.site fetch-models")
    p = StoreConfig.load(STORE_ZERO).privacy
    need = p.blur_min_recall
    r = blur_eval.score(YuNetFaces(p.blur_min_conf, p.blur_work_side), blur_eval.load())
    assert r.gated_faces >= 200, "the eval set is too small to gate on"
    assert blur_eval.passes(r, need), f"blur recall {r.recall:.3f} < {need}"
