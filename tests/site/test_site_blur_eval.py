"""Blur recall harness: the scoring counts what the blur stage would actually pixelate, the gate fails below
the config threshold, the store-condition variants keep their labels true, and the store's detector must meet
the threshold on the public Open Images face set clean and under every variant."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from site_helpers import STORE_ZERO, store_dict

from scs.site import blur_eval, blur_variants
from scs.site.blur import MODEL_PATH, Box, YuNetFaces, is_dark_or_gray
from scs.site.config import StoreConfig


def run(found: list[Box], truth: list[Box]) -> blur_eval.Recall:
    return blur_eval.score(lambda _: found, [(np.full((300, 300, 3), 128, np.uint8), truth)])


def test_a_face_the_detector_boxes_is_recalled_and_a_miss_is_not():
    face = (100, 100, 60, 60)
    assert run([face], [face]).recall == 1.0
    assert run([], [face]).recall == 0.0
    assert run([(300 - 40, 0, 40, 40)], [face]).recall == 0.0  # box elsewhere in the frame


def test_padding_counts_because_the_blur_stage_grows_every_box():
    face = (100, 100, 60, 60)
    half = (100, 100, 30, 60)  # alone it covers half the face; the blurrer's 35 % padding covers 2/3
    assert run([half], [face]).recall == 1.0
    sliver = (100, 100, 10, 60)
    assert run([sliver], [face]).recall == 0.0


def test_small_faces_are_reported_but_not_gated():
    big, small = (100, 100, 60, 60), (10, 10, 20, 20)
    r = run([big], [big, small])
    assert (r.faces, r.recalled, r.gated_faces) == (2, 1, 1) and r.recall == 1.0 and r.recall_all_sizes == 0.5


def test_stray_boxes_are_counted():
    face = (100, 100, 60, 60)
    assert run([face, (0, 0, 20, 20), (250, 250, 20, 20)], [face]).stray_boxes_per_image == 2.0


def test_gate_fails_below_the_threshold_and_with_nothing_to_measure():
    face = (100, 100, 60, 60)
    hit, miss = run([face], [face, (200, 200, 60, 60)]), run([], [face])
    assert hit.recall == 0.5 and blur_eval.passes(hit, 0.5) and not blur_eval.passes(hit, 0.51)
    assert miss.recall == 0.0 and not blur_eval.passes(miss, 0.1)
    assert not blur_eval.passes(run([], []), 0.0)  # an empty eval set must not pass silently


def test_threshold_is_validated_config(tmp_path: Path):
    with pytest.raises(ValidationError):
        StoreConfig.model_validate(store_dict(tmp_path, privacy={"blur_min_recall": 1.2}))
    assert StoreConfig.load(STORE_ZERO).privacy.blur_min_recall >= 0.95  # a real gate, not the 0 default


def test_every_variant_has_a_gate_and_unknown_or_missing_ones_are_refused():
    p = StoreConfig.load(STORE_ZERO).privacy
    assert blur_eval.gates(p).keys() == blur_variants.VARIANTS.keys()
    floors = blur_eval.gates(p)
    assert floors["clean"] >= 0.95 and min(floors.values()) >= 0.9  # one frame alone; the video gates are higher
    with pytest.raises(ValueError, match="cover exactly"):
        blur_eval.gates(p.model_copy(update={"blur_min_recall_by_variant": {"ir": 0.9}}))
    with pytest.raises(ValidationError):
        StoreConfig.model_validate(store_dict(Path("."), privacy={"blur_min_recall_by_variant": {"ir": 1.5}}))


def test_variants_keep_the_labels_on_the_faces():
    rng = np.random.default_rng(0)
    img = np.full((400, 600, 3), 128, np.uint8)
    img[100:200, 250:350] = (30, 60, 200)  # a red "face"
    face = [(250, 100, 100, 100)]
    out, moved = blur_variants.overhead(img, face, rng)
    x, y, w, h = moved[0]
    assert out.shape == img.shape and w < 100 and tuple(out[y + h // 2, x + w // 2]) == (30, 60, 200)
    out, moved = blur_variants.wide_4k(img, face, rng)
    x, y, w, h = moved[0]
    assert out.shape[:2] == blur_variants.FRAME_4K and tuple(out[y + h // 2, x + w // 2]) == (30, 60, 200)
    gray, _ = blur_variants.ir(img, face, rng)
    assert (gray[..., 0] == gray[..., 1]).all() and is_dark_or_gray(gray) and not is_dark_or_gray(img)
    dark, _ = blur_variants.low_light(img, face, rng)
    assert dark.mean() < img.mean() / 2 and is_dark_or_gray(dark)
    assert blur_variants.motion(img, face, rng)[0].shape == img.shape
    coded, kept = blur_variants.h264(img, face, rng)
    assert coded.shape == img.shape and kept == face


def test_detector_recall_on_open_images_meets_every_store_gate():
    if not ((blur_eval.DATA_DIR / "index.json").is_file() and MODEL_PATH.is_file()):
        if os.environ.get("SCS_REQUIRE_FACE_EVAL"):
            pytest.fail("face eval set or model missing: blur_eval fetch, then scs.site fetch-models")
        pytest.skip("not fetched: python -m scs.site.blur_eval fetch; python -m scs.site fetch-models")
    p = StoreConfig.load(STORE_ZERO).privacy
    floors = blur_eval.gates(p)
    results = blur_eval.score_variants(YuNetFaces(p.blur_min_conf, p.blur_work_side, p.blur_dark_conf),
                                       blur_eval.load())
    assert results["clean"].gated_faces >= 200, "the eval set is too small to gate on"
    short = {n: f"{r.recall:.3f} < {floors[n]}" for n, r in results.items()
             if not blur_eval.passes(r, floors[n])}
    assert not short, f"blur recall below its gate: {short}"
