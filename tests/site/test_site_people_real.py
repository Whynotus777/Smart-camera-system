"""The head fallback end to end with real D-FINE and YuNet on AI-generated (not real-person) figures with
occluded faces; plus stored-box reuse and the fail-closed missing model."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from scs.site.blur import MODEL_PATH, Box, FaceBlurrer, YuNetFaces
from scs.site.blur_people import PERSON_MODEL, PersonBoxes, StoredPeople
from scs.site.config import Privacy

FIGURES = sorted((Path(__file__).parent.parent / "data" / "people").glob("figure*.jpg"))
pytestmark = pytest.mark.skipif(  # CI sets SCS_REQUIRE_FACE_EVAL: a missing model fails there
    not (MODEL_PATH.is_file() and PERSON_MODEL.is_file()) and not os.environ.get("SCS_REQUIRE_FACE_EVAL"),
    reason="run python -m scs.site fetch-models",
)


def occlude_lower(img: np.ndarray, face: Box) -> np.ndarray:
    x, y, w, h = face
    cv2.rectangle(img, (x - 2, y + h // 2), (x + w + 2, y + h + 2), (205, 205, 205), -1)  # mask or scarf
    return img


def occlude_side(img: np.ndarray, face: Box) -> np.ndarray:
    x, y, w, h = face
    cv2.rectangle(img, (x - 2, y - 2), (x + w // 2 + 2, y + h + 2), (50, 50, 50), -1)  # a shelf edge, a hand
    return img


def occlude_eyes_up(img: np.ndarray, face: Box) -> np.ndarray:
    x, y, w, h = face
    cv2.rectangle(img, (x - 2, y - 2), (x + w + 2, y + h // 2), (40, 40, 60), -1)  # cap and sunglasses
    return img


def occlude_all(img: np.ndarray, face: Box) -> np.ndarray:
    x, y, w, h = face
    cv2.rectangle(img, (x - 3, y - 3), (x + w + 3, y + h + 3), (70, 90, 120), -1)  # a hood, a held product
    return img


OCCLUSIONS = {
    "whole_face": occlude_all,
    "lower_half": occlude_lower,
    "one_side": occlude_side,
    "upper_half": occlude_eyes_up,
}


@pytest.fixture(scope="module")
def faces() -> YuNetFaces:
    p = Privacy()
    return YuNetFaces(p.blur_min_conf, p.blur_work_side, p.blur_dark_conf)


@pytest.fixture(scope="module")
def people() -> PersonBoxes:
    return PersonBoxes(Privacy().blur_people_conf)


def head_of(img: np.ndarray, faces: YuNetFaces) -> Box:
    found = faces(img)
    assert found, "the generated figure must have a detectable face to measure against"
    return max(found, key=lambda b: b[2] * b[3])


def covered(truth: Box, b: FaceBlurrer) -> float:
    mask = np.zeros((360, 640), np.uint8)
    for (x, y, w, h), _ in b.active:
        px, py = int(w * b.pad), int(h * b.pad)
        cv2.rectangle(mask, (x - px, y - py), (x + w + px, y + h + py), 1, -1)
    x, y, w, h = truth
    return float(mask[y : y + h, x : x + w].mean())


def test_there_are_figures() -> None:
    assert len(FIGURES) >= 3


@pytest.mark.parametrize("figure", FIGURES, ids=lambda p: p.stem)
def test_real_person_detector_finds_the_rendered_figure(figure: Path, people: PersonBoxes) -> None:
    img = cv2.imread(str(figure))
    assert len(people(img)) >= 1


@pytest.mark.parametrize("occlusion", OCCLUSIONS)
@pytest.mark.parametrize("figure", FIGURES, ids=lambda p: p.stem)
def test_occluded_face_is_blurred_end_to_end(
    figure: Path, occlusion: str, faces: YuNetFaces, people: PersonBoxes
) -> None:
    clean = cv2.imread(str(figure))
    face = head_of(clean, faces)
    img = OCCLUSIONS[occlusion](clean.copy(), face)
    face_only = FaceBlurrer(faces)
    face_only(img.copy())
    both = FaceBlurrer(faces, people=people)
    both(img.copy())
    print(
        f"REAL {figure.stem} {occlusion} face-only={covered(face, face_only):.2f} "
        f"with-fallback={covered(face, both):.2f}"
    )
    assert covered(face, both) >= 0.8, "the occluded head was left unblurred"


def test_stored_boxes_replace_the_second_detection_and_gaps_fall_back(people: PersonBoxes) -> None:
    img = cv2.imread(str(FIGURES[0]))
    ran: list[int] = []

    def counting(frame: np.ndarray) -> list:
        ran.append(1)
        return people(frame)

    detected = people(img)
    (x, y, w, h), _ = detected[0]
    rows = [(10.0 + i / 10, 640, 360, [(x, y, x + w, y + h)]) for i in range(5)]  # frames at 10..10.4 s
    stored = StoredPeople(rows, 10.0, 10.0, counting)
    boxes = [stored(img) for _ in range(5)]
    assert not ran and boxes[0][0][0] == (x, y, w, h)  # all five frames came from the live path's boxes
    stored.frame = 20  # t = 12 s: no stored detection within the tolerance
    stored(img)
    assert ran and stored.stored_frames == 5 and stored.fallback_frames == 1


def test_a_store_without_the_person_model_refuses_to_export(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="fetch-models"):
        PersonBoxes(0.25, tmp_path / "missing.onnx")
