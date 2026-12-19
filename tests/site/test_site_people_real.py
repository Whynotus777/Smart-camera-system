"""The head fallback end to end with real D-FINE and YuNet on AI-generated (not real-person) figures with
occluded faces; plus stored-box reuse and the fail-closed missing model."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from scs.site.blur import MODEL_PATH, Box, FaceBlurrer, YuNetFaces, dedup_people, overlap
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


def flat(img: np.ndarray, box: Box) -> float:
    """Share of pixels in the box equal to their right neighbour: ~0 in a photo, ~1 in a mosaic."""
    x, y, w, h = box
    r = img[y : y + h, x : x + w]
    return float((r[:, 1:] == r[:, :-1]).all(axis=2).mean())


def hidden_scene(faces: YuNetFaces, people: PersonBoxes) -> tuple[np.ndarray, Box, Box, Box]:
    """Person B stands behind person A so that B's head is under A's: scene, A's box, B's box, B below A."""
    back, front = cv2.imread(str(FIGURES[1])), cv2.imread(str(FIGURES[0]))
    (b_box, _), (ax, ay, aw, ah) = people(back)[0], people(front)[0][0]
    bust = front[ay : ay + int(ah * 0.62), ax : ax + aw]  # the front person from the waist up
    scene = back.copy()
    hx, hy, hw, _ = head_of(back, faces)
    x0, y0 = hx + hw // 2 - bust.shape[1] // 2 + 8, max(0, hy - 8)
    scene[y0 : y0 + bust.shape[0], x0 : x0 + bust.shape[1]] = bust
    a_box = (x0, y0, bust.shape[1], bust.shape[0])
    visible = (b_box[0], y0 + bust.shape[0], b_box[2], b_box[1] + b_box[3] - y0 - bust.shape[0])
    return scene, a_box, b_box, visible


@pytest.mark.parametrize("sticks_out", [0, 4], ids=["as-detected", "0.96-inside"])
def test_a_head_hidden_behind_another_person_gets_the_whole_person_blurred(
    faces: YuNetFaces, people: PersonBoxes, sticks_out: int
) -> None:
    """The tracker counts B; however much of A's box lies inside B's, B is not dropped as a duplicate."""
    scene, a_box, b_box, visible = hidden_scene(faces, people)
    if sticks_out:  # A's box moved so that only 4 px of it lie outside B's: containment well above 0.95
        a_box = (b_box[0] + sticks_out, a_box[1], b_box[2], a_box[3])
    assert sticks_out == 0 or overlap(a_box, b_box) >= 0.95
    both = FaceBlurrer(faces, people=lambda _: [(a_box, None), (b_box, None)])
    out = both(scene.copy())
    assert both.whole_person_blurs == 1, "the hidden person was not pixelated whole"
    assert flat(out, visible) > 0.8 > 2 * flat(scene, visible)  # pixelated into blocks, not a photo any more


def test_duplicate_detections_merge_but_containment_alone_drops_nothing() -> None:
    standing, front = (100, 0, 60, 180), (100, 0, 60, 90)
    assert dedup_people([(standing, None), ((102, 2, 58, 178), None)]) == [(standing, None)]  # one person
    assert len(dedup_people([(standing, None), (front, None)])) == 2  # inside the other, plausible: both stay
    tall = (90, 0, 100, 450)  # taller than 4 widths, wholly around a smaller person: two merged
    assert dedup_people([(tall, None), ((100, 0, 60, 180), None)]) == [((100, 0, 60, 180), None)]
