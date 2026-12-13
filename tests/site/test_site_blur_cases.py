"""Blur recall per hard case on generated faces (no photos); gated where it copes, reported where not."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from scs.site.blur import MODEL_PATH, FaceBlurrer, YuNetFaces
from scs.site.config import Privacy

W, H, PER_CASE = 640, 360, 16
TONES = [(150, 175, 225), (120, 150, 200), (90, 120, 170), (70, 95, 140), (170, 190, 235)]  # BGR skin tones
Box = tuple[int, int, int, int]


def draw_face(img: np.ndarray, cx: int, cy: int, r: int, tone: tuple[int, int, int], yaw: float = 0.0) -> Box:
    """A shaded head with hair, brows, eyes, nose and mouth (yaw 1.0 = profile); returns its box."""
    ry, rx = int(r * 1.25), max(2, int(r * (1 - 0.35 * yaw)))
    shade = np.zeros(img.shape[:2], np.uint8)
    cv2.ellipse(shade, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    ys, xs = np.nonzero(shade)
    k = 1.0 - 0.25 * (xs - cx) / max(rx, 1)  # light from the left
    img[ys, xs] = np.clip(np.array(tone) * k[:, None], 0, 255).astype(np.uint8)
    cv2.ellipse(img, (cx, cy - int(ry * 0.72)), (rx, int(ry * 0.42)), 0, 180, 360, (25, 30, 45), -1)  # hair
    side = 1 if yaw else 0
    for dx in (-0.4, 0.4) if not yaw else (0.35,):
        ex, ey = cx + int(dx * rx) + side * int(rx * 0.25), cy - int(r * 0.15)
        cv2.ellipse(
            img, (ex, ey), (max(1, int(r * 0.2)), max(1, int(r * 0.11))), 0, 0, 360, (240, 240, 240), -1
        )
        cv2.circle(img, (ex, ey), max(1, int(r * 0.07)), (25, 20, 20), -1)
        cv2.line(
            img,
            (ex - int(r * 0.2), ey - int(r * 0.22)),
            (ex + int(r * 0.2), ey - int(r * 0.2)),
            (30, 35, 50),
            max(1, r // 14),
        )
    nose = (cx + side * int(rx * 0.95), cy + int(r * 0.25)) if yaw else (cx, cy + int(r * 0.3))
    cv2.line(
        img,
        (cx + side * int(rx * 0.6), cy - int(r * 0.05)),
        nose,
        tuple(int(c * 0.7) for c in tone),
        max(1, r // 12),
    )
    mouth = (cx + side * int(rx * 0.35), cy + int(r * 0.6))
    cv2.ellipse(
        img, mouth, (max(1, int(rx * 0.35)), max(1, int(r * 0.1))), 0, 0, 180, (60, 60, 170), max(1, r // 10)
    )
    if yaw:
        cv2.ellipse(
            img,
            (cx - int(rx * 0.7), cy),
            (max(1, int(r * 0.12)), max(1, int(r * 0.25))),
            0,
            0,
            360,
            tuple(int(c * 0.85) for c in tone),
            -1,
        )  # ear
    return cx - rx, cy - ry, 2 * rx, 2 * ry


def scene(rng: np.random.Generator, r: int, yaw: float = 0.0) -> tuple[np.ndarray, Box]:
    bg = cv2.GaussianBlur(rng.integers(50, 150, (H, W, 3), dtype=np.uint8), (0, 0), 4)
    cx, cy = int(rng.integers(120, W - 120)), int(rng.integers(100, H - 100))
    box = draw_face(bg, cx, cy, r, TONES[int(rng.integers(len(TONES)))], yaw)
    cv2.rectangle(
        bg, (cx - 3 * r, cy + int(1.3 * r)), (cx + 3 * r, cy + 7 * r), (110, 70, 40), -1
    )  # shoulders
    return cv2.GaussianBlur(bg, (0, 0), 0.6), box


# A degradation maps (frame, head box) to (frame, the part of the head still visible in it).
def occlude_lower(img: np.ndarray, box: Box) -> tuple[np.ndarray, Box]:
    x, y, w, h = box
    cv2.rectangle(
        img, (x - 2, y + int(h * 0.55)), (x + w + 2, y + h + 2), (200, 200, 200), -1
    )  # mask or scarf
    return img, (x, y, w, int(h * 0.55))


def occlude_side(img: np.ndarray, box: Box) -> tuple[np.ndarray, Box]:
    x, y, w, h = box
    cv2.rectangle(
        img, (x - 2, y - 2), (x + int(w * 0.5), y + h + 2), (60, 60, 60), -1
    )  # shelf edge or a hand
    return img, (x + int(w * 0.5), y, w - int(w * 0.5), h)


def motion_blur(img: np.ndarray, box: Box) -> tuple[np.ndarray, Box]:
    return cv2.filter2D(img, -1, np.full((1, 15), 1 / 15, np.float32)), box


def low_light(img: np.ndarray, box: Box) -> tuple[np.ndarray, Box]:
    noise = np.random.default_rng(3).normal(0, 4, img.shape)
    return np.clip(img.astype(np.float32) * 0.15 + noise, 0, 255).astype(np.uint8), box


# case -> (face radius px, yaw, degradation)
CASES = {
    "frontal": (34, 0.0, None),
    "small_30px": (15, 0.0, None),
    "small_20px": (10, 0.0, None),
    "small_12px": (6, 0.0, None),
    "profile": (34, 1.0, None),
    "occluded_lower_half": (34, 0.0, occlude_lower),
    "occluded_side": (34, 0.0, occlude_side),
    "motion_blur": (34, 0.0, motion_blur),
    "low_light": (34, 0.0, low_light),
}
# Recall the blur must keep (measured 1.00 1.00 1.00 0.94 0.94). Cases absent here are detector gaps:
# small_12px 0.75, motion_blur 0.81, occluded_lower_half 0.56, occluded_side 0.44: printed, never gated.
GATES = {"frontal": 1.0, "small_30px": 1.0, "small_20px": 0.9, "profile": 0.85, "low_light": 0.85}


def production_blurrer(boxes: list[Box]) -> FaceBlurrer:
    p = Privacy()
    yunet = YuNetFaces(p.blur_min_conf, p.blur_work_side, p.blur_dark_conf)

    def detect(frame: np.ndarray) -> list[Box]:
        found = yunet(frame)
        boxes.extend(found)
        return found

    return FaceBlurrer(detect, p.blur_hold_frames)


def covered(truth: Box, blurred: list[Box], pad: float) -> float:
    """Share of the visible head box under a pixelated (padded) box."""
    mask = np.zeros((H, W), np.uint8)
    for x, y, w, h in blurred:
        px, py = int(w * pad), int(h * pad)
        cv2.rectangle(mask, (x - px, y - py), (x + w + px, y + h + py), 1, -1)
    x, y, w, h = truth
    return float(mask[max(y, 0) : y + h, max(x, 0) : x + w].mean())


def recall(case: str) -> float:
    r, yaw, degrade = CASES[case]
    rng = np.random.default_rng(sum(map(ord, case)))
    hits = 0
    for _ in range(PER_CASE):
        img, box = scene(rng, r, yaw)
        if degrade:
            img, box = degrade(img, box)
        boxes: list[Box] = []
        b = production_blurrer(boxes)
        b(img)
        hits += covered(box, boxes, b.pad) >= 0.8
    return hits / PER_CASE


@pytest.mark.parametrize("case", CASES)
def test_blur_recall_per_case(case: str) -> None:
    if not MODEL_PATH.is_file():
        pytest.skip("run python -m scs.site fetch-models")
    got = recall(case)
    print(f"BLUR_CASE {case} recall={got:.2f} gate={GATES.get(case)}")
    if case in GATES:
        assert got >= GATES[case], f"{case}: recall {got:.2f} below the {GATES[case]:.2f} gate"
