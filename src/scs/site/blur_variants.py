"""Degrades labeled face photos as the store's cameras will (IR night, low light, motion, H.264 at the store
bitrate, overhead tilt, a 4K frame), so blur_eval scores recall under those conditions, not just clean ones.

Each variant maps (image, face boxes) to a new pair, since geometry changes move the labels too. They are
seeded numpy/OpenCV synthetics, not real footage: they bound the gap, and the store's own frames replace them.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable

import cv2
import numpy as np

from scs.app.source import FFMPEG
from scs.site.blur import Box

Rng = np.random.Generator
Variant = Callable[[np.ndarray, list[Box], Rng], tuple[np.ndarray, list[Box]]]
STORE_KBPS_4K = 6144  # main-stream bitrate of the store's 4K cameras (configs/camera_profiles)
FRAME_4K = (2160, 3840)


def clean(img: np.ndarray, faces: list[Box], rng: Rng) -> tuple[np.ndarray, list[Box]]:
    return img, faces


def ir(img: np.ndarray, faces: list[Box], rng: Rng) -> tuple[np.ndarray, list[Box]]:
    """Grayscale with a brighter midtone curve and sensor noise, as an IR-cut-off night image."""
    g = 255 * (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) / 255.0) ** 0.8 + rng.normal(0, 4, img.shape[:2])
    return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), faces


def low_light(img: np.ndarray, faces: list[Box], rng: Rng) -> tuple[np.ndarray, list[Box]]:
    """Gamma 2.5 darkening to 60 % exposure with shot-like and row noise on top."""
    x = (img / 255.0) ** 2.5 * 153 + rng.normal(0, 8, img.shape) + rng.normal(0, 4, img.shape[:2])[..., None]
    return np.clip(x, 0, 255).astype(np.uint8), faces


def motion(img: np.ndarray, faces: list[Box], rng: Rng, length: int = 15) -> tuple[np.ndarray, list[Box]]:
    """A 15 px linear blur at a random angle: a person walking past the shutter."""
    line = np.zeros((length, length), np.float32)
    line[length // 2] = 1
    mid = (length - 1) / 2
    ker = cv2.warpAffine(line, cv2.getRotationMatrix2D((mid, mid), rng.uniform(0, 180), 1), (length, length))
    return cv2.filter2D(img, -1, ker / ker.sum()), faces


def h264(img: np.ndarray, faces: list[Box], rng: Rng) -> tuple[np.ndarray, list[Box]]:
    """Encode as a 15 fps clip at the store's bits per pixel; return the decoded last frame (a P-frame)."""
    h, w = (d - d % 2 for d in img.shape[:2])
    kbps = max(64, round(STORE_KBPS_4K * w * h / (FRAME_4K[0] * FRAME_4K[1])))

    def ffmpeg(*args: str, data: bytes) -> bytes:
        return subprocess.run([FFMPEG, "-v", "error", *args], input=data, capture_output=True,  # noqa: S603
                              check=True, timeout=120).stdout

    raw = np.ascontiguousarray(img[:h, :w]).tobytes()
    rate = ["-b:v", f"{kbps}k", "-maxrate", f"{kbps}k", "-bufsize", f"{2 * kbps}k"]
    clip = ffmpeg(*"-f rawvideo -pix_fmt bgr24 -s".split(), f"{w}x{h}", *"-r 15 -i - -frames:v 5".split(),
                  *"-c:v libx264 -pix_fmt yuv420p".split(), *rate,
                  *"-f mp4 -movflags frag_keyframe+empty_moov -".split(), data=raw * 5)
    out = ffmpeg(*"-i - -f rawvideo -pix_fmt bgr24 -".split(), data=clip)
    kept = [b for b in faces if b[0] + b[2] <= w and b[1] + b[3] <= h]
    return np.frombuffer(out, np.uint8).reshape(-1, h, w, 3)[-1].copy(), kept


def overhead(img: np.ndarray, faces: list[Box], rng: Rng, tilt: float = 0.55) -> tuple[np.ndarray, list[Box]]:
    """Squeeze the top edge to 55 % of the bottom: the foreshortening of a camera looking down."""
    h, w = img.shape[:2]
    inset = w * (1 - tilt) / 2
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    dst = np.array([[inset, 0], [w - inset, 0], [w, h], [0, h]], np.float32)
    mat = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, mat, (w, h), borderValue=(96, 96, 96))
    moved = []
    for x, y, bw, bh in faces:
        corners = np.array([[[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]]], np.float32)
        pts = cv2.perspectiveTransform(corners, mat)[0]
        (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
        moved.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
    return out, moved


def wide_4k(img: np.ndarray, faces: list[Box], rng: Rng) -> tuple[np.ndarray, list[Box]]:
    """The photo centered in a 3840x2160 frame (shrunk only if taller): a 4K frame detected at 1280 px."""
    s = min(1.0, FRAME_4K[0] / img.shape[0], FRAME_4K[1] / img.shape[1])
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    h, w = small.shape[:2]
    y0, x0 = (FRAME_4K[0] - h) // 2, (FRAME_4K[1] - w) // 2
    out = np.full((*FRAME_4K, 3), 96, np.uint8)
    out[y0: y0 + h, x0: x0 + w] = small
    return out, [(int(x * s) + x0, int(y * s) + y0, int(bw * s), int(bh * s)) for x, y, bw, bh in faces]


VARIANTS: dict[str, Variant] = {"clean": clean, "ir": ir, "low_light": low_light, "motion": motion,
                                "h264": h264, "overhead": overhead, "wide_4k": wide_4k}
