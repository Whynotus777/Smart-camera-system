"""Keeps a face blurred through frames where the detector misses it, by following each face box from frame to
frame (IoU match, constant-velocity coast), and lets weak detections only extend a track, so a low detector
floor would no longer cost a pixelated stray box on every frame.

Measured on AVA video it did not beat a plain fixed-box hold (docs/reports/store-zero-face-blur.md), so
FaceBlurrer ships the hold and this stays as the tested, scored alternative (blur_video_eval's `track` mode).

Anonymous boxes only: a track is a position and a velocity with a counter, never an appearance or an identity.
A confident detection starts a blurred track at once; a weak one starts a silent candidate that is blurred
only after it recurs. A blurred track stays blurred for `hold_frames` frames after its last detection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scs.site.blur import Box, Scored


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two (cx, cy, w, h) boxes."""
    ix = max(0.0, min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2))
    iy = max(0.0, min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


@dataclass
class _Track:
    state: np.ndarray  # cx, cy, w, h
    vel: np.ndarray  # vx, vy per frame
    hits: int = 1
    miss: int = 0
    blurred: bool = False

    def predicted(self) -> np.ndarray:
        return self.state + np.array([*self.vel, 0.0, 0.0])


class FaceTracker:
    """Alpha-beta (fixed-gain Kalman) box tracker with greedy IoU association."""

    def __init__(self, hold_frames: int = 8, iou_min: float = 0.2, confirm_hits: int = 2,
                 alpha: float = 0.7, beta: float = 0.3, damp: float = 0.8) -> None:
        self.hold_frames, self.iou_min, self.confirm_hits = hold_frames, iou_min, confirm_hits
        self.alpha, self.beta, self.damp = alpha, beta, damp
        self.tracks: list[_Track] = []

    def update(self, dets: list[Scored], spawn_conf: float) -> list[Box]:
        """Advance one frame; `dets` is every detection above the follow floor, `spawn_conf` the confidence a
        detection needs to start a blurred track. Returns the boxes to blur on this frame."""
        pred = [t.predicted() for t in self.tracks]
        meas = [np.array([x + w / 2, y + h / 2, w, h], float) for (x, y, w, h), _ in dets]
        pairs = sorted(((iou(p, m), i, j) for i, p in enumerate(pred) for j, m in enumerate(meas)),
                       reverse=True)
        taken_t: dict[int, int] = {}
        taken_d: set[int] = set()
        for score, i, j in pairs:
            if score >= self.iou_min and i not in taken_t and j not in taken_d:
                taken_t[i] = j
                taken_d.add(j)
        out: list[Box] = []
        for i, t in enumerate(self.tracks):
            if i in taken_t:
                m, conf = meas[taken_t[i]], dets[taken_t[i]][1]
                resid = m[:2] - pred[i][:2]
                t.vel = t.vel + self.beta * resid
                t.state = np.concatenate([pred[i][:2] + self.alpha * resid, 0.5 * (t.state[2:] + m[2:])])
                t.hits, t.miss = t.hits + 1, 0
                t.blurred |= t.hits >= self.confirm_hits or conf >= spawn_conf
                if t.blurred:
                    out.append(dets[taken_t[i]][0])
            else:
                t.miss += 1
                t.vel = t.vel * self.damp
                t.state = pred[i]
                if t.blurred and t.miss <= self.hold_frames:
                    cx, cy, w, h = t.state
                    out.append((int(cx - w / 2), int(cy - h / 2), int(w), int(h)))
        for j, ((box, conf), m) in enumerate(zip(dets, meas, strict=True)):
            if j not in taken_d:
                self.tracks.append(_Track(m.copy(), np.zeros(2), blurred=conf >= spawn_conf))
                if conf >= spawn_conf:
                    out.append(box)
        self.tracks = [t for t in self.tracks if t.miss <= (self.hold_frames if t.blurred else 1)]
        return out
