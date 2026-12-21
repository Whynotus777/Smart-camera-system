"""Turns a pose model's COCO17 output into the one point the shelf logic needs, each person's extended wrist
as a fraction of the frame (None when no arm is out), reading only shoulder, elbow and wrist: no face keypoint
is looked at and nothing is kept past the call."""

from __future__ import annotations

import math
from collections.abc import Sequence

from scs.contracts import Pose

ARMS = ((5, 7, 9), (6, 8, 10))  # COCO17 (shoulder, elbow, wrist) of each side
EXTENDED = 0.6  # wrist-to-shoulder distance as a share of the arm's length above which the arm is out


def wrists_from_poses(
    poses: Sequence[Pose], width: int, height: int, min_conf: float, extend: float = 0.0
) -> dict[int, tuple[float, float] | None]:
    """Per track id, the wrist of the arm held furthest out, or None if no arm is out or one is unsure.
    extend moves the hand on beyond the wrist, along the forearm, by that share of its length."""
    out: dict[int, tuple[float, float] | None] = {}
    for pose in poses:
        best, reach = None, 0.0
        for shoulder, elbow, wrist in ARMS:
            (sx, sy, sc), (ex, ey, ec), (wx, wy, wc) = (pose.keypoints[i] for i in (shoulder, elbow, wrist))
            wx, wy = wx + extend * (wx - ex), wy + extend * (wy - ey)
            arm = math.hypot(ex - sx, ey - sy) + math.hypot(wx - ex, wy - ey)
            out_by = math.hypot(wx - sx, wy - sy)
            if min(sc, ec, wc) >= min_conf and out_by >= EXTENDED * arm and out_by > reach:
                best, reach = (wx / width, wy / height), out_by
        out[pose.track_id] = best
    return out
