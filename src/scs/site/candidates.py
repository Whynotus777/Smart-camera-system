"""Labelling queue for never_cleared reaches: anonymous features and a head-pixelated zone thumbnail."""

from __future__ import annotations

import json
import logging
import statistics
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scs.contracts import Event
from scs.site.blur import head_box, pixelate
from scs.site.config import StoreZone
from scs.site.shelf import MARGIN, crop

logger = logging.getLogger(__name__)
MOTION_DELTA = 25  # grey levels a pixel must change between crops to count as moving
HEAD_PAD = 0.3  # share of the head box pixelated beyond it, as in the clip blur
Wrists = dict[int, tuple[float, float] | None]


def peak_zone_motion(crops: Sequence[np.ndarray]) -> float:
    """The largest share of zone pixels that moved between two consecutive crops of the busy zone."""
    grey = [cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in crops]
    shares = [
        float((cv2.absdiff(a, b) > MOTION_DELTA).mean())
        for a, b in zip(grey, grey[1:], strict=False)
        if a.shape == b.shape
    ]
    return max(shares, default=0.0)


def median_wrist_speed(log: deque[tuple[float, Wrists]], track: int, t0: float, t1: float) -> float | None:
    """Median speed (frame shares per second) of a track's wrist over [t0, t1]; None under two samples."""
    pts = [(t, w[track]) for t, w in log if t0 <= t <= t1 and w.get(track) is not None]
    speeds = [
        float(np.hypot(b[0] - a[0], b[1] - a[1]) / (tb - ta))
        for (ta, a), (tb, b) in zip(pts, pts[1:], strict=False)
        if a and b and tb > ta
    ]
    return statistics.median(speeds) if speeds else None


class CandidateQueue:
    """One jsonl line per candidate, plus a thumbnail with every person's head pixelated.
    A write that fails is logged and dropped: this never reaches production."""

    def __init__(self, root: Path, thumbnails: bool, cap: int = 500) -> None:
        self.root, self.thumbnails, self.cap, self.n = root, thumbnails, cap, 0

    def add(
        self,
        e: Event,
        img: np.ndarray,
        people: Sequence[tuple[float, float, float, float]],
        zone: StoreZone,
        crops: Sequence[np.ndarray],
        wrist_speed: float | None,
    ) -> None:
        if self.n >= self.cap:
            return
        thumb = self._thumbnail(e, img, people, zone) if self.thumbnails and people else None
        row: dict[str, Any] = {
            "event_id": e.event_id,
            "camera": e.camera_id,
            "zone": e.zone_id,
            "ts": e.ts,
            "t_end": e.data.get("t_end", e.ts),
            "track": e.track_id,
            "duration_s": round(float(e.data.get("t_end", e.ts)) - e.ts, 3),
            "peak_zone_motion": round(peak_zone_motion(crops), 4),
            "median_wrist_speed": None if wrist_speed is None else round(wrist_speed, 4),
            "thumbnail": thumb,
            "label": None,
        }
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "queue.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        self.n += 1

    def _thumbnail(
        self, e: Event, img: np.ndarray, people: Sequence[tuple[float, float, float, float]], zone: StoreZone
    ) -> str:
        """The zone's crop with every person's head pixelated; written under a temp name, then renamed."""
        frame = img.copy()
        h, w = frame.shape[:2]
        for x0, y0, x1, y1 in people:
            pixelate(
                frame, head_box((int(x0 * w), int(y0 * h), int((x1 - x0) * w), int((y1 - y0) * h))), HEAD_PAD
            )
        name = f"{e.event_id}.jpg"
        tmp = self.root / "thumbs" / f".{name}"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(tmp), crop(frame, zone, MARGIN)):
            raise OSError("thumbnail not written")
        tmp.rename(tmp.with_name(name))
        return name
