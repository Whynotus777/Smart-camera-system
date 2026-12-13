"""What a reach did to the shelf: the zone's last quiet crop before a reach against the settled crop after it
(aligned, diffed) calls pickup, put-back or touch with a confidence; plus a motion reach detector for cameras
without pose. Events carry the versioned scs.site.shelf_event schema."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel

from scs.contracts import Event, EventType, FrameRef, Track
from scs.geometry import normalize_bbox
from scs.site.config import Interaction, StoreZone
from scs.site.interaction import event_id

SHELF_SCHEMA = "scs.site.shelf_event/1"
MOTION_SOURCE = "scs.site.shelf.motion@1"
Action = Literal["pickup", "put_back", "touch"]
ACTIONS: tuple[Action, ...] = ("pickup", "put_back", "touch")
DIFF_LEVEL = 30  # grey levels a pixel must change by to count as changed (after a 5 px blur)
TOUCH_MAX = 0.012  # changed share of the zone below which nothing was moved
SETTLE_FRAMES = 3  # quiet frames after a reach before the after-crop is taken
MARGIN = 16  # px of context around a zone that the before/after alignment also sees
LEAD_FRAMES = 5  # the before-crop is this many frames older than the reach: an arm arrives before its hand


class ShelfEvent(BaseModel):
    """One classified reach, as stored in the event's data and sent downstream."""

    schema_: str = SHELF_SCHEMA
    store: str
    camera: str
    zone: str
    zones_version: int
    track_id: int | None  # anonymous tracker id, never an identity
    t_start: float
    t_end: float
    type: Action
    conf: float
    changed: float  # share of the zone that changed


def zone_rect(z: StoreZone, w: int, h: int) -> tuple[int, int, int, int]:
    xs, ys = [p[0] * w for p in z.polygon], [p[1] * h for p in z.polygon]
    x0, y0 = max(0, int(min(xs))), max(0, int(min(ys)))
    return x0, y0, max(x0 + 2, min(w, int(max(xs)))), max(y0 + 2, min(h, int(max(ys))))


def zone_mask(z: StoreZone, w: int, h: int) -> np.ndarray:
    import cv2

    x0, y0, x1, y1 = zone_rect(z, w, h)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    pts = np.array([(p[0] * w - x0, p[1] * h - y0) for p in z.polygon], np.int32)
    cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


def crop(img: np.ndarray, z: StoreZone, margin: int = 0) -> np.ndarray:
    """The zone rectangle plus margin px of context per side (edge-replicated at the frame edge)."""
    import cv2

    h, w = img.shape[:2]
    x0, y0, x1, y1 = zone_rect(z, w, h)
    padded = cv2.copyMakeBorder(img, margin, margin, margin, margin, cv2.BORDER_REPLICATE) if margin else img
    return padded[y0 : y1 + 2 * margin, x0 : x1 + 2 * margin].copy()


def content(bgr: np.ndarray, where: np.ndarray) -> float:
    """How much 'product' a region holds: edge density plus colour saturation (shelf backing is plain)."""
    import cv2

    if not where.any():
        return 0.0
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(grey, 60, 160) > 0
    sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 1] / 255.0
    return float(edges[where].mean() + sat[where].mean())


def classify(
    before: np.ndarray, after: np.ndarray, mask: np.ndarray | None = None, margin: int = 0
) -> tuple[Action, float, float]:
    """(type, confidence, changed share) from the zone before and after a reach. Crops carry margin px of
    context: the after crop is aligned to the before crop by phase correlation over the whole crop, so a
    camera nudge is not read as a moved product, and only the zone inside the margin is compared."""
    import cv2

    g0 = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    g1 = cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    # a camera nudge is a few whole pixels: try every integer shift in +/- 8 and keep the one that
    # best matches the before crop (phase correlation drifts on a shelf of near-identical products)
    best, dx, dy = float("inf"), 0, 0
    for y in range(-8, 9):
        for x in range(-8, 9):
            shifted = np.roll(np.roll(g1, -y, 0), -x, 1)
            cost = float(np.abs(shifted - g0).mean())
            if cost < best:
                best, dx, dy = cost, x, y
    if dx or dy:
        after = np.roll(np.roll(after, -dy, 0), -dx, 1)
        g1 = np.roll(np.roll(g1, -dy, 0), -dx, 1)
    if margin:
        inner = (slice(margin, -margin), slice(margin, -margin))
        before, after, g0, g1 = before[inner], after[inner], g0[inner], g1[inner]
    inside = mask if mask is not None else np.ones(g0.shape, bool)
    changed_px = (
        cv2.morphologyEx(
            (np.abs(g1 - g0) > DIFF_LEVEL).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        ).astype(bool)
        & inside
    )
    changed = float(changed_px.sum() / max(1, inside.sum()))
    if changed < TOUCH_MAX:
        return "touch", round(1.0 - 0.5 * changed / TOUCH_MAX, 3), changed
    delta = content(after, changed_px) - content(before, changed_px)
    extent = min(1.0, changed / (3 * TOUCH_MAX))
    conf = round(min(1.0, abs(delta) / 0.25) * 0.6 + 0.4 * extent, 3)
    return ("put_back" if delta > 0 else "pickup"), conf, changed


@dataclass
class _Pending:
    event: Event
    quiet: int = 0


@dataclass
class ShelfChange:
    """Per camera: keeps each zone's last quiet crop, freezes it when a reach starts, and turns each closed
    reach into a classified event once the zone has been quiet for SETTLE_FRAMES frames."""

    store: str
    camera: str
    zones: list[StoreZone]
    zones_version: int = 1
    quiet: dict[str, deque[np.ndarray]] = field(default_factory=dict)
    before: dict[str, np.ndarray] = field(default_factory=dict)
    pending: list[_Pending] = field(default_factory=list)

    def update(self, img: np.ndarray, busy: set[str], closed: Sequence[Event]) -> list[Event]:
        by_id = {z.id: z for z in self.zones}
        for zid in busy:
            if zid in self.quiet and zid not in self.before:
                self.before[zid] = self.quiet[zid][0]
        for z in self.zones:
            if z.id not in busy and not any(p.event.zone_id == z.id for p in self.pending):
                self.quiet.setdefault(z.id, deque(maxlen=LEAD_FRAMES)).append(crop(img, z, MARGIN))
        self.pending += [_Pending(e) for e in closed if e.zone_id in by_id]
        out, keep = [], []
        for p in self.pending:
            zid = p.event.zone_id or ""
            p.quiet = 0 if zid in busy else p.quiet + 1
            if p.quiet < SETTLE_FRAMES:
                keep.append(p)
                continue
            if not any(q is not p and q.event.zone_id == zid for q in keep):
                before = self.before.pop(zid, None)
            else:
                before = self.before.get(zid)
            out.append(self._finish(p.event, img, by_id[zid], before))
        self.pending = keep
        return out

    def _finish(self, e: Event, img: np.ndarray, z: StoreZone, before: np.ndarray | None) -> Event:
        after = crop(img, z, MARGIN)
        if before is None or before.shape != after.shape:  # no quiet view before the reach: unknown change
            action, conf, changed = "touch", 0.0, 0.0
        else:
            h, w = img.shape[:2]
            action, conf, changed = classify(before, after, zone_mask(z, w, h), MARGIN)
        shelf = ShelfEvent(
            store=self.store,
            camera=self.camera,
            zone=z.id,
            zones_version=self.zones_version,
            track_id=e.track_id,
            t_start=e.ts,
            t_end=float(e.data.get("t_end", e.ts)),
            type=action,
            conf=round(conf * e.confidence, 3),
            changed=round(changed, 4),
        )
        typ = EventType.ITEM_PICKUP if action == "pickup" else EventType.SHELF_INTERACTION
        return e.model_copy(
            update={
                "type": typ,
                "confidence": shelf.conf,
                "data": {**e.data, "action": action, "shelf_event": shelf.model_dump(by_alias=False)},
            }
        )

    def flush(self, reaches: Sequence[Event] = ()) -> list[Event]:
        """Reconnect or shutdown: pending reaches (and those cut short) go out unclassified (action None), as
        no settled after-view exists; the clip and a labeler still decide them."""
        out = [
            e.model_copy(update={"data": {**e.data, "action": None, "shelf_event": None}})
            for e in [*(p.event for p in self.pending), *reaches]
        ]
        self.pending.clear()
        self.before.clear()
        return out


@dataclass
class _Reach:
    streak_out: int = 0
    frames: int = 0  # frames the person box overlapped the zone
    moved: int = 0  # of those, frames with in-zone motion
    t_enter: float = 0.0
    t_last: float = 0.0
    track_id: int | None = None
    motion_sum: float = 0.0


class MotionInteractionDetector:
    """Reaches on a camera without pose: a person box overlapping a shelf zone, with in-zone motion on at
    least enter_frames of those frames. The reach lasts while the box overlaps the zone and ends exit_frames
    after that, so a hand held still on a product does not split it. Same event shape as the pose detector."""

    def __init__(
        self,
        camera_id: str,
        zones: list[StoreZone],
        cfg: Interaction,
        epoch: int = 0,
        motion_min: float = 0.02,
    ) -> None:
        self.camera_id, self.cfg, self.epoch, self.motion_min = camera_id, cfg, epoch, motion_min
        self.zones = [z for z in zones if z.type in cfg.zone_types]
        self.prev: dict[str, np.ndarray] = {}
        self.reach = {z.id: _Reach() for z in self.zones}

    @property
    def busy(self) -> set[str]:
        return {zid for zid, r in self.reach.items() if r.frames}

    def update(self, frame: FrameRef, img: np.ndarray, tracks: Sequence[Track]) -> list[Event]:
        import cv2

        out = []
        for z in self.zones:
            g = cv2.GaussianBlur(cv2.cvtColor(crop(img, z), cv2.COLOR_BGR2GRAY), (5, 5), 0)
            prev, self.prev[z.id] = self.prev.get(z.id), g
            motion = 0.0 if prev is None else float((cv2.absdiff(g, prev) > DIFF_LEVEL).mean())
            xs, ys = [p[0] for p in z.polygon], [p[1] for p in z.polygon]
            rect = (min(xs), min(ys), max(xs), max(ys))
            near = [
                t for t in tracks if t.state != "lost" and self._overlaps(normalize_bbox(t.bbox, frame), rect)
            ]
            r = self.reach[z.id]
            if near:
                if not r.frames:
                    r.t_enter, r.track_id = frame.ts, near[0].track_id
                r.frames, r.streak_out, r.t_last = r.frames + 1, 0, frame.ts
                if motion >= self.motion_min:
                    r.moved, r.motion_sum = r.moved + 1, r.motion_sum + motion
                continue
            if r.frames:
                r.streak_out += 1
                if r.streak_out >= self.cfg.exit_frames:
                    if r.moved >= self.cfg.enter_frames:
                        out.append(self._event(z, r))
                    self.reach[z.id] = _Reach()
        return out

    @staticmethod
    def _overlaps(b: tuple[float, float, float, float], r: tuple[float, float, float, float]) -> bool:
        return b[0] < r[2] and r[0] < b[2] and b[1] < r[3] and r[1] < b[3]

    def _event(self, z: StoreZone, r: _Reach) -> Event:
        clip = [r.t_enter - self.cfg.pre_roll_s, r.t_last + self.cfg.post_roll_s]
        return Event(
            event_id=event_id(self.camera_id, self.epoch, r.track_id, z.id, f"{r.t_enter:.3f}", "m"),
            type=EventType.SHELF_INTERACTION,
            camera_id=self.camera_id,
            ts=r.t_enter,
            track_id=r.track_id,
            zone_id=z.id,
            confidence=min(1.0, 0.5 + r.moved / max(1, r.frames) / 2),
            source=MOTION_SOURCE,
            data={
                "kind": "pickup_candidate",
                "t_end": r.t_last,
                "duration_s": round(r.t_last - r.t_enter, 3),
                "hands": [],
                "frames_in": r.frames,
                "aisle": z.aisle,
                "planogram": z.planogram,
                "epoch": self.epoch,
                "truncated": False,
                "clip_window": clip,
            },
        )

    def flush(self) -> list[Event]:
        out = [
            self._event(z, r) for z in self.zones if (r := self.reach[z.id]).moved >= self.cfg.enter_frames
        ]
        self.reach = {z.id: _Reach() for z in self.zones}
        return out
