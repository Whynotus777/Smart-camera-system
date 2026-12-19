"""Turns tracks and poses into store events: hand-in-shelf pickup candidates for training data and
zone dwell for analytics, emitting one event per reach instead of per frame.

Hand point = wrist pushed further along the forearm (elbow -> wrist) by `hand_extend`, because the
palm, not the wrist joint, is what crosses the shelf face. Enter/exit hysteresis keeps keypoint
jitter on a polygon edge from splitting one reach into several events, and the event is emitted
when the hand leaves, so its clip window spans the whole reach. Polygon tests go through
`scs.geometry` so pose gating, these events and eval agree on edges. Event ids hash (camera,
epoch, track, zone, start), so replaying the same frames is idempotent.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field

from scs.contracts import BBox, Event, EventType, FrameRef, Pose, Track, ZoneType
from scs.geometry import (
    Point,
    foot_point,
    normalize_bbox,
    normalize_point,
    point_in_polygon,
    zones_containing,
)
from scs.site.config import Interaction, StoreZone

SOURCE = "scs.site.interaction@1"
ARMS = {"left": (7, 9), "right": (8, 10)}  # COCO17 (elbow, wrist)
DWELL_TYPES = frozenset({ZoneType.AISLE, ZoneType.CHECKOUT, ZoneType.ENTRY_EXIT, ZoneType.STAFF_ONLY})


def event_id(*parts: object) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:32]  # noqa: S324 (id, not a secret)


def hand_points(pose: Pose, extend: float, min_conf: float) -> dict[str, tuple[Point, float]]:
    """Confident hands of a pose as {side: ((x, y) main-stream px, wrist confidence)}."""
    out = {}
    for side, (e, w) in ARMS.items():
        wx, wy, wc = pose.keypoints[w]
        if wc < min_conf:
            continue
        ex, ey, ec = pose.keypoints[e]
        k = extend if ec >= min_conf else 0.0
        out[side] = ((wx + k * (wx - ex), wy + k * (wy - ey)), wc)
    return out


@dataclass
class _Visit:
    zone: StoreZone
    track_id: int
    streak_in: int = 0
    streak_out: int = 0
    open: bool = False
    t_enter: float = 0.0
    t_last_in: float = 0.0
    frames_in: int = 0
    conf_sum: float = 0.0
    hands: set[str] = field(default_factory=set)
    bbox: BBox | None = None  # normalized person box when the hand first entered


class ShelfInteractionDetector:
    """Per camera and causal: call `update` once per analysed frame with that frame's poses and tracks."""

    def __init__(self, camera_id: str, zones: list[StoreZone], cfg: Interaction, epoch: int = 0) -> None:
        self.camera_id, self.cfg, self.epoch = camera_id, cfg, epoch
        self.zones = [z for z in zones if z.type in cfg.zone_types]
        self.visits: dict[tuple[int, str], _Visit] = {}

    def update(self, frame: FrameRef, poses: Sequence[Pose], tracks: Sequence[Track] = ()) -> list[Event]:
        boxes = {t.track_id: normalize_bbox(t.bbox, frame) for t in tracks}
        out: list[Event] = []
        seen = set()
        for p in poses:
            hands = {s: (normalize_point(pt, frame), c)
                     for s, (pt, c) in hand_points(p, self.cfg.hand_extend, self.cfg.wrist_min_conf).items()}
            for z in self.zones:
                inside = {s: c for s, (pt, c) in hands.items() if point_in_polygon(pt, z.polygon)}
                key = (p.track_id, z.id)
                if inside or key in self.visits:
                    seen.add(key)
                    v = self.visits.setdefault(key, _Visit(z, p.track_id))
                    out += self._step(v, frame.ts, inside, boxes.get(p.track_id))
        for key in [k for k in self.visits if k not in seen]:  # no pose this frame counts as "out"
            out += self._step(self.visits[key], frame.ts, {}, None)
        return out

    def _step(self, v: _Visit, ts: float, inside: dict[str, float], bbox: BBox | None) -> list[Event]:
        if inside:
            v.streak_in, v.streak_out = v.streak_in + 1, 0
            if not v.open and v.streak_in == 1:
                v.t_enter, v.bbox = ts, bbox
            v.open = v.open or v.streak_in >= self.cfg.enter_frames
            v.t_last_in = ts
            v.frames_in += 1
            v.conf_sum += max(inside.values())
            v.hands |= inside.keys()
            return [self._close(v, truncated=True)] if v.open and ts - v.t_enter >= self.cfg.max_s else []
        v.streak_out, v.streak_in = v.streak_out + 1, 0
        if v.streak_out < self.cfg.exit_frames:
            return []
        self.visits.pop((v.track_id, v.zone.id))
        return [self._close(v)] if v.open else []

    def _close(self, v: _Visit, truncated: bool = False) -> Event:
        self.visits.pop((v.track_id, v.zone.id), None)
        clip = [v.t_enter - self.cfg.pre_roll_s, v.t_last_in + self.cfg.post_roll_s]
        return Event(
            event_id=event_id(self.camera_id, self.epoch, v.track_id, v.zone.id, f"{v.t_enter:.3f}"),
            type=EventType.SHELF_INTERACTION, camera_id=self.camera_id, ts=v.t_enter, track_id=v.track_id,
            zone_id=v.zone.id, confidence=min(1.0, v.conf_sum / max(v.frames_in, 1)), source=SOURCE,
            data={"kind": "pickup_candidate", "t_end": v.t_last_in,
                  "duration_s": round(v.t_last_in - v.t_enter, 3), "hands": sorted(v.hands),
                  "frames_in": v.frames_in, "aisle": v.zone.aisle,
                  "planogram": v.zone.planogram, "epoch": self.epoch, "bbox_norm": v.bbox,
                  "truncated": truncated, "clip_window": clip},
        )

    def flush(self) -> list[Event]:
        """Close every open visit (reconnect or shutdown): a reach cut short is still a candidate."""
        events = [self._close(v) for v in list(self.visits.values()) if v.open]
        self.visits.clear()
        return events


class ZoneDwell:
    """ZONE_ENTER / ZONE_EXIT per track from its foot point: traffic (entry zone), dwell (aisle, checkout)."""

    def __init__(self, camera_id: str, zones: list[StoreZone], epoch: int = 0, lost_s: float = 2.0) -> None:
        self.camera_id, self.epoch, self.lost_s = camera_id, epoch, lost_s
        self.zones = [z for z in zones if z.type in DWELL_TYPES]
        self.inside: dict[int, dict[str, float]] = {}  # track -> zone -> t_enter
        self.last_seen: dict[int, float] = {}

    def update(self, ts: float, tracks: Sequence[Track]) -> list[Event]:
        out: list[Event] = []
        for t in tracks:
            if t.state != "confirmed":
                continue
            foot = normalize_point(foot_point(t.bbox), t.frame)
            now_in = {z.id for z in zones_containing(foot, self.zones)}
            cur = self.inside.setdefault(t.track_id, {})
            out += [self._exit(t.track_id, zid, ts) for zid in sorted(cur.keys() - now_in)]
            for zid in sorted(now_in - cur.keys()):
                cur[zid] = ts
                out.append(self._event(EventType.ZONE_ENTER, t.track_id, zid, ts, {}))
            self.last_seen[t.track_id] = ts
        for tid in [k for k, seen in self.last_seen.items() if ts - seen > self.lost_s]:
            out += [self._exit(tid, zid, self.last_seen[tid]) for zid in sorted(self.inside.get(tid, {}))]
            self.inside.pop(tid, None)
            del self.last_seen[tid]
        return out

    def _exit(self, tid: int, zid: str, ts: float) -> Event:
        t_enter = self.inside[tid].pop(zid)
        dwell = {"t_enter": t_enter, "dwell_s": round(ts - t_enter, 3)}
        return self._event(EventType.ZONE_EXIT, tid, zid, ts, dwell)

    def _event(self, typ: EventType, tid: int, zid: str, ts: float, data: dict) -> Event:
        eid = event_id(self.camera_id, self.epoch, tid, zid, typ.value, f"{ts:.3f}")
        return Event(event_id=eid, type=typ, camera_id=self.camera_id, ts=ts, track_id=tid, zone_id=zid,
                     source=SOURCE, data={"epoch": self.epoch, **data})

    def flush(self) -> list[Event]:
        out = [self._exit(tid, zid, self.last_seen[tid])
               for tid, zs in self.inside.items() for zid in sorted(zs)]
        self.inside.clear()
        self.last_seen.clear()
        return out
