"""Merges the shadow's typed events that are one reach split in two: same zone, track and action, a short gap
apart, the pose wrist inside the shelf front all through it. It only touches the shadow stream."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence

from scs.contracts import Event
from scs.site.config import StoreZone

HOLD_LIMIT_S = 30.0  # a held event is let go this long after it ended: the next one in its zone is later
FRAMES_KEPT_S = 60.0  # wrist frames remembered, since an event is classified some time after it ends


class HeldMerge:
    """Holds each typed event until the next one of its zone shows whether it continues it."""

    def __init__(self, held_s: float, zones: Sequence[StoreZone]) -> None:
        self.held_s = held_s
        self.rects = [
            (
                min(x for x, _ in z.polygon),
                min(y for _, y in z.polygon),
                max(x for x, _ in z.polygon),
                max(y for _, y in z.polygon),
            )
            for z in zones
        ]
        self.frames: deque[tuple[float, frozenset[int]]] = (
            deque()
        )  # (ts, tracks whose wrist is on the shelf front)
        self.held: dict[tuple[str | None, int | None], Event] = {}

    def see(self, ts: float, wrists: Mapping[int, tuple[float, float] | None] | None) -> None:
        """Remembers which tracks had a confident wrist inside the shelf front in this frame."""
        on = {
            t
            for t, p in (wrists or {}).items()
            if p and any(r[0] <= p[0] <= r[2] and r[1] <= p[1] <= r[3] for r in self.rects)
        }
        self.frames.append((ts, frozenset(on)))
        while self.frames[0][0] < ts - FRAMES_KEPT_S:
            self.frames.popleft()

    def joins(self, held: Event, new: Event) -> bool:
        """new continues held: same action, within held_s, the wrist inside in every frame between them."""
        end, action = float(held.data.get("t_end", held.ts)), held.data.get("action")
        gap = [on for ts, on in self.frames if end <= ts <= new.ts]
        return (
            action is not None
            and action == new.data.get("action")
            and 0 <= new.ts - end <= self.held_s
            and bool(gap)
            and all(held.track_id in on for on in gap)
        )

    def push(self, ts: float, events: Sequence[Event]) -> list[Event]:
        """The events let go now: held ones the new events do not continue, or that are too old to be."""
        out: list[Event] = []
        for e in events:
            key = (e.zone_id, e.track_id)
            held = self.held.get(key)
            if held is not None and self.joins(held, e):
                e = held.model_copy(update={"data": {**held.data, "t_end": e.data.get("t_end", e.ts)}})
            elif held is not None:
                out.append(held)
            self.held[key] = e
        for key, e in list(self.held.items()):
            if ts - float(e.data.get("t_end", e.ts)) > HOLD_LIMIT_S:
                out.append(self.held.pop(key))
        return out

    def flush(self) -> list[Event]:
        """Every held event, at a close."""
        out, self.held = list(self.held.values()), {}
        return out
