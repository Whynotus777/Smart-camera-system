"""What a reach did to the shelf: the zone's last quiet crop before a reach against the settled crop after it
(aligned coarse-to-fine, diffed, off the frame loop) calls pickup, put-back or touch with a confidence;
plus a motion reach detector for cameras without pose that credits motion to the zone nearest the reaching
hand. Events carry the versioned scs.site.shelf_event schema."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import Executor, Future
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from scs.contracts import Detection, Event, EventType, FrameRef, Track
from scs.geometry import normalize_bbox
from scs.site.config import Interaction, StoreZone
from scs.site.hands import WIN, HandDetector
from scs.site.interaction import event_id

SHELF_SCHEMA = "scs.site.shelf_event/1"
logger = logging.getLogger(__name__)
MOTION_SOURCE = "scs.site.shelf.motion@1"
SHELF_SOURCE = "scs.site.shelf.change@1"
Action = Literal["pickup", "put_back", "touch"]
ACTIONS: tuple[Action, ...] = ("pickup", "put_back", "touch")
NOMINAL_DT = 0.1  # s between frames that the frame counts below are written for (10 fps)
HAND_MOVED_MIN = 1  # frames of motion in the zone a detected-hand reach needs
HAND_STILL_MIN = (
    5  # frames a detected hand in the zone makes a touch with no motion at all, wherever it moves
)
# A hand that stays within one hand window (WIN) is held, not passing: a person crosses a zone in about
# 0.3 s, so a held hand is a touch once it has stayed one frame longer than that.
HAND_MOVED_LONG = 8  # frames of motion in the zone that make a reach whose hand was never seen inside it
HAND_HELD_MIN = 4  # frames (0.4 s at NOMINAL_DT) a held hand in the zone makes a touch with no motion at all
HANDOVER_MIN = 3  # frames another person must lead a zone before its reach is split between them
ARM_OUT = 1.5  # times its resting width a person box must grow for an arm to be reaching out of the body
HAND_SCORE_SLACK = 0.15  # score a hand may trail an off-shelf best one by and still win for being at a shelf
SAME_PERSON_OVERLAP = 0.2  # least IoU between a track's consecutive boxes for them to be one person
MOVED_FRAC = 0.1  # share of its height a person box edge must shift to count as a person who moved
MOVED_FRAMES = 10  # frames (1 s at NOMINAL_DT) in which that shift is looked for
TRAIL_MAX = 300  # crops of a busy zone kept for the times its changes happened
TRAIL = 64  # person boxes kept per track for that look
HAND_OUT_MIN = 10  # frames a detected hand stays outside the zone before the reach is over
HAND_EDGE_PX = 3.0  # pixels outside the zone edge that still count as the hand inside it
HAND_INSIDE_MIN = 2  # frames the detected hand must stay inside the zone
RESCAN = 10  # frames after which a still person box is scanned for hands anyway
NEAR = 32  # px around a track's last hand that is searched instead of its whole box
FULL_EVERY = 3  # every this many hand scans searches the whole person box
DIFF_LEVEL = 30  # grey levels a pixel must change by to count as changed (after a 5 px blur)
TOUCH_MAX = 0.010  # changed share of the zone below which nothing was moved
# a rescued reach may be a touch only if it began this long after the previous one ended
RESCUED_TOUCH_GAP_S = 1.0
TAIL_MAX_S = 0.6  # s a rescued reach may last and still be the tail of a split one
TAIL_SHARE = 2 * TOUCH_MAX  # changed share a tail must reach to be read as moving an item
SETTLE_FRAMES = 3  # quiet frames after a reach before the after-crop is taken
SPLIT_GAP_S = 0.5  # s after a reach closes in which the same person's next is its tail
INTRUSION_MAX = 0.01  # share of the context ring that may change before a crop counts as holding a person
WINDOW_KEEP_S = 10.0  # s the windows of closed reaches are kept, for the reaches that settle after them
PERSON_PAD = 8  # px a person box is grown by before a region touching it counts as under the person
WINDOW_SLACK_S = 0.2  # s either side of a reach's window that a change still counts as made in it
BLOB_MIN = 150  # px of changed pixels a separate change region needs to be one product's worth
MARGIN = 16  # px of context around a zone that the before/after alignment also sees
LEAD_FRAMES = 5  # the before-crop is this many frames older than the reach: an arm arrives before its hand
LIGHT_GAIN = (0.6, 1.6)  # contrast change a lighting fit may explain
GLARE_WINDOW = 81  # px, odd: the median window that follows a glare blob but not a product
GLARE_SMOOTH = 8.0  # px, sigma that rounds the median's steps into a blob
LIGHT_INLIER = 20.0  # grey levels a pixel may sit from the lighting fit and still be fitted
STRUCTURE_LEVEL = 20.0  # smeared gradient change a changed pixel needs nearby: brighter alone is not moved
MAX_WAIT = 30  # frames a reach waits for its zone to clear of people before it is dropped, never guessed
OCCLUDED_SHARE = 0.02  # share of a zone a person box must cover to count as blocking its view
REACH = 8  # px of camera nudge the alignment searches either way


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


def _cost(a: np.ndarray, b: np.ndarray, dx: int, dy: int, r: int) -> float:
    """Mean grey difference between a and b shifted by (dx, dy), over a's interior r px from each edge."""
    import cv2

    h, w = a.shape
    return float(cv2.absdiff(a[r : h - r, r : w - r], b[r + dy : h - r + dy, r + dx : w - r + dx]).mean())


def _edge_energy(g: np.ndarray) -> np.ndarray:
    """Gradient magnitude smeared over about a product width, so interiors of a product count as structure."""
    import cv2

    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return np.asarray(cv2.blur(mag, (15, 15)), np.float32)


def align(g0: np.ndarray, g1: np.ndarray, reach: int = REACH) -> tuple[int, int]:
    """The integer shift (dx, dy) within +/- reach px that best maps g1 onto g0: a search at quarter scale,
    then a +/- 2 px refinement at full scale (phase correlation drifts on rows of near-identical products)."""
    import cv2

    s0, s1 = (cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) for g in (g0, g1))
    q = reach // 4
    coarse = min(
        ((x, y) for y in range(-q, q + 1) for x in range(-q, q + 1)),
        key=lambda d: _cost(s0, s1, d[0], d[1], q),
    )
    fine = {
        (max(-reach, min(reach, 4 * coarse[0] + x)), max(-reach, min(reach, 4 * coarse[1] + y)))
        for y in range(-2, 3)
        for x in range(-2, 3)
    }
    return min(fine, key=lambda d: _cost(g0, g1, d[0], d[1], reach))


def _gain_offset(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """src as a lighting change would show it in dst: gain * src + offset, fitted by least squares over the
    pixels within LIGHT_INLIER of the fit, so a moved product is not fitted into the lighting."""
    x, y = src.ravel(), dst.ravel()
    keep = np.ones(x.shape, bool)
    gain, offset = 1.0, 0.0
    for _ in range(4):
        if keep.sum() < 50:
            break
        fit = np.linalg.lstsq(np.stack([x[keep], np.ones(keep.sum(), np.float32)], 1), y[keep], rcond=None)[0]
        gain, offset = float(np.clip(fit[0], *LIGHT_GAIN)), float(fit[1])
        keep = np.abs(gain * x + offset - y) < LIGHT_INLIER
    return np.asarray(gain * src + offset, np.float32)


def _without_glare(g0: np.ndarray, g1: np.ndarray) -> np.ndarray:
    """g1 less the smooth brightness a local glare adds: the median of g1 - g0 over a window wider than a
    product follows a glare blob and a moved product, under half the window, leaves it alone. The median
    flattens a blob's peak, so a second pass takes what the first left, each pass smoothed."""
    import cv2

    for _ in range(2):
        diff = np.clip(g1 - g0 + 128, 0, 255).astype(np.uint8)
        glare = cv2.medianBlur(diff, GLARE_WINDOW).astype(np.float32) - 128
        g1 = np.asarray(g1 - cv2.GaussianBlur(glare, (0, 0), GLARE_SMOOTH), np.float32)
    return g1


def _changed(g0: np.ndarray, g1: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """The zone pixels that changed by DIFF_LEVEL where the structure changed too: glare and lighting
    steps shift brightness smoothly and leave edges alone; a moved product changes both."""
    import cv2

    rebuilt = np.abs(_edge_energy(g1) - _edge_energy(g0)) > STRUCTURE_LEVEL
    opened = cv2.morphologyEx(
        ((np.abs(g1 - g0) > DIFF_LEVEL) & rebuilt).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    return opened.astype(bool) & inside


def intrusion(before: np.ndarray, after: np.ndarray, margin: int) -> float:
    """Share of the context ring (the margin around the zone, where no product sits) that changed: a body or
    its shadow in the crop shows there, a moved product never does."""
    import cv2

    g0, g1 = (
        cv2.GaussianBlur(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        for v in (before, after)
    )
    ring = np.ones(g0.shape, bool)
    ring[margin:-margin, margin:-margin] = False
    return float(_changed(g0, g1, ring).sum() / ring.sum())


def change_times(
    before: np.ndarray,
    after: np.ndarray,
    trail: Sequence[tuple[float, np.ndarray, np.ndarray | None]],
    labels: np.ndarray,
    regions: Sequence[int],
    margin: int,
    since: float = 0.0,
) -> dict[int, float]:
    """The first time of each change region (a label in labels, over the margin-trimmed zone) at which its
    diff from the before view reached half of its final size, read off the zone's crops over the reach.
    A region already changed in the zone's earliest crop has no time if that crop was taken after since (the
    crops miss the start of the reach, so it may be this reach's own) or has a person box over the region."""
    import cv2

    def grey(img: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)

    g0 = grey(before)
    dx, dy = align(g0, grey(after))
    inner = (slice(margin, -margin), slice(margin, -margin)) if margin else (slice(None), slice(None))
    ones = np.ones(g0[inner].shape, bool)
    final = _changed(g0[inner], np.roll(np.roll(grey(after), -dy, 0), -dx, 1)[inner], ones)
    half = {c: 0.5 * int((final & (labels == c)).sum()) for c in regions}
    out: dict[int, float] = {}
    unknown: set[int] = set()
    first = True  # the earliest sighting: a region already changed there may have done so before it
    for ts, img, covered in trail:
        if img.shape != before.shape:
            continue
        g1 = np.roll(np.roll(grey(img), -dy, 0), -dx, 1)
        g1 = g1 + float(np.clip(np.median(g0) - np.median(g1), -60, 60))
        now = _changed(g0[inner], g1[inner], ones)
        covered_px = None if covered is None else covered[inner]
        for c in regions:
            if c in out or c in unknown or int((now & (labels == c)).sum()) < max(1.0, half[c]):
                continue
            if first and (ts > since or covered_px is not None and (covered_px & (labels == c)).any()):
                unknown.add(c)
            else:
                out[c] = ts
        first = False
    return out


def classify(
    before: np.ndarray,
    after: np.ndarray,
    mask: np.ndarray | None = None,
    margin: int = 0,
    trail: Sequence[tuple[float, np.ndarray, np.ndarray | None]] = (),
    own: tuple[float, float] = (0.0, 0.0),
    others: Sequence[tuple[float, float]] = (),
) -> tuple[Action, float, float]:
    """(type, confidence, changed share) from the zone before and after a reach. Crops carry margin px of
    context: the after crop is aligned to the before crop over the whole crop, and its lighting is matched
    two ways (a level shift, a gain and offset) keeping whichever leaves fewer pixels changed, so a camera
    nudge, a lighting step or a contrast change is not read as a moved product; only the zone inside the
    margin is compared."""
    import cv2

    whole = (before, after)
    g0 = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    g1 = cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    dx, dy = align(g0, g1)
    if dx or dy:
        after = np.roll(np.roll(after, -dy, 0), -dx, 1)
        g1 = np.roll(np.roll(g1, -dy, 0), -dx, 1)
    lit = [g1 + float(np.clip(np.median(g0) - np.median(g1), -60, 60)), _gain_offset(g1, g0)]
    lit.append(_without_glare(g0, lit[1]))
    if margin:
        inner = (slice(margin, -margin), slice(margin, -margin))
        before, after, g0, lit = before[inner], after[inner], g0[inner], [g[inner] for g in lit]
    inside = mask if mask is not None else np.ones(g0.shape, bool)
    changed_px = min((_changed(g0, g1, inside) for g1 in lit), key=lambda c: int(c.sum()))
    if others and trail and changed_px.any():
        changed_px = _without_others(*whole, changed_px, trail, own, others, margin)
    changed = float(changed_px.sum() / max(1, inside.sum()))
    if changed < TOUCH_MAX:
        return "touch", round(1.0 - 0.5 * changed / TOUCH_MAX, 3), changed
    delta = content(after, changed_px) - content(before, changed_px)
    extent = min(1.0, changed / (3 * TOUCH_MAX))
    conf = round(min(1.0, abs(delta) / 0.25) * 0.6 + 0.4 * extent, 3)
    return ("put_back" if delta > 0 else "pickup"), conf, changed


def _without_others(
    before: np.ndarray,
    after: np.ndarray,
    changed: np.ndarray,
    trail: Sequence[tuple[float, np.ndarray, np.ndarray | None]],
    own: tuple[float, float],
    others: Sequence[tuple[float, float]],
    margin: int,
) -> np.ndarray:
    """The changed pixels less every change region that first appeared inside another reach's window on the
    zone and not inside this reach's own: that region is the other reach's item, in both views."""
    import cv2

    count, labels = cv2.connectedComponents(cv2.dilate(changed.astype(np.uint8), np.ones((3, 3), np.uint8)))
    regions = [c for c in range(1, count) if int((changed & (labels == c)).sum()) >= BLOB_MIN]
    when = change_times(before, after, trail, labels, regions, margin, own[0] - WINDOW_SLACK_S)

    def inside(t: float, window: tuple[float, float]) -> bool:
        return window[0] - WINDOW_SLACK_S <= t <= window[1] + WINDOW_SLACK_S

    theirs = [c for c, t in when.items() if not inside(t, own) and any(inside(t, o) for o in others)]
    return changed & ~np.isin(labels, theirs)


class FrameClock:
    """The stream's real frame gap, so a count written for NOMINAL_DT frames holds as seconds at any rate."""

    def __init__(self) -> None:
        self.gaps: deque[float] = deque(maxlen=8)
        self.last: float | None = None
        self.elapsed = (
            1  # frames of the usual gap since the last frame: a stretch with no frames counts as time passed
        )

    def tick(self, ts: float | None) -> None:
        self.elapsed = 1
        if ts is not None and self.last is not None and ts > self.last:
            if self.gaps:
                self.elapsed = max(1, round((ts - self.last) / float(np.median(self.gaps))))
            self.gaps.append(ts - self.last)
        self.last = ts if ts is not None else self.last

    def n(self, frames: int) -> int:
        dt = float(np.median(self.gaps)) if self.gaps else NOMINAL_DT
        return max(
            1, int(round(frames * NOMINAL_DT / dt, 6) + 0.5)
        )  # rounded first: 1.4999999 must not flip a 1.5


@dataclass
class _Pending:
    event: Event
    quiet: int = 0
    waited: int = 0  # frames spent waiting for the zone to clear of people
    before: np.ndarray | None = None  # the zone's clean view from before this reach
    after: np.ndarray | None = (
        None  # the view at the moment a reach was split off: it need not wait for the zone
    )
    closed: np.ndarray | None = (
        None  # the zone as this reach closed, the chain link to a reach that follows it
    )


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
    late: set[str] = field(default_factory=set)  # zones whose before-view came from the kept last quiet crop
    ended: dict[str, float] = field(default_factory=dict)  # t_end of the last reach closed on each zone
    # last quiet crop per zone, kept after its queue is cleared
    seen: dict[str, np.ndarray] = field(default_factory=dict)
    pending: list[_Pending] = field(default_factory=list)
    trail: dict[str, deque[tuple[float, np.ndarray, np.ndarray | None]]] = field(
        default_factory=dict
    )  # a busy zone's crops
    windows: dict[str, list[tuple[float, float, str]]] = field(default_factory=dict)  # (start, end, reach)
    pool: Executor | None = None  # classify off the frame loop; events come out on a later update or flush
    emit_never_cleared: bool = False  # a reach whose zone never cleared goes out unclassified, not dropped
    on_never_cleared: Callable[..., None] | None = (
        None  # sees each such reach (event, frame, people, zone, crops)
    )
    running: list[Future[Event]] = field(default_factory=list)
    jobs: dict[Any, Event] = field(default_factory=dict)  # the reach each running future classifies
    clock: FrameClock = field(default_factory=FrameClock)
    dropped: dict[tuple[str, str], int] = field(
        default_factory=dict
    )  # (zone, reason) -> reaches with no event

    def update(
        self,
        img: np.ndarray,
        busy: set[str],
        closed: Sequence[Event],
        occluded: Collection[str] = (),
        ts: float | None = None,
        people: Sequence[tuple[float, float, float, float]] = (),
    ) -> list[Event]:
        """occluded: zones under a person box right now. They are never sampled as quiet, and a closed reach
        waits (up to MAX_WAIT frames, then is dropped: no event rather than a guess) until its zone clears.
        people: the person boxes (frame shares), so a body in the zone's crops is not read as a change."""
        by_id = {z.id: z for z in self.zones}
        self.clock.tick(ts)
        lead, settle, max_wait = (self.clock.n(n) for n in (LEAD_FRAMES, SETTLE_FRAMES, MAX_WAIT))
        busy = busy | set(occluded)
        for zid in busy:
            if zid not in self.before and (self.quiet.get(zid) or zid in self.seen):
                # the lead-old quiet crop, else the last quiet crop when the previous reach cleared the queue
                self.before[zid] = self.quiet[zid][0] if self.quiet.get(zid) else self.seen[zid]
                if not self.quiet.get(zid):
                    self.late.add(zid)
        for z in self.zones:
            if z.id in busy or any(p.event.zone_id == z.id for p in self.pending):
                self.quiet.pop(z.id, None)  # whatever happens while people are there makes old crops stale
            else:
                held = self.quiet.get(z.id)
                if held is None or held.maxlen != lead:
                    held = self.quiet[z.id] = deque(held or (), maxlen=lead)
                held.append(crop(img, z, MARGIN))
                self.seen[z.id] = held[-1]
        for z in self.zones:
            if ts is None or not (z.id in busy or any(p.event.zone_id == z.id for p in self.pending)):
                self.trail.pop(z.id, None)
            else:
                under = person_pixels(people, z, img.shape[1], img.shape[0])
                self.trail.setdefault(z.id, deque(maxlen=TRAIL_MAX)).append((ts, crop(img, z, MARGIN), under))
        for e in closed:
            if (zone := e.zone_id) is not None and zone in by_id:
                earlier = any(p.event.zone_id == zone for p in self.pending)
                view = self.seen.get(zone) if earlier else self.before.get(zone)
                at_close = crop(img, by_id[zone], MARGIN) if e.source == MOTION_SOURCE else None
                first = next(
                    (
                        p
                        for p in reversed(self.pending)
                        if p.event.zone_id == zone and p.closed is not None and p.after is None
                    ),
                    None,
                )
                chained = (
                    first is not None
                    and first.before is not None
                    and first.closed is not None
                    and intrusion(first.before, first.closed, MARGIN) < INTRUSION_MAX
                )
                if chained and first is not None:  # that reach left no person in view: this one starts there
                    first.after = view = first.closed
                elif (
                    first is not None
                    and e.track_id == first.event.track_id
                    and e.ts - float(first.event.data.get("t_end", first.event.ts)) <= SPLIT_GAP_S
                ):  # the tail of one person's split reach, with no clean view between: a touch at most
                    e = e.model_copy(update={"data": {**e.data, "touch_only": True}})
                if earlier or zone in self.late:
                    gap = e.ts - self.ended.get(zone, -1e9)
                    e = e.model_copy(update={"data": {**e.data, "needs_change": True, "rescued_gap_s": gap}})
                    self.late.discard(zone)
                self.ended[zone] = float(e.data.get("t_end", e.ts))
                kept = [w for w in self.windows.get(zone, []) if w[1] > e.ts - WINDOW_KEEP_S]
                self.windows[zone] = [*kept, (e.ts, self.ended[zone], e.event_id)]
                # a reach begun while an earlier one on its zone settled takes the quiet crop between them
                stays = zone in occluded and e.source == MOTION_SOURCE  # closed under a person who stays:
                now = crop(img, by_id[zone], MARGIN) if stays else None  # its after-view is now
                self.pending.append(_Pending(e, before=view, after=now, closed=at_close))
                if now is not None:
                    self.before[zone] = now  # the next reach from this visit starts from what this one left
        for zid in [
            z for z in self.before if z not in busy and all(p.event.zone_id != z for p in self.pending)
        ]:
            del self.before[zid]  # a reach that closed without an event leaves no stale before-crop
        h, w = img.shape[:2]
        out, keep = [], []
        for p in self.pending:
            zid = p.event.zone_id or ""
            p.quiet = 0 if zid in busy and p.after is None else p.quiet + 1
            p.waited += zid in busy and p.after is None
            if p.waited > max_wait:
                self.drop(zid, "never_cleared_emitted" if self.emit_never_cleared else "never_cleared")
                self._offer(p.event, img, people, by_id[zid])
                if self.emit_never_cleared:
                    out.append(self._unclassified(p.event, "never_cleared"))
                if not any(q is not p and q.event.zone_id == zid for q in self.pending):
                    self.before.pop(zid, None)
                continue
            if p.quiet < settle:
                keep.append(p)
                continue
            before = p.before
            after = p.after if p.after is not None else crop(img, by_id[zid], MARGIN)
            if p.after is None and not any(q.event.zone_id == zid for q in keep):
                self.before.pop(zid, None)
            if before is None or before.shape != after.shape:  # no clean view from before the reach: no event
                self.drop(zid, "no_before_view")
                continue
            wins = [(a, b) for a, b, who in self.windows.get(zid, []) if who != p.event.event_id]
            job = (
                p.event,
                by_id[zid],
                before,
                after,
                zone_mask(by_id[zid], w, h),
                tuple(self.trail.get(zid, ())),
                wins,
            )
            if self.pool is None:
                try:
                    if (done := self._finish(*job)) is not None:
                        out.append(done)
                except Exception as exc:  # noqa: BLE001 (one failed classification must not stop the frame loop)
                    out.append(self._failed(p.event, exc))
            else:
                self.running.append(fut := self.pool.submit(self._finish, *job))  # type: ignore[arg-type]
                self.jobs[fut] = p.event
        self.pending = keep
        out += [e for f in self.running if f.done() for e in self._settled(f)]
        self.running = [f for f in self.running if not f.done()]
        return out

    def _offer(
        self, e: Event, img: np.ndarray, people: Sequence[tuple[float, float, float, float]], z: StoreZone
    ) -> None:
        """Hands a never_cleared reach to the observer, read-only; a fault switches only the observer off."""
        if self.on_never_cleared is None:
            return
        try:
            self.on_never_cleared(e, img, people, z, [c for _, c, _ in self.trail.get(z.id, ())])
        except Exception:  # noqa: BLE001 (an observer fault must never reach production)
            logger.warning("never_cleared observer failed, switched off", exc_info=True)
            self.on_never_cleared = None

    def drop(self, zone: str, reason: str) -> None:
        self.dropped[(zone, reason)] = self.dropped.get((zone, reason), 0) + 1

    def _finish(
        self,
        e: Event,
        z: StoreZone,
        before: np.ndarray,
        after: np.ndarray,
        mask: np.ndarray,
        trail: Sequence[tuple[float, np.ndarray, np.ndarray | None]] = (),
        others: Sequence[tuple[float, float]] = (),
    ) -> Event | None:
        own = (e.ts, float(e.data.get("t_end", e.ts)))
        action, conf, changed = classify(before, after, mask, MARGIN, trail, own, others)
        tail = "rescued_gap_s" in e.data and own[1] - own[0] <= TAIL_MAX_S
        if tail and action != "touch" and changed < TAIL_SHARE:  # a brief tail near the threshold: a touch
            action, conf = "touch", 0.5
        apart = e.data.get("rescued_gap_s", 0.0) >= RESCUED_TOUCH_GAP_S  # a separate visit, not a split tail
        if e.data.get("needs_change") and action == "touch" and not ("rescued_gap_s" in e.data and apart):
            self.drop(z.id, "weak_touch")
            return None
        if e.data.get("touch_only") and action != "touch":  # a hand with no motion moved no item
            self.drop(z.id, "still_change")
            return None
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

    def _settled(self, f: Future[Event]) -> list[Event]:
        """A finished classification as events: none if it dropped the reach, an error event if it raised."""
        reach = self.jobs.pop(f, None)
        try:
            e = f.result()
        except Exception as exc:  # noqa: BLE001 (the other closing events must still go out)
            return [self._failed(reach, exc)]
        return [] if e is None else [e]

    def _failed(self, reach: Event | None, exc: BaseException) -> Event:
        """A camera_health event for a reach whose classification raised: its zone, track and time."""
        logger.warning("shelf classification failed, reach dropped: %s", type(exc).__name__, exc_info=exc)
        return Event(
            type=EventType.CAMERA_HEALTH,
            camera_id=self.camera,
            ts=reach.ts if reach else 0.0,
            track_id=reach.track_id if reach else None,
            zone_id=reach.zone_id if reach else None,
            source=SHELF_SOURCE,
            data={"state": "classification_failed", "reason": type(exc).__name__},
        )

    @staticmethod
    def _unclassified(e: Event, why: str) -> Event:
        """The reach as it was seen, with no action guessed and the reason it was never classified."""
        return e.model_copy(
            update={"data": {**e.data, "action": None, "shelf_event": None, "unclassified": why}}
        )

    def flush(self, reaches: Sequence[Event] = ()) -> list[Event]:
        """Reconnect or shutdown: pending reaches (and those cut short) go out unclassified (action None), as
        no settled after-view exists; the clip and a labeler still decide them."""
        done = [e for f in self.running for e in self._settled(f)]  # in-flight ones finish first
        self.running.clear()
        self.jobs.clear()
        out = done + [
            e.model_copy(update={"data": {**e.data, "action": None, "shelf_event": None}})
            for e in [*(p.event for p in self.pending), *reaches]
        ]
        self.pending.clear()
        self.before.clear()
        return out


def person_pixels(
    people: Sequence[tuple[float, float, float, float]], z: StoreZone, w: int, h: int
) -> np.ndarray | None:
    """The pixels of the zone's margined crop under a person box grown by PERSON_PAD (None if none are)."""
    x0, y0, _, _ = zone_rect(z, w, h)
    ox, oy = x0 - MARGIN, y0 - MARGIN
    x1, y1 = zone_rect(z, w, h)[2:]
    out = np.zeros((y1 - y0 + 2 * MARGIN, x1 - x0 + 2 * MARGIN), bool)
    for b in people:
        a = max(0, int(b[0] * w - ox - PERSON_PAD)), max(0, int(b[1] * h - oy - PERSON_PAD))
        c = int(b[2] * w - ox + PERSON_PAD), int(b[3] * h - oy + PERSON_PAD)
        out[a[1] : max(0, c[1]), a[0] : max(0, c[0])] = True
    return out if out.any() else None


def person_boxes(tracks: Sequence[Track], frame: FrameRef) -> list[tuple[float, float, float, float]]:
    """The live person boxes as shares of the frame."""
    return [normalize_bbox(t.bbox, frame) for t in tracks if t.state != "lost"]


def covered_zones(zones: Sequence[StoreZone], tracks: Sequence[Track], frame: FrameRef) -> set[str]:
    """Zones with at least OCCLUDED_SHARE of their area under a live person box (the body hides the shelf)."""
    boxes = person_boxes(tracks, frame)
    out = set()
    for z in zones:
        r = _rect(z)
        area = max(1e-9, (r[2] - r[0]) * (r[3] - r[1]))
        if any(
            max(0.0, min(b[2], r[2]) - max(b[0], r[0])) * max(0.0, min(b[3], r[3]) - max(b[1], r[1])) / area
            >= OCCLUDED_SHARE
            for b in boxes
        ):
            out.add(z.id)
    return out


def _rect(z: StoreZone) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in z.polygon], [p[1] for p in z.polygon]
    return min(xs), min(ys), max(xs), max(ys)


def _overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection over union of two pixel boxes."""
    both = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def _gap(p: tuple[float, float], r: tuple[float, float, float, float]) -> float:
    """Distance from a point to a rectangle (0 inside it)."""
    return float(np.hypot(max(r[0] - p[0], 0, p[0] - r[2]), max(r[1] - p[1], 0, p[1] - r[3])))


@dataclass
class _Reach:
    streak_out: int = 0
    frames: int = 0  # frames the person box overlapped the zone
    moved: int = 0  # of those, frames with in-zone motion
    hand_out: int = 0  # consecutive frames the detected hand stayed outside the zone after being in it
    inside: int = 0  # of those, frames with the hand inside the zone (a pass-through is not a reach)
    pose_inside: int = 0  # of those, frames the hand was a confident pose wrist inside the zone
    hand_lo: tuple[float, float] = (1.0, 1.0)  # the box around the hand's places in the zone, as frame shares
    hand_hi: tuple[float, float] = (0.0, 0.0)
    takeover: int = 0  # consecutive frames another person has led the zone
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
        hands: HandDetector | None = None,
    ) -> None:
        self.camera_id, self.cfg, self.epoch, self.motion_min = camera_id, cfg, epoch, motion_min
        self.hands = hands  # when set, the hand comes from this detector instead of the motion proxy
        self.zones = [z for z in zones if z.type in cfg.zone_types]
        self.prev: dict[str, np.ndarray] = {}
        self.prev_frame: np.ndarray | None = None
        self.hand: dict[int | None, tuple[float, float]] = {}  # last hand proxy per anonymous track
        self.pose_hands: set[int | None] = set()  # tracks whose hand this frame is a pose wrist
        self.scanned: dict[int | None, int] = {}  # frame index of each track's last hand scan
        self.scans = -1  # hand scans so far; the first is a full-box scan
        self.boxes: dict[int | None, deque[tuple[float, float, float, float]]] = {}
        self.trail: dict[int | None, deque[tuple[float, float, float, float]]] = {}  # recent pixel boxes
        self.owner: dict[int | None, str] = {}  # the zone each track is reaching into
        self.covered: set[str] = set()
        self.reach = {z.id: _Reach() for z in self.zones}
        self.clock = FrameClock()

    @property
    def busy(self) -> set[str]:
        """Zones in a reach or under any person box: no quiet before/after view is taken from them."""
        return {zid for zid, r in self.reach.items() if r.frames} | self.covered

    def _hands(self, frame: FrameRef, img: np.ndarray, tracks: Sequence[Track]) -> None:
        """Box-path hand proxy: the moving pixels inside a person box farthest from the box centre (a reaching
        hand is the far end of the motion), kept per track while the hand holds still."""
        import cv2

        g = cv2.GaussianBlur(
            cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25), (3, 3), 0
        )
        prev, self.prev_frame = self.prev_frame, g
        if prev is None:
            return
        moving = cv2.absdiff(g, prev) > DIFF_LEVEL
        h, w = g.shape
        for t in tracks:
            x0, y0, x1, y1 = normalize_bbox(t.bbox, frame)
            ys, xs = np.nonzero(moving[int(y0 * h) : int(y1 * h) + 1, int(x0 * w) : int(x1 * w) + 1])
            if len(xs) < 3:
                continue
            xs, ys = (xs + int(x0 * w)) / w, (ys + int(y0 * h)) / h
            seen = self.boxes.setdefault(t.track_id, deque(maxlen=30))
            seen.append((x0, y0, x1, y1))
            rx0, ry0, rx1, ry1 = min(seen, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))  # the body at rest
            out_of_body = (xs < rx0) | (xs > rx1) | (ys < ry0) | (ys > ry1)
            if out_of_body.sum() >= 3:  # an arm reaching out of the resting box: its far end is the hand
                xs, ys = xs[out_of_body], ys[out_of_body]
            d = np.hypot(xs - (rx0 + rx1) / 2, ys - (ry0 + ry1) / 2)
            far = d >= np.quantile(d, 0.9)
            self.hand[t.track_id] = (float(xs[far].mean()), float(ys[far].mean()))

    def _lead(self, near: Sequence[Track], r: _Reach, zone: tuple[float, float, float, float]) -> Track:
        """The person a zone's reach is about when several are at it: the reach's own, unless it stopped
        moving while another who moved has a hand in the zone. A new reach goes to such a mover."""
        if self.hands is None:
            return near[0]

        def active(t: Track) -> bool:
            hand = self.hand.get(t.track_id)
            return t.track_id in self.trail and self._moved(t) and hand is not None and _gap(hand, zone) == 0

        own = next((t for t in near if t.track_id == r.track_id and r.frames), None)
        if own is not None and (own.track_id not in self.trail or self._moved(own)):
            return own
        return next((t for t in near if t is not own and active(t)), own or near[0])

    def _moved(self, t: Track) -> bool:
        """Whether any edge of the person box shifted by MOVED_FRAC of its height within MOVED_FRAMES: an idle
        person standing by a shelf has not, and a detector's stray hand on them is not a reach."""
        trail = list(self.trail[t.track_id])[-self.clock.n(MOVED_FRAMES) - 1 :]
        now = trail[-1]
        shift = max(abs(a - b) for old in trail for a, b in zip(old, now, strict=True))
        return shift > MOVED_FRAC * (now[3] - now[1])

    def _detected_hands(self, frame: FrameRef, img: np.ndarray, tracks: Sequence[Track]) -> None:
        """The best-scoring detected hand in each person box, scanned only where the box has motion (or every
        RESCAN frames): a still box keeps its last hand, a scanned box with no hand clears the track."""
        import cv2

        assert self.hands is not None
        g = cv2.GaussianBlur(
            cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25), (3, 3), 0
        )
        prev, self.prev_frame = self.prev_frame, g
        moving = None if prev is None else cv2.absdiff(g, prev) > DIFF_LEVEL
        h, w = g.shape
        due: list[Track] = []
        ids = {t.track_id for t in tracks}
        self.trail = {k: v for k, v in self.trail.items() if k in ids}  # a person who left starts a new trail
        for t in tracks:
            if t.state == "lost":
                continue
            trail = self.trail.setdefault(t.track_id, deque(maxlen=TRAIL))
            if trail and _overlap(trail[-1], t.bbox) < SAME_PERSON_OVERLAP:
                trail.clear()  # a box that barely overlaps the last is another person under the same track id
            trail.append(t.bbox)
            x0, y0, x1, y1 = normalize_bbox(t.bbox, frame)
            area = (
                None
                if moving is None
                else moving[int(y0 * h) : int(y1 * h) + 1, int(x0 * w) : int(x1 * w) + 1]
            )
            if (
                area is None
                or area.sum() >= 3
                or frame.frame_idx - self.scanned.get(t.track_id, -RESCAN) >= self.clock.n(RESCAN)
            ):
                due.append(t)
                self.scanned[t.track_id] = frame.frame_idx
        if not due:
            return
        self.scans += 1
        regions = []
        for t in due:  # a known hand is searched for near its last place; else the whole person box
            last = self.hand.get(t.track_id)
            x0, y0, x1, y1 = t.bbox
            if last is None or self.scans % FULL_EVERY == 0:
                regions.append(t.bbox)
            else:
                cx, cy = last[0] * frame.width, last[1] * frame.height
                regions.append(
                    (max(x0, cx - NEAR), max(y0, cy - NEAR), min(x1, cx + NEAR), min(y1, cy + NEAR))
                )
        found = self.hands.detect([(frame, img)], [regions])[0]
        for t, (x0, y0, x1, y1) in zip(due, regions, strict=True):
            mine = [
                d
                for d in found
                if d.cls == "hand"
                and x0 - 16 <= (d.bbox[0] + d.bbox[2]) / 2 <= x1 + 16
                and y0 - 16 <= (d.bbox[1] + d.bbox[3]) / 2 <= y1 + 16
            ]
            if not mine:
                self.hand.pop(t.track_id, None)
                if (x0, y0, x1, y1) != t.bbox:  # lost near the last place: look over the whole box next frame
                    self.scanned[t.track_id] = -RESCAN
                continue
            best = max(mine, key=lambda d: d.score)
            fw, fh = frame.width, frame.height
            shelves = [(x0 * fw, y0 * fh, x1 * fw, y1 * fh) for x0, y0, x1, y1 in map(_rect, self.zones)]

            def to_shelf(d: Detection, shelves: list[tuple[float, float, float, float]] = shelves) -> float:
                c = ((d.bbox[0] + d.bbox[2]) / 2, (d.bbox[1] + d.bbox[3]) / 2)
                return min(_gap(c, r) for r in shelves)

            # a head scores like a hand: on a moving person a near-best one at a shelf beats an off-shelf best
            if self._moved(t) and to_shelf(best) > WIN:
                best = min((d for d in mine if d.score >= best.score - HAND_SCORE_SLACK), key=to_shelf)
            rest = min(self.trail[t.track_id], key=lambda q: (q[2] - q[0]) * (q[3] - q[1]))
            if t.bbox[2] - t.bbox[0] > ARM_OUT * (
                rest[2] - rest[0]
            ):  # an arm out of the body: its far end is the hand
                body = ((rest[0] + rest[2]) / 2, (rest[1] + rest[3]) / 2)
                best = max(
                    (d for d in mine if d.score >= best.score - HAND_SCORE_SLACK),
                    key=lambda d: np.hypot(
                        (d.bbox[0] + d.bbox[2]) / 2 - body[0], (d.bbox[1] + d.bbox[3]) / 2 - body[1]
                    ),
                )
            b = best.bbox
            at = ((b[0] + b[2]) / 2 / frame.width, (b[1] + b[3]) / 2 / frame.height)
            last = self.hand.get(t.track_id)
            if (  # mid-reach, a detection that leaves the zone the last hand was in is a misdetection
                last is not None
                and any(r.frames for r in self.reach.values())
                and any(_gap(last, _rect(z)) == 0 < _gap(at, _rect(z)) for z in self.zones)
            ):
                continue
            self.hand[t.track_id] = at

    def update(
        self,
        frame: FrameRef,
        img: np.ndarray,
        tracks: Sequence[Track],
        wrists: Mapping[int, tuple[float, float] | None] | None = None,
    ) -> list[Event]:
        """wrists: a pose model's wrist per track id, as (x, y) fractions of the frame, or None where it sees
        none. Where a track is listed that is the hand; the hand detector (or the motion proxy) stays the
        fallback for every track the pose model does not cover."""
        import cv2

        self.clock.tick(frame.ts)
        if self.hands is not None:
            self._detected_hands(frame, img, tracks)
        else:
            self._hands(frame, img, tracks)
        for track_id, wrist in (wrists or {}).items():
            if wrist is None:
                self.hand.pop(track_id, None)
            else:
                self.hand[track_id] = wrist
        self.pose_hands = {t for t, w in (wrists or {}).items() if w is not None}
        rects = {z.id: _rect(z) for z in self.zones}
        owner: dict[int | None, str] = {}  # each track reaches into exactly one overlapping zone
        covered: set[str] = set()
        for t in tracks:
            box = normalize_bbox(t.bbox, frame)
            touching = [z for z, r in rects.items() if self._overlaps(box, r)]
            covered.update(touching)
            if not touching:
                continue
            x0, y0, x1, y1 = box  # no motion yet: the box edge nearest a touching zone stands in for the hand
            edges = (((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1), (x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2))
            at = self.hand.get(t.track_id) or min(
                edges, key=lambda p: min(_gap(p, rects[z]) for z in touching)
            )
            best, cur = min(touching, key=lambda zid: _gap(at, rects[zid])), self.owner.get(t.track_id)
            if cur in touching and not _gap(at, rects[best]) == 0 < _gap(at, rects[cur]):
                best = cur  # sticky: a reach changes zone only once the hand is inside the other one
            owner[t.track_id] = best
        self.owner, self.covered = owner, covered
        out = []
        for z in self.zones:
            g = cv2.GaussianBlur(cv2.cvtColor(crop(img, z), cv2.COLOR_BGR2GRAY), (5, 5), 0)
            prev, self.prev[z.id] = self.prev.get(z.id), g
            motion = 0.0 if prev is None else float((cv2.absdiff(g, prev) > DIFF_LEVEL).mean())
            near = [
                t
                for t in tracks
                if t.state != "lost"
                and self._overlaps(normalize_bbox(t.bbox, frame), rects[z.id])
                and owner.get(t.track_id, z.id) == z.id
            ]
            r = self.reach[z.id]
            lead = self._lead(near, r, rects[z.id]) if near else None
            if lead is not None and r.frames and lead.track_id != r.track_id and self.hands is not None:
                r.takeover += 1
                own = next((t for t in near if t.track_id == r.track_id), None)
                if own is not None and r.takeover < self.clock.n(HANDOVER_MIN):
                    lead = own  # the other must lead for a while before this reach is split
                else:  # another person's reach now: this one is over, theirs starts next frame
                    near, lead = [], None
                    r.streak_out = self.clock.n(self.cfg.exit_frames)
            elif r.takeover:
                r.takeover = 0
            if near and lead is not None:
                if not r.frames:
                    r.t_enter, r.track_id = frame.ts, lead.track_id
                r.frames, r.streak_out, r.t_last = r.frames + 1, 0, frame.ts
                if motion >= self.motion_min:
                    r.moved, r.motion_sum = r.moved + 1, r.motion_sum + motion
                hand = self.hand.get(lead.track_id)
                x0, y0, x1, y1 = rects[z.id]
                ex, ey = HAND_EDGE_PX / frame.width, HAND_EDGE_PX / frame.height
                near_in = hand is not None and x0 - ex <= hand[0] <= x1 + ex and y0 - ey <= hand[1] <= y1 + ey
                r.inside += int(near_in)
                r.pose_inside += int(near_in and lead.track_id in self.pose_hands)
                if near_in and hand is not None:
                    r.hand_lo = (min(r.hand_lo[0], hand[0]), min(r.hand_lo[1], hand[1]))
                    r.hand_hi = (max(r.hand_hi[0], hand[0]), max(r.hand_hi[1], hand[1]))
                r.hand_out = (
                    0 if near_in else r.hand_out + self.clock.elapsed * int(hand is not None and r.inside > 0)
                )
                if r.hand_out < self.clock.n(HAND_OUT_MIN):
                    continue
                r.streak_out = self.clock.n(self.cfg.exit_frames)  # the hand left for good: the reach is over
            elif r.frames:
                r.streak_out += 1
            if r.frames:
                if r.streak_out >= self.clock.n(self.cfg.exit_frames):
                    strict = (  # the original rule: enough motion and the hand inside
                        r.moved >= self.clock.n(self.cfg.enter_frames)
                        and r.inside >= self.clock.n(self.cfg.enter_frames)
                    )
                    held = (
                        max(  # how far the hand went while in the zone, px
                            (r.hand_hi[0] - r.hand_lo[0]) * frame.width,
                            (r.hand_hi[1] - r.hand_lo[1]) * frame.height,
                        )
                        <= WIN
                    )
                    still = (
                        self.hands is not None
                        and (  # a hand kept in the zone is a touch where nothing moves
                            r.inside >= self.clock.n(HAND_STILL_MIN)
                            or held
                            and r.inside >= self.clock.n(HAND_HELD_MIN)
                        )
                    )
                    relaxed = (  # a detected hand needs less motion, but only an item change may vouch for it
                        self.hands is not None
                        and r.moved >= self.clock.n(HAND_MOVED_MIN)
                        and r.inside >= self.clock.n(HAND_INSIDE_MIN)
                    )
                    long = self.hands is not None and r.moved >= self.clock.n(HAND_MOVED_LONG)
                    posed = bool(self.cfg.still_pose_frames) and r.pose_inside >= self.clock.n(
                        self.cfg.still_pose_frames
                    )  # a confident wrist held in the zone is a touch where nothing moves
                    if strict or still or posed or relaxed or long:  # a long one is weak: a change vouches
                        out.append(
                            self._event(
                                z,
                                r,
                                weak=not (strict or still or posed),
                                touch_only=not (strict or relaxed or long),
                            )
                        )
                    self.reach[z.id] = _Reach()
        return out

    @staticmethod
    def _overlaps(b: tuple[float, float, float, float], r: tuple[float, float, float, float]) -> bool:
        return b[0] < r[2] and r[0] < b[2] and b[1] < r[3] and r[1] < b[3]

    def _event(self, z: StoreZone, r: _Reach, weak: bool = False, touch_only: bool = False) -> Event:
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
                **({"needs_change": True} if weak else {}),
                **({"touch_only": True} if touch_only else {}),
                "aisle": z.aisle,
                "planogram": z.planogram,
                "epoch": self.epoch,
                "truncated": False,
                "clip_window": clip,
            },
        )

    def flush(self) -> list[Event]:
        out = [
            self._event(z, r)
            for z in self.zones
            if (r := self.reach[z.id]).moved >= self.clock.n(self.cfg.enter_frames)
            and r.inside >= self.clock.n(self.cfg.enter_frames)
            or bool(self.cfg.still_pose_frames)
            and r.pose_inside >= self.clock.n(self.cfg.still_pose_frames)
        ]
        self.reach = {z.id: _Reach() for z in self.zones}
        return out
