"""Two shoppers at the overhead shelves at once, each reaching into a shelf (sometimes across the aisle into
the other's) while the other leans in too: a seed set of its own, scored apart from the shelf_eval gate, with
the conditions behind every missed or wrong event counted so the hardest cases are measured, not guessed."""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from scs.contracts import Event, FrameRef, Track
from scs.site.config import Interaction
from scs.site.shelf import MotionInteractionDetector, ShelfChange, person_boxes
from scs.site.shelf_eval import ACTIONS, FPS, H, OverheadScene, Truth, W, hand_detector, sprite

Box = tuple[float, float, float, float]
Frame = tuple[
    int, tuple[int, int] | None, np.ndarray | None, bool, "Visit"
]  # x, hand, carried, lingering, reach
STAND = (-70, 70)  # px each shopper stands off the aisle's middle, so they are side by side


@dataclass
class Actor:
    """One shopper's drawn state: how far they lean in, whether they linger, and which shelf they face."""

    shirt: tuple[int, ...]
    lean: float = 0.0
    side: int = 0
    linger: bool = False


@dataclass
class Visit:
    """One reach: who made it, the shelf, what they did, whether across the aisle, when the hand was in."""

    who: int
    zone: str
    kind: str
    cross: bool
    span: list[float] = field(default_factory=list)

    def truth(self, now: float) -> Truth:
        return Truth(
            self.zone, self.span[0] if self.span else now, self.span[-1] if self.span else now, self.kind
        )


class TwoScene(OverheadScene):
    """The overhead scene with a second shopper drawn over the first one's frame (after its sensor noise)."""

    def draw(
        self, img: np.ndarray, who: Actor, sx: int, hand: tuple[int, int] | None, carry: np.ndarray | None
    ) -> Box:
        import cv2

        who.lean = 0.5 * who.lean + 0.5 * (1.0 if hand is not None or who.linger else 0.0)
        cy = self.shoulder(sx)[1] - int(95 * who.lean)
        if who.linger:
            sx += who.side * 62
        cv2.ellipse(img, (sx, cy), (62, 26), 0, 0, 360, who.shirt, -1)
        cv2.circle(img, (sx, cy - 6), 21, (45, 40, 38), -1)
        x1, y1, x2, y2 = sx - 62, cy - 27, sx + 62, min(H, cy + 26)
        if hand is not None:
            arm = (sx - 40, cy)
            elbow = ((arm[0] + hand[0]) // 2, (arm[1] + hand[1]) // 2)
            cv2.line(img, arm, elbow, who.shirt, 13)
            cv2.line(img, elbow, hand, self.skin, 9)
            cv2.circle(img, hand, 9, self.skin, -1)
            if carry is not None:
                ch, cw = carry.shape[:2]
                hx, hy = max(0, hand[0] - cw // 2), max(0, hand[1] - ch // 2)
                img[hy : hy + ch, hx : hx + cw] = carry[: H - hy, : W - hx]
            x1, y1, x2, y2 = (
                min(x1, hand[0] - 12),
                min(y1, hand[1] - 12),
                max(x2, hand[0] + 12),
                max(y2, hand[1] + 12),
            )
        return (max(0, x1), max(0, y1), min(W, x2), y2)


def _shopper(
    scene: TwoScene,
    rng: np.random.Generator,
    n: int,
    who: int,
    now: list[float],
    visits: list[Visit],
    cross: float,
) -> Iterator[Frame | None]:
    """Frames of one shopper's n reaches (None when away); a reach changes the shared shelf as it happens."""
    home = scene.zones[who]
    for _ in range(n):
        for _ in range(int(rng.integers(5, 40))):
            yield None  # away from the shelves
        z = scene.zones[1 - who] if rng.random() < cross else home
        slots = scene.slots[z.id]
        full, empty = (
            [i for i, s in enumerate(slots) if s is not None],
            [i for i, s in enumerate(slots) if s is None],
        )
        kind = ACTIONS[int(rng.integers(0, 3))]
        if kind == "pickup" and not full or kind == "put_back" and not empty:
            kind = "touch"
        i = int(rng.choice(empty if kind == "put_back" else full or range(len(slots))))
        sx, sy = scene.slot_xy(z, i)
        sw, sh = scene.slot_size(z)
        target = (sx + sw // 2, sy + sh // 2)
        px = int(0.47 * W) + STAND[who] + int(rng.integers(-10, 10))
        held = sprite(rng, sw, sh) if kind == "put_back" else None
        steps = [("idle", None)] * 3 + [("in", k / 4) for k in range(1, 5)] + [("hold", 1.0)] * 4
        steps += [("out", 1 - k / 4) for k in range(1, 5)] + [("linger", None)] * int(rng.integers(0, 15))
        visit = Visit(who, z.id, kind, z is not home)
        start = scene.shoulder(px)
        for phase, frac in steps:
            if phase == "hold" and kind == "pickup" and slots[i] is not None:
                held, slots[i] = slots[i], None
            if phase == "out" and kind == "put_back" and held is not None:
                slots[i], held = held, None
            hand = None
            if frac is not None:
                aim = (start[0] + (target[0] - start[0]) * frac, start[1] + (target[1] - start[1]) * frac)
                hand = scene.wrist(aim, px)
                if scene.entered(aim, z):
                    visit.span.append(now[0])
            yield px, hand, held if phase in ("in", "hold", "out") else None, phase == "linger", visit
        visits.append(visit)


def episodes_two(seed: int, n: int = 30, cross: float = 0.3, wrists: list | None = None):  # noqa: ANN201 (frames, visits)
    """Frames (ts, image, [box per shopper or None]) for two shoppers of n reaches each, and their visits.
    A list passed as wrists gets each frame's drawn wrist (px) per shopper, for a pose-wrist eval."""
    rng = np.random.default_rng(seed)
    scene = TwoScene(rng)
    actors = [Actor(tuple(map(int, rng.integers(40, 200, 3)))) for _ in range(2)]
    now: list[float] = [0.0]
    visits: list[Visit] = []
    gens = [_shopper(scene, rng, n, who, now, visits, cross) for who in (0, 1)]
    frames: list[tuple[float, np.ndarray, list[Box | None]]] = []
    live = [True, True]
    while any(live):
        now[0] += 1 / FPS
        step: list[Frame | None] = []
        for who, g in enumerate(gens):
            try:
                step.append(next(g) if live[who] else None)
            except StopIteration:
                live[who] = False
                step.append(None)
        if not any(step):
            frames.append((now[0], scene.render(None, None, None, (0, 0))[0], [None, None]))
            if wrists is not None:
                wrists.append([None, None])
            continue
        a, b = step
        scene.lean, scene.linger = actors[0].lean, bool(a and a[3])
        scene.side = -1 if (a and a[4] and a[4].zone == "s1") else 1
        who_a = a[:3] if a else (None, None, None)
        img, box_a, _ = scene.render(who_a[0], who_a[1], who_a[2], (0, 0))
        actors[0].lean = scene.lean
        boxes: list[Box | None] = [box_a, None]
        if b:
            actors[1].linger = b[3]
            actors[1].side = -1 if b[4] and b[4].zone == "s1" else 1
            boxes[1] = scene.draw(img, actors[1], b[0], b[1], b[2])
        frames.append((now[0], img, boxes))
        if wrists is not None:
            wrists.append([a[1] if a else None, b[1] if b else None])
    return frames, visits


def run_two(frames: list, cfg: Interaction | None = None) -> tuple[list[Event], dict[tuple[str, str], int]]:
    """Events from the box+motion+hand path over two shoppers' frames, and why reaches were dropped."""
    cfg = cfg or Interaction()
    zones = TwoScene.zones
    det = MotionInteractionDetector("cam", zones, cfg, hands=hand_detector())
    change = ShelfChange("synthetic", "cam", zones)
    out: list[Event] = []
    for k, (ts, img, boxes) in enumerate(frames):
        ref = FrameRef(camera_id="cam", epoch=0, seq=k, frame_idx=k, ts=ts, width=W, height=H)
        tracks = [Track(frame=ref, track_id=i + 1, bbox=b, score=0.9) for i, b in enumerate(boxes) if b]
        out += change.update(
            img, det.busy, det.update(ref, img, tracks), (), ref.ts, person_boxes(tracks, ref)
        )
    out += change.flush(det.flush())
    return out, change.dropped


def measure(seed: int, n: int = 30) -> tuple[Counter[str], Counter[str]]:
    """Hits, false events and misses of one seed (counted by type), and the conditions behind each failure."""
    frames, visits = episodes_two(seed, n)
    events, dropped = run_two(frames)
    truth = [v.truth(0.0) for v in visits]
    other_over = {}
    for j, v in enumerate(visits):
        zr = next(OverheadScene.rect(z) for z in TwoScene.zones if z.id == v.zone)
        other_over[j] = any(
            (b := boxes[1 - v.who]) is not None
            and b[0] < zr[2]
            and zr[0] < b[2]
            and b[1] < zr[3]
            and zr[1] < b[3]
            for ts, _, boxes in frames
            if truth[j].t_start - 0.3 <= ts <= truth[j].t_end + 0.3
        )
    used: set[int] = set()
    tally: Counter[str] = Counter()
    why: Counter[str] = Counter()
    for e in sorted(events, key=lambda e: e.ts):
        a = e.data["action"]
        if a is None:
            continue
        hit = next(
            (
                j
                for j, g in enumerate(truth)
                if j not in used
                and g.zone == e.zone_id
                and e.ts <= g.t_end + 0.3
                and e.data["t_end"] >= g.t_start - 0.3
            ),
            None,
        )
        if hit is None:
            tally["fp"] += 1
            near = any(
                g.zone == e.zone_id and e.ts <= g.t_end + 2.0 and e.data["t_end"] >= g.t_start - 2.0
                for g in truth
            )
            why[
                "extra event next to a reach already counted"
                if near
                else "event with no reach near it in its zone"
            ] += 1
            continue
        used.add(hit)
        if truth[hit].type == a:
            tally["tp"] += 1
        else:
            tally["fp"] += 1
            why[
                f"wrong class (cross={visits[hit].cross}, other shopper over the zone={other_over[hit]})"
            ] += 1
    for j in range(len(truth)):
        tally["truth"] += 1
        if j not in used:
            tally["miss"] += 1
            why[f"missed (cross={visits[j].cross}, other shopper over the zone={other_over[j]})"] += 1
    for (_, reason), c in dropped.items():
        why[f"dropped reach: {reason}"] += c
    return tally, why


if __name__ == "__main__":
    seeds = [int(a) for a in sys.argv[1:]] or [21, 22, 23, 24]
    total: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    for sd in seeds:
        t, w = measure(sd)
        print(sd, dict(t), flush=True)
        total += t
        reasons += w
    print("TOTAL", dict(total))
    for k, c in reasons.most_common():
        print(f"  {c:3d}  {k}")
