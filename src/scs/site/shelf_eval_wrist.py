"""Opt-in ceiling for the pose-wrist hand: reruns the two-shopper eval with noisy ground-truth wrists as a
pose model's output, and sorts every false event by cause, so what a perfect hand point cannot fix is
measured. Not part of the shelf_eval gate:
python -m scs.site.shelf_eval_wrist [--never-cleared] [sigma_px|none] [seeds...]."""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np

from scs.contracts import Event, FrameRef, Track
from scs.site.config import Interaction
from scs.site.shelf import MotionInteractionDetector, ShelfChange, person_boxes
from scs.site.shelf_eval import H, Truth, W, hand_detector
from scs.site.shelf_eval_two import TwoScene, episodes_two

NEAR_S = 2.0  # s either side of a true reach inside which a false event counts as that reach's neighbour
SLACK_S = 0.3  # s of slack when an event is matched to a true reach
Wrists = list[list[tuple[int, int] | None]]  # per frame, the drawn wrist (px) of each shopper


def run_wrist(
    frames: list, wrists: Wrists, sigma: float | None, seed: int = 999, never_cleared: bool = False
) -> list[Event]:
    """Events from the box+motion path, hands from wrists with sigma px of noise (None: the hand detector)."""
    rng = np.random.default_rng(seed)
    zones = TwoScene.zones
    det = MotionInteractionDetector("cam", zones, Interaction(), hands=hand_detector())
    change = ShelfChange("synthetic", "cam", zones, emit_never_cleared=never_cleared)
    out: list[Event] = []
    for k, (ts, img, boxes) in enumerate(frames):
        ref = FrameRef(camera_id="cam", epoch=0, seq=k, frame_idx=k, ts=ts, width=W, height=H)
        tracks = [Track(frame=ref, track_id=i + 1, bbox=b, score=0.9) for i, b in enumerate(boxes) if b]
        seen: dict[int, tuple[float, float] | None] = {}  # a shopper in view with no arm out has no wrist
        for i, (box, wrist) in enumerate(zip(boxes, wrists[k], strict=True)):
            if sigma is not None and box:
                dx, dy = rng.normal(0, sigma, 2) if sigma else (0.0, 0.0)
                seen[i + 1] = None if wrist is None else ((wrist[0] + dx) / W, (wrist[1] + dy) / H)
        out += change.update(
            img, det.busy, det.update(ref, img, tracks, seen), (), ref.ts, person_boxes(tracks, ref)
        )
    return out + change.flush(det.flush())


def sort_events(events: list[Event], truth: list[Truth]) -> tuple[Counter[str], Counter[str]]:
    """Hits and false events by type, and the false ones by cause."""
    used: set[int] = set()
    tally: Counter[str] = Counter()
    cause: Counter[str] = Counter()
    for e in sorted(events, key=lambda e: e.ts):
        action = e.data["action"]
        if action is None:
            tally["unclassified"] += e.data.get("unclassified") == "never_cleared"  # counted, never scored
            continue
        end = float(e.data["t_end"])

        def overlaps(g: Truth, zone: str | None, slack: float, e: Event = e, end: float = end) -> bool:
            return g.zone == zone and e.ts <= g.t_end + slack and end >= g.t_start - slack

        hit = next(
            (j for j, g in enumerate(truth) if j not in used and overlaps(g, e.zone_id, SLACK_S)), None
        )
        if hit is not None:
            used.add(hit)
            if truth[hit].type == action:
                tally["tp"] += 1
            else:
                tally["fp"] += 1
                cause["wrong event type"] += 1
            continue
        tally["fp"] += 1
        if any(overlaps(g, e.zone_id, SLACK_S) for g in truth):
            cause["duplicate of a true event"] += 1
        elif any(g.zone != e.zone_id and overlaps(g, g.zone, SLACK_S) for g in truth):
            cause["during a reach in the other zone"] += 1
        elif any(overlaps(g, e.zone_id, NEAR_S) for g in truth):
            cause["outside the truth window"] += 1
        else:
            cause["no reach near it"] += 1
    tally["truth"], tally["miss"] = len(truth), len(truth) - len(used)
    return tally, cause


def measure_wrist(
    seed: int, sigma: float | None, never_cleared: bool = False
) -> tuple[Counter[str], Counter[str]]:
    wrists: Wrists = []
    frames, visits = episodes_two(seed, wrists=wrists)
    events = run_wrist(frames, wrists, sigma, never_cleared=never_cleared)
    return sort_events(events, [v.truth(0.0) for v in visits])


if __name__ == "__main__":
    flag = "--never-cleared" in sys.argv
    argv = [a for a in sys.argv if a != "--never-cleared"]
    arg = argv[1] if len(argv) > 1 else "4"
    noise = None if arg == "none" else float(arg)
    total: Counter[str] = Counter()
    causes: Counter[str] = Counter()
    for sd in [int(a) for a in argv[2:]] or [21, 22, 23, 24]:
        t, c = measure_wrist(sd, noise, flag)
        print(sd, dict(t), flush=True)
        total, causes = total + t, causes + c
    print("TOTAL", dict(total), "sigma px", noise)
    for k, n in causes.most_common():
        print(f"  {n:3d}  {k}")
