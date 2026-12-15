"""Tells split reaches from second touches in a shadow log: for pose-wrist typed events in a zone a short gap
apart, did the wrist leave the shelf front between them? (python -m eval.shadow_splits CFG LOGS)"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval import shadow_compare as sc
from eval.shelf_reach import Config
from scs.contracts import FrameRef, Pose
from scs.site.config import Interaction
from scs.site.wrists import ARMS, wrists_from_poses

GAPS = (0.25, 0.5, 1.0, 1.5, 2.0)  # s between one event's end and the next one's start


def arm_state(row: dict[str, Any], track: str, cfg: Config, min_conf: float) -> str:
    """The track's arm in one cached frame: inside or outside the shelf front, withdrawn (seen) or unsure."""
    if track not in row["kps"]:
        return "unsure"
    keypoints = [(0.0, 0.0, 0.0)] * 5 + [tuple(p) for p in row["kps"][track]]
    ref = FrameRef(
        camera_id="eval", epoch=0, seq=row["k"], frame_idx=row["k"], ts=0.0, width=row["w"], height=row["h"]
    )
    pose = Pose(frame=ref, track_id=int(track), model_id="rows", keypoints=keypoints)
    hand = wrists_from_poses([pose], row["w"], row["h"], min_conf)[int(track)]
    if hand is not None:
        x, y = hand
        return "inside" if cfg.x[0] <= x <= cfg.x[1] and cfg.y[0] <= y <= cfg.y[1] else "outside"
    seen = any(min(keypoints[i][2] for i in arm) >= min_conf for arm in ARMS)
    return "withdrawn" if seen else "unsure"


def verdict(states: Sequence[str]) -> str:
    """second touch if the wrist left the shelf front or was seen withdrawn, split if it was seen inside the
    whole way, else unknown (no frame, or only unsure ones)."""
    if {"outside", "withdrawn"} & set(states):
        return "second touch"
    return "split" if states and set(states) == {"inside"} else "unknown"


def pairs(events: Sequence[dict[str, Any]], gap: float) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Consecutive events of one camera zone whose gap is at most gap seconds."""
    out = []
    for zone in {(e["camera"], e["zone"]) for e in events}:
        mine = sorted((e for e in events if (e["camera"], e["zone"]) == zone), key=lambda e: e["ts"])
        out += [(a, b) for a, b in zip(mine, mine[1:], strict=False) if 0 <= b["ts"] - a["t_end"] <= gap]
    return out


def analyse(rows: Sequence[dict[str, Any]], log: Sequence[str], cfg: Config, fps: float) -> list[str]:
    """Per gap: pairs and their verdicts; then each pose-only event the production stream has no match for."""
    min_conf = Interaction().wrist_min_conf
    typed = sc.parse(log).get("typed", {"production": [], "pose_wrist": []})
    shadow = typed["pose_wrist"]

    def judge(a: dict[str, Any], b: dict[str, Any]) -> str:
        track = str(a["track"])
        states = [arm_state(r, track, cfg, min_conf) for r in rows if a["t_end"] <= r["k"] / fps <= b["ts"]]
        return verdict(states)

    out = ["gap s | pairs | split | second touch | unknown"]
    for gap in GAPS:
        got = Counter(judge(a, b) for a, b in pairs(shadow, gap))
        out.append(f"{gap} | {sum(got.values())} | {got['split']} | {got['second touch']} | {got['unknown']}")
    extras = sc.match(typed["production"], shadow, cfg.slack_s, 1)[2]
    out.append(f"pose-only typed events: {len(extras)}; the later half of a pair within {GAPS[-1]} s:")
    later = {id(b): (a, b) for a, b in pairs(shadow, GAPS[-1])}
    for e in extras:
        half = later.get(id(e))
        what = "not a later half"
        if half:
            what = f"{judge(*half)}, {e['ts'] - half[0]['t_end']:.2f} s after the previous one"
        out.append(f"  {e['zone']} {e['ts']:.1f}-{e['t_end']:.1f} {e.get('action')}: {what}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", type=Path, help="shelf_reach config: zone, names, cache of per-frame keypoints")
    ap.add_argument("logs", type=Path, help="directory of shadow_<name>.log files")
    ap.add_argument("--fps", type=float, default=30.0, help="frame rate of the cached frame indices")
    args = ap.parse_args(argv)
    cfg = Config.load(args.config)
    for name in cfg.names:
        rows = json.loads((cfg.cache / f"{name}.json").read_text())
        print(f"## {name}")
        log = (args.logs / f"shadow_{name}.log").read_text().splitlines()
        print("\n".join(analyse(rows, log, cfg, args.fps)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
