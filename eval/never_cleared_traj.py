"""Wrist-trajectory features of a never_cleared event, scored against yes/no labels by held-out video."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

CONF = 0.3
NAMES = (
    "dmin",
    "dmean",
    "inside",
    "dwell_s",
    "approach",
    "retreat",
    "valley",
    "vmed",
    "vmax",
    "reach",
    "n_wrist",
)

Frame = tuple[
    float, Sequence[float], Sequence[Sequence[float]]
]  # (t s, person box, wrists as (x, y, conf)), all normalised


def _gap(x: float, y: float, zone: Sequence[float]) -> float:
    """Distance from a point to the zone rectangle (0 inside)."""
    return math.hypot(max(zone[0] - x, 0.0, x - zone[2]), max(zone[1] - y, 0.0, y - zone[3]))


def features(frames: Sequence[Frame], zone: Sequence[float]) -> dict[str, float]:
    """Per frame the wrist nearest the zone: distance curve, dwell, approach and retreat, speed, reach."""
    pts: list[tuple[float, float, float, float, float]] = []
    for t, box, wrists in frames:
        ok = [(_gap(x, y, zone), x, y) for x, y, c in wrists if c >= CONF]
        if ok:
            d, x, y = min(ok)
            width = max(box[2] - box[0], 1e-6)
            pts.append((t, d, x, y, math.hypot(x - (box[0] + box[2]) / 2, y - (box[1] + box[3]) / 2) / width))
    if not pts:
        return {n: (1.0 if n == "dmin" or n == "dmean" else 0.0) for n in NAMES}
    dist = np.array([p[1] for p in pts])
    third = max(1, len(dist) // 3)
    dmin = float(dist.min())
    approach, retreat = float(np.median(dist[:third]) - dmin), float(np.median(dist[-third:]) - dmin)
    run = best = 0.0
    for (t0, d0, *_), (t1, *_) in zip(pts, pts[1:], strict=False):
        run = run + (t1 - t0) if d0 == 0 else 0.0
        best = max(best, run)
    speed = [
        math.hypot(b[2] - a[2], b[3] - a[3]) / (b[0] - a[0])
        for a, b in zip(pts, pts[1:], strict=False)
        if b[0] > a[0]
    ]
    return {
        "dmin": dmin,
        "dmean": float(dist.mean()),
        "inside": float((dist == 0).mean()),
        "dwell_s": best,
        "approach": approach,
        "retreat": retreat,
        "valley": min(approach, retreat),
        "vmed": float(np.median(speed)) if speed else 0.0,
        "vmax": float(max(speed)) if speed else 0.0,
        "reach": float(max(p[4] for p in pts)),
        "n_wrist": float(len(pts)),
    }


def auc(rows: Sequence[dict[str, Any]], key: str) -> float:
    """P(no scores below yes) with ties half, so 0.5 is chance and 1 means yes events always score higher."""
    yes = [r[key] for r in rows if r["label"] == "yes"]
    no = [r[key] for r in rows if r["label"] == "no"]
    return float(np.mean([(n < y) + 0.5 * (n == y) for n in no for y in yes]))


def _logistic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Weights of an L2-regularised, class-balanced logistic regression (last weight is the bias)."""
    xb = np.hstack([x, np.ones((len(x), 1))])
    w = np.zeros(xb.shape[1])
    cw = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
    for _ in range(400):
        p = 1 / (1 + np.exp(-xb @ w))
        w -= 0.1 * (xb.T @ (cw * (p - y)) / len(y) + 0.05 * np.r_[w[:-1], 0])
    return w


def lovo_scores(rows: Sequence[dict[str, Any]], names: Sequence[str] = NAMES) -> list[float]:
    """Out-of-sample logistic score per yes/no row, fitted on every other video."""
    lab = [i for i, r in enumerate(rows) if r["label"] in ("yes", "no")]
    out = [float("nan")] * len(rows)
    for v in sorted({rows[i]["video"] for i in lab}):
        tr = [i for i in lab if rows[i]["video"] != v]
        x = np.array([[rows[i][n] for n in names] for i in tr])
        mu, sd = x.mean(0), x.std(0) + 1e-9
        w = _logistic((x - mu) / sd, np.array([rows[i]["label"] == "yes" for i in tr], float))
        for i in lab:
            if rows[i]["video"] == v:
                z = (np.array([rows[i][n] for n in names]) - mu) / sd
                out[i] = float(z @ w[:-1] + w[-1])
    return out


def best_cut(rows: Sequence[dict[str, Any]], key: str, allowed: int = 1) -> tuple[float, int, int]:
    """(cut, no removed, yes lost): most no rows at or below one cut, losing at most allowed yes rows."""
    best = (-1e9, 0, 0)
    for t in sorted({r[key] for r in rows}):
        no = sum(r["label"] == "no" and r[key] <= t for r in rows)
        yes = sum(r["label"] == "yes" and r[key] <= t for r in rows)
        if yes <= allowed and no > best[1]:
            best = (t, no, yes)
    return best


def lovo_cut(rows: Sequence[dict[str, Any]], key: str, allowed: int = 1) -> dict[str, int]:
    """Suppress below (or above) a cut fitted without the held-out video; pooled counts."""
    lab = [r for r in rows if r["label"] in ("yes", "no")]
    tot = {"no_removed": 0, "yes_lost": 0}
    for v in sorted({r["video"] for r in lab}):
        tr = [r for r in lab if r["video"] != v]
        te = [r for r in lab if r["video"] == v]
        best = (0, 1, -1e9)  # (no removed, direction, cut)
        for sign in (1, -1):
            flip = [{**r, key: sign * r[key]} for r in tr]
            cut, no, _ = best_cut(flip, key, allowed)
            if no > best[0]:
                best = (no, sign, cut)
        _, sign, cut = best
        tot["no_removed"] += sum(r["label"] == "no" and sign * r[key] <= cut for r in te)
        tot["yes_lost"] += sum(r["label"] == "yes" and sign * r[key] <= cut for r in te)
    return tot


def main(path: str) -> None:
    rows = json.load(open(path))
    scored = [r for r in rows if r["label"] in ("yes", "no")]
    for n in NAMES:
        print(f"{n:8s} AUC {auc(scored, n):.2f} leave-one-video-out cut {lovo_cut(scored, n)}")
    for r, s in zip(rows, lovo_scores(rows), strict=True):
        r["lovo"] = s
    scored = [r for r in rows if r["label"] in ("yes", "no")]
    cut, no, yes = best_cut(scored, "lovo")
    print(
        f"held-out logistic AUC {auc(scored, 'lovo'):.2f}; cut <= {cut:.2f} removes no {no}, loses yes {yes}"
    )


if __name__ == "__main__":
    main(sys.argv[1])
