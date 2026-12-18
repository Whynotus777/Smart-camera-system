"""Terminal review of the never_cleared labelling queue: list, blurred contact sheet, labels."""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

LABELS = ("yes", "no", "unclear")
TILE = 224


def root(store_dir: Path) -> Path:
    return store_dir / "labelling" / "never_cleared"


def _lines(path: Path) -> list[dict[str, Any]]:
    return (
        [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []
    )


def rows(store_dir: Path) -> list[dict[str, Any]]:
    """Every queued candidate with its latest label; a candidate is keyed by event_id across cameras."""
    labels = {r["event_id"]: r["label"] for r in _lines(root(store_dir) / "labels.jsonl")}
    out: dict[str, dict[str, Any]] = {}
    for q in sorted(root(store_dir).glob("*/queue.jsonl")):
        for r in _lines(q):
            out[r["event_id"]] = {**r, "dir": q.parent, "label": labels.get(r["event_id"])}
    return list(out.values())


def summary(store_dir: Path) -> dict[str, Any]:
    all_rows = rows(store_dir)
    counts = Counter(r["label"] or "open" for r in all_rows)
    return {
        "queued": len(all_rows),
        "open": counts["open"],
        "yes": counts["yes"],
        "no": counts["no"],
        "unclear": counts["unclear"],
        "with_thumbnail": sum(r.get("thumbnail") is not None for r in all_rows),
    }


def label(store_dir: Path, event_id: str, value: str) -> None:
    """Appends a label; only a known candidate and one of yes, no, unclear are accepted."""
    if value not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    if event_id not in {r["event_id"] for r in rows(store_dir)}:
        raise KeyError(f"no queued candidate {event_id}")
    with (root(store_dir) / "labels.jsonl").open("a") as f:
        f.write(json.dumps({"event_id": event_id, "label": value, "at": round(time.time(), 3)}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def sheet(open_rows: list[dict[str, Any]], out: Path, cols: int = 4) -> int:
    """Numbered contact sheet of the open candidates' head-pixelated thumbnails; returns tiles drawn."""
    tiles = []
    for i, r in enumerate(open_rows):
        path = r["dir"] / "thumbs" / str(r["thumbnail"])
        ok = r["thumbnail"] and not str(r["thumbnail"]).startswith(".")
        img = cv2.imread(str(path)) if ok else None
        if img is None:
            continue
        t = cv2.resize(img, (TILE, TILE))
        cv2.putText(t, str(i), (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(t)
    if not tiles:
        return 0
    n_rows = -(-len(tiles) // cols)
    canvas = np.zeros((n_rows * TILE, cols * TILE, 3), np.uint8)
    for j, t in enumerate(tiles):
        canvas[(j // cols) * TILE : (j // cols + 1) * TILE, (j % cols) * TILE : (j % cols + 1) * TILE] = t
    if not cv2.imwrite(str(out), canvas):
        raise OSError(f"contact sheet not written to {out}")
    return len(tiles)


def export(store_dir: Path, out: Path) -> dict[str, int]:
    """Writes labelled candidates (features and label, no pixels) as jsonl; returns label counts."""
    done = [r for r in rows(store_dir) if r["label"]]
    keep = (
        "event_id",
        "camera",
        "zone",
        "ts",
        "t_end",
        "duration_s",
        "peak_zone_motion",
        "median_wrist_speed",
        "label",
    )
    out.write_text("".join(json.dumps({k: r[k] for k in keep}) + "\n" for r in done))
    return dict(Counter(r["label"] for r in done))
