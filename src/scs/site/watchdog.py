"""Fleet watchdog over deployed stores: queue backlog, disk, privacy and heartbeat freshness."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

from scs.site import preflight, queue_review
from scs.site.config import StoreConfig

SCHEMA = "scs.watchdog/1"
QUEUE_WARN_SHARE = 0.8  # share of the per-camera cap at which the backlog is a warning
OPEN_WARN = 30  # open candidates at which the backlog is worth a labeller's time
OPEN_AGE_WARN_S = 7 * 86400  # an open candidate older than this is a warning
LIVE_STALE_S = 30.0  # the live role rewrites state/live.json every 5 s
EVENT_STALE_S = 3600.0  # no event for an hour while the store is open is a warning
WALL_MIN = 1e9  # event ts above this is Unix time; below it is clip time and has no age

Finding = dict[str, str]


def _finding(level: str, key: str, text: str) -> Finding:
    return {"level": level, "key": key, "text": text}


def queue_backlog(cfg: StoreConfig, now: float) -> tuple[dict[str, Any], list[Finding]]:
    root = queue_review.root(cfg.store_dir)
    per_cam = {
        q.parent.name: sum(1 for line in q.read_text().splitlines() if line.strip())
        for q in sorted(root.glob("*/queue.jsonl"))
    }
    opened = [r for r in queue_review.rows(cfg.store_dir) if r["label"] is None]
    ages = [
        now - float(r["ts"]) for r in opened if isinstance(r.get("ts"), int | float) and r["ts"] > WALL_MIN
    ]
    fullest = max(per_cam.values(), default=0)
    share = fullest / preflight.QUEUE_CAP
    info = {
        "queued": sum(per_cam.values()),
        "open": len(opened),
        "fullest_camera_lines": fullest,
        "cap_share": round(share, 3),
        "oldest_open_age_s": round(max(ages), 1) if ages else None,
    }
    found = []
    if share >= 1:
        found.append(_finding("critical", "queue_cap", f"a camera queue is at the {preflight.QUEUE_CAP} cap"))
    elif share >= QUEUE_WARN_SHARE:
        found.append(_finding("warn", "queue_cap", f"a camera queue is {share:.0%} of the cap"))
    if len(opened) >= OPEN_WARN:
        found.append(_finding("warn", "queue_open", f"{len(opened)} candidates wait for a label"))
    if ages and max(ages) > OPEN_AGE_WARN_S:
        found.append(
            _finding("warn", "queue_age", f"oldest open candidate is {max(ages) / 86400:.1f} days old")
        )
    return info, found


def freshness(cfg: StoreConfig, now: float) -> tuple[dict[str, Any], list[Finding]]:
    """Ages of the live snapshot, the upload snapshot and the newest event; missing files mean not started."""
    root = cfg.store_dir
    ages: dict[str, float | None] = {}
    for name in ("live", "upload"):
        p = root / "state" / f"{name}.json"
        ages[f"{name}_age_s"] = round(now - p.stat().st_mtime, 1) if p.is_file() else None
    db = root / "db" / "events.sqlite"
    ages["event_age_s"] = None
    if db.is_file():
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            newest = con.execute("SELECT MAX(ts) FROM events").fetchone()[0]
            con.close()
            ages["event_age_s"] = None if newest is None else round(now - newest, 1)
        except sqlite3.Error:
            ages["event_age_s"] = None
    found = []
    if ages["live_age_s"] is None:
        found.append(_finding("info", "live", "live role has not written a snapshot (not started)"))
    elif ages["live_age_s"] > LIVE_STALE_S:
        found.append(_finding("critical", "live", f"live snapshot is {ages['live_age_s']:.0f} s old"))
    if ages["event_age_s"] is not None and ages["event_age_s"] > EVENT_STALE_S:
        found.append(_finding("warn", "events", f"newest event is {ages['event_age_s'] / 3600:.1f} h old"))
    return ages, found


def store(path: Path, now: float) -> dict[str, Any]:
    try:
        cfg = StoreConfig.load(path)
    except Exception as ex:  # noqa: BLE001 (an unreadable config is a critical store, not a crashed run)
        bad = _finding("critical", "load", f"{type(ex).__name__}: {ex}"[:300])
        return {"config": str(path), "result": "critical", "findings": [bad]}
    found: list[Finding] = []
    priv = preflight.privacy(cfg)
    if priv["result"] == "fail":
        found.append(_finding("critical", "privacy", priv["detail"]))
    disk = preflight.disk(cfg)
    if disk["result"] == "fail":
        found.append(_finding("warn", "disk", disk["detail"]))
    queue, q_found = queue_backlog(cfg, now)
    fresh, f_found = freshness(cfg, now)
    found += q_found + f_found
    levels = {f["level"] for f in found}
    verdict = "critical" if "critical" in levels else "warn" if "warn" in levels else "ok"
    return {
        "config": str(path),
        "site_id": cfg.site_id,
        "result": verdict,
        "privacy": priv["result"],
        "disk": {k: disk[k] for k in ("usable_gb", "need_gb")},
        "queue": queue,
        "freshness": fresh,
        "findings": found,
    }


def watchdog(paths: list[Path], now: float | None = None) -> dict[str, Any]:
    now = time.time() if now is None else now
    stores = [store(p, now) for p in paths]
    return {
        "schema": SCHEMA,
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        "stores": stores,
        "critical": sum(s["result"] == "critical" for s in stores),
        "warn": sum(s["result"] == "warn" for s in stores),
    }


def table(rep: dict[str, Any]) -> str:
    lines = [f"{'store':16s} {'state':8s} {'open':>5s} {'cap%':>5s} {'live_age':>9s}  findings"]
    for s in rep["stores"]:
        if "queue" not in s:
            name = Path(s["config"]).name[:16]
            lines.append(
                f"{name:16s} {s['result']:8s} {'-':>5s} {'-':>5s} {'-':>9s}  {s['findings'][0]['text']}"
            )
            continue
        live = s["freshness"]["live_age_s"]
        text = "; ".join(f["text"] for f in s["findings"]) or "-"
        age = "-" if live is None else f"{live:.0f}s"
        pct = s["queue"]["cap_share"] * 100
        lines.append(
            f"{s['site_id'][:16]:16s} {s['result']:8s} {s['queue']['open']:5d} {pct:5.0f} {age:>9s}  {text}"
        )
    return "\n".join(lines)


def healthz(cfg: StoreConfig, now: float | None = None) -> dict[str, Any]:
    """Anonymous queue and privacy fields for /healthz; a read fault reports unknown, never raises."""
    try:
        info, found = queue_backlog(cfg, time.time() if now is None else now)
        levels = {f["key"]: f["level"] for f in found}
        return {
            "queue": {k: info[k] for k in ("open", "cap_share", "oldest_open_age_s")}
            | {"cap": levels.get("queue_cap", "ok"), "backlog": levels.get("queue_open", "ok")},
            "privacy_ok": preflight.privacy(cfg)["result"] == "pass",
        }
    except Exception:  # noqa: BLE001 (status must answer even if the queue cannot be read)
        return {"queue": None, "privacy_ok": None}
