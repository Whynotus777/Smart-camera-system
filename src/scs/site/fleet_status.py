"""Local fleet status from disk: reads the monitor's persisted snapshot and alert state, never the network,
so an operator on the central box can inspect per-store health, active alerts and freshness in one command."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from scs.site.fleet_preflight import DEPLOYED_DIR, _read, persisted

SCHEMA = "scs.fleet_status/1"
FIGURES = ("cap_share", "oldest_open_age_s", "privacy_ok")  # queue and privacy fields persisted per store


def fleet_status(
    config: str | Path, store: str | None = None, max_age: float | None = None
) -> dict[str, Any]:
    """Per-store rows from the snapshot plus persisted alerts and freshness; error is set if unreadable."""
    try:
        raw = yaml.safe_load(Path(config).read_text())
    except (OSError, yaml.YAMLError) as e:
        raw = None
        err = f"cannot read config ({type(e).__name__})"
    if not isinstance(raw, dict):
        return {"schema": SCHEMA, "error": err if raw is None else "config is not a mapping"}
    p = persisted(raw)
    snap, _ = _read(Path(raw.get("summary_path") or DEPLOYED_DIR / "summary.json"))
    rows = snap.get("stores", []) if isinstance(snap, dict) else []
    stores = [
        {"store_id": r.get("store_id"), "state": r.get("state"), "open": r.get("open")}
        | {k: r.get(k) for k in FIGURES}  # None when an older snapshot or an unreachable store lacks it
        for r in rows
        if isinstance(r, dict)
    ]
    rep = {
        "schema": SCHEMA,
        "error": None,
        "at": snap.get("at") if isinstance(snap, dict) else None,
        "stores": stores,
        "unreachable": [s["store_id"] for s in stores if s["state"] == "unreachable"],
        "alerts": p["alerts"],
        "alerts_source": p["alerts_source"],
        "snapshot_age_s": p["snapshot_age_s"],
        "snapshot_stale": p["snapshot_stale"],
    }
    if max_age is not None:  # operator override of the 2-poll staleness budget
        age = rep["snapshot_age_s"]
        rep |= {"max_age_s": max_age, "snapshot_stale": None if age is None else age > max_age}
    rep["privacy_breach"] = breaches(stores)
    return rep if store is None else only_store(rep, raw, store)


def breaches(stores: list[dict[str, Any]]) -> list[Any]:
    """Store ids whose persisted privacy_ok is False (fail closed: a breach is never reported as ok)."""
    return [s["store_id"] for s in stores if s.get("privacy_ok") is False]


def only_store(rep: dict[str, Any], raw: dict[str, Any], store: str) -> dict[str, Any]:
    """The report narrowed to one configured store; an unknown store id is an error."""
    ids = [x.get("store_id") for x in raw.get("stores", []) if isinstance(x, dict)]
    if store not in ids:
        return {"schema": SCHEMA, "error": f"unknown store {store}"}
    stores = [x for x in rep["stores"] if x["store_id"] == store]
    return rep | {
        "store": store,
        "stores": stores,
        "unreachable": [x for x in rep["unreachable"] if x == store],
        "alerts": [a for a in rep["alerts"] if a.get("store_id") == store],
        "privacy_breach": breaches(stores),
    }


def render(rep: dict[str, Any]) -> str:
    """Human summary: freshness line, one line per store, then active alerts."""
    if rep["error"]:
        return f"fleet-status: {rep['error']}"
    if rep["alerts_source"] == "none":
        head = "snapshot: none persisted"
    else:
        age = rep["snapshot_age_s"]
        fresh = "stale" if rep["snapshot_stale"] else "fresh"
        head = f"snapshot: from {rep['alerts_source']}, age {age:.0f}s, {fresh}"
    lines = [head]
    for s in rep["stores"]:
        opened = "-" if s["open"] is None else str(s["open"])
        share = s.get("cap_share")
        cap = "-" if not isinstance(share, int | float) else f"{share * 100:.0f}%"
        age = s.get("oldest_open_age_s")
        if not isinstance(age, int | float):
            oldest = "-"
        else:
            oldest = f"{age / 86400:.1f}d" if age >= 86400 else f"{age / 3600:.1f}h"
        priv = {True: "ok", False: "BREACH"}.get(s.get("privacy_ok"), "unknown")
        lines.append(
            f"  {str(s['store_id']):16s} {str(s['state']):12s} open {opened}  "
            f"fullest cap {cap}  oldest {oldest}  privacy {priv}"
        )
    if not rep["stores"]:
        lines.append("  (no store rows: the monitor has not written a snapshot)")
    if rep["privacy_breach"]:
        lines.append("privacy breach: " + ", ".join(map(str, rep["privacy_breach"])) + " (exit 1)")
    lines.append(f"active alerts: {len(rep['alerts'])}")
    lines += [f"  ! {a.get('store_id')}: {a.get('key')}" for a in rep["alerts"]]
    return "\n".join(lines)


def exit_code(rep: dict[str, Any]) -> int:
    """2 if the config is unreadable; 1 if nothing persisted, stale, alerts active, or a privacy breach."""
    if rep["error"]:
        return 2
    bad = rep["alerts_source"] == "none" or rep["snapshot_stale"] or bool(rep["alerts"])
    bad = bad or ("store" in rep and bool(rep["unreachable"]))
    bad = bad or bool(rep["privacy_breach"])
    return 1 if bad else 0


def as_json(rep: dict[str, Any]) -> str:
    return json.dumps(rep, indent=1)
