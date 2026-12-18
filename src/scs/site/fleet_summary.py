"""Fleet-wide labelling-queue and privacy summary from store /healthz payloads, with totals and a table."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

SCHEMA = "scs.fleet_summary/1"


def row(store_id: str, health: dict[str, Any] | None) -> dict[str, Any]:
    """One store's anonymous queue and privacy figures; health None means unreachable."""
    base = {
        "store_id": store_id,
        "open": None,
        "cap_share": None,
        "oldest_open_age_s": None,
        "privacy_ok": None,
    }
    if health is None:
        return base | {"state": "unreachable"}
    q = health.get("queue")
    priv = health.get("privacy_ok")
    if "queue" not in health:
        return base | {"state": "older", "privacy_ok": priv}
    if not isinstance(q, dict):
        return base | {"state": "unknown", "privacy_ok": priv}
    levels = {q.get("cap", "ok"), q.get("backlog", "ok")}
    state = "critical" if "critical" in levels else "warn" if "warn" in levels else "ok"
    return base | {
        "state": state,
        "open": q.get("open"),
        "cap_share": q.get("cap_share"),
        "oldest_open_age_s": q.get("oldest_open_age_s"),
        "privacy_ok": priv,
    }


def summarize(rows: list[dict[str, Any]], at: str) -> dict[str, Any]:
    """Totals over the rows; unreachable, older or unknown stores are counted apart."""
    return {
        "schema": SCHEMA,
        "at": at,
        "stores": rows,
        "total_open": sum(r["open"] or 0 for r in rows if isinstance(r["open"], int)),
        "stores_backlog_flagged": sum(r["state"] in ("warn", "critical") for r in rows),
        "stores_privacy_breach": sum(r["privacy_ok"] is False for r in rows),
        "stores_not_reporting": sum(r["state"] in ("unreachable", "older", "unknown") for r in rows),
    }


def table(summary: dict[str, Any]) -> str:
    lines = [f"{'store':16s} {'queue':11s} {'open':>5s} {'cap%':>5s} {'oldest':>8s}  privacy"]
    for r in summary["stores"]:
        share = "-" if r["cap_share"] is None else f"{r['cap_share'] * 100:.0f}"
        age = r["oldest_open_age_s"]
        oldest = "-" if age is None else f"{age / 86400:.1f}d" if age >= 86400 else f"{age / 3600:.1f}h"
        priv = {True: "ok", False: "BREACH", None: "unknown"}[r["privacy_ok"]]
        opened = "-" if r["open"] is None else str(r["open"])
        lines.append(
            f"{r['store_id'][:16]:16s} {r['state']:11s} {opened:>5s} {share:>5s} {oldest:>8s}  {priv}"
        )
    lines.append(
        f"total open {summary['total_open']}, backlog flagged {summary['stores_backlog_flagged']}, "
        f"privacy breach {summary['stores_privacy_breach']}, not reporting {summary['stores_not_reporting']}"
    )
    return "\n".join(lines)


def scrape(stores: Any, fetch: Callable[[str], tuple[int, dict]], now: float | None = None) -> dict[str, Any]:
    """One /healthz request per store, summarised; an unreachable store is a row, not an error."""
    rows = []
    for store in stores:
        try:
            health = fetch(store.url + "/healthz")[1]
        except (OSError, ValueError):
            health = None
        rows.append(row(store.store_id, health))
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if now is None else now))
    return summarize(rows, stamp)


def critical(summary: dict[str, Any]) -> bool:
    """True if any store has a critical queue, a privacy breach, or cannot be reached."""
    return any(
        r["state"] in ("critical", "unreachable") or r["privacy_ok"] is False for r in summary["stores"]
    )
