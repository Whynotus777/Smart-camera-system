"""Prometheus text (format 0.0.4) of the central fleet snapshot, served by fleet-serve at GET /metrics, so a
monitoring stack can scrape fleet and per-store gauges instead of parsing /api/fleet."""

from __future__ import annotations

from typing import Any

from scs.site.fleet_view import SEVERITY, STATE_FILTERS, privacy_breach, state_matches
from scs.site.metrics import CONTENT_TYPE, _esc

ALERT_KEYS = tuple(SEVERITY)

__all__ = ["CONTENT_TYPE", "render"]

FLEET = (
    ("scs_fleet_snapshot_present", "1 when the monitor's snapshot is readable."),
    ("scs_fleet_snapshot_stale", "1 when the snapshot is missing or older than the stale threshold."),
    ("scs_fleet_snapshot_age_seconds", "Age of the monitor's snapshot."),
    ("scs_fleet_stores_total", "Stores in the snapshot."),
    ("scs_fleet_stores_up", "Stores that are reporting (not unreachable, older or unknown)."),
    ("scs_fleet_privacy_breach_count", "Stores whose privacy_ok is false."),
    ("scs_fleet_active_alerts", "Active monitor alerts."),
)
STORE = (
    ("scs_store_up", "1 when the store is reporting."),
    ("scs_store_privacy_ok", "1 when the store's privacy_ok is true, 0 when false."),
    ("scs_store_queue_open", "Open labelling candidates at the store."),
    ("scs_store_queue_cap_share", "Fullest camera's share of the labelling queue cap."),
    ("scs_store_oldest_open_age_seconds", "Age of the oldest open labelling candidate."),
    ("scs_store_active_alerts", "Active monitor alerts for the store."),
)
DOWN = ("unreachable", "older", "unknown")


def num(v: Any) -> float | None:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None


def breakdown(name: str, label: str, help_: str, counts: dict[str, int]) -> list[str]:
    """One labelled gauge with a sample per fixed label value, zeros included, so scrapes never see a gap."""
    return [f"# HELP {name} {help_}", f"# TYPE {name} gauge"] + [
        f'{name}{{{label}="{k}"}} {v}' for k, v in counts.items()
    ]


def render(got: dict[str, Any] | None, snapshot_mode: bool = True) -> str:
    """Metrics text; a missing snapshot reports present 0 and stale 1, and unknown values are left out."""
    rows = [r for r in (got or {}).get("stores") or [] if isinstance(r, dict)]
    alerts = [a for a in (got or {}).get("alerts") or [] if isinstance(a, dict)] if snapshot_mode else []
    stale = got is None or (snapshot_mode and bool(got.get("stale")))
    fleet = {
        "scs_fleet_snapshot_present": int(got is not None),
        "scs_fleet_snapshot_stale": int(stale),
        "scs_fleet_snapshot_age_seconds": num(got.get("snapshot_age_s")) if snapshot_mode and got else None,
        "scs_fleet_stores_total": len(rows),
        "scs_fleet_stores_up": sum(r.get("state") not in DOWN for r in rows),
        "scs_fleet_privacy_breach_count": len(privacy_breach(got)),
        "scs_fleet_active_alerts": len(alerts),
    }
    out: dict[str, list[str]] = {name: [] for name, _ in STORE}
    for r in rows:
        lab = '{store="' + _esc(r.get("store_id")) + '"}'
        priv = r.get("privacy_ok")
        vals = {
            "scs_store_up": float(r.get("state") not in DOWN),
            "scs_store_privacy_ok": float(priv) if isinstance(priv, bool) else None,
            "scs_store_queue_open": num(r.get("open")),
            "scs_store_queue_cap_share": num(r.get("cap_share")),
            "scs_store_oldest_open_age_seconds": num(r.get("oldest_open_age_s")),
            "scs_store_active_alerts": float(sum(a.get("store_id") == r.get("store_id") for a in alerts)),
        }
        for name, v in vals.items():
            if v is not None:
                out[name].append(f"{name}{lab} {v:g}")
    lines = []
    for name, help_ in FLEET:
        if fleet[name] is not None:
            lines += [f"# HELP {name} {help_}", f"# TYPE {name} gauge", f"{name} {fleet[name]:g}"]
    lines += breakdown(
        "scs_fleet_stores_by_state",
        "state",
        "Stores in each /fleet ?state= group (groups can overlap).",
        {f: sum(state_matches(r, f) for r in rows) for f in STATE_FILTERS},
    )
    sev = dict.fromkeys(("critical", "warning", "notice"), 0)
    for a in alerts:
        sev[SEVERITY.get(str(a.get("key")), "warning")] += 1
    lines += breakdown("scs_fleet_alerts_by_severity", "severity", "Active monitor alerts by severity.", sev)
    by_key = dict.fromkeys(ALERT_KEYS, 0)
    for a in alerts:
        k = str(a.get("key"))
        by_key[k] = by_key.get(k, 0) + 1
    lines += [
        "# HELP scs_fleet_alerts_by_key Active monitor alerts by alert key.",
        "# TYPE scs_fleet_alerts_by_key gauge",
    ]
    lines += [f'scs_fleet_alerts_by_key{{key="{_esc(k)}"}} {by_key[k]}' for k in sorted(by_key)]
    for name, help_ in STORE:
        if out[name]:
            lines += [f"# HELP {name} {help_}", f"# TYPE {name} gauge", *out[name]]
    return "\n".join(lines) + "\n"
