"""Preflight of a central fleet config before bring-up: store ids, status URLs, poll and backlog settings,
snapshot directory, the alerts still active in the monitor's snapshot or state, and with live=True one
/healthz probe per store, reported as scs.fleet_preflight/1."""

from __future__ import annotations

import calendar
import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from pydantic import ValidationError

from scs.site.fleet import FleetConfig, http_json

SCHEMA = "scs.fleet_preflight/1"


def check(name: str, bad: list[str], ok: str, level: str = "fail") -> dict[str, Any]:
    return {"check": name, "result": level if bad else "pass", "detail": "; ".join(bad) or ok}


def url_ok(url: Any) -> bool:
    parts = urlsplit(url) if isinstance(url, str) else None
    return parts is not None and parts.scheme in ("http", "https") and bool(parts.hostname)


def snapshot_dir(path: Any) -> dict[str, Any]:
    if path is None:
        return check("summary_path", [], "not set: the dashboard scrapes stores itself")
    parent = Path(path).parent
    bad = [] if parent.is_dir() else ["parent directory does not exist"]
    bad += ["parent directory is not writable"] if parent.is_dir() and not os.access(parent, os.W_OK) else []
    return check("summary_path", bad, "parent directory exists and is writable")


DEPLOYED_DIR = Path("/var/lib/scs-fleet")  # where the systemd units and compose stack keep state and snapshot


def _read(path: Path) -> tuple[Any, float | None]:
    """Parsed JSON and file mtime, or (None, None) if missing or unreadable."""
    try:
        return json.loads(path.read_text()), path.stat().st_mtime
    except (OSError, ValueError):
        return None, None


def _snapshot_time(snap: dict[str, Any], mtime: float) -> float:
    try:
        return calendar.timegm(time.strptime(snap["at"], "%Y-%m-%dT%H:%M:%SZ"))
    except (KeyError, TypeError, ValueError):
        return mtime


def persisted(raw: dict[str, Any], now: float | None = None) -> dict[str, Any]:
    """Active alerts plus their source (summary, state or none), age and staleness (older than 2 poll_s)."""
    now = time.time() if now is None else now
    source, alerts, written = "none", [], None
    snap, mtime = _read(Path(raw.get("summary_path") or DEPLOYED_DIR / "summary.json"))
    if isinstance(snap, dict) and isinstance(snap.get("alerts"), list) and mtime is not None:
        source, written = "summary", _snapshot_time(snap, mtime)
        alerts = [a for a in snap["alerts"] if isinstance(a, dict)]
    else:
        st, mtime = _read(Path(raw.get("state_path") or DEPLOYED_DIR / "state.json"))
        if isinstance(st, dict) and mtime is not None and isinstance(st.get("alerted", []), list):
            source, written, since = "state", mtime, st.get("since", {})
            alerts = [
                {
                    "store_id": k.split("|", 1)[0] if "|" in k else "fleet",
                    "key": k.split("|", 1)[-1],
                    "since": since.get(k) if isinstance(since, dict) else None,
                }
                for k in sorted(st.get("alerted", []))
                if isinstance(k, str)
            ]
    poll = raw.get("poll_s", 30)
    poll = poll if isinstance(poll, int | float) and not isinstance(poll, bool) and poll > 0 else 30
    age = None if written is None else round(max(now - written, 0.0), 1)
    stale = None if age is None else age > 2 * poll
    return {"alerts": alerts, "alerts_source": source, "snapshot_age_s": age, "snapshot_stale": stale}


def privacy_breach(raw: dict[str, Any]) -> list[Any]:
    """Store ids whose privacy_ok is False in the persisted snapshot (empty if there is no snapshot)."""
    snap, _ = _read(Path(raw.get("summary_path") or DEPLOYED_DIR / "summary.json"))
    rows = snap.get("stores") if isinstance(snap, dict) else None
    return [r.get("store_id") for r in rows or [] if isinstance(r, dict) and r.get("privacy_ok") is False]


def fleet_preflight(path: str | Path, live: bool = False) -> dict[str, Any]:
    """Validate the fleet config; errors fail, unreachable stores in the live probe only warn."""
    try:
        raw = yaml.safe_load(Path(path).read_text())
        err = "config is not a mapping"
    except (OSError, yaml.YAMLError) as e:
        raw, err = None, f"cannot read config ({type(e).__name__})"
    if not isinstance(raw, dict):
        err_rep = {"schema": SCHEMA, "checks": [check("config", [err], "")], "passed": False}
        return err_rep | persisted({}) | {"privacy_breach": []}
    stores: list[Any] = raw["stores"] if isinstance(raw.get("stores"), list) else []
    ids = [s.get("store_id") if isinstance(s, dict) else None for s in stores]
    bad_ids = [] if stores else ["no stores"]
    bad_ids += ["empty store_id"] if any(not isinstance(i, str) or not i.strip() for i in ids) else []
    dupes = sorted({i for i in ids if isinstance(i, str) and ids.count(i) > 1})
    bad_ids += [f"duplicate store_id {d}" for d in dupes]
    urls = [
        (s.get("store_id"), u)
        for s in stores
        if isinstance(s, dict)
        for u in (s.get("url"), s.get("standby_url"))
    ]
    bad_urls = [f"{sid}: not an http/https URL" for sid, u in urls if u is not None and not url_ok(u)]
    bad_urls += [
        f"{s.get('store_id')}: missing url" for s in stores if isinstance(s, dict) and "url" not in s
    ]
    poll = raw.get("poll_s", 30)
    bad_poll = (
        []
        if isinstance(poll, int | float) and not isinstance(poll, bool) and poll > 0
        else ["poll_s must be > 0"]
    )
    warn = raw.get("fleet_backlog_warn", 100)
    ok_warn = warn is None or (isinstance(warn, int) and not isinstance(warn, bool) and warn >= 1)
    checks = [
        check("store_ids", bad_ids, f"{len(ids)} unique store ids"),
        check("urls", bad_urls, f"{len(stores)} store URLs are http/https"),
        check("poll_s", bad_poll, f"poll every {poll} s"),
        check("fleet_backlog_warn", [] if ok_warn else ["must be null or a positive integer"], "valid"),
        snapshot_dir(raw.get("summary_path")),
    ]
    try:
        cfg = FleetConfig.model_validate(raw)
        checks.append(check("config", [], "loads as a fleet config"))
    except ValidationError as e:
        cfg = None
        fields = sorted({".".join(str(p) for p in x["loc"][:1]) or "config" for x in e.errors()})
        checks.append(check("config", [f"invalid: {', '.join(fields)}"], ""))
    if live and cfg is not None:
        down = []
        for s in cfg.stores:
            try:
                http_json(s.url + "/healthz")
            except (OSError, ValueError):
                down.append(s.store_id)
        checks.append(
            check(
                "live",
                [f"unreachable: {', '.join(down)}"] if down else [],
                f"{len(cfg.stores)} stores answered /healthz",
                "warn",
            )
        )
    return {
        "schema": SCHEMA,
        "checks": checks,
        "passed": all(c["result"] != "fail" for c in checks),
    } | persisted(raw) | {"privacy_breach": privacy_breach(raw)}  # alerts/breaches fail only --fail-on-alerts
