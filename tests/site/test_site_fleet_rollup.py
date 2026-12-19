"""Tests the fleet dashboard GET /api/fleet/summary rollup (scs.fleet_rollup/1): store counts by state,
privacy breach stores, active alerts grouped by severity, snapshot freshness,
503 when the snapshot is missing,
and 200 with snapshot_stale true for a stale snapshot."""

import json
from datetime import datetime

from test_site_fleet_healthz import write_rows
from test_site_fleet_snapshot import get, health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

FS = fleet_view.fleet_summary


def rollup(base):
    code, body = get(base + "/api/fleet/summary")
    return code, json.loads(body)


def snap_with(tmp_path, rows, alert_list):
    snap = write_rows(tmp_path, rows)
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"alerts": alert_list}))
    return snap


def warn_health():
    h = health()
    h["queue"] = h["queue"] | {"backlog": "warn"}
    return h


def test_rollup_counts_stores_breaches_and_alert_severities(view, tmp_path):
    rows = [
        FS.row("a", health()),
        FS.row("b", warn_health()),
        FS.row("c", None),
        FS.row("d", health(privacy=False)),
    ]
    alerts = [
        {"store_id": "c", "key": "unreachable", "since": 1.0},
        {"store_id": "d", "key": "privacy", "since": 1.0},
        {"store_id": "b", "key": "queue-backlog", "since": 1.0},
        {"store_id": "a", "key": "upload", "since": 1.0},
        {"store_id": "a", "key": "mystery", "since": 1.0},
    ]
    base, _ = view({"a": health()}, snap=snap_with(tmp_path, rows, alerts))
    code, d = rollup(base)
    assert code == 200 and d["schema"] == "scs.fleet_rollup/1"
    assert (d["stores_total"], d["stores_ok"], d["stores_degraded"], d["stores_offline"]) == (4, 2, 1, 1)
    assert d["privacy_breach_stores"] == ["d"]
    assert d["active_alerts_total"] == 5
    assert d["alerts_by_severity"] == {"critical": 2, "warning": 2, "notice": 1}
    assert d["snapshot_present"] is True and d["snapshot_stale"] is False
    assert datetime.fromisoformat(d["generated_at"]).tzinfo is not None


def test_clean_fleet_rollup(view, tmp_path):
    base, _ = view({"a": health()}, snap=snap_with(tmp_path, [FS.row("a", health())], []))
    code, d = rollup(base)
    assert code == 200 and d["stores_ok"] == 1 and d["active_alerts_total"] == 0
    assert d["alerts_by_severity"] == {"critical": 0, "warning": 0, "notice": 0}
    assert d["privacy_breach_stores"] == []


def test_missing_snapshot_is_503(view, tmp_path):
    code, d = rollup(view({"a": health()}, snap=tmp_path / "missing.json")[0])
    assert code == 503 and d["snapshot_present"] is False and d["snapshot_stale"] is True
    assert d["stores_total"] == 0 and d["active_alerts_total"] == 0


def test_stale_snapshot_is_200_with_snapshot_stale(view, tmp_path):
    snap = snap_with(tmp_path, [FS.row("a", health())], [])
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"at": "2020-01-01T00:00:00Z"}))
    code, d = rollup(view({"a": health()}, snap=snap)[0])
    assert code == 200 and d["snapshot_stale"] is True and d["stores_total"] == 1
