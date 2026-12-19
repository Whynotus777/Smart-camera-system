"""Tests the fleet dashboard GET /api/fleet/alerts (scs.fleet_alerts/1): flat active alerts across stores,
optional URL-decoded ?store= filter, privacy breach list, snapshot freshness, 503 when the snapshot is
missing, and 200 for a stale snapshot."""

import json
from urllib.parse import quote

from test_site_fleet_healthz import write_rows
from test_site_fleet_snapshot import get, health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

FS = fleet_view.fleet_summary
A_ALERT = {"store_id": "a", "key": "disk", "since": 1.0}
B_ALERT = {"store_id": "b", "key": "unreachable", "since": 2.0}


def alerts(base, query=""):
    code, body = get(base + "/api/fleet/alerts" + query)
    return code, json.loads(body)


def snap_with(tmp_path, rows, alert_list):
    snap = write_rows(tmp_path, rows)
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"alerts": alert_list}))
    return snap


def test_all_alerts_with_freshness_and_no_breach(view, tmp_path):
    rows = [FS.row("a", health()), FS.row("b", health())]
    base, _ = view({"a": health()}, snap=snap_with(tmp_path, rows, [A_ALERT, B_ALERT]))
    code, d = alerts(base)
    assert code == 200 and d["schema"] == "scs.fleet_alerts/1" and "store" not in d
    assert d["alerts"] == [A_ALERT, B_ALERT] and d["count"] == 2 and d["privacy_breach"] == []
    assert d["snapshot_present"] is True and d["stale"] is False and d["snapshot_age_s"] < 60 and d["at"]


def test_store_filter_is_url_decoded(view, tmp_path):
    rows = [FS.row("a b", health()), FS.row("b", health())]
    both = [A_ALERT | {"store_id": "a b"}, B_ALERT]
    base, _ = view({"a b": health(), "b": health()}, snap=snap_with(tmp_path, rows, both))
    code, d = alerts(base, "?store=" + quote("a b"))
    assert code == 200 and d["store"] == "a b" and d["alerts"] == [both[0]] and d["count"] == 1
    code, d = alerts(base, "?store=nobody")
    assert code == 200 and d["alerts"] == [] and d["count"] == 0


def test_privacy_breach_then_recovery(view, tmp_path):
    base, _ = view({"a": health()}, snap=snap_with(tmp_path, [FS.row("a", health(privacy=False))], []))
    code, d = alerts(base)
    assert code == 200 and d["privacy_breach"] == ["a"] and d["count"] == 0
    assert alerts(base, "?store=b")[1]["privacy_breach"] == []
    base, _ = view({"a": health()}, snap=snap_with(tmp_path, [FS.row("a", health())], []))
    assert alerts(base)[1]["privacy_breach"] == []


def test_missing_snapshot_is_503(view, tmp_path):
    code, d = alerts(view({"a": health()}, snap=tmp_path / "missing.json")[0])
    assert code == 503 and d["snapshot_present"] is False and d["alerts"] == [] and d["count"] == 0
    assert d["privacy_breach"] == [] and d["stale"] is True


def test_stale_snapshot_is_200_with_stale_true(view, tmp_path):
    snap = snap_with(tmp_path, [FS.row("a", health())], [A_ALERT])
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"at": "2020-01-01T00:00:00Z"}))
    code, d = alerts(view({"a": health()}, snap=snap)[0])
    assert code == 200 and d["stale"] is True and d["alerts"] == [A_ALERT]
