"""Tests the per-store alerts JSON GET /api/fleet/stores/<store_id>/alerts (scs.fleet_alerts/1 scoped to the
store): optional ?severity= (400 on unknown or empty), 404 JSON for an unknown store, 503 when the snapshot is
missing, parity with /api/fleet/alerts?store=, and that the store drilldown JSON still works."""

import json
from urllib.parse import quote

from test_site_fleet_healthz import write_rows
from test_site_fleet_snapshot import get, health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

FS = fleet_view.fleet_summary
ALERTS = [
    {"store_id": "a", "key": "privacy", "since": 1.0},
    {"store_id": "a", "key": "queue-backlog", "since": 2.0},
    {"store_id": "b", "key": "unreachable", "since": 3.0},
]


def setup(view, tmp_path):
    snap = write_rows(tmp_path, [FS.row("a", health()), FS.row("b", health())])
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"alerts": ALERTS}))
    return view({"a": health(), "b": health()}, snap=snap)[0]


def api(base, path):
    code, body = get(base + path)
    return code, json.loads(body)


def test_store_alerts_json_is_scoped_and_matches_the_filtered_alerts_api(view, tmp_path):
    base = setup(view, tmp_path)
    code, d = api(base, "/api/fleet/stores/a/alerts")
    assert code == 200 and d["schema"] == "scs.fleet_alerts/1" and d["store"] == "a" and d["count"] == 2
    assert d["alerts"] == ALERTS[:2]
    _, flat = api(base, "/api/fleet/alerts?store=a")
    assert d["alerts"] == flat["alerts"] and d["count"] == flat["count"]
    assert api(base, "/api/fleet/stores/a")[1]["schema"] == "scs.fleet_store/1"


def test_severity_filter(view, tmp_path):
    base = setup(view, tmp_path)
    code, d = api(base, "/api/fleet/stores/a/alerts?severity=critical")
    assert code == 200 and d["alerts"] == [ALERTS[0]] and d["severity"] == "critical"
    code, d = api(base, "/api/fleet/stores/a/alerts?severity=warn")
    assert code == 200 and d["alerts"] == [ALERTS[1]]
    for q in ("?severity=bogus", "?severity="):
        code, d = api(base, "/api/fleet/stores/a/alerts" + q)
        assert code == 400 and d == {"error": "unknown severity"}


def test_unknown_store_is_404_json_and_store_id_is_url_decoded(view, tmp_path):
    base = setup(view, tmp_path)
    code, d = api(base, "/api/fleet/stores/nobody/alerts")
    assert code == 404 and d == {"error": "unknown store"}
    assert api(base, "/api/fleet/stores/" + quote("a", safe="") + "/alerts")[0] == 200


def test_missing_snapshot_is_503_json(view, tmp_path):
    base, _ = view({"a": health()}, snap=tmp_path / "missing.json")
    code, d = api(base, "/api/fleet/stores/a/alerts")
    assert code == 503 and d == {"error": "snapshot unavailable"}
