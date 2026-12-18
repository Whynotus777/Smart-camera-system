"""Tests additive privacy_breach (store ids with privacy_ok False) on the fleet dashboard: /healthz JSON
without changing its status code, /api/fleet JSON, and a privacy-breach banner on the /fleet page."""

import json

from test_site_fleet_healthz import write_rows
from test_site_fleet_snapshot import get, health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]  # the view fixture

CLEAN = [fleet_view.fleet_summary.row("a", health()), fleet_view.fleet_summary.row("b", health())]
BREACH = [
    fleet_view.fleet_summary.row("a", health()),
    fleet_view.fleet_summary.row("b", health(privacy=False)),
]
BANNER = "<b>privacy breach:</b> b</p>"


def surfaces(base):
    code, body = get(base + "/healthz")
    return code, json.loads(body), json.loads(get(base + "/api/fleet")[1]), get(base + "/fleet")[1]


def test_clean_snapshot_reports_empty_privacy_breach_and_no_banner(view, tmp_path):
    base, _ = view({"a": health()}, snap=write_rows(tmp_path, CLEAN))
    code, hz, api, page = surfaces(base)
    assert code == 200 and hz["privacy_breach"] == [] and api["privacy_breach"] == []
    assert "privacy breach:</b>" not in page


def test_privacy_breach_is_listed_on_healthz_and_api_and_bannered_while_healthz_stays_200(view, tmp_path):
    base, _ = view({"a": health()}, snap=write_rows(tmp_path, BREACH))
    code, hz, api, page = surfaces(base)
    assert code == 200 and hz["ok"] is True and hz["active_alerts"] == 0
    assert hz["privacy_breach"] == ["b"] and api["privacy_breach"] == ["b"]
    assert api["stores_privacy_breach"] == 1  # existing count unchanged
    assert BANNER in page


def test_stale_snapshot_with_a_breach_keeps_503_and_still_lists_it(view, tmp_path):
    snap = write_rows(tmp_path, BREACH)
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"at": "2020-01-01T00:00:00Z"}))
    base, _ = view({"a": health()}, snap=snap)
    code, hz, api, _ = surfaces(base)
    assert code == 503 and hz["stale"] is True and hz["privacy_breach"] == ["b"]
    assert api["privacy_breach"] == ["b"]


def test_missing_snapshot_healthz_reports_empty_privacy_breach(view, tmp_path):
    base, _ = view({"a": health()}, snap=tmp_path / "missing.json")
    code, body = get(base + "/healthz")
    assert code == 503 and json.loads(body)["privacy_breach"] == []


def test_live_mode_scrape_reports_a_privacy_breach(view):
    base, _ = view({"a": health(), "b": health(privacy=False)})
    code, hz, api, page = surfaces(base)
    assert code == 200 and hz["privacy_breach"] == ["b"] and api["privacy_breach"] == ["b"]
    assert BANNER in page
