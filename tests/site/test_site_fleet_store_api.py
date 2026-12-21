"""Tests the fleet dashboard per-store drilldown GET /api/fleet/stores/<store_id>: 200 with the store's row,
up flag, privacy, queue figures, active alerts and snapshot freshness, 404 JSON for unknown stores, URL
decoding, and 503 JSON when the snapshot is missing."""

import json
from urllib.parse import quote

from test_site_fleet_healthz import write_rows
from test_site_fleet_snapshot import get, health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

FS = fleet_view.fleet_summary


def drill(base, store):
    code, body = get(base + "/api/fleet/stores/" + store)
    return code, json.loads(body)


def test_known_store_returns_row_figures_alerts_and_freshness(view, tmp_path):
    snap = write_rows(tmp_path, [FS.row("a", health()), FS.row("b", None)])
    body = json.loads(snap.read_text())
    body["alerts"] = [{"store_id": "b", "key": "unreachable", "since": 1.0}]
    snap.write_text(json.dumps(body))
    base, _ = view({"a": health(), "b": health()}, snap=snap)
    code, d = drill(base, "a")
    assert code == 200 and d["schema"] == "scs.fleet_store/1" and d["store_id"] == "a"
    assert d["state"] == "ok" and d["up"] is True and d["privacy_ok"] is True
    assert (d["open"], d["cap_share"]) == (2, 0.1) and d["alerts"] == []
    assert d["snapshot_present"] is True and d["stale"] is False and d["snapshot_age_s"] < 60 and d["at"]
    code, d = drill(base, "b")
    assert code == 200 and d["up"] is False and d["state"] == "unreachable" and d["open"] is None
    assert d["alerts"] == [{"store_id": "b", "key": "unreachable", "since": 1.0}]


def test_privacy_breach_then_recovery_in_drilldown(view, tmp_path):
    base, _ = view({"a": health()}, snap=write_rows(tmp_path, [FS.row("a", health(privacy=False))]))
    assert drill(base, "a")[1]["privacy_ok"] is False
    base, _ = view({"a": health()}, snap=write_rows(tmp_path, [FS.row("a", health())]))
    assert drill(base, "a")[1]["privacy_ok"] is True


def test_unknown_store_is_404_json(view, tmp_path):
    base, _ = view({"a": health()}, snap=write_rows(tmp_path, [FS.row("a", health())]))
    code, d = drill(base, "nope")
    assert code == 404 and d["error"] == "unknown store nope"


def test_store_id_is_url_decoded(view, tmp_path):
    base, _ = view({"a b": health()}, snap=write_rows(tmp_path, [FS.row("a b", health())]))
    code, d = drill(base, quote("a b"))
    assert code == 200 and d["store_id"] == "a b"


def test_missing_snapshot_is_503_json_for_known_store_and_404_for_unknown(view, tmp_path):
    base, _ = view({"a": health()}, snap=tmp_path / "missing.json")
    code, d = drill(base, "a")
    assert code == 503 and d["snapshot_present"] is False and d["stale"] is True
    assert d["up"] is False and d["state"] is None and d["alerts"] == []
    assert drill(base, "nope")[0] == 404


def test_stale_snapshot_still_returns_200_with_stale_true(view, tmp_path):
    snap = write_rows(tmp_path, [FS.row("a", health())])
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"at": "2020-01-01T00:00:00Z"}))
    code, d = drill(view({"a": health()}, snap=snap)[0], "a")
    assert code == 200 and d["stale"] is True and d["up"] is True
