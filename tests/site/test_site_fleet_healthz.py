"""Tests fleet-serve GET /healthz: 200 for a fresh snapshot, 503 when it is missing or stale."""

import json

from test_site_fleet_snapshot import get, health, write_snap

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]  # the view fixture


def test_healthz_is_200_for_a_fresh_snapshot(view, tmp_path):
    both = {"a": health(), "b": health()}
    base, calls = view({"a": health(), "b": health()}, snap=write_snap(tmp_path, both))
    code, body = get(base + "/healthz")
    rep = json.loads(body)
    assert code == 200 and rep["schema"] == fleet_view.HEALTH_SCHEMA
    assert rep["ok"] is True and rep["stale"] is False and rep["store_count"] == 2
    assert rep["stale_after_s"] == 60 and rep["age_s"] < 60 and calls == []


def test_healthz_is_503_when_the_snapshot_is_missing_or_unreadable(view, tmp_path):
    base, _ = view({"a": health()}, snap=tmp_path / "missing.json")
    code, body = get(base + "/healthz")
    rep = json.loads(body)
    assert code == 503 and rep["ok"] is False and rep["age_s"] is None and rep["store_count"] == 0
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    base, _ = view({"a": health()}, snap=bad)
    assert get(base + "/healthz")[0] == 503


def test_healthz_is_503_when_the_snapshot_is_stale(view, tmp_path):
    base, _ = view({"a": health()}, snap=write_snap(tmp_path, {"a": health()}, age_s=120))
    code, body = get(base + "/healthz")
    rep = json.loads(body)
    assert code == 503 and rep["ok"] is False and rep["stale"] is True and rep["age_s"] >= 120


def test_healthz_in_live_mode_is_200_and_counts_stores(view):
    base, _ = view({"a": health(), "b": None})
    code, body = get(base + "/healthz")
    assert code == 200 and json.loads(body)["store_count"] == 2


def write_rows(tmp_path, rows):
    """A fresh snapshot written now, with the given store rows."""
    out = write_snap(tmp_path, {"a": health()})
    snap = json.loads(out.read_text())
    out.write_text(json.dumps(snap | fleet_view.fleet_summary.summarize(rows, snap["at"])))
    return out


def test_healthz_stays_200_when_a_fresh_snapshot_has_an_unreachable_store(view, tmp_path):
    rows = [fleet_view.fleet_summary.row("a", health()), fleet_view.fleet_summary.row("b", None)]
    base, _ = view({"a": health()}, snap=write_rows(tmp_path, rows))
    code, body = get(base + "/healthz")
    rep = json.loads(body)
    assert code == 200 and rep["ok"] is True and rep["stale"] is False and rep["store_count"] == 2
    api = json.loads(get(base + "/api/fleet")[1])
    assert [r["state"] for r in api["stores"]] == ["ok", "unreachable"]
    assert "&gt;unreachable" in get(base + "/fleet")[1] or ">unreachable</b>" in get(base + "/fleet")[1]
