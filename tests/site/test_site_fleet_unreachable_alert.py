"""Tests the store-unreachable alert as the monitor records it in its snapshot: fires after down_after_s,
stays active while unreachable, clears when the store reports again, and leaves /healthz at 200."""

import json
import time

from test_site_fleet_snapshot import bodies_fetch, config, get, health

from scs.site.fleet import Monitor

pytest_plugins = ["test_site_fleet_snapshot"]  # the view fixture


def unreachable(snap):
    return [(a["store_id"], a["key"]) for a in snap.get("alerts", []) if a["key"] == "unreachable"]


def run(tmp_path):
    out = tmp_path / "snap/summary.json"
    bodies = {"a": health(), "b": health()}
    sent: list[dict] = []
    cfg = config(tmp_path, ["a", "b"], summary_path=out, down_after_s=60)
    mon = Monitor(cfg, fetch=bodies_fetch(bodies), send=sent.append)
    return out, bodies, sent, mon


def test_unreachable_alert_fires_only_after_down_after_s(tmp_path):
    out, bodies, sent, mon = run(tmp_path)
    mon.step(1000.0)
    assert unreachable(json.loads(out.read_text())) == []
    bodies["b"] = None
    mon.step(1030.0)
    assert unreachable(json.loads(out.read_text())) == [] and sent == []  # not yet a minute
    mon.step(1090.0)
    assert unreachable(json.loads(out.read_text())) == [("b", "unreachable")]
    assert [(a["store_id"], a["key"], a["state"]) for a in sent] == [("b", "unreachable", "firing")]


def test_unreachable_alert_stays_active_without_paging_again(tmp_path):
    out, bodies, sent, mon = run(tmp_path)
    mon.step(1000.0)
    bodies["b"] = None
    for now in (1030.0, 1090.0, 1120.0, 1200.0):
        mon.step(now)
        if now >= 1090.0:
            assert unreachable(json.loads(out.read_text())) == [("b", "unreachable")]
    assert [a["state"] for a in sent] == ["firing"]


def test_unreachable_alert_clears_when_the_store_reports_again(tmp_path):
    out, bodies, sent, mon = run(tmp_path)
    mon.step(1000.0)
    bodies["b"] = None
    mon.step(1030.0)
    mon.step(1090.0)
    bodies["b"] = health()
    mon.step(1120.0)
    snap = json.loads(out.read_text())
    assert unreachable(snap) == [] and snap["alerts"] == []
    assert [(a["key"], a["state"]) for a in sent] == [("unreachable", "firing"), ("unreachable", "resolved")]
    mon.step(1150.0)
    assert len(sent) == 2  # resolves once


def test_healthz_stays_200_while_the_store_unreachable_alert_is_active(view, tmp_path):
    out, bodies, sent, mon = run(tmp_path / "m")
    now = time.time()
    mon.step(now)
    bodies["b"] = None
    mon.step(now + 1)
    mon.step(now + 61)  # past down_after_s; the snapshot is stamped now, so it is fresh
    assert unreachable(json.loads(out.read_text())) == [("b", "unreachable")]
    base, _ = view({"a": health()}, snap=out)
    code, body = get(base + "/healthz")
    rep = json.loads(body)
    assert code == 200 and rep["ok"] is True and rep["stale"] is False
    api = json.loads(get(base + "/api/fleet")[1])
    assert unreachable(api) == [("b", "unreachable")]
    assert "active alerts: b unreachable" in get(base + "/fleet")[1]


def test_healthz_active_alerts_goes_0_to_1_while_unreachable_then_back_to_0(view, tmp_path):
    out, bodies, sent, mon = run(tmp_path / "m")
    now = time.time()
    mon.step(now)
    base, _ = view({"a": health()}, snap=out)
    count = lambda: json.loads(get(base + "/healthz")[1])["active_alerts"]  # noqa: E731
    assert get(base + "/healthz")[0] == 200 and count() == 0
    bodies["b"] = None
    mon.step(now + 1)
    assert count() == 0  # unreachable, but not yet down_after_s
    mon.step(now + 61)
    assert get(base + "/healthz")[0] == 200 and count() == 1
    bodies["b"] = health()
    mon.step(now + 63)
    assert get(base + "/healthz")[0] == 200 and count() == 0
