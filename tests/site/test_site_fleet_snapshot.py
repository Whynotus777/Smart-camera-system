"""Tests fail-closed fleet-backlog clearing, the /fleet backlog banner, and serving the monitor's snapshot."""

import json
import os
import threading
import time
import urllib.error
import urllib.request

import pytest

from scs.site import fleet_summary, fleet_view
from scs.site.fleet import FleetConfig, FleetStore, Monitor

Q_OK = {"open": 2, "cap_share": 0.1, "oldest_open_age_s": 60.0, "cap": "ok", "backlog": "ok"}


def health(open_=2, privacy=True):
    return {"healthy": True, "down": [], "privacy_ok": privacy, "queue": {**Q_OK, "open": open_}}


def bodies_fetch(bodies, calls=None):
    def fetch(url):
        if calls is not None:
            calls.append(url)
        body = bodies[url.split("//")[1].split("/")[0]]
        if body is None:
            raise OSError("down")
        return 200, body if url.endswith("/healthz") else {"disk": {"used_pct": 1}, "alerts": []}

    return fetch


def config(tmp_path, ids, **kw):
    return FleetConfig(
        stores=[FleetStore(store_id=k, url=f"http://{k}") for k in ids],
        state_path=tmp_path / "f/state.json",
        alert_log=tmp_path / "f/alerts.jsonl",
        **kw,
    )


def backlog(sent):
    return [a["state"] for a in sent if a["key"] == "fleet-backlog"]


def test_an_active_fleet_backlog_stays_firing_while_a_store_is_unreachable_then_resolves_once(tmp_path):
    bodies = {"a": health(60), "b": health(60)}
    sent: list[dict] = []
    mon = Monitor(config(tmp_path, ["a", "b"]), fetch=bodies_fetch(bodies), send=sent.append)
    mon.step(1000.0)
    bodies["b"] = None
    mon.step(1030.0)
    mon.step(1060.0)
    assert backlog(sent) == ["firing"] and mon.backlog_state() == "held"
    bodies["b"] = health(5)
    mon.step(1090.0)
    mon.step(1120.0)
    assert backlog(sent) == ["firing", "resolved"] and mon.backlog_state() == "ok"


def test_a_held_fleet_backlog_clears_when_the_alert_is_disabled(tmp_path):
    bodies = {"a": health(60), "b": health(60)}
    sent: list[dict] = []
    cfg = config(tmp_path, ["a", "b"])
    Monitor(cfg, fetch=bodies_fetch(bodies), send=sent.append).step(1000.0)
    bodies["b"] = None
    off = cfg.model_copy(update={"fleet_backlog_warn": None})
    Monitor(off, fetch=bodies_fetch(bodies), send=sent.append).step(1030.0)
    assert backlog(sent) == ["firing", "resolved"]


def test_the_monitor_writes_its_snapshot_atomically_with_the_backlog_state(tmp_path):
    out = tmp_path / "snap/summary.json"
    bodies = {"a": health(120)}
    Monitor(config(tmp_path, ["a"], summary_path=out), fetch=bodies_fetch(bodies), send=lambda a: None).step()
    snap = json.loads(out.read_text())
    assert snap["schema"] == fleet_summary.SCHEMA and snap["total_open"] == 120
    assert snap["fleet_backlog"] == "firing" and snap["poll_s"] == 30
    assert not out.with_suffix(".tmp").exists()


def test_without_summary_path_the_monitor_writes_no_snapshot(tmp_path):
    Monitor(config(tmp_path, ["a"]), fetch=bodies_fetch({"a": health()}), send=lambda a: None).step()
    assert sorted(p.name for p in (tmp_path / "f").iterdir()) == ["state.json"]


@pytest.fixture
def view(tmp_path, monkeypatch):
    started = []

    def start(bodies, snap=None, **kw):
        calls: list[str] = []
        monkeypatch.setattr(fleet_view, "http_json", bodies_fetch(bodies, calls))
        stop = threading.Event()
        srv = fleet_view.serve(config(tmp_path, bodies, **kw), stop, port=0, snapshot=snap)
        started.append((stop, srv))
        return f"http://127.0.0.1:{srv.server_address[1]}", calls

    yield start
    for stop, srv in started:
        stop.set()
        srv.server_close()


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:  # noqa: S310 (local test server)
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_the_page_banner_shows_the_fleet_total_against_the_threshold(view):
    base, _ = view({"a": health(10)})
    assert "fleet backlog: 10 open across all stores, alert at 100 (ok)" in get(base + "/fleet")[1]
    base, _ = view({"b": health(120)})
    html = get(base + "/fleet")[1]
    assert (
        "120 open across all stores, alert at 100 (firing)" in html and "background:#ffebe9;padding" in html
    )


def write_snap(tmp_path, bodies, age_s=0.0, **kw):
    out = tmp_path / "snap.json"
    mon = Monitor(config(tmp_path, bodies, **kw), fetch=bodies_fetch(bodies), send=lambda a: None)
    mon.step(time.time() - age_s)
    out.write_text(json.dumps(mon.summary | {"fleet_backlog": mon.backlog_state(), "poll_s": 30}))
    return out


def test_snapshot_mode_serves_the_monitor_poll_without_scraping_and_shows_its_age(view, tmp_path):
    snap = write_snap(tmp_path, {"a": health(7)})
    base, calls = view({"a": health(999)}, snap=snap)
    code, rep = get(base + "/api/fleet")
    body = json.loads(rep)
    assert code == 200 and body["schema"] == fleet_summary.SCHEMA and body["total_open"] == 7
    assert body["stale"] is False and calls == []
    assert "snapshot age" in get(base + "/fleet")[1] and "STALE" not in get(base + "/fleet")[1]


def test_a_snapshot_older_than_two_polls_is_flagged_stale(view, tmp_path):
    base, _ = view({"a": health()}, snap=write_snap(tmp_path, {"a": health()}, age_s=120))
    assert "STALE" in get(base + "/fleet")[1]
    assert json.loads(get(base + "/api/fleet")[1])["stale"] is True


def test_the_snapshot_banner_shows_held_when_a_store_is_unreachable(view, tmp_path):
    bodies = {"a": health(60), "b": health(60)}
    cfg = config(tmp_path / "m", ["a", "b"])
    mon = Monitor(cfg, fetch=bodies_fetch(bodies), send=lambda a: None)
    mon.step()
    bodies["b"] = None
    mon.step()
    snap = tmp_path / "held.json"
    snap.write_text(json.dumps(mon.summary | {"fleet_backlog": mon.backlog_state()}))
    base, _ = view({"a": health()}, snap=snap)
    html = get(base + "/fleet")[1]
    assert "(held): kept open because a store is unreachable" in html and "background:#fff8c5" in html


def test_a_missing_snapshot_answers_503_instead_of_scraping(view, tmp_path):
    base, calls = view({"a": health()}, snap=tmp_path / "missing.json")
    assert get(base + "/api/fleet")[0] == 503 and calls == []


def test_snapshot_output_has_no_paths_or_store_urls(view, tmp_path):
    base, _ = view({"a": health()}, snap=write_snap(tmp_path, {"a": health()}))
    for path in ("/fleet", "/api/fleet"):
        body = get(base + path)[1]
        assert str(tmp_path) not in body and "http://a" not in body and os.sep + "snap" not in body
