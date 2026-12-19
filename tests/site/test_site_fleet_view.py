"""Tests the read-only fleet dashboard (/fleet, /api/fleet) and the monitor's fleet-wide backlog alert."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from scs.site import fleet_view
from scs.site.fleet import FleetConfig, FleetStore, Monitor

Q_OK = {"open": 2, "cap_share": 0.1, "oldest_open_age_s": 60.0, "cap": "ok", "backlog": "ok"}


def health(open_=2, cap="ok", privacy=True):
    return {"healthy": True, "down": [], "privacy_ok": privacy, "queue": {**Q_OK, "open": open_, "cap": cap}}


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


@pytest.fixture
def view(tmp_path, monkeypatch):
    started = []

    def start(bodies):
        calls: list[str] = []
        monkeypatch.setattr(fleet_view, "http_json", bodies_fetch(bodies, calls))
        stop = threading.Event()
        srv = fleet_view.serve(config(tmp_path, bodies), stop, port=0)
        started.append((stop, srv))
        return f"http://127.0.0.1:{srv.server_address[1]}", srv, calls

    yield start
    for stop, srv in started:
        stop.set()
        srv.server_close()


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:  # noqa: S310 (local test server)
        return r.status, r.headers["Content-Type"], r.read().decode()


def test_api_fleet_returns_the_summary_schema_with_one_scrape_per_store(view):
    base, _, calls = view({"a": health(), "b": health()})
    code, ctype, body = get(base + "/api/fleet")
    rep = json.loads(body)
    assert code == 200 and ctype == "application/json" and rep["schema"] == "scs.fleet_summary/1"
    assert [r["store_id"] for r in rep["stores"]] == ["a", "b"] and rep["total_open"] == 4
    assert sorted(calls) == ["http://a/healthz", "http://b/healthz"]


def test_the_page_shows_healthy_stores_and_totals_on_fleet_and_root(view):
    base, _, _ = view({"a": health(), "b": health()})
    for path in ("/fleet", "/"):
        code, ctype, html = get(base + path)
        assert code == 200 and ctype.startswith("text/html")
        assert '<a href="/fleet/stores/a">a</a></td>' in html and ">ok</b>" in html and "total open 4" in html
        assert "background:#ffebe9" not in html and "background:#fff8c5" not in html


def test_the_page_highlights_warn_critical_privacy_breach_and_unreachable_rows(view):
    base, _, _ = view(
        {
            "w": health(cap="warn"),
            "c": health(cap="critical"),
            "p": health(privacy=False),
            "u": None,
        }
    )
    _, _, html = get(base + "/fleet")
    assert html.count('style="background:#ffebe9"') == 3 and html.count('style="background:#fff8c5"') == 1
    assert "BREACH" in html and ">unreachable</b>" in html and "privacy breach 1" in html
    assert "not reporting 1" in html


def test_the_view_exposes_no_paths_urls_or_secrets_and_binds_localhost_by_default(view, tmp_path):
    base, srv, _ = view({"a": health()})
    for path in ("/fleet", "/api/fleet"):
        _, _, body = get(base + path)
        assert "http://" not in body.replace(base, "") and str(tmp_path) not in body
        assert "/healthz" not in body and "webhook" not in body.lower()
    assert srv.server_address[0] == "127.0.0.1"
    with pytest.raises(urllib.error.HTTPError) as e:
        get(base + "/etc/passwd")
    assert e.value.code == 404


def backlog_alerts(tmp_path, opens, **kw):
    ids = [f"s{i}" for i in range(len(opens))]
    bodies = {k: health(open_=n) for k, n in zip(ids, opens, strict=True)}
    sent: list[dict] = []
    mon = Monitor(config(tmp_path, ids, **kw), fetch=bodies_fetch(bodies), send=sent.append)
    mon.step(1000.0)
    mon.step(1030.0)
    return [a for a in sent if a["key"] == "fleet-backlog"]


def test_fleet_backlog_fires_once_when_the_fleet_total_reaches_the_default_100(tmp_path):
    assert backlog_alerts(tmp_path, [20, 20, 20, 20]) == []
    fired = backlog_alerts(tmp_path / "b", [25, 25, 25, 25])
    assert len(fired) == 1 and fired[0]["state"] == "firing" and "100 open" in fired[0]["text"]


def test_fleet_backlog_threshold_is_configurable_and_resolves_when_disabled(tmp_path):
    assert len(backlog_alerts(tmp_path, [10, 10], fleet_backlog_warn=20)) == 1
    assert backlog_alerts(tmp_path / "b", [10, 10], fleet_backlog_warn=21) == []
    assert backlog_alerts(tmp_path / "c", [60, 60], fleet_backlog_warn=None) == []


def test_fleet_backlog_resolves_once_when_the_total_falls_back(tmp_path):
    cfg = config(tmp_path, ["a"])
    sent: list[dict] = []
    bodies = {"a": health(open_=120)}
    mon = Monitor(cfg, fetch=bodies_fetch(bodies), send=sent.append)
    mon.step(1000.0)
    bodies["a"] = health(open_=3)
    mon.step(1030.0)
    mon.step(1060.0)
    assert [a["state"] for a in sent if a["key"] == "fleet-backlog"] == ["firing", "resolved"]
