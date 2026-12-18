"""Tests one /healthz request per store per fleet poll, and the one-shot fleet-summary command."""

import json

import pytest

from scs.site import cli, fleet_summary
from scs.site.fleet import FleetConfig, FleetStore, Monitor

Q_OK = {"open": 2, "cap_share": 0.1, "oldest_open_age_s": 60.0, "cap": "ok", "backlog": "ok"}


def health(queue=Q_OK, privacy=True):
    return {"healthy": True, "down": [], "queue": queue, "privacy_ok": privacy}


def make(tmp_path, bodies):
    stores = [FleetStore(store_id=k, url=f"http://{k}") for k in bodies]
    calls: list[str] = []

    def fetch(url):
        calls.append(url)
        body = bodies[url.split("//")[1].split("/")[0]]
        if body is None:
            raise OSError("down")
        return 200, body if url.endswith("/healthz") else {"disk": {"used_pct": 1}, "alerts": []}

    cfg = FleetConfig(
        stores=stores, state_path=tmp_path / "f/state.json", alert_log=tmp_path / "f/alerts.jsonl"
    )
    return cfg, fetch, calls


def test_a_poll_makes_exactly_one_healthz_request_per_store(tmp_path):
    cfg, fetch, calls = make(tmp_path, {"a": health(), "b": health(), "c": None})
    Monitor(cfg, fetch=fetch, send=lambda a: None).step(1000.0)
    for store in ("a", "b", "c"):
        assert sum(u == f"http://{store}/healthz" for u in calls) == 1


def test_the_summary_row_uses_the_response_the_alerts_used(tmp_path):
    cfg, fetch, _ = make(tmp_path, {"a": health({**Q_OK, "open": 5, "cap": "critical"})})
    mon = Monitor(cfg, fetch=fetch, send=lambda a: None)
    mon.step(1000.0)
    assert mon.summary is not None and mon.summary["stores"][0]["open"] == 5


def run_cli(tmp_path, monkeypatch, bodies, *extra):
    cfg, fetch, calls = make(tmp_path, bodies)
    path = tmp_path / "fleet.yaml"
    path.write_text(
        "stores:\n" + "".join(f"  - store_id: {s.store_id}\n    url: {s.url}\n" for s in cfg.stores)
    )
    monkeypatch.setattr("scs.site.fleet.http_json", fetch)
    return cli.main(["fleet-summary", str(path), *extra]), calls


@pytest.mark.parametrize(
    ("bodies", "code"),
    [
        ({"a": health(), "b": health()}, 0),
        ({"a": health({**Q_OK, "cap": "warn"}), "b": health({**Q_OK, "backlog": "warn"})}, 0),
        ({"a": health({**Q_OK, "cap": "critical"})}, 1),
        ({"a": health(privacy=False)}, 1),
        ({"a": health(), "b": None}, 1),
    ],
)
def test_the_one_shot_exit_code_flags_critical_privacy_and_unreachable_only(
    tmp_path, monkeypatch, bodies, code
):
    assert run_cli(tmp_path, monkeypatch, bodies)[0] == code


def test_the_one_shot_writes_the_schema_and_scrapes_each_store_once(tmp_path, monkeypatch):
    out = tmp_path / "s.json"
    code, calls = run_cli(tmp_path, monkeypatch, {"a": health(), "b": health()}, "--out", str(out))
    rep = json.loads(out.read_text())
    assert code == 0 and rep["schema"] == fleet_summary.SCHEMA and len(rep["stores"]) == 2
    assert sorted(calls) == ["http://a/healthz", "http://b/healthz"]
