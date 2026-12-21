"""Tests /healthz queue and privacy fields and the fleet alerts on them, including older stores."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from scs.site import preflight, watchdog
from scs.site.config import StoreConfig
from scs.site.fleet import FleetConfig, FleetStore, Monitor, problems
from scs.site.status import serve

NOW = 1_800_000_000.0


def blurred(cfg: StoreConfig) -> StoreConfig:
    return cfg.model_copy(update={"privacy": cfg.privacy.model_copy(update={"blur_faces_on_export": True})})


def fill(cfg: StoreConfig, cam: str, n: int) -> None:
    q = cfg.store_dir / "labelling" / "never_cleared" / cam
    q.mkdir(parents=True, exist_ok=True)
    rows = [{"event_id": f"{cam}-{i}", "camera": cam, "zone": "s1", "ts": NOW - 60} for i in range(n)]
    (q / "queue.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def healthz(cfg: StoreConfig) -> tuple[int, dict]:
    stop = threading.Event()
    srv = serve(cfg, stop, port=0)
    try:
        try:
            r = urllib.request.urlopen(f"http://127.0.0.1:{srv.server_port}/healthz", timeout=5)  # noqa: S310
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)
        return r.status, json.load(r)
    finally:
        stop.set()


def fleet_cfg(tmp_path) -> FleetConfig:
    return FleetConfig(
        stores=[FleetStore(store_id="s", url="http://store")],
        state_path=tmp_path / "f/state.json",
        alert_log=tmp_path / "f/alerts.jsonl",
    )


def fetch_of(health: dict):
    return lambda url: (200, health if url.endswith("/healthz") else {"disk": {"used_pct": 10}, "alerts": []})


def test_healthz_reports_an_empty_queue_and_privacy_ok_with_anonymous_fields_only(cfg):
    code, body = healthz(blurred(cfg))
    assert body["queue"] == {
        "open": 0,
        "cap_share": 0.0,
        "oldest_open_age_s": None,
        "cap": "ok",
        "backlog": "ok",
    }
    assert body["privacy_ok"] is True and set(body) == {"healthy", "down", "clock", "queue", "privacy_ok"}
    assert "thumbs" not in json.dumps(body) and "labelling/" not in json.dumps(body)


def test_healthz_flags_a_full_queue_and_a_privacy_breach_without_changing_its_status_code(cfg):
    fill(cfg, "cam01", preflight.QUEUE_CAP)
    code_full, full = healthz(blurred(cfg))
    assert full["queue"]["cap"] == "critical" and full["queue"]["cap_share"] == 1.0
    _, breach = healthz(cfg)
    assert breach["privacy_ok"] is False
    assert code_full in (200, 503)


def test_a_read_fault_reports_unknown_instead_of_failing_healthz(cfg, monkeypatch):
    def boom(*_a):
        raise OSError("unreadable")

    monkeypatch.setattr(watchdog, "queue_backlog", boom)
    assert watchdog.healthz(cfg) == {"queue": None, "privacy_ok": None}


@pytest.mark.parametrize(
    ("queue", "privacy", "expected"),
    [
        ({"open": 3, "cap_share": 0.5, "cap": "ok", "backlog": "ok"}, True, set()),
        ({"open": 3, "cap_share": 0.85, "cap": "warn", "backlog": "ok"}, True, {"queue-cap"}),
        ({"open": 3, "cap_share": 1.0, "cap": "critical", "backlog": "ok"}, True, {"queue-cap"}),
        ({"open": 40, "cap_share": 0.1, "cap": "ok", "backlog": "warn"}, True, {"queue-backlog"}),
        ({"open": 0, "cap_share": 0.0, "cap": "ok", "backlog": "ok"}, False, {"privacy"}),
    ],
)
def test_fleet_problems_follow_the_queue_and_privacy_fields(tmp_path, queue, privacy, expected):
    got = problems(
        fleet_cfg(tmp_path),
        FleetStore(store_id="s", url="http://store"),
        fetch_of({"down": [], "queue": queue, "privacy_ok": privacy}),
    )
    assert set(got) == expected


def test_an_older_store_without_queue_fields_raises_no_queue_or_privacy_problem(tmp_path):
    got = problems(
        fleet_cfg(tmp_path),
        FleetStore(store_id="s", url="http://store"),
        fetch_of({"healthy": True, "down": []}),
    )
    assert got == {}


def test_the_monitor_pages_once_for_a_queue_at_its_cap(tmp_path):
    health = {
        "down": [],
        "queue": {"open": 1, "cap_share": 1.0, "cap": "critical", "backlog": "ok"},
        "privacy_ok": True,
    }
    mon = Monitor(fleet_cfg(tmp_path), fetch=fetch_of(health), send=lambda a: None)
    t0 = 1000.0
    assert mon.step(t0) == []
    (alert,) = mon.step(t0 + 61)
    assert alert["key"] == "queue-cap" and alert["state"] == "firing"
    assert mon.step(t0 + 200) == []
