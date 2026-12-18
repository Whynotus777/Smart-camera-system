"""Fleet monitor: an unplugged camera alerts only after a minute, once, and resolves; full disks alert at
once; unreachable stores alert; restarts neither re-page nor forget."""

from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from test_site_status import fresh_store

from scs.site.config import StoreConfig
from scs.site.fleet import FleetConfig, FleetStore, Monitor, problems
from scs.site.live import write_json_atomic
from scs.site.status import serve


def fleet(tmp_path: Path, url: str) -> FleetConfig:
    return FleetConfig(stores=[FleetStore(store_id="store-test", url=url)],
                       state_path=tmp_path / "fleet/state.json", alert_log=tmp_path / "fleet/alerts.jsonl")


def unplug(cfg: StoreConfig, cam: str) -> None:
    """The camera's last segment stops growing and the live role stops getting its frames."""
    seg = next((cfg.store_dir / "segments" / cam).glob("*.ts"))
    old = time.time() - 120
    os.utime(seg, (old, old))
    live = {c: {"ingest": {"fps": 15.0, "fresh_frame_age_s": 120.0 if c == cam else 0.1}}
            for c in ("cam01", "cam02")}
    write_json_atomic(cfg.store_dir / "state" / "live.json", {"ts": time.time(), "cameras": live})


def test_a_failing_upload_pages_after_down_after_s(cfg: StoreConfig, tmp_path: Path):
    cfg = cfg.model_copy(update={"upload": cfg.upload.model_copy(update={"backend": "local", "target": "/"})})
    cfg = cfg.model_copy(update={"privacy": cfg.privacy.model_copy(update={"blur_faces_on_export": True})})
    stop = threading.Event()
    srv = serve(cfg, stop, port=0)
    try:
        fresh_store(cfg)
        write_json_atomic(cfg.store_dir / "state" / "upload.json",
                          {"ts": time.time(), "failed": 1, "error": "e", "last_ok_ts": None})
        mon, t0 = Monitor(fleet(tmp_path, f"http://127.0.0.1:{srv.server_port}")), time.time()
        assert mon.step(t0) == []
        (alert,) = mon.step(t0 + 60)
        assert alert["key"] == "upload" and "upload failing" in alert["text"]
    finally:
        stop.set()


def test_unplugged_camera_alerts_after_a_minute_then_resolves(cfg: StoreConfig, tmp_path: Path):
    cfg = cfg.model_copy(update={"privacy": cfg.privacy.model_copy(update={"blur_faces_on_export": True})})
    stop = threading.Event()
    srv = serve(cfg, stop, port=0)
    fc = fleet(tmp_path, f"http://127.0.0.1:{srv.server_port}")
    try:
        fresh_store(cfg)
        mon = Monitor(fc)
        t0 = time.time()
        assert mon.step(t0) == []
        unplug(cfg, "cam01")
        assert mon.step(t0 + 30) == []  # just went down: no page yet
        assert mon.step(t0 + 30 + 59) == []
        (alert,) = mon.step(t0 + 30 + 60)
        assert alert["state"] == "firing" and alert["key"] == "camera:cam01"
        assert alert["text"].startswith("🔴 store-test: cam01 down")
        assert Monitor(fc).step(t0 + 400) == []  # restarted monitor remembers it already paged
        fresh_store(cfg)  # plugged back in
        (ok,) = mon.step(t0 + 500)
        assert ok["state"] == "resolved" and ok["text"] == "✅ store-test: cam01 ok again"
        assert len(fc.alert_log.read_text().splitlines()) == 2  # default delivery keeps a JSONL record
    finally:
        stop.set()


def test_full_disk_alerts_immediately_and_unreachable_after_a_minute(tmp_path: Path):
    used = {"pct": 91.0}
    fc = fleet(tmp_path, "http://store")
    sent: list[dict] = []

    def fetch(url: str) -> tuple[int, dict]:
        return (200, {"healthy": True, "down": []}) if url.endswith("/healthz") else (
            200, {"disk": {"used_pct": used["pct"]}})

    mon = Monitor(fc, fetch, sent.append)
    (disk,) = mon.step(1000.0)
    assert disk["key"] == "disk" and "91.0% used" in disk["text"]
    used["pct"] = 80.0
    assert mon.step(1010.0)[0]["state"] == "resolved"

    def dead(url: str) -> tuple[int, dict]:
        raise ConnectionRefusedError(url)

    mon = Monitor(fleet(tmp_path / "b", "http://127.0.0.1:9"), dead, sent.append)
    assert mon.step(2000.0) == [] and mon.step(2059.0) == []
    assert mon.step(2060.0)[0]["key"] == "unreachable"
    assert Monitor(fleet(tmp_path / "c", "http://127.0.0.1:9")).step(3000.0) == []  # real HTTP, refused


def test_alerts_reach_the_webhook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    got: list[dict] = []

    class Hook(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_: object) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Hook)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("SCS_FLEET_WEBHOOK", f"http://127.0.0.1:{srv.server_port}/hook")
    try:
        Monitor(fleet(tmp_path, "http://store")).deliver({"text": "🔴 store-test: cam01 down (5 min)"})
    finally:
        srv.shutdown()
    assert got == [{"text": "🔴 store-test: cam01 down (5 min)"}]


def test_production_fleet_pages_a_dead_box_after_a_minute():
    """The shipped example and the code default agree: down_after_s is 60 and a poll is 30 s, so <= 90 s."""
    from site_helpers import REPO

    shipped = FleetConfig.load(REPO / "configs" / "fleet.example.yaml")
    default = FleetConfig(stores=shipped.stores)
    assert shipped.down_after_s == default.down_after_s == 60 and shipped.poll_s == default.poll_s == 30


def pair(primary: dict | None, standby: dict | None):
    """A fetch over a primary and a standby store; None means that box does not answer."""

    def fetch(url: str) -> tuple[int, dict]:
        body = primary if url.startswith("http://primary") else standby
        if body is None:
            raise ConnectionRefusedError(url)
        return 200, body["healthz"] if url.endswith("/healthz") else body["status"]

    return fetch


UP = {"healthz": {"healthy": True, "down": []}, "status": {"disk": {"used_pct": 10}}}


def standby_box(state: str | None) -> dict:
    sb = {"state": state} if state else None
    return {"healthz": UP["healthz"], "status": {"standby": sb, "alerts": []}}


def test_pages_say_who_is_recording_when_the_primary_dies(tmp_path: Path):
    store = FleetStore(store_id="store-test", url="http://primary:8780", standby_url="http://standby:8780")
    fc = FleetConfig(stores=[store], state_path=tmp_path / "s.json", alert_log=tmp_path / "a.jsonl")

    def text(primary: dict | None, standby: dict | None) -> dict[str, str]:
        return problems(fc, store, pair(primary, standby))

    assert text(UP, standby_box("watching")) == {}
    assert text(None, standby_box("active")) == {"unreachable": "primary down, standby recording"}
    assert text(None, None)["unreachable"].startswith("both down")
    assert "not recording" in text(None, standby_box("watching"))["unreachable"]
    assert text(UP, None) == {"standby-unreachable": "standby box unreachable (the primary is fine)"}
    plain = FleetStore(store_id="store-test", url="http://primary:8780")  # no standby configured: as before
    (only,) = problems(fc, plain, pair(None, None)).values()
    assert only == "status endpoint unreachable (ConnectionRefusedError)"


def test_the_standby_page_goes_out_once_after_down_after_s(tmp_path: Path):
    store = FleetStore(store_id="store-test", url="http://primary:8780", standby_url="http://standby:8780")
    sent: list[dict] = []
    mon = Monitor(FleetConfig(stores=[store], state_path=tmp_path / "s.json", alert_log=tmp_path / "a.jsonl"),
                  pair(None, standby_box("active")), sent.append)
    assert mon.step(1000.0) == [] and mon.step(1059.0) == []
    (alert,) = mon.step(1060.0)
    assert alert["text"] == "🔴 store-test: primary down, standby recording (1 min)"
    assert mon.step(1090.0) == []  # paged once

