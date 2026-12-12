"""Clock checks: chrony offset and ONVIF camera drift are parsed, and a clock off by more than 1 s turns
/healthz unhealthy."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import pytest
from test_site_status import fresh_store

from scs.site import clock
from scs.site.config import StoreConfig
from scs.site.status import collect

TRACKING = "A9FEA97B,169.254.169.123,4,1797000000.1,{off},1e-4,2e-4,-12.3,1e-3,0.01,4e-4,5e-4,64.2,{leap}"


def chronyc(off: float = 0.0004, leap: str = "Normal") -> Any:
    return lambda *_a, **_k: SimpleNamespace(stdout=TRACKING.format(off=off, leap=leap))


def onvif_reply(ts: float) -> bytes:
    t = time.gmtime(ts)
    return (f'<env:Envelope xmlns:env="http://www.w3.org/2003/05/soap-envelope" xmlns:tt="http://www.onvif.org/ver10/schema">'
            f"<env:Body><tds:GetSystemDateAndTimeResponse><tds:SystemDateAndTime><tt:UTCDateTime>"
            f"<tt:Time><tt:Hour>{t.tm_hour}</tt:Hour><tt:Minute>{t.tm_min}</tt:Minute><tt:Second>{t.tm_sec}"
            f"</tt:Second></tt:Time><tt:Date><tt:Year>{t.tm_year}</tt:Year><tt:Month>{t.tm_mon}</tt:Month>"
            f"<tt:Day>{t.tm_mday}</tt:Day></tt:Date></tt:UTCDateTime></tds:SystemDateAndTime>"
            "</tds:GetSystemDateAndTimeResponse></env:Body></env:Envelope>").encode()


def fake_camera(skew_s: float) -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            body = onvif_reply(time.time() + skew_s)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_: Any) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_chrony_tracking_parse_and_absence():
    assert clock.chrony_tracking(chronyc(-0.25)) == (-0.25, True)
    assert clock.chrony_tracking(chronyc(leap="Not synchronised"))[1] is False

    for err in (FileNotFoundError("chronyc"), subprocess.TimeoutExpired("chronyc", 5)):
        def fail(*_a: Any, err: Exception = err, **_k: Any) -> Any:
            raise err

        assert clock.chrony_tracking(fail) == (None, None)


@pytest.mark.parametrize("skew,bad", [(0.0, False), (6.0, True)])
def test_camera_drift_over_onvif(skew: float, bad: bool):
    srv = fake_camera(skew)
    try:
        drift = clock.camera_drift(f"127.0.0.1:{srv.server_port}")
    finally:
        srv.shutdown()
    assert drift == pytest.approx(skew, abs=0.6)
    measured = {"ntp_offset_s": 0.0, "ntp_synced": True, "camera_drift_s": {"cam01": drift}}
    assert bool(clock.issues(measured)) is bad
    assert clock.camera_drift("127.0.0.1:9", timeout_s=0.5) is None  # silent camera: unknown, not a guess


def test_status_shows_clock_and_turns_unhealthy_above_1s(cfg: StoreConfig):
    fresh_store(cfg)
    srv = fake_camera(0.0)
    cfg = cfg.model_copy(update={"cameras": [cfg.cameras[0].model_copy(
        update={"onvif_host": f"127.0.0.1:{srv.server_port}"}), cfg.cameras[1]]})
    try:
        good = clock.measure(cfg, chronyc(0.002))
        drifted = clock.measure(cfg, chronyc(1.5))
    finally:
        srv.shutdown()
    s = collect(cfg, clock=good)
    assert s["healthy"] and s["clock"]["ntp_offset_s"] == 0.002
    assert s["cameras"][0]["clock_drift_s"] is not None
    bad = collect(cfg, clock=drifted)
    assert not bad["healthy"] and bad["clock"]["issues"] == ["box clock +1.500 s from NTP"]
    assert all(c["ok"] for c in bad["cameras"])  # streams are fine; only the clock is off
    unsynced = collect(cfg, clock={**good, "ntp_synced": False})
    assert unsynced["clock"]["issues"] == ["box clock not synchronised to NTP"]
    assert collect(cfg)["healthy"] and json.dumps(collect(cfg, clock=good))  # unmeasured yet: not an issue
