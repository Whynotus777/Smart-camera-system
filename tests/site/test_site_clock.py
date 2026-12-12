"""Clock checks: chrony offset and ONVIF camera drift are parsed, and a clock off by more than 1 s turns
/healthz unhealthy."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest
from fake_onvif import FakeCamera
from test_site_status import fresh_store

from scs.site import clock
from scs.site.config import StoreConfig
from scs.site.status import collect

TRACKING = "A9FEA97B,169.254.169.123,4,1797000000.1,{off},1e-4,2e-4,-12.3,1e-3,0.01,4e-4,5e-4,64.2,{leap}"


def chronyc(off: float = 0.0004, leap: str = "Normal") -> Any:
    return lambda *_a, **_k: SimpleNamespace(stdout=TRACKING.format(off=off, leap=leap))


def test_chrony_tracking_parse_and_absence():
    assert clock.chrony_tracking(chronyc(-0.25)) == (-0.25, True)
    assert clock.chrony_tracking(chronyc(leap="Not synchronised"))[1] is False

    for err in (FileNotFoundError("chronyc"), subprocess.TimeoutExpired("chronyc", 5)):
        def fail(*_a: Any, err: Exception = err, **_k: Any) -> Any:
            raise err

        assert clock.chrony_tracking(fail) == (None, None)


@pytest.mark.parametrize("skew,bad", [(0.0, False), (6.0, True)])
def test_camera_drift_over_onvif(skew: float, bad: bool):
    cam = FakeCamera(skew)
    try:
        drift = clock.camera_drift(cam.host)
    finally:
        cam.close()
    assert drift == pytest.approx(skew, abs=0.6)
    measured = {"ntp_offset_s": 0.0, "ntp_synced": True, "camera_drift_s": {"cam01": drift}}
    assert bool(clock.issues(measured)) is bad
    assert clock.camera_drift("127.0.0.1:9", timeout_s=0.5) is None  # silent camera: unknown, not a guess


def test_status_shows_clock_and_turns_unhealthy_above_1s(cfg: StoreConfig):
    fresh_store(cfg)
    cam = FakeCamera()
    cfg = cfg.model_copy(update={"cameras": [cfg.cameras[0].model_copy(update={"onvif_host": cam.host}),
                                             cfg.cameras[1]]})
    try:
        good = clock.measure(cfg, chronyc(0.002))
        drifted = clock.measure(cfg, chronyc(1.5))
    finally:
        cam.close()
    s = collect(cfg, clock=good)
    assert s["healthy"] and s["clock"]["ntp_offset_s"] == 0.002
    assert s["cameras"][0]["clock_drift_s"] is not None
    bad = collect(cfg, clock=drifted)
    assert not bad["healthy"] and bad["clock"]["issues"] == ["box clock +1.500 s from NTP"]
    assert all(c["ok"] for c in bad["cameras"])  # streams are fine; only the clock is off
    unsynced = collect(cfg, clock={**good, "ntp_synced": False})
    assert unsynced["clock"]["issues"] == ["box clock not synchronised to NTP"]
    assert collect(cfg)["healthy"] and json.dumps(collect(cfg, clock=good))  # unmeasured yet: not an issue
