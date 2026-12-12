"""Camera config push: drift is read over ONVIF, only the differences are written, the result is verified by
re-reading, a second run changes nothing, and drift shows in /api/status."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fake_onvif import FakeCamera
from pydantic import ValidationError
from site_helpers import store_dict

from scs.contracts import StreamSpec
from scs.site.camconfig import drift_report, sync, wanted
from scs.site.cli import main
from scs.site.config import StoreConfig
from scs.site.status import collect, render

MAIN = StreamSpec(width=3840, height=2160, fps=15, codec="h265", bitrate_kbps=6144)


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cam = FakeCamera()
    monkeypatch.setenv("SZT_CAM01", "rtsp://scs:pw@127.0.0.1/stream")
    d = store_dict(tmp_path, camera_settings={"ntp_server": "ntp.store.lan"})
    d["cameras"][0].update(onvif_host=cam.host, main_stream=MAIN.model_dump())
    cfg = StoreConfig.model_validate(d)
    yield cfg, cam
    cam.close()


def test_wanted_comes_from_the_stream_spec_and_keyframe_interval(rig):
    cfg, _ = rig
    w = wanted(cfg, cfg.cameras[0])
    assert (w.width, w.height, w.fps, w.bitrate_kbps) == (3840, 2160, 15, 6144)
    assert (w.gop, w.ntp) == (15, "ntp.store.lan")
    assert wanted(cfg, cfg.cameras[1]).bitrate_kbps == cfg.profile(cfg.cameras[1]).main_stream.bitrate_kbps


def test_read_only_reports_every_drifted_field_and_writes_nothing(rig):
    cfg, cam = rig
    (o,) = sync(cfg)
    assert set(o.drift) == {"width", "height", "fps", "bitrate_kbps", "gop", "ntp"} and not o.ok
    assert o.drift["fps"] == (25.0, 15) and o.drift["ntp"] == (None, "ntp.store.lan")
    assert cam.sets == []


def test_apply_changes_only_the_main_stream_verifies_and_is_idempotent(rig):
    cfg, cam = rig
    (o,) = sync(cfg, apply=True)
    assert o.ok and o.applied and o.remaining == {}
    assert cam.configs["main"] == {"w": 3840, "h": 2160, "fps": 15.0, "kbps": 6144, "gop": 15, "name": "Main"}
    assert cam.configs["sub"]["w"] == 640 and cam.ntp == "ntp.store.lan"
    assert cam.sets == ["SetVideoEncoderConfiguration", "SetNTP"]
    (again,) = sync(cfg, apply=True)
    assert again.ok and not again.applied and again.drift == {} and len(cam.sets) == 2  # no new writes


def test_only_the_differing_group_is_written(rig):
    cfg, cam = rig
    cam.ntp = "ntp.store.lan"
    (o,) = sync(cfg, apply=True)
    assert o.ok and cam.sets == ["SetVideoEncoderConfiguration"]
    cam.configs["main"]["fps"] = 20.0
    assert sync(cfg, apply=True)[0].drift == {"fps": (20.0, 15)}
    assert cam.sets == ["SetVideoEncoderConfiguration"] * 2


def test_verification_catches_a_camera_that_clamps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cam = FakeCamera(max_bitrate=4096)
    monkeypatch.setenv("SZT_CAM01", "rtsp://scs:pw@127.0.0.1/stream")
    d = store_dict(tmp_path)
    d["cameras"][0].update(onvif_host=cam.host, main_stream=MAIN.model_dump())
    try:
        (o,) = sync(StoreConfig.model_validate(d), apply=True)
    finally:
        cam.close()
    assert not o.ok and o.remaining == {"bitrate_kbps": (4096, 6144)}


def test_wrong_password_is_an_error_that_never_echoes_it(rig, monkeypatch: pytest.MonkeyPatch):
    cfg, cam = rig
    monkeypatch.setenv("SZT_CAM01", "rtsp://scs:hunter2@127.0.0.1/stream")
    (o,) = sync(cfg, apply=True)
    assert not o.ok and o.error and "400" in o.error and "hunter2" not in o.error and cam.sets == []


def test_status_shows_drift_then_clears_it(rig):
    cfg, _ = rig
    drifted = collect(cfg, camconf=drift_report(cfg))
    c = drifted["cameras"][0]["config"]
    assert c["error"] is None and set(c["drift"]) >= {"fps", "gop", "ntp"} and json.dumps(drifted)
    assert drifted["cameras"][1]["config"] is None  # no onvif_host: unknown, not a failure
    assert "fps 25.0-&gt;15" in render(drifted)
    sync(cfg, apply=True)
    assert collect(cfg, camconf=drift_report(cfg))["cameras"][0]["config"]["drift"] == {}


def test_cli_checks_then_applies(rig, tmp_path: Path, capsys: pytest.CaptureFixture):
    cfg, _ = rig
    conf = tmp_path / "store.yaml"
    conf.write_text(json.dumps(cfg.model_dump(mode="json")))
    assert main(["camera-config", str(conf)]) == 1 and "DRIFT" in capsys.readouterr().out
    assert main(["camera-config", str(conf), "--apply"]) == 0 and "fixed" in capsys.readouterr().out
    assert main(["camera-config", str(conf)]) == 0


def test_ntp_server_must_be_a_hostname(tmp_path: Path):
    with pytest.raises(ValidationError):
        StoreConfig.model_validate(store_dict(tmp_path, camera_settings={"ntp_server": "x; reboot"}))
