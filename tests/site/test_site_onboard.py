"""Onboarding: WS-Discovery parsing, stream checks against the camera profile, URL redaction, zone
previews."""

from __future__ import annotations

import socket

import numpy as np
import pytest
from site_helpers import make_video

from scs.contracts import CameraProfile
from scs.site.config import StoreConfig
from scs.site.onboard import (
    StreamHealth,
    check_camera,
    draw_zones,
    grab_frame,
    health_table,
    judge,
    parse_probe_match,
    scan_rtsp,
)

MATCH = """<?xml version="1.0"?><s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"
 xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"><s:Body><d:ProbeMatches><d:ProbeMatch>
 <d:Scopes>onvif://www.onvif.org/type/video_encoder onvif://www.onvif.org/name/RLC-810A
 onvif://www.onvif.org/hardware/IPC%20523</d:Scopes>
 <d:XAddrs>http://10.20.0.101:8000/onvif/device_service</d:XAddrs></d:ProbeMatch></d:ProbeMatches></s:Body></s:Envelope>"""


def profile(w: int = 320, h: int = 180, fps: float = 10) -> CameraProfile:
    return CameraProfile(id="t", vendor="t", model="t", hfov_deg=90,
                         main_stream={"width": w, "height": h, "fps": fps, "codec": "h264"})


def test_parse_probe_match():
    f = parse_probe_match(MATCH, "10.20.0.101")
    assert f is not None and f.name == "RLC-810A" and f.hardware == "IPC 523"
    assert f.xaddrs == ("http://10.20.0.101:8000/onvif/device_service",)
    assert parse_probe_match("<not xml", "h") is None and parse_probe_match("<a/>", "h") is None


def test_judge_flags_every_mismatch():
    good = judge(StreamHealth("c", codec="h264", width=320, height=180, fps=10.0, keyframe_s=1.0,
                              first_frame_s=1.0, read_ratio=1.0), profile())
    assert good.ok and good.problems == []
    bad = judge(StreamHealth("c", codec="hevc", width=640, height=360, fps=20.0, keyframe_s=4.0,
                             first_frame_s=9.0, read_ratio=1.5), profile())
    assert not bad.ok and len(bad.problems) == 6


def test_check_camera_on_a_real_stream(cfg: StoreConfig, tmp_path):
    src = make_video(tmp_path / "cam.mp4", 4)
    h = check_camera(cfg.cameras[0], profile(), seconds=3, url=str(src))
    assert h.ok, h.problems
    assert (h.codec, h.width, h.height) == ("h264", 320, 180) and h.fps == pytest.approx(10, abs=0.3)
    assert h.keyframe_s == pytest.approx(1.0, abs=0.05) and h.first_frame_s is not None
    assert "cam01" in health_table([h]) and "yes" in health_table([h])


def test_unreachable_camera_hides_credentials(cfg: StoreConfig, monkeypatch: pytest.MonkeyPatch):
    pw = "hunter" + "2"
    monkeypatch.setenv("SZT_CAM01", f"rtsp://admin:{pw}@127.0.0.1:9/main")
    h = check_camera(cfg.cameras[0], profile(), seconds=1)
    assert not h.ok and h.problems and pw not in " ".join(h.problems)


def test_scan_finds_an_open_port():
    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen()
        assert scan_rtsp("127.0.0.1/32", port=srv.getsockname()[1]) == ["127.0.0.1"]


def test_zone_preview_draws_on_a_grabbed_frame(cfg: StoreConfig, tmp_path):
    img = grab_frame(str(make_video(tmp_path / "cam.mp4", 2)))
    assert img.shape == (180, 320, 3)
    drawn = draw_zones(img.copy(), cfg.cameras[0])
    assert not np.array_equal(drawn, img)
