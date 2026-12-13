"""Video path selection for clip export: first working vendor wins, stages are taken one by one, a failing
hardware stage (at open or mid-clip) falls back to the CPU path without losing or unblurring a clip."""

from __future__ import annotations

import pytest
from site_helpers import make_video

from scs.site import hwvideo
from scs.site.blur import FaceBlurrer, HwVideoError, blur_video, video_stream
from scs.site.config import StoreConfig
from scs.site.hwvideo import CPU, CPU_ENCODE, VideoPath, VideoSelector, choose
from scs.site.status import collect

OK = {"decode": None, "encode": None}
NO = {"decode": "no device", "encode": "no device"}


def prober(**by_vendor):
    seen = []

    def probe(vendor):
        seen.append(vendor)
        return by_vendor.get(vendor, NO)

    probe.seen = seen
    return probe


def test_first_vendor_that_opens_wins_and_later_ones_are_not_probed():
    p = prober(vaapi=OK, qsv=OK)
    path, report = choose("auto", p)
    assert path.name == "vaapi" and path.hw_encode and path.decode and p.seen == ["nvidia", "vaapi"]
    assert report["nvidia"] == NO


def test_a_working_decoder_is_used_when_the_encoder_will_not_open():
    path, _ = choose("auto", prober(nvidia={"decode": None, "encode": "no nvenc session"}))
    assert path.decode and not path.hw_encode and path.encode == CPU_ENCODE and path.hardware


def test_an_encoder_without_hardware_decode_is_used_too():
    path, _ = choose("auto", prober(qsv={"decode": "no", "encode": None}))
    assert path.name == "qsv" and not path.decode and path.hw_encode


def test_jetson_is_decode_only_and_encodes_on_the_cpu():
    path, report = choose("auto", prober(jetson={"decode": None, "encode": "no hardware encoder"}))
    assert path.name == "jetson" and path.decode == ("-c:v", "hevc_nvv4l2dec")
    assert not path.hw_encode and path.encode == CPU_ENCODE and path.hardware and "jetson" in report


def test_jetson_probe_opens_the_decoder_and_never_tries_an_encoder(monkeypatch: pytest.MonkeyPatch):
    ran: list[list[str]] = []
    def fake(args: list[str]) -> str | None:
        ran.append(args)
        return None if "libx265" in args else "no device"  # the HEVC sample is made, no Jetson decoder opens

    monkeypatch.setattr(hwvideo, "_ffmpeg", fake)
    res = hwvideo.probe("jetson")
    assert res["encode"] == "no hardware encoder on this vendor"
    assert any("hevc_nvv4l2dec" in a for a in ran)
    assert not any("testsrc2=s=3840x2160" in " ".join(a) for a in ran)


def test_nothing_opens_means_cpu_and_cpu_or_a_named_vendor_limit_the_probing():
    assert choose("auto", prober())[0] is CPU
    p = prober(nvidia=OK, qsv=OK)
    assert choose("qsv", p)[0].name == "qsv" and p.seen == ["qsv"]
    q = prober(nvidia=OK)
    assert choose("cpu", q)[0] is CPU and q.seen == []


def test_this_box_probes_for_real_and_lands_on_a_path_that_exports(tmp_path):
    path, report = choose("auto")  # real ffmpeg: no GPU on CI, a GPU on the store box
    src = make_video(tmp_path / "s.mp4", seconds=1)
    n = blur_video(src, tmp_path / "o.mp4", FaceBlurrer(lambda _: []), path if report else CPU)
    assert n > 0 and video_stream(tmp_path / "o.mp4")["codec_name"] == "h264"


def test_the_selector_logs_its_choice_and_demotes_for_ten_minutes_then_probes_again(tmp_path):
    said, now = [], [1000.0]
    p = prober(nvidia=OK)
    sel = VideoSelector("auto", said.append, p, lambda: now[0], tmp_path / "video.json")
    first = sel.get()
    assert first.name == "nvidia" and "video path: nvidia" in said[0] and sel.get() is first
    sel.demote(first, "NVENC session limit")
    assert sel.get() is CPU and sel.status()["degraded"] and sel.status()["fallbacks"] == 1
    now[0] += hwvideo.RETRY_S - 1
    assert sel.get() is CPU and p.seen == ["nvidia"]
    now[0] += 2
    assert sel.get().name == "nvidia" and p.seen == ["nvidia", "nvidia"] and not sel.status()["degraded"]
    assert hwvideo.read_state(tmp_path.parent / "none") is None


def test_status_shows_the_path_and_alerts_when_a_requested_gpu_is_not_in_use(cfg: StoreConfig):
    assert collect(cfg)["video"] is None
    sel = VideoSelector("nvidia", lambda _: None, prober(), state_file=cfg.store_dir / "state" / "video.json")
    sel.get()
    s = collect(cfg)
    assert s["video"]["path"] == "cpu" and s["video"]["probes"]["nvidia"] == NO
    assert "video" in [a["key"] for a in s["alerts"]]  # a requested GPU that did not open
    auto = VideoSelector("auto", lambda _: None, prober(), state_file=cfg.store_dir / "state" / "video.json")
    auto.get()
    assert "video" not in [a["key"] for a in collect(cfg)["alerts"]]  # no GPU asked for, none missing


@pytest.mark.parametrize("encode", [
    ("-c:v", "scs_no_such_encoder"),  # the encoder does not open
    (*CPU_ENCODE, "-frames:v", "3"),  # the encoder dies after three frames, mid-clip
])
def test_a_hardware_stage_that_fails_raises_hw_error_and_leaves_nothing(tmp_path, encode):
    src = make_video(tmp_path / "s.mp4", seconds=2)
    bad = VideoPath("nvidia", encode=encode, hw_encode=True)
    with pytest.raises(HwVideoError):
        blur_video(src, tmp_path / "o.mp4", FaceBlurrer(lambda _: []), bad)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s.mp4"]
    with pytest.raises((RuntimeError, OSError)) as cpu_only:  # on the CPU path the failure is plain
        blur_video(src, tmp_path / "o.mp4", FaceBlurrer(lambda _: []), VideoPath("cpu", encode=encode))
    assert not isinstance(cpu_only.value, HwVideoError)
