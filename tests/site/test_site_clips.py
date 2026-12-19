"""Clip export: cut from recorded segments, manifest line per clip, blur pass, retries never leave
unblurred files."""

from __future__ import annotations

import time

import pytest
from site_helpers import make_segments, need_ffmpeg

from scs.contracts import Event, EventType
from scs.site import hwvideo
from scs.site.blur import MODEL_PATH, FaceBlurrer, video_stream
from scs.site.clips import clip_path, manifest_path, process_due, read_manifest
from scs.site.config import StoreConfig
from scs.site.eventlog import EventLog
from scs.site.hwdetect import CPU as CPU_DETECTOR
from scs.site.hwdetect import DetectorBackend, DetectorSelector
from scs.site.hwvideo import CPU_ENCODE, VideoSelector


def pickup(ts: float) -> Event:
    return Event(event_id="evt1", type=EventType.SHELF_INTERACTION, camera_id="cam01", ts=ts, track_id=3,
                 zone_id="s1", confidence=0.8, source="test",
                 data={"kind": "pickup_candidate", "t_end": ts + 1.0, "hands": ["left"]})


def setup(cfg: StoreConfig) -> tuple[EventLog, float]:
    need_ffmpeg()
    t0 = float(int(time.time()) // 2 * 2 - 600)  # recorded 10 min ago, on the 2 s clock grid
    make_segments(cfg, "cam01", t0, 4)  # 8 s of footage
    log = EventLog(cfg.store_dir / "db" / "events.sqlite")
    log.add([pickup(t0 + 3.5)], {"evt1": (t0 + 2.5, t0 + 5.5)})
    return log, t0


def test_clip_is_cut_and_manifested(cfg: StoreConfig):
    log, t0 = setup(cfg)
    assert process_due(cfg, log, time.time()) == 1
    e = log.event("evt1")
    clip = clip_path(cfg.store_dir, e)
    info = video_stream(clip)
    assert info["codec_name"] == "h264"
    assert info["duration"] == pytest.approx(3.5, abs=0.15)  # from the keyframe at t0+2
    (rec,) = read_manifest([manifest_path(cfg.store_dir, e.ts)])
    assert rec["clip_id"] == "evt1" and rec["clip"].startswith("clips/") and rec["aisle"] == "1"
    assert rec["planogram"] == "A1-L" and rec["zone_type"] == "shelf" and rec["face_blurred"] is False
    assert rec["schema"] == "scs.site.manifest/3"
    assert rec["sku_candidates"] == ["sku-cola-12oz", "sku-chips-bbq"]
    assert rec["clip_t0"] == t0 + 2.0 and rec["clip_t1"] == t0 + 5.5
    assert rec["event_offset_s"] == pytest.approx(1.5)
    assert rec["label"] == {"action": "pickup", "sku": None, "labeler": "auto:event-v1", "source": "auto",
                            "confidence": 0.8, "status": "accepted"}  # 0.8 meets the default threshold
    assert log.clip_counts() == {"done": 1} and process_due(cfg, log, time.time()) == 0


def test_a_window_mid_segment_starts_at_its_keyframe_not_the_segment_start(cfg: StoreConfig):
    need_ffmpeg()
    cfg = cfg.model_copy(update={"recording": cfg.recording.model_copy(update={"segment_s": 6})})
    t0 = float(int(time.time()) // 6 * 6 - 600)
    make_segments(cfg, "cam01", t0, 1)  # keyframe every 1 s
    log = EventLog(cfg.store_dir / "db" / "events.sqlite")
    log.add([pickup(t0 + 4.0)], {"evt1": (t0 + 3.5, t0 + 5.5)})
    assert process_due(cfg, log, time.time()) == 1
    clip = clip_path(cfg.store_dir, log.event("evt1"))
    assert video_stream(clip)["duration"] == pytest.approx(2.5, abs=0.15)  # from the keyframe at t0+3


def test_blur_pass_reencodes_every_frame(cfg: StoreConfig, tmp_path):
    cfg = cfg.model_copy(update={"privacy": cfg.privacy.model_copy(update={"blur_faces_on_export": True})})
    log, _ = setup(cfg)
    seen = []

    clip = clip_path(cfg.store_dir, log.event("evt1"))

    def fake_faces(frame):
        assert not clip.exists()  # while blurring, the unblurred cut is only a dot-file upload ignores
        seen.append(frame.shape)
        return [(10, 10, 40, 40)]

    assert process_due(cfg, log, time.time(), blurrer=lambda: FaceBlurrer(fake_faces)) == 1
    assert [p.name for p in clip.parent.iterdir()] == [clip.name]
    assert video_stream(clip)["codec_name"] == "h264" and len(seen) == 35
    (rec,) = read_manifest(cfg.store_dir.glob("manifests/*.jsonl"))
    assert rec["face_blurred"] is True


def test_a_hardware_encoder_dying_mid_clip_exports_the_clip_on_cpu_blurred(cfg: StoreConfig, monkeypatch):
    cfg = cfg.model_copy(update={"privacy": cfg.privacy.model_copy(update={"blur_faces_on_export": True})})
    log, _ = setup(cfg)
    dying = (*CPU_ENCODE, "-frames:v", "3")  # the encoder quits after three frames
    monkeypatch.setitem(hwvideo.VENDORS, "nvidia", ((), (), dying))
    said = []
    probe = {"nvidia": {"decode": None, "encode": None}}
    video = VideoSelector("auto", said.append, lambda v: probe.get(v, {"decode": "x", "encode": "x"}),
                          state_file=cfg.store_dir / "state" / "video.json")
    seen = []

    def faces(frame):
        seen.append(1)
        return [(10, 10, 40, 40)]

    assert process_due(cfg, log, time.time(), blurrer=lambda: FaceBlurrer(faces), video=video) == 1
    clip = clip_path(cfg.store_dir, log.event("evt1"))
    assert [p.name for p in clip.parent.iterdir()] == [clip.name]
    assert video_stream(clip)["codec_name"] == "h264" and len(seen) > 35  # redone from frame 1 on CPU
    (rec,) = read_manifest(cfg.store_dir.glob("manifests/*.jsonl"))
    assert rec["face_blurred"] is True and log.clip_counts() == {"done": 1}
    assert video.status()["fallbacks"] == 1 and video.get().name == "cpu"
    assert "exported on CPU instead" in said[-1]


def test_default_blurrer_is_the_configured_yunet(cfg: StoreConfig):
    if not MODEL_PATH.is_file():
        pytest.skip("run python -m scs.site fetch-models")
    cfg = cfg.model_copy(update={"privacy": cfg.privacy.model_copy(update={"blur_faces_on_export": True})})
    log, _ = setup(cfg)
    assert process_due(cfg, log, time.time()) == 1  # no blurrer argument: built from cfg.privacy
    assert read_manifest(cfg.store_dir.glob("manifests/*.jsonl"))[0]["face_blurred"] is True


def test_failures_retry_then_give_up_without_leaving_files(cfg: StoreConfig):
    log, _ = setup(cfg)

    def broken():
        raise RuntimeError("blur model missing")

    cfg = cfg.model_copy(update={"privacy": cfg.privacy.model_copy(update={"blur_faces_on_export": True})})
    for _ in range(5):
        assert process_due(cfg, log, time.time(), say=lambda _: None, blurrer=broken) == 0  # type: ignore[arg-type]
    assert log.clip_counts() == {"failed": 1}
    assert not list(cfg.store_dir.glob("clips/*/*.mp4")) and not list(cfg.store_dir.glob("manifests/*"))


def test_jobs_wait_for_footage_to_close(cfg: StoreConfig):
    log, t0 = setup(cfg)
    assert process_due(cfg, log, t0 + 5.5) == 0  # post-roll segment may still be open
    assert log.clip_counts() == {"pending": 1}


def test_clip_export_survives_a_gpu_detector_that_fails_mid_clip(cfg: StoreConfig):
    """The CPU detector takes over at the first frame: the clip is blurred as ever, the selector demotes."""
    if not MODEL_PATH.is_file():
        pytest.skip("run python -m scs.site fetch-models")

    def boom(_m, _f):
        return lambda _img: (_ for _ in ()).throw(RuntimeError("CUDA error"))

    cfg = cfg.model_copy(update={"privacy": cfg.privacy.model_copy(update={"blur_faces_on_export": True})})
    log, _ = setup(cfg)
    said: list[str] = []
    fake = DetectorBackend("fake-gpu", boom)
    det = DetectorSelector(MODEL_PATH, "auto", said.append, lambda _n, _m: (fake, None))
    assert process_due(cfg, log, time.time(), detector=det) == 1
    assert read_manifest(cfg.store_dir.glob("manifests/*.jsonl"))[0]["face_blurred"] is True
    assert det.status()["fallbacks"] == 1 and det.get() is CPU_DETECTOR
    assert "failed, detecting on CPU" in said[-1]
