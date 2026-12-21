"""The post-blur audit: a broken blurrer's clip is quarantined and never uploaded; a clean one passes."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest
from site_helpers import need_ffmpeg

from scs.contracts import Event, EventType
from scs.site.audit import audit_clip
from scs.site.blur import MODEL_PATH, FaceBlurrer
from scs.site.blur_people import PERSON_MODEL
from scs.site.clips import clip_path, process_due, quarantine_path, read_manifest
from scs.site.config import StoreConfig
from scs.site.eventlog import EventLog
from scs.site.metrics import render
from scs.site.upload import LocalDirStorage, upload_pending

FIGURE = Path(__file__).parent.parent / "data" / "people" / "figure1.jpg"
pytestmark = pytest.mark.skipif(
    not (MODEL_PATH.is_file() and PERSON_MODEL.is_file()), reason="run python -m scs.site fetch-models"
)


def face_segments(cfg: StoreConfig, t0: float, n: int) -> None:
    """n segments that show an AI-generated figure (not a real person) for the whole segment."""
    seg = cfg.recording.segment_s
    d = cfg.store_dir / "segments" / "cam01"
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        name = f"cam01_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(t0 + i * seg))}.ts"
        subprocess.run(  # noqa: S603
            [
                need_ffmpeg(),
                *"-v error -y -loop 1 -framerate 10".split(),
                "-i",
                str(FIGURE),  # noqa: S603
                "-t",
                str(seg),
                *"-c:v libx264 -preset ultrafast -g 10 -pix_fmt yuv420p".split(),
                "-f",
                "mpegts",
                str(d / name),
            ],
            check=True,
        )


@pytest.fixture
def due(cfg: StoreConfig) -> tuple[StoreConfig, EventLog, Event]:
    cfg = cfg.model_copy(update={"privacy": cfg.privacy.model_copy(update={"blur_faces_on_export": True})})
    t0 = float(int(time.time()) // 2 * 2 - 600)
    face_segments(cfg, t0, 4)
    e = Event(
        event_id="evt1",
        type=EventType.SHELF_INTERACTION,
        camera_id="cam01",
        ts=t0 + 3.5,
        track_id=3,
        zone_id="s1",
        confidence=0.8,
        source="test",
        data={"kind": "pickup_candidate", "t_end": t0 + 4.5},
    )
    log = EventLog(cfg.store_dir / "db" / "events.sqlite")
    log.add([e], {"evt1": (t0 + 2.5, t0 + 5.5)})
    return cfg, log, e


def test_a_clip_whose_blur_missed_the_face_is_quarantined_and_never_uploaded(due, tmp_path: Path) -> None:
    cfg, log, e = due
    lines: list[str] = []
    assert (
        process_due(cfg, log, time.time(), say=lines.append, blurrer=lambda: FaceBlurrer(lambda _: [])) == 0
    )
    assert log.clip_counts() == {"quarantined": 1} and any("QUARANTINED evt1" in x for x in lines)
    assert not clip_path(cfg.store_dir, e).exists() and quarantine_path(cfg.store_dir, e).is_file()
    assert not list((cfg.store_dir / "clips").glob("*/*.mp4"))
    assert not (cfg.store_dir / "manifests").exists() or not read_manifest(
        (cfg.store_dir / "manifests").glob("*")
    )
    bucket = tmp_path / "bucket"
    res = upload_pending(cfg, LocalDirStorage(bucket), say=lambda _: None)
    assert res.uploaded == 0 and not list(bucket.rglob("*.mp4"))
    assert (
        process_due(cfg, log, time.time() + 600, blurrer=lambda: FaceBlurrer(lambda _: [])) == 0
    )  # no retry
    assert 'scs_clips_quarantined_total{store="store-test"} 1' in render(_snapshot(cfg, log))


def _snapshot(cfg: StoreConfig, log: EventLog) -> dict:
    snap = {
        "store_id": cfg.site_id,
        "healthy": 1,
        "alerts": [],
        "live_snapshot_age_s": None,
        "cameras": [],
        "disk": {"used_pct": 1, "free_gb": 1, "evict_above_pct": 90},
        "clock": {"ntp_offset_s": 0, "ntp_synced": True},
        "clips": log.clip_counts(),
        "upload": {"backend": "off"},
    }
    return snap


def test_a_properly_blurred_clip_passes_the_audit_and_records_its_cost(due) -> None:
    cfg, log, e = due
    lines: list[str] = []
    assert process_due(cfg, log, time.time(), say=lines.append) == 1, lines
    (rec,) = read_manifest((cfg.store_dir / "manifests").glob("*"))
    a = rec["audit"]
    assert a["every"] == 1 and a["sampled"] == a["frames"] >= 30 and a["ms_per_frame"] > 0
    print(f"AUDIT {a['sampled']} frames at {a['ms_per_frame']} ms per frame (640x360)")
    assert (
        not list((cfg.store_dir / "quarantine").glob("*/*"))
        if (cfg.store_dir / "quarantine").exists()
        else True
    )


def test_the_sample_rate_is_configurable_and_a_raw_face_is_caught(due) -> None:
    cfg, log, e = due
    process_due(cfg, log, time.time(), blurrer=lambda: FaceBlurrer(lambda _: []))
    held = quarantine_path(cfg.store_dir, e)
    every_frame, every_fifth = audit_clip(held, (), 1), audit_clip(held, (), 5)
    assert every_frame.faces == 1 and every_frame.worst >= 0.5
    assert every_fifth.faces == 1 and every_fifth.sampled <= every_frame.sampled
