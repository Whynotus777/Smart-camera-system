"""Retention: per-policy deletion by filename age, disk-pressure eviction order, newest segment spared,
events pruned."""

from __future__ import annotations

import time
from pathlib import Path

from scs.contracts import Event, EventType
from scs.site.config import StoreConfig
from scs.site.eventlog import EventLog
from scs.site.retention import sweep

NOW = 1_800_000_000.0  # fixed clock: 2027-01-15


def seg(cfg: StoreConfig, cam: str, ts: float) -> Path:
    g = time.gmtime(ts)
    p = cfg.store_dir / "segments" / cam / f"{cam}_{time.strftime('%Y%m%dT%H%M%SZ', g)}.ts"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    return p


def clip(cfg: StoreConfig, ts: float, name: str) -> Path:
    p = cfg.store_dir / "clips" / time.strftime("%Y%m%d", time.gmtime(ts)) / f"{name}.mp4"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    return p


def test_policy_ages_out_each_kind(cfg: StoreConfig):
    old, fresh = seg(cfg, "cam01", NOW - 80 * 3600), seg(cfg, "cam01", NOW - 3600)
    old_clip, new_clip = clip(cfg, NOW - 40 * 86400, "a"), clip(cfg, NOW - 86400, "b")
    m_old = cfg.store_dir / "manifests" / time.strftime("%Y-%m-%d.jsonl", time.gmtime(NOW - 40 * 86400))
    m_old.parent.mkdir(parents=True)
    m_old.write_text("{}\n")
    log = EventLog(cfg.store_dir / "db" / "events.sqlite")
    log.add([Event(event_id=f"e{i}", type=EventType.ZONE_ENTER, camera_id="cam01", ts=ts, source="t")
             for i, ts in enumerate((NOW - 100 * 86400, NOW - 86400))])
    res = sweep(cfg, NOW, used_pct=lambda _: 10.0, log=log)
    assert (res.segments, res.clips, res.manifests, res.events, res.evicted) == (1, 1, 1, 1, 0)
    assert not old.exists() and fresh.exists() and not old_clip.exists() and new_clip.exists()
    assert not old_clip.parent.exists() and fresh.parent.exists()  # empty clip days go; camera folders stay


def test_disk_pressure_evicts_segments_oldest_first_then_clips(cfg: StoreConfig):
    segs = [seg(cfg, "cam01", NOW - 3600 * k) for k in (5, 4, 3, 2, 1)]
    c = clip(cfg, NOW - 86400, "keep-me-longest")
    used = iter([90.0, 90.0, 88.0, 80.0, 74.0])  # first call decides; then one reading per deletion

    res = sweep(cfg, NOW, used_pct=lambda _: next(used))
    assert res.evicted == 3
    assert [p.exists() for p in segs] == [False, False, False, True, True] and c.exists()


def test_newest_segment_per_camera_is_never_evicted(cfg: StoreConfig):
    a, b = seg(cfg, "cam01", NOW - 60), seg(cfg, "cam02", NOW - 60)
    res = sweep(cfg, NOW, used_pct=lambda _: 99.0)
    assert a.exists() and b.exists() and res.evicted == 0
