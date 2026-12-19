"""Status: health is derived from segment ages and the live snapshot; /healthz flips to 503 when a camera
is down."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

from scs.site.config import StoreConfig
from scs.site.live import write_json_atomic
from scs.site.status import collect, render, serve


def fresh_store(cfg: StoreConfig) -> None:
    for cam in ("cam01", "cam02"):
        p = cfg.store_dir / "segments" / cam / f"{cam}_20261213T150000Z.ts"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    ingest = {"fps": 15.0, "fresh_frame_age_s": 0.1, "reconnects": 0}
    write_json_atomic(cfg.store_dir / "state" / "live.json",
                      {"ts": time.time(), "cameras": {c: {"ingest": ingest} for c in ("cam01", "cam02")}})


def test_collect_healthy_then_stale(cfg: StoreConfig):
    fresh_store(cfg)
    s = collect(cfg)
    assert s["healthy"] and [c["decode_fps"] for c in s["cameras"]] == [15.0, 15.0]
    assert "store-test: healthy" in render(s)
    stale = collect(cfg, now=time.time() + 120)
    assert not stale["healthy"] and "ATTENTION" in render(stale)


def test_upload_and_disk_problems_are_alerts_but_not_unhealthy(cfg: StoreConfig):
    fresh_store(cfg)
    assert collect(cfg)["alerts"] == [] and collect(cfg)["upload"]["problem"] is None  # backend off
    cfg = cfg.model_copy(update={"upload": cfg.upload.model_copy(update={"backend": "local", "target": "/"})})
    assert collect(cfg)["alerts"] == [{"key": "upload", "text": "upload role not running"}]
    now = time.time()
    state = {"ts": now, "failed": 2, "held": 0, "error": "a.mp4: ConnectionError", "last_ok_ts": now - 90}
    write_json_atomic(cfg.store_dir / "state" / "upload.json", state)
    s = collect(cfg, now=now)
    assert s["healthy"] and s["alerts"][0]["text"].startswith("upload failing since 90 s: 2 files waiting")
    write_json_atomic(cfg.store_dir / "state" / "upload.json", {**state, "failed": 0})
    assert collect(cfg, now=now)["alerts"] == []
    assert "silent for 600 s" in collect(cfg, now=now + 600)["upload"]["problem"]
    tiny = cfg.retention.model_copy(update={"disk_high_pct": 0.01, "disk_low_pct": 0.005})
    full = cfg.model_copy(update={"retention": tiny})
    (disk,) = [a for a in collect(full, now=now)["alerts"] if a["key"] == "disk"]
    assert "oldest footage is being evicted" in disk["text"]
    assert "Alerts: disk" in render(collect(full, now=now))


def test_http_endpoints(cfg: StoreConfig):
    stop = threading.Event()
    srv = serve(cfg, stop, port=0)
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        try:
            urllib.request.urlopen(base + "/healthz")  # noqa: S310
            raise AssertionError("expected 503 with nothing recorded")
        except urllib.error.HTTPError as e:
            assert e.code == 503 and json.load(e)["down"] == ["cam01", "cam02"]
        fresh_store(cfg)
        assert json.load(urllib.request.urlopen(base + "/healthz"))["healthy"] is True  # noqa: S310
        assert json.load(urllib.request.urlopen(base + "/api/status"))["store_id"] == "store-test"  # noqa: S310
        assert b"<table>" in urllib.request.urlopen(base + "/").read()  # noqa: S310
        with urllib.request.urlopen(base + "/metrics") as r:  # noqa: S310
            assert r.headers["Content-Type"].startswith("text/plain; version=0.0.4")
            assert 'scs_camera_up{store="store-test",camera="cam01"} 1' in r.read().decode()
    finally:
        stop.set()


def test_ingest_counters_reach_metrics(cfg: StoreConfig):
    fresh_store(cfg)
    ingest = {"fps": 15.0, "fresh_frame_age_s": 0.1, "reconnects": 3, "errors": 2, "dropped": 9}
    write_json_atomic(cfg.store_dir / "state" / "live.json",
                      {"ts": time.time(), "cameras": {c: {"ingest": ingest} for c in ("cam01", "cam02")}})
    from scs.site.metrics import render as metrics_text
    text = metrics_text(collect(cfg))
    assert 'scs_camera_frames_dropped_total{store="store-test",camera="cam01"} 9' in text
    assert 'scs_camera_decode_errors_total{store="store-test",camera="cam02"} 2' in text
    assert 'scs_camera_reconnects_total{store="store-test",camera="cam01"} 3' in text
