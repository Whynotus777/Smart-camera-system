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
    finally:
        stop.set()
