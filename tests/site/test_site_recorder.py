"""Recorder: segment naming and indexing, argv never maps audio, and a real ffmpeg run produces parsable
segments."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

from site_helpers import make_video, need_ffmpeg

from scs.site.config import StoreConfig
from scs.site.recorder import list_segments, newest_age, record_cmd, segment_root, segments_between, supervise


def touch(root: Path, cam: str, stamp: str) -> Path:
    p = root / "segments" / cam / f"{cam}_{stamp}.ts"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    return p


def test_list_segments_closes_contiguous_and_open_ends(tmp_path: Path):
    for s in ("20261213T150000Z", "20261213T150100Z", "20261213T150500Z"):
        touch(tmp_path, "cam01", s)
    touch(tmp_path, "cam011", "20261213T150000Z")  # a camera whose id is a prefix must not leak in
    (tmp_path / "segments" / "cam01" / "junk.ts").write_bytes(b"")
    segs = list_segments(tmp_path, "cam01", 60)
    t0 = segs[0].t0
    assert [(s.t0 - t0, s.t1 - t0) for s in segs] == [(0, 60), (60, 120), (300, 360)]
    assert [s.t0 - t0 for s in segments_between(tmp_path, "cam01", 60, t0 + 90, t0 + 310)] == [60, 300]


def test_record_cmd_is_video_only_and_clock_aligned(tmp_path: Path):
    cmd = record_cmd("rtsp://u:p@10.0.0.5/main", tmp_path, "cam01", 60)
    assert cmd[cmd.index("-map") + 1] == "0:v:0" and "-an" in cmd and cmd[cmd.index("-c") + 1] == "copy"
    assert cmd[cmd.index("-rtsp_transport") + 1] == "tcp" and "-segment_atclocktime" in cmd
    assert cmd[-1].endswith("cam01_%Y%m%dT%H%M%SZ.ts") and "-re" not in cmd
    assert "-rtsp_transport" not in record_cmd(str(tmp_path / "x.mp4"), tmp_path, "c", 2, realtime=True)


def test_recording_a_stream_with_audio_keeps_only_video(cfg: StoreConfig, tmp_path: Path):
    need_ffmpeg()
    src = make_video(tmp_path / "src.mp4", 5, audio=True)
    root = segment_root(cfg.store_dir, "cam01")
    root.mkdir(parents=True)  # supervise() does this before each start
    cmd = record_cmd(str(src), root, "cam01", 2, realtime=True)
    subprocess.run(cmd, check=True, timeout=60, env={**os.environ, "TZ": "UTC"})  # noqa: S603
    segs = list_segments(cfg.store_dir, "cam01", 2)
    assert len(segs) >= 2 and abs(segs[0].t0 - time.time()) < 60
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json",  # noqa: S603, S607
                            str(segs[0].path)], capture_output=True, check=True)
    streams = json.loads(probe.stdout)["streams"]
    assert [s["codec_type"] for s in streams] == ["video"]
    assert newest_age(cfg.store_dir, "cam01") is not None


def test_supervisor_restarts_a_dying_process(tmp_path: Path):
    logs: list[str] = []
    stop = threading.Event()
    args = (["false"], "cam01", tmp_path, stop, logs.append)
    t = threading.Thread(target=supervise, args=args, daemon=True)
    t.start()
    deadline = time.time() + 10
    while sum("restart in" in m for m in logs) < 2 and time.time() < deadline:
        time.sleep(0.1)
    stop.set()
    t.join(15)
    assert sum("restart in" in m for m in logs) >= 2 and not t.is_alive()
