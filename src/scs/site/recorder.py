"""Continuous per-camera recording to clock-aligned MPEG-TS segments by stream copy, so recording
costs no GPU and survives crashes.

One supervised ffmpeg per camera copies the encoded video (never audio: `-map 0:v:0 -an`) into
fixed-length segments named by their UTC start time, one flat folder per camera. The clipper and the retention
sweeper read time straight from the filename, so there is no index database to drift from what is on disk.
MPEG-TS stays readable up to the last packet when ffmpeg or the box dies mid-segment; MP4 doesn't. A
watchdog restarts a camera whose newest segment stops growing (Reolinks stall with RTSP up)."""

from __future__ import annotations

import calendar
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from scs.app.source import FFMPEG, die_with_parent
from scs.ingest.backoff import Backoff
from scs.ingest.urls import redact_text, url_from_env
from scs.site.config import StoreConfig

SEG_TS = "%Y%m%dT%H%M%SZ"
_SEG_RE = re.compile(r"^(?P<cam>.+)_(?P<ts>\d{8}T\d{6}Z)\.ts$")


@dataclass(frozen=True)
class Segment:
    camera_id: str
    path: Path
    t0: float  # UTC epoch s when ffmpeg opened the segment (first keyframe after the clock tick)
    t1: float  # next segment's start, or t0 + segment_s for the newest one / after a gap


def segment_root(store_dir: Path, camera_id: str) -> Path:
    return store_dir / "segments" / camera_id


def list_segments(store_dir: Path, camera_id: str, segment_s: float) -> list[Segment]:
    """All segments of a camera, oldest first; t1 is closed by the next segment when they are contiguous."""
    starts = []
    for p in segment_root(store_dir, camera_id).glob("*.ts"):
        m = _SEG_RE.match(p.name)
        if m and m["cam"] == camera_id:
            starts.append((float(calendar.timegm(time.strptime(m["ts"], SEG_TS))), p))
    starts.sort()
    out = []
    for i, (t0, p) in enumerate(starts):
        nxt = starts[i + 1][0] if i + 1 < len(starts) else None
        out.append(Segment(camera_id, p, t0, nxt if nxt is not None and nxt - t0 <= 1.5 * segment_s
                           else t0 + segment_s))
    return out


def segments_between(store_dir: Path, camera_id: str, segment_s: float, t0: float,
                     t1: float) -> list[Segment]:
    return [s for s in list_segments(store_dir, camera_id, segment_s) if s.t0 < t1 and s.t1 > t0]


def record_cmd(url: str, out_root: Path, camera_id: str, segment_s: int, transport: str = "tcp",
               realtime: bool = False) -> list[str]:
    """ffmpeg argv for one camera. `realtime` paces a file input like a live camera (tests, replays)."""
    src = ["-rtsp_transport", transport, "-timeout", "10000000"] if url.startswith("rtsp") else []
    return [FFMPEG, *"-nostdin -hide_banner -loglevel warning".split(), *src, *(["-re"] if realtime else []),
            "-i", url, *"-map 0:v:0 -an -sn -dn -c copy -f segment -segment_format mpegts".split(),
            "-segment_time", str(segment_s), *"-segment_atclocktime 1 -reset_timestamps 1".split(),
            "-strftime", "1", str(out_root / f"{camera_id}_{SEG_TS}.ts")]


def newest_age(store_dir: Path, camera_id: str, now: float | None = None) -> float | None:
    """Seconds since the newest segment was last written, or None if the camera never recorded."""
    newest = max(segment_root(store_dir, camera_id).glob("*.ts"), default=None)  # names sort by start time
    return (now or time.time()) - newest.stat().st_mtime if newest else None


def supervise(cmd: list[str], camera_id: str, store_dir: Path, stop: threading.Event,
              log: Callable[[str], None], stall_s: float = 30.0, backoff: Backoff | None = None) -> None:
    """Run `cmd` until `stop`; restart it on exit or stall, with jittered exponential backoff."""
    backoff = backoff or Backoff(initial_s=1.0)
    while not stop.is_set():
        segment_root(store_dir, camera_id).mkdir(parents=True, exist_ok=True)  # segment muxer won't
        started = time.time()
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,  # noqa: S603
                             stderr=subprocess.PIPE, text=True, env={**os.environ, "TZ": "UTC"},
                             preexec_fn=die_with_parent)
        threading.Thread(target=_drain, args=(p, camera_id, log), daemon=True).start()
        reason = "exited"
        while p.poll() is None and not stop.wait(1.0):
            age = newest_age(store_dir, camera_id)
            if time.time() - started > stall_s and (age is None or age > stall_s):
                reason = "stalled"
                break
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
        if stop.is_set():
            return
        if time.time() - started > 120:
            backoff.reset()
        delay = backoff.next_delay()
        log(f"[record] {camera_id} {reason} (rc={p.returncode}); restart in {delay:.1f} s")
        stop.wait(delay)


def _drain(p: subprocess.Popen, camera_id: str, log: Callable[[str], None]) -> None:
    assert p.stderr is not None
    for line in p.stderr:
        log(f"[record] {camera_id}: {redact_text(line.rstrip())}")


def run(cfg: StoreConfig, stop: threading.Event, log: Callable[[str], None] = print) -> None:
    """The `record` role: record every `record: true` camera until `stop` is set."""
    threads = []
    for cam in (c for c in cfg.cameras if c.record):
        env = cam.rtsp_sub_env if cfg.recording.stream == "sub" and cam.rtsp_sub_env else cam.rtsp_main_env
        cmd = record_cmd(url_from_env(env), segment_root(cfg.store_dir, cam.camera_id), cam.camera_id,
                         cfg.recording.segment_s, cfg.recording.rtsp_transport)
        t = threading.Thread(target=supervise, args=(cmd, cam.camera_id, cfg.store_dir, stop, log),
                             name=f"rec-{cam.camera_id}", daemon=True)
        t.start()
        threads.append(t)
    log(f"[record] {len(threads)} cameras -> {cfg.store_dir / 'segments'}")
    for t in threads:
        t.join()
