"""Picks the video path for clip export (NVDEC/NVENC, VAAPI, QSV, Jetson NVDEC or CPU) by opening each
hardware stage on this box once, and demotes it to CPU when it fails on a clip, so a missing or flaky GPU
never costs a clip.

Availability is tested by running ffmpeg, not by reading what it was built with: a built-in encoder with
no device behind it still lists. Hardware decode needs an explicit device (a bare "-hwaccel auto"
silently falls back to software, so it can't tell), and each stage is probed on its own: a box whose
decoder works but whose encoder doesn't still gets the decoder. Frames cross to the CPU between the stages
because blurring happens there, so the blur and the manifest gate see exactly the pixels they always did.
Output is always playable H.264.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from scs.app.source import FFMPEG

PROBE_SIZE = "3840x2160"  # the store cameras' size: a 4K session is what has to open
CPU_ENCODE = ("-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p")
RETRY_S = 600.0  # after a hardware failure on a clip, stay on CPU this long before probing again


@dataclass(frozen=True)
class VideoPath:
    name: str
    decode: tuple[str, ...] = ()  # decoder input options (hardware decode, frames returned to the CPU)
    encode_pre: tuple[str, ...] = ()  # global options the encoder needs before its input
    encode: tuple[str, ...] = CPU_ENCODE  # output codec options
    hw_encode: bool = False

    @property
    def hardware(self) -> bool:
        return bool(self.decode) or self.hw_encode


CPU = VideoPath("cpu")
Prober = Callable[[str], dict[str, str | None]]  # vendor -> {"decode": error|None, "encode": error|None}
DRM_DEVICE = "/dev/dri/renderD128"
VENDORS = {  # name -> (decode options, encoder global options, encoder options), documented ffmpeg flags
    "nvidia": (("-hwaccel", "cuda", "-hwaccel_device", "0"), (),
               ("-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "23", "-b:v", "0",
                "-pix_fmt", "yuv420p")),
    "vaapi": (("-hwaccel", "vaapi", "-hwaccel_device", DRM_DEVICE), ("-vaapi_device", DRM_DEVICE),
              ("-vf", "format=nv12,hwupload", "-c:v", "h264_vaapi", "-qp", "23")),
    "qsv": (("-hwaccel", "qsv"), (),
            ("-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "23", "-pix_fmt", "nv12")),
    # Jetson (jetson-ffmpeg, built in deploy/store/Dockerfile.jetson): NVDEC as hevc_nvmpi (that build has no
    # hevc_nvv4l2dec) for the cameras' H.265 only. The Orin Nano has no encoder block, so the encoder options
    # are empty and the clip is encoded on the CPU like any decode-only path.
    "jetson": (("-c:v", "hevc_nvmpi"), (), ()),
}


def _ffmpeg(args: list[str]) -> str | None:
    """Run ffmpeg quietly; None on success, else the first line it complained with."""
    try:
        r = subprocess.run([FFMPEG, "-v", "error", "-nostdin", *args], capture_output=True, text=True,  # noqa: S603
                           timeout=30)
    except (OSError, subprocess.TimeoutExpired) as ex:
        return f"{type(ex).__name__}: {ex}"
    return None if r.returncode == 0 else (r.stderr.strip().splitlines() or [f"exit {r.returncode}"])[0]


def probe(vendor: str) -> dict[str, str | None]:
    """Open this vendor's decoder and encoder once each; maps stage to None (works) or the error."""
    dec, pre, enc = VENDORS[vendor]
    with tempfile.TemporaryDirectory() as d:
        sample = Path(d) / "s.mp4"  # HEVC, like the cameras' segments
        made = _ffmpeg(["-f", "lavfi", "-i", "testsrc2=s=1280x720:d=0.3:r=15", "-c:v", "libx265", "-preset",
                        "ultrafast", "-y", str(sample)])
        decode = made or _ffmpeg([*dec, "-i", str(sample), "-frames:v", "2", "-f", "null", "-"])
    encode = _ffmpeg([*pre, "-f", "lavfi", "-i", f"testsrc2=s={PROBE_SIZE}:d=0.2:r=15", "-an", *enc,
                      "-f", "null", "-"]) if enc else "no hardware encoder on this vendor"
    return {"decode": decode, "encode": encode}


def choose(preference: str, prober: Prober = probe) -> tuple[VideoPath, dict]:
    """The path for `preference` ("auto", "cpu" or a vendor) and what each probed vendor said."""
    report: dict[str, dict[str, str | None]] = {}
    for vendor in [v for v in VENDORS if preference in ("auto", v)]:
        report[vendor] = res = prober(vendor)
        dec, pre, enc = VENDORS[vendor]
        if res["decode"] is None or res["encode"] is None:
            hw_enc = res["encode"] is None
            path = VideoPath(vendor, dec if res["decode"] is None else (), pre if hw_enc else (),
                             enc if hw_enc else CPU_ENCODE, hw_enc)
            return path, report
    return CPU, report


class VideoSelector:
    """The path clip export uses, chosen on first use, logged, and shared by the worker threads."""

    def __init__(self, preference: str = "cpu", say: Callable[[str], None] = print, prober: Prober = probe,
                 clock: Callable[[], float] = time.time, state_file: Path | None = None) -> None:
        self.preference, self.say, self.prober = preference, say, prober
        self.clock, self.state_file = clock, state_file
        self.lock = threading.Lock()
        self.path: VideoPath | None = None
        self.report: dict = {}
        self.fallbacks, self.last_error, self.retry_at = 0, "", 0.0

    def get(self) -> VideoPath:
        with self.lock:
            if self.path is None or (self.path is CPU and self.retry_at and self.clock() >= self.retry_at):
                self.path, self.report = choose(self.preference, self.prober)
                self.retry_at = 0.0
                self._announce()
            return self.path

    def demote(self, path: VideoPath, error: str) -> None:
        """A clip failed on `path` but exported on CPU: use CPU for RETRY_S, then probe again."""
        with self.lock:
            if self.path is not path:
                return
            self.fallbacks += 1
            self.last_error, self.path, self.retry_at = error, CPU, self.clock() + RETRY_S
            self.say(f"[clips] video path {path.name} failed on a clip, exported on CPU instead: {error}")
            self._save()

    def status(self) -> dict:
        p = self.path or CPU
        wanted = self.preference not in ("auto", "cpu")
        return {"path": p.name, "hw_decode": bool(p.decode), "hw_encode": p.hw_encode,
                "preference": self.preference, "probes": self.report, "fallbacks": self.fallbacks,
                "last_error": self.last_error,
                "degraded": bool(self.fallbacks and self.retry_at) or (wanted and p is CPU)}

    def _announce(self) -> None:
        p = self.path or CPU
        tried = "; ".join(f"{v} decode {r['decode'] or 'ok'}, encode {r['encode'] or 'ok'}"
                          for v, r in self.report.items())
        self.say(f"[clips] video path: {p.name} (hardware decode {bool(p.decode)}, "
                 f"hardware encode {p.hw_encode})" + (f"; probed {tried}" if tried else ""))
        self._save()

    def _save(self) -> None:
        if self.state_file is not None:
            from scs.site.live import write_json_atomic  # live imports config, which imports blur and us

            write_json_atomic(self.state_file, {**self.status(), "ts": self.clock()})


def read_state(store_dir: Path) -> dict | None:
    """What the clips role last wrote about its video path (state/video.json), or None before it ran."""
    try:
        return json.loads((store_dir / "state" / "video.json").read_text())
    except (OSError, ValueError):
        return None
