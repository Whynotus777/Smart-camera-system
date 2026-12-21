"""Post-blur audit, the last line of defence: runs the face detector over a finished clip (every frame by
default, privacy.audit_every to sample), so a face the blur missed is caught before the clip can leave."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scs.app.source import FFMPEG, die_with_parent
from scs.site.blur import Box, HwVideoError, YuNetFaces, overlap, video_stream
from scs.site.hwvideo import CPU, VideoPath

_HW: dict[str, VideoPath | None] = {}


def hw_decode_path() -> VideoPath | None:
    """The NVIDIA (NVDEC) decode path when this box can open it, else None; probed once per process."""
    if "p" not in _HW:
        from scs.site.hwvideo import choose

        path = choose("nvidia")[0]
        _HW["p"] = path if path.decode else None
    return _HW["p"]


@dataclass(frozen=True)
class Audit:
    frames: int  # decoded
    sampled: int  # run through the detector
    faces: int  # frames audited up to and including the first with a surviving face (0 or 1: it stops there)
    worst: float  # highest face confidence seen
    seconds: float

    @property
    def ms_per_frame(self) -> float:
        return 1000 * self.seconds / max(1, self.sampled)


def surviving_faces(frame: np.ndarray, regions: Sequence[Box], conf: float,
                    detector: YuNetFaces | None = None) -> list[tuple[Box, float]]:
    """Faces at or above conf in one frame that lie outside the regions the blurrer pixelated."""
    found, _ = (detector or YuNetFaces(conf, 1280, conf)).detect(frame)
    return [(f, c) for f, c in found if c >= conf and not any(overlap(f, r) >= 0.5 for r in regions)]


class Quarantined(Exception):  # noqa: N818 (a verdict about a clip, not an error to retry)
    """A face survived the blur: the clip was moved to quarantine and must never be uploaded."""

    def __init__(self, message: str, path: Path, audit: Audit) -> None:
        super().__init__(message)
        self.path, self.audit = path, audit


def audit_clip(path: Path, trail: Sequence[Sequence[Box]] = (), every: int = 1, conf: float = 0.5,
               work_side: int = 1280, detector: YuNetFaces | None = None,
               video: VideoPath | None = None) -> Audit:
    """Audit on the NVDEC path when it is available and video is not given, falling back to the CPU decoder
    when the hardware one fails on this clip."""
    hw = video if video is not None else hw_decode_path()
    if hw is not None and hw.decode:
        try:
            return _audit(path, trail, every, conf, work_side, detector, hw)
        except HwVideoError:
            pass
    return _audit(path, trail, every, conf, work_side, detector, CPU)


def _audit(path: Path, trail: Sequence[Sequence[Box]], every: int, conf: float, work_side: int,
           detector: YuNetFaces | None, video: VideoPath) -> Audit:
    """Run the face detector over every 'every'-th decoded frame of the clip, stopping at the first face
    at or above conf that is not inside a region the blurrer pixelated in that frame (trail[i]); the detector
    also fires on a correct mosaic, so only a face outside it counts. A clip with no decodable frame raises:
    an unauditable clip is never a clean one."""
    info = video_stream(path)
    w, h = int(info["width"]), int(info["height"])
    det = detector or YuNetFaces(conf, work_side, conf)
    dec = subprocess.Popen([FFMPEG, *"-v error -nostdin".split(), *video.decode, "-i", str(path),  # noqa: S603
                            *"-map 0:v:0 -f rawvideo -pix_fmt bgr24 -".split()],
                           stdout=subprocess.PIPE, preexec_fn=die_with_parent)
    assert dec.stdout is not None
    n = sampled = faces = 0
    worst = 0.0
    spent = 0.0
    try:
        while len(buf := dec.stdout.read(w * h * 3)) == w * h * 3:
            n += 1
            if (n - 1) % every:
                continue
            t = time.perf_counter()
            found, _ = det.detect(np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy())
            spent += time.perf_counter() - t
            sampled += 1
            regions = trail[n - 1] if n <= len(trail) else ()
            bare = [c for f, c in found if not any(overlap(f, r) >= 0.5 for r in regions)]
            if hit := max(bare, default=0.0):
                worst = max(worst, hit)
            if hit >= conf:
                faces = 1
                break
    finally:
        dec.kill()
        dec.wait()
    if n == 0:
        if video.decode:
            raise HwVideoError(f"audit: hardware decode gave no frame from {path.name}")
        raise RuntimeError(f"audit: no frame decoded from {path.name}")
    return Audit(n, sampled, faces, worst, spent)
