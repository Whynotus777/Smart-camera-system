"""Helpers for the store kit tests: a two-camera store under tmp_path, frame refs and synthetic H.264
media."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import pytest

from scs.contracts import FrameRef
from scs.site.config import StoreConfig

REPO = Path(__file__).resolve().parents[2]
STORE_ZERO = REPO / "configs" / "stores" / "store-zero.yaml"
SHELF = [(0.0, 0.0), (0.4, 0.0), (0.4, 1.0), (0.0, 1.0)]  # left 40 % of the frame
W, H = 2560, 1440  # reolink_4mp_bullet main stream


def store_dict(root: Path, **over: object) -> dict:
    cams = [{"camera_id": "cam01", "profile_id": "reolink_4mp_bullet", "rtsp_main_env": "SZT_CAM01",
             "zones": [{"id": "s1", "type": "shelf", "aisle": "1", "planogram": "A1-L", "polygon": SHELF},
                       {"id": "floor", "type": "aisle",
                        "polygon": [(0.4, 0.0), (1.0, 0.0), (1.0, 1.0), (0.4, 1.0)]}]},
            {"camera_id": "cam02", "profile_id": "reolink_4mp_bullet", "rtsp_main_env": "SZT_CAM02",
             "pose": False,
             "zones": [{"id": "door", "type": "entry_exit", "polygon": [(0, 0), (1, 0), (1, 1), (0, 1)]}]}]
    return {"site_id": "store-test", "data_root": str(root), "cameras": cams,
            "recording": {"segment_s": 2}, "privacy": {"blur_faces_on_export": False},
            "planograms": {"A1-L": ["sku-cola-12oz", "sku-chips-bbq"]}, **over}


def ref(ts: float, camera_id: str = "cam01", epoch: int = 0, seq: int = 0) -> FrameRef:
    return FrameRef(camera_id=camera_id, epoch=epoch, seq=seq, frame_idx=seq, ts=ts, width=W, height=H)


def need_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not (exe and shutil.which("ffprobe")):
        pytest.skip("needs ffmpeg + ffprobe")
    return exe


def make_video(path: Path, seconds: float, size: str = "320x180", fps: int = 10, audio: bool = False) -> Path:
    """Synthetic H.264 test pattern with a keyframe every second (optionally with a sine audio track)."""
    ff = need_ffmpeg()
    aud = ["-f", "lavfi", "-i", f"sine=duration={seconds}"] if audio else []
    path.parent.mkdir(parents=True, exist_ok=True)
    src = f"testsrc=duration={seconds}:size={size}:rate={fps}"
    subprocess.run([ff, "-v", "error", "-y", "-f", "lavfi", "-i", src,  # noqa: S603
                    *aud, "-c:v", "libx264", "-preset", "ultrafast", "-g", str(fps), "-pix_fmt", "yuv420p",
                    *(["-c:a", "aac"] if audio else []), str(path)], check=True)
    return path


def make_segments(cfg: StoreConfig, camera_id: str, t0: float, n: int) -> list[Path]:
    """n contiguous segment_s-long segments from UTC t0, named the way the recorder names them."""
    ff = need_ffmpeg()
    seg = cfg.recording.segment_s
    out = []
    for i in range(n):
        t = t0 + i * seg
        d = cfg.store_dir / "segments" / camera_id
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{camera_id}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(t))}.ts"
        subprocess.run([ff, "-v", "error", "-y", "-f", "lavfi", "-i",  # noqa: S603
                        f"testsrc=duration={seg}:size=320x180:rate=10", "-c:v", "libx264", "-preset",
                        "ultrafast", "-g", "10", "-pix_fmt", "yuv420p", "-f", "mpegts",
                        str(p)], check=True)
        out.append(p)
    return out
