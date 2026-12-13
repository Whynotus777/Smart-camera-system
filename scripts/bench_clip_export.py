"""One-command benchmark of Store Zero clip export on this machine: seconds per 4K clip and how many cameras
one box can feed, for the auto-selected hardware video path and the CPU path side by side.

    python scripts/bench_clip_export.py                      # synthetic 4K clip (no faces: a floor)
    python scripts/bench_clip_export.py --clip some_4k.mp4   # a real clip cut from a store segment
    python scripts/bench_clip_export.py --workers 4 --clips 8 --every 30 --json bench.json

It runs the production export (YuNet blur through blur_video, the same ffmpeg commands) one clip at a
time, then `--workers` at once as the clips role does. Cameras per box = clips per second the box sustains
with all workers busy x seconds between clips per camera (`--every`; the soak assumes 30). CPU seconds count
this process and its ffmpeg children, not GPU time. Needs models/yunet (python -m scs.site fetch-models).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scs.app.source import FFMPEG
from scs.site.blur import FaceBlurrer, YuNetFaces, blur_video
from scs.site.config import StoreConfig
from scs.site.hwvideo import CPU, VideoPath, choose

REPO = Path(__file__).resolve().parents[1]


def synthetic_clip(dest: Path) -> Path:
    """9.6 s of moving 4K test pattern as H.265 at 15 fps, like a store segment."""
    subprocess.run(  # noqa: S603
        [
            FFMPEG,
            *"-v error -y -f lavfi -i".split(),
            "testsrc2=s=3840x2160:r=15:d=9.6",
            *"-c:v libx265 -preset ultrafast -pix_fmt yuv420p".split(),
            "-tag:v",
            "hvc1",
            str(dest),
        ],
        check=True,
    )
    return dest


def cpu_seconds() -> float:
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


def run(clip: Path, out: Path, path: VideoPath, clips: int, workers: int) -> dict:
    p = StoreConfig.load(REPO / "configs/stores/store-zero.yaml").privacy

    def one(i: int) -> int:
        blurrer = FaceBlurrer(
            YuNetFaces(p.blur_min_conf, p.blur_work_side, p.blur_dark_conf), p.blur_hold_frames
        )
        return blur_video(clip, out / f"{path.name}-{i}.mp4", blurrer, path)

    one(-1)  # warm-up: model load, encoder session
    c0, t0 = cpu_seconds(), time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        frames = sum(pool.map(one, range(clips)))
    wall, cpu = time.perf_counter() - t0, cpu_seconds() - c0
    return {
        "path": path.name,
        "workers": workers,
        "clips": clips,
        "frames": frames,
        "s_per_clip": round(wall / clips, 2),
        "clips_per_s": round(clips / wall, 3),
        "cpu_s_per_clip": round(cpu / clips, 1),
        "cores_busy": round(cpu / wall, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--clip", type=Path, help="a 4K clip to export (default: a synthetic one)")
    ap.add_argument("--clips", type=int, default=6, help="clips per measurement")
    ap.add_argument("--workers", type=int, default=0, help="parallel exports (default: privacy.blur_workers)")
    ap.add_argument("--every", type=float, default=30, help="seconds between clips per camera")
    ap.add_argument("--prefer", default="auto", choices=["auto", "nvidia", "vaapi", "qsv"])
    ap.add_argument("--out", type=Path, default=REPO / "data/bench")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    clip = a.clip or synthetic_clip(a.out / "synthetic_4k.mp4")
    workers = a.workers or StoreConfig.load(REPO / "configs/stores/store-zero.yaml").privacy.blur_workers
    best, probes = choose(a.prefer)
    print(f"video path: {best.name} (hardware decode {bool(best.decode)}, hardware encode {best.hw_encode})")
    for vendor, r in probes.items():
        print(f"  probed {vendor}: decode {r['decode'] or 'ok'}; encode {r['encode'] or 'ok'}")
    rows = []
    for path in dict.fromkeys([best, CPU]):
        for w in (1, workers):
            rows.append(run(clip, a.out, path, a.clips, w))
            r = rows[-1]
            r["cameras"] = int(r["clips_per_s"] * a.every)
            print(
                f"{r['path']:8} workers {w}: {r['s_per_clip']:6.2f} s/clip {r['cpu_s_per_clip']:5.1f} CPU-s"
                f"  {r['cores_busy']:5.2f} cores  -> {r['cameras']} cameras at one clip per {a.every:g} s",
                flush=True,
            )
    print(
        f"cameras per box (path {rows[-1]['path'] if best is CPU else best.name}, {workers} workers): "
        f"{[r for r in rows if r['workers'] == workers][0]['cameras']}"
    )
    if a.json:
        a.json.write_text(json.dumps({"clip": str(clip), "every_s": a.every, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
