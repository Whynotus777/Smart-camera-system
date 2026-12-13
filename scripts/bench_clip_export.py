"""One-command benchmark of Store Zero clip export on this machine: seconds per 4K clip and how many cameras
one box can feed, for the auto-selected hardware video path and face-detection backend and the CPU path
side by side, plus a check that the GPU detector finds the same faces as the CPU one.

    python scripts/bench_clip_export.py                      # synthetic 4K clip (no faces: a floor)
    python scripts/bench_clip_export.py --clip some_4k.mp4   # a real clip cut from a store segment
    python scripts/bench_clip_export.py --workers 4 --clips 8 --every 30 --json bench.json

Parity: when a GPU detector is selected (or `--detector onnxruntime-cpu`, which checks the ONNX decode on any
box), it runs both detectors on frames sampled from the clip at the production work side and floor, and
exits 1
unless every CPU box above the floor (plus a small margin for scores that flip at the threshold) has a GPU box
with IoU >= 0.5: a face the CPU finds and the GPU misses would leak. Extra GPU boxes only pixelate more.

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

import numpy as np

from scs.app.source import FFMPEG
from scs.site import hwdetect
from scs.site.blur import MODEL_PATH, FaceBlurrer, YuNetFaces, blur_video
from scs.site.config import StoreConfig
from scs.site.hwdetect import DetectorBackend
from scs.site.hwvideo import CPU, VideoPath, choose

REPO = Path(__file__).resolve().parents[1]
MARGIN = 0.05  # CPU boxes this close above the floor may flip on a GPU's different rounding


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


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of one (x, y, w, h) box against rows of them."""
    w = np.clip(np.minimum(a[0] + a[2], b[:, 0] + b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    h = np.clip(np.minimum(a[1] + a[3], b[:, 1] + b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    return w * h / (a[2] * a[3] + b[:, 2] * b[:, 3] - w * h)


def parity(clip: Path, backend: DetectorBackend, frames: int = 40) -> dict:
    """CPU vs `backend` detections on frames sampled across `clip`, at the production work side and floor."""
    import cv2

    p = StoreConfig.load(REPO / "configs/stores/store-zero.yaml").privacy
    floor = min(p.blur_min_conf, p.blur_dark_conf)
    cpu, other = hwdetect.CPU.make(MODEL_PATH, floor), backend.make(MODEL_PATH, floor)
    cap = cv2.VideoCapture(str(clip))
    step = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // frames)
    r = {"frames": 0, "cpu_boxes": 0, "missed": 0, "near_floor_flips": 0, "extra_gpu_boxes": 0,
         "max_score_diff": 0.0, "cpu_ms": 0.0, "backend_ms": 0.0}
    while r["frames"] < frames:
        ok, img = cap.read()
        if not ok:
            break
        for _ in range(step - 1):
            cap.grab()
        s = min(1.0, p.blur_work_side / max(img.shape[:2]))
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        t = time.perf_counter()
        a = cpu(img)
        t1 = time.perf_counter()
        b = other(img)
        t2 = time.perf_counter()
        a, b = (np.zeros((0, 5)) if x is None else x for x in (a, b))
        r["frames"] += 1
        r["cpu_ms"] += (t1 - t) * 1e3
        r["backend_ms"] += (t2 - t1) * 1e3
        r["cpu_boxes"] += len(a)
        for row in a:
            hit = np.flatnonzero(iou(row[:4], b[:, :4]) >= 0.5) if len(b) else []
            if len(hit):
                r["max_score_diff"] = max(r["max_score_diff"], float(np.abs(b[hit, 4] - row[4]).min()))
            elif row[4] >= floor + MARGIN:
                r["missed"] += 1
            else:
                r["near_floor_flips"] += 1
        r["extra_gpu_boxes"] += sum(not len(a) or not (iou(row[:4], a[:, :4]) >= 0.5).any() for row in b)
    for k in ("cpu_ms", "backend_ms"):
        r[k] = round(r[k] / max(1, r["frames"]), 1)
    r["max_score_diff"] = round(r["max_score_diff"], 4)
    r["ok"] = r["missed"] == 0 and r["frames"] > 0
    return r


def run(clip: Path, out: Path, path: VideoPath, det: DetectorBackend, clips: int, workers: int) -> dict:
    p = StoreConfig.load(REPO / "configs/stores/store-zero.yaml").privacy
    name = f"{path.name}+{det.name}"

    def one(i: int) -> int:
        blurrer = FaceBlurrer(
            YuNetFaces(p.blur_min_conf, p.blur_work_side, p.blur_dark_conf, MODEL_PATH, det),
            p.blur_hold_frames,
        )
        return blur_video(clip, out / f"{name}-{i}.mp4", blurrer, path)

    one(-1)  # warm-up: model load, encoder session
    c0, t0 = cpu_seconds(), time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        frames = sum(pool.map(one, range(clips)))
    wall, cpu = time.perf_counter() - t0, cpu_seconds() - c0
    return {
        "path": name,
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
    ap.add_argument("--prefer", default="auto", choices=["auto", "nvidia", "vaapi", "qsv", "jetson"])
    ap.add_argument("--detector", default="auto",
                    choices=["auto", "cpu", *hwdetect.GPU_NAMES, "onnxruntime-cpu"])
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
    det, why = hwdetect.choose(a.detector, MODEL_PATH)
    print(f"face detector: {det.name}")
    for name, err in why.items():
        print(f"  probed {name}: {err or 'ok'}")
    par = None
    if det is not hwdetect.CPU:
        par = parity(clip, det)
        print(f"detector parity {det.name} vs cpu: {'PASS' if par['ok'] else 'FAIL'} {par}")
    else:
        print("detector parity: skipped (no GPU detector backend on this box; the CPU one is the reference)")
    rows = []
    for path, dbk in dict.fromkeys([(best, det), (CPU, hwdetect.CPU)]):
        for w in (1, workers):
            rows.append(run(clip, a.out, path, dbk, a.clips, w))
            r = rows[-1]
            r["cameras"] = int(r["clips_per_s"] * a.every)
            print(
                f"{r['path']:8} workers {w}: {r['s_per_clip']:6.2f} s/clip {r['cpu_s_per_clip']:5.1f} CPU-s"
                f"  {r['cores_busy']:5.2f} cores  -> {r['cameras']} cameras at one clip per {a.every:g} s",
                flush=True,
            )
    print(
        f"cameras per box (path {rows[0]['path']}, {workers} workers): "
        f"{[r for r in rows if r['workers'] == workers][0]['cameras']}"
    )
    if a.json:
        report = {"clip": str(clip), "every_s": a.every, "rows": rows, "parity": par}
        a.json.write_text(json.dumps(report, indent=1))
    return 0 if par is None or par["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
