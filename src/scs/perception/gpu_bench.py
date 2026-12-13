"""Benchmarks D-FINE on one clip across TensorRT, ONNX Runtime and PyTorch: fps, p50/p99 latency, peak memory,
and parity against PyTorch, as one JSON result (scripts/gpu_bench.sh runs it).

Latency is one detector batch (preprocess excluded, decode of the outputs included) after a few warm-up
batches; fps is frames per second at that batch size. Peak GPU memory is the device's used memory sampled from
NVML (pynvml) while a backend loads and runs, minus what was in use before it loaded, so TensorRT's own
allocations count; without pynvml it falls back to cudaMemGetInfo, and without a GPU it is left out.
A backend that cannot run here is recorded with its reason, not skipped silently.
With --cpu the same code runs ONNX Runtime and PyTorch on the CPU, which is the CI dry run.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import platform
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from scs.perception.detect import iou_matrix

CONF = 0.1  # DetectorConfig.score_thresh: the floor below which no detection reaches tracking


def read_clip(path: Path, frames: int, size: int = 640) -> Any:
    import cv2
    import torch

    cap, out = cv2.VideoCapture(str(path)), []
    while len(out) < frames:
        ok, img = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(cv2.resize(img, (size, size)), cv2.COLOR_BGR2RGB))
    if not out:
        raise SystemExit(f"no frames decoded from {path}")
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float() / 255


def parity(ref: dict[str, Any], got: dict[str, Any]) -> dict[str, Any]:
    """Detections at or above CONF in the torch output matched to the nearest box of the other output."""
    worst_iou, worst_score, n, count_mismatch = 1.0, 0.0, 0, 0
    for i in range(len(ref["scores"])):
        a, b = ref["scores"][i] >= CONF, got["scores"][i] >= CONF
        count_mismatch += int(a.sum()) != int(b.sum())
        if not a.any() or not b.any():
            continue
        iou = iou_matrix(ref["boxes"][i][a].numpy(), got["boxes"][i][b].numpy())
        j = iou.argmax(1)
        worst_iou = min(worst_iou, float(iou[np.arange(len(j)), j].min()))
        diff = np.abs(ref["scores"][i][a].numpy() - got["scores"][i][b].numpy()[j])
        worst_score = max(worst_score, float(diff.max()))
        n += len(j)
    return {"detections_compared": n, "frames_with_count_mismatch": count_mismatch,
            "worst_box_iou": round(worst_iou, 6), "worst_score_diff": round(worst_score, 6)}


class GpuMem:
    """Device memory in use: NVML (pynvml) if it works here, else cudaMemGetInfo, else nothing."""

    def __init__(self, enabled: bool = True) -> None:
        self.source: str | None = None
        self.used: Callable[[], int] = lambda: 0
        if not enabled:
            return
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.used = lambda: int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
            self.used()
            self.source = "nvml"
        except Exception:  # no pynvml, no NVML on this box (Jetsons often lack it) or no GPU
            import torch

            if torch.cuda.is_available():
                self.used = lambda: (lambda f, t: t - f)(*torch.cuda.mem_get_info())
                self.source = "cudaMemGetInfo"

    @contextlib.contextmanager
    def peak(self, every_s: float = 0.005) -> Iterator[dict[str, float]]:
        """Samples used memory on a thread; on exit out["mb"] is the peak above the level at entry."""
        out: dict[str, float] = {}
        if self.source is None:
            yield out
            return
        base, top, stop = self.used(), [0], threading.Event()

        def sample() -> None:
            while not stop.is_set():
                top[0] = max(top[0], self.used())
                stop.wait(every_s)

        t = threading.Thread(target=sample, daemon=True)
        t.start()
        try:
            yield out
        finally:
            stop.set()
            t.join()
            top[0] = max(top[0], self.used())
            out["mb"] = round((top[0] - base) / 1e6, 1)


def bench(run: Any, batches: list[Any], iters: int, cuda: bool) -> dict[str, Any]:
    import torch

    sync = torch.cuda.synchronize if cuda else (lambda: None)
    for x in batches[:3]:
        run(x)
    sync()
    times, t_all, frames = [], time.perf_counter(), 0
    for i in range(iters):
        x = batches[i % len(batches)]
        t0 = time.perf_counter()
        run(x)
        sync()
        times.append((time.perf_counter() - t0) * 1000)
        frames += len(x)
    wall = time.perf_counter() - t_all
    out = {"fps": round(frames / wall, 1), "p50_ms": round(float(np.percentile(times, 50)), 2),
           "p99_ms": round(float(np.percentile(times, 99)), 2), "batches": iters}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", type=Path, default=Path("tests/fixtures/video/demo_1.mp4"))
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--models", type=Path, default=Path("models/dfine-s"))
    ap.add_argument("--out", type=Path, default=Path("gpu_bench.json"))
    ap.add_argument("--cpu", action="store_true", help="dry run: ONNX Runtime and PyTorch on the CPU")
    a = ap.parse_args(argv)

    import torch

    from scs.perception.detect_backends import OrtRunner, TorchRunner
    from scs.perception.detect_dfine import HF_ID, HF_REVISION, PERSON, export_dfine_onnx

    cuda = torch.cuda.is_available() and not a.cpu
    device = "cuda" if cuda else "cpu"
    result: dict[str, Any] = {
        "clip": str(a.clip), "batch": a.batch, "device": device, "host": platform.machine(),
        "gpu": torch.cuda.get_device_name(0) if cuda else None, "torch": torch.__version__, "backends": {},
    }
    onnx = a.models / "dfine.onnx"
    if not onnx.exists():
        export_dfine_onnx(HF_ID, a.models, HF_REVISION)
    x = read_clip(a.clip, a.frames)
    batches = [x[i : i + a.batch] for i in range(0, len(x) - a.batch + 1, a.batch)] or [x]

    ref_runner = TorchRunner(HF_ID, HF_REVISION, PERSON, 640, device)
    ref = {k: torch.cat([ref_runner(b)[k] for b in batches]) for k in ("scores", "boxes")}
    del ref_runner  # each backend below is loaded fresh inside its own memory measurement
    mem = GpuMem(enabled=cuda)
    result["memory_source"] = mem.source
    runners: dict[str, Any] = {
        "torch": lambda: TorchRunner(HF_ID, HF_REVISION, PERSON, 640, device),
        "onnx": lambda: OrtRunner(onnx, device),
    }
    if not a.cpu:
        def trt() -> Any:
            from scs.perception.detect_trt import TrtRunner

            engines = sorted(a.models.glob("dfine_*.engine"))
            if not engines:
                raise FileNotFoundError(f"no dfine_*.engine in {a.models}")
            inner = TrtRunner(engines[-1])
            return lambda t: {k: v.float().cpu() for k, v in inner(t.to("cuda")).items()}
        runners["trt"] = trt

    ok = True
    for name in ("trt", "onnx", "torch"):
        if name not in runners:
            continue
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
        try:
            with mem.peak() as peak:
                run = runners[name]()
                got = {k: torch.cat([run(b)[k] for b in batches]) for k in ("scores", "boxes")}
                entry = {"status": "ok", **bench(run, batches, a.iters, cuda)}
                entry["parity_vs_torch"] = parity(ref, got)
            if "mb" in peak:
                entry["peak_gpu_mem_mb"] = peak["mb"]
            del run
        except Exception as e:  # missing package, engine or GPU, or failed build: record why
            entry = {"status": "unavailable", "reason": f"{type(e).__name__}: {str(e)[:200]}"}
            ok = ok and name != "torch"
        result["backends"][name] = entry
        print(name, json.dumps(entry))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"result: {a.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
