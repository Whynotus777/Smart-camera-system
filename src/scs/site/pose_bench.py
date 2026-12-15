"""Times LiveService._wrists, the batched pose call across N cameras, at p50 and p99 after warm-up, on the
store config's pose backend (RTMPose on TensorRT, an Orin) or, where that cannot load, RTMPose on ONNX CPU.

    python -m scs.site.pose_bench [--cameras 4] [--people 2] [--iters 50] [--backend auto|onnx|reference|M:C]
        [--fleet-cameras 12] [--fleet-people 2] [--fps 10] [--share 0.3]

It also prints ms per crop and checks the fleet budget: cameras x people at a shelf x fps x ms per crop must
fit in share of every second; a TensorRT run over budget exits 2.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from scs.contracts import FrameRef, Track
from scs.perception.pose import TopDownPoseEstimator
from scs.perception.pose_rtmpose import RTMPoseOnnx
from scs.site.config import StoreConfig
from scs.site.eventlog import EventLog
from scs.site.live import LiveService, load_object, tracker_factory

STORE_ZERO = Path(__file__).resolve().parents[3] / "configs/stores/store-zero.yaml"


class ReferenceBackend:
    """Four random-weight strided 3x3 convolutions (numpy matmuls, about 0.1 GFLOPs a crop) at a top-down pose
    model's input size (192x256, 17 keypoints): the CPU reference this bench reports, never a trained model's
    accuracy or a Jetson's speed."""

    model_id = "reference-conv-random-weights"
    runtime = "numpy-reference"
    input_wh = (192, 256)
    max_batch = 8

    def __init__(self) -> None:
        rng = np.random.default_rng(0)
        widths = [3, 16, 32, 64, 128]
        self.convs = [
            rng.standard_normal((9 * a, b)).astype(np.float32) / np.sqrt(9 * a)
            for a, b in zip(widths, widths[1:], strict=False)
        ]
        self.head = rng.standard_normal((widths[-1], 51)).astype(np.float32)

    def infer(self, crops: Any) -> np.ndarray:
        x = np.asarray(crops, dtype=np.float32).transpose(0, 2, 3, 1) / 255  # (N, H, W, C)
        for w in self.convs:
            x = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
            win = sliding_window_view(x, (3, 3), axis=(1, 2))[:, ::2, ::2]  # type: ignore[call-overload]
            x = np.maximum(win.transpose(0, 1, 2, 4, 5, 3).reshape(*win.shape[:3], -1) @ w, 0)
        out = 1 / (1 + np.exp(-(x.mean((1, 2)) @ self.head)))
        return out.reshape(-1, 17, 3) * np.array([*self.input_wh, 1], np.float32)


def choose_backend(cfg: StoreConfig, spec: str) -> tuple[Any, str]:
    """(backend, label). auto is the config's backend, kwargs and all; where it cannot load (no TensorRT here)
    it is RTMPose on ONNX Runtime CPU. A backend that loads but fails to start (no engine) raises."""
    if spec == "reference":
        return ReferenceBackend(), "reference"
    if spec == "onnx":
        return RTMPoseOnnx(), "RTMPoseOnnx"
    if spec != "auto":
        return load_object(spec)(), spec
    try:
        return load_object(cfg.inference.pose_backend)(
            **cfg.inference.pose_kwargs
        ), cfg.inference.pose_backend
    except (ImportError, AttributeError) as e:
        return RTMPoseOnnx(), f"RTMPoseOnnx ({cfg.inference.pose_backend} unavailable: {e})"


def rig(
    cfg: StoreConfig, backend: Any, cameras: int, people: int, size: tuple[int, int] = (1920, 1080)
) -> tuple[LiveService, list[tuple[Any, FrameRef, Any, list[Track]]]]:
    """A LiveService with the wrist path on and one frame's work as _wrists takes it: per camera a main-stream
    frame and people boxes standing at its first shelf."""
    cfg = cfg.model_copy(update={"interaction": cfg.interaction.model_copy(update={"pose_wrists": True})})
    log = EventLog(Path(tempfile.mkdtemp()) / "bench.sqlite")
    svc = LiveService(cfg, cast(Any, None), tracker_factory(cfg), TopDownPoseEstimator(backend), log)
    states = [s for s in svc.cams.values() if s.wrists]
    if not states:
        raise SystemExit("no pose camera in the store config")
    w, h = size
    rng = np.random.default_rng(0)
    items = []
    for k in range(cameras):
        st = states[k % len(states)]
        ref = FrameRef(
            camera_id=st.cam.camera_id, epoch=0, seq=k, frame_idx=k, ts=float(k), width=w, height=h
        )
        xs, ys = zip(*st.cam.zones[0].polygon, strict=True)
        cx, cy = (min(xs) + max(xs)) / 2 * w, (min(ys) + max(ys)) / 2 * h
        boxes = [(cx - 90 + 60 * i, cy - 200, cx + 90 + 60 * i, cy + 200) for i in range(people)]
        tracks = [Track(frame=ref, track_id=i + 1, bbox=b, score=0.9) for i, b in enumerate(boxes)]
        items.append((st, ref, rng.integers(0, 255, (h, w, 3), dtype=np.uint8), tracks))
    return svc, items


def measure(svc: LiveService, items: list[Any], iters: int, warmup: int = 3) -> dict[str, Any]:
    """p50 and p99 of one _wrists call (all cameras' crops in one batched pass) after warm-up."""
    for _ in range(warmup):
        svc._wrists(items)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = svc._wrists(items)
        times.append((time.perf_counter() - t0) * 1000)
    return {
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p99_ms": round(float(np.percentile(times, 99)), 2),
        "iters": iters,
        "wrists_found": sum(w is not None for ws in out for w in (ws or {}).values()),
    }


def budget(cameras: int, people: float, fps: float, ms_per_crop: float, share: float) -> dict[str, Any]:
    """The pose path's load, in ms of pose time per second of wall time, against share of that second."""
    need, allowed = cameras * people * fps * ms_per_crop, 1000 * share
    return {
        "fleet_cameras": cameras,
        "fleet_people": people,
        "fps": fps,
        "need_ms_per_s": round(need, 1),
        "allowed_ms_per_s": round(allowed, 1),
        "within": need <= allowed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cameras", type=int, default=4)
    ap.add_argument("--people", type=int, default=2, help="gated people per camera")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument(
        "--backend", default="auto", help="auto, onnx, reference, or module:Class built with no arguments"
    )
    ap.add_argument("--fleet-cameras", type=int, default=12, help="cameras the budget is checked for")
    ap.add_argument("--fleet-people", type=float, default=2, help="people at a shelf per camera")
    ap.add_argument("--fps", type=float, default=10, help="analysed frames per second per camera")
    ap.add_argument("--share", type=float, default=0.3, help="share of each second the pose path may use")
    ap.add_argument("--config", type=Path, default=STORE_ZERO)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    cfg = StoreConfig.load(a.config)
    backend, label = choose_backend(cfg, a.backend)
    svc, items = rig(cfg, backend, a.cameras, a.people)
    result = {
        "backend": label,
        "model_id": backend.model_id,
        "runtime": backend.runtime,
        "reference_only": backend.runtime != "tensorrt",
        "host": platform.machine() + " " + platform.system(),
        "load_1m": round(os.getloadavg()[0], 1),
        "cameras": a.cameras,
        "people_per_camera": a.people,
        **measure(svc, items, a.iters),
    }
    crops = a.cameras * a.people
    result["p50_ms_per_crop"] = round(result["p50_ms"] / crops, 2)
    result["p99_ms_per_crop"] = round(result["p99_ms"] / crops, 2)
    result["budget"] = budget(a.fleet_cameras, a.fleet_people, a.fps, result["p50_ms_per_crop"], a.share)
    print("pose_bench " + json.dumps(result))
    if a.out:
        a.out.write_text(json.dumps(result, indent=1))
    return 0 if result["reference_only"] or result["budget"]["within"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
