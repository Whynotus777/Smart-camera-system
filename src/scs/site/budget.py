"""GPU, VRAM and disk budget for a store config on a target GPU, so hardware is sized from the actual
camera plan before anything is bought, and re-checked whenever a config changes.

Inference costs are the RTX 5090 measurements from the T03/T04 reports (TensorRT, exclusive GPU),
scaled to the target by the lower of its memory-bandwidth and FP16-tensor ratios. Small-batch CNN
inference at these sizes is usually bandwidth bound, so taking the lower ratio is the conservative
choice. NVDEC capacity comes from NVIDIA's NVDEC application note (Video Codec SDK 13.0, indicative
1080p fps per engine). These are estimates to plan with; `scs.perception.detect_bench` and
`pose_bench` on the real box replace them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from scs.site.config import StoreConfig

DET_MS_PER_IMAGE_5090 = 5.45 / 10  # D-FINE-S BF16 TRT, batch 10 x 640 px from 1440p, end to end (T03 report)
POSE_MS_PER_CROP_5090 = 8.45 / 30  # RTMPose-m FP16 TRT, paced 300 crops/s in batches of 30, p50 (T04 report)
VRAM_FIXED_GB = 3.0  # CUDA context + D-FINE and RTMPose engines + TRT workspace + torch allocator slack
DECODE_SURFACES = 8  # NVDEC surfaces per stream (NV12)
FRAME_QUEUE = 4  # decoded RGB frames held per camera (ingest drop-oldest queue)
HEADROOM = 0.6  # plan to stay under 60 % so bursts (crowds, reconnect storms) don't drop frames


@dataclass(frozen=True)
class Gpu:
    name: str
    vram_gb: float
    nvdec: int  # engines
    nvdec_1080p_fps: dict[str, float]  # per engine, by contracts.Codec
    infer_scale: float  # throughput relative to the RTX 5090 = min(bandwidth ratio, FP16 tensor ratio)


_ADA = {"h264": 903.0, "h265": 1641.0}
GPUS = {  # bandwidth GB/s and dense FP16-tensor TFLOPS (FP16 accumulate) vs 5090: 1792 / 419
    "rtx5090": Gpu("RTX 5090", 32, 2, {"h264": 2172.0, "h265": 1872.0}, 1.0),
    "rtx4090": Gpu("RTX 4090", 24, 1, _ADA, min(1008 / 1792, 330 / 419)),  # bandwidth-limited: 0.56
    "rtx4070": Gpu("RTX 4070", 12, 1, _ADA, min(504 / 1792, 117 / 419)),  # 0.28 by both measures
}


@dataclass(frozen=True)
class Budget:
    gpu: str
    analytics_cameras: int
    pose_cameras: int
    nvdec_pct: float
    detect_pct: float
    pose_pct: float
    compute_pct: float
    vram_gb: float
    record_mbps: float
    disk_tb_for_retention: float
    verdict: str


def estimate(cfg: StoreConfig, gpu_key: str | None = None) -> Budget:
    gpu = GPUS[gpu_key or cfg.gpu]
    inf = cfg.inference
    ana = [c for c in cfg.cameras if c.analytics]
    decode_1080p = {"h264": 0.0, "h265": 0.0}
    vram = VRAM_FIXED_GB
    for c in ana:
        m = cfg.profile(c).main_stream
        px = m.width * m.height
        decode_1080p["h265" if m.codec == "h265" else "h264"] += m.fps * px / (1920 * 1080)
        vram += px * (1.5 * DECODE_SURFACES + 3 * FRAME_QUEUE) / 1e9
    nvdec = sum(load / (gpu.nvdec * gpu.nvdec_1080p_fps[codec]) for codec, load in decode_1080p.items())
    images = len(ana) * inf.detect_fps
    crops = sum(c.pose for c in ana) * inf.detect_fps * inf.people_per_camera
    detect = images * DET_MS_PER_IMAGE_5090 / gpu.infer_scale / 1000
    pose = crops * POSE_MS_PER_CROP_5090 / gpu.infer_scale / 1000
    compute = detect + pose
    rec = [c for c in cfg.cameras if c.record]
    mbps = sum((cfg.profile(c).main_stream.bitrate_kbps or 4096) for c in rec) / 1000
    disk_tb = mbps / 8 * cfg.retention.segments_hours * 3600 / 1e6
    worst = max(nvdec, compute, vram / gpu.vram_gb)
    verdict = "ok" if worst < HEADROOM else "tight" if worst < 0.85 else "over"
    return Budget(gpu.name, len(ana), sum(c.pose for c in ana), round(100 * nvdec, 1), round(100 * detect, 1),
                  round(100 * pose, 1), round(100 * compute, 1), round(vram, 1), round(mbps, 1),
                  round(disk_tb, 2), verdict)


def report(b: Budget) -> str:
    return "\n".join(f"{k:22} {v}" for k, v in asdict(b).items())
