"""Parity of the CPU ONNX export against PyTorch for the D-FINE detector, plus the backend fallback order.

The export is what TensorRT builds from, so if ONNX Runtime on CPU agrees with PyTorch on real frames
(same boxes, same scores within tolerance) the graph is right and an engine that disagrees is the
engine's fault. Needs torch, transformers, onnx, onnxruntime and the pinned HF weights (CI job
`detector-parity`); skipped when they are absent. Writes the numbers to the job summary.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from scs.perception.detect import iou_matrix
from scs.perception.detect_backends import pick_runner

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/video/demo_1.mp4"  # plus demo2.mp4: 24 frames from two clips
CONF = 0.1  # the detector's own score floor (DetectorConfig.score_thresh): what tracking can ever see
IOU_MIN, SCORE_TOL = 0.99, 0.01  # worst matched-box IoU, worst score difference


def test_pick_runner_falls_back_in_order_and_says_why():
    def boom() -> None:
        raise ImportError("no tensorrt")

    runner, name = pick_runner({"trt": boom, "onnx": boom, "torch": lambda: "torch-runner"})
    assert (runner, name) == ("torch-runner", "torch")
    assert pick_runner({"trt": boom, "onnx": lambda: "ort", "torch": boom})[1] == "onnx"
    with pytest.raises(RuntimeError, match="trt: ImportError: no tensorrt; onnx: .*; torch: ImportError"):
        pick_runner({"trt": boom, "onnx": boom, "torch": boom})


@pytest.mark.data
def test_onnx_cpu_matches_torch(tmp_path):
    for mod in ("torch", "transformers", "onnx", "onnxruntime", "cv2"):
        pytest.importorskip(mod)
    import cv2
    import torch

    from scs.perception.detect_backends import OrtRunner, TorchRunner
    from scs.perception.detect_dfine import HF_ID, HF_REVISION, PERSON, export_dfine_onnx
    from scs.perception.detect_trt import BatchProfile

    onnx, fixed = export_dfine_onnx(HF_ID, tmp_path, HF_REVISION, BatchProfile())
    ort = OrtRunner(onnx, "cpu")
    ref = TorchRunner(HF_ID, HF_REVISION, PERSON, 640, "cpu")

    frames = []
    for clip in (FIXTURE, FIXTURE.with_name("demo2.mp4")):
        cap = cv2.VideoCapture(str(clip))
        while len(frames) < (12 if clip == FIXTURE else 24):
            ok, img = cap.read()
            if not ok:
                break
            for _ in range(14):  # spread the frames out a little
                cap.grab()
            frames.append(cv2.cvtColor(cv2.resize(img, (640, 640)), cv2.COLOR_BGR2RGB))
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255

    a, b = ref(x), ort(x)
    low = float((a["scores"] - b["scores"]).abs().max())  # all 300 queries: reported only
    solo = ort(x[:1])  # dynamic batch: image 0 alone must equal image 0 in the batch of 4
    batch_dev = float((solo["scores"][0] - b["scores"][0]).abs().max())
    worst_iou, worst_score, n = 1.0, 0.0, 0
    for i in range(len(frames)):
        keep_a, keep_b = a["scores"][i] >= CONF, b["scores"][i] >= CONF
        assert int(keep_a.sum()) == int(keep_b.sum()), f"frame {i}: detections above {CONF} differ"
        if not keep_a.any():
            continue
        boxes_a, boxes_b = a["boxes"][i][keep_a].numpy(), b["boxes"][i][keep_b].numpy()
        sa, sb = a["scores"][i][keep_a].numpy(), b["scores"][i][keep_b].numpy()
        iou = iou_matrix(boxes_a, boxes_b)
        j = iou.argmax(1)
        worst_iou = min(worst_iou, float(iou[np.arange(len(j)), j].min()))
        worst_score = max(worst_score, float(np.abs(sa - sb[j]).max()))
        n += len(j)
    stats = {
        "frames": len(frames), "detections_compared": n, "worst_box_iou": round(worst_iou, 6),
        "worst_score_diff": round(worst_score, 6), "worst_score_diff_all_queries": round(low, 6),
        "batch_vs_single_score_diff": round(batch_dev, 6), "fp16_sentinel_fixes": fixed,
    }
    print("ONNX vs torch parity:", json.dumps(stats))
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as f:
            f.write("### D-FINE ONNX (CPU) vs PyTorch\n\n| measure | value | tolerance |\n|---|---|---|\n")
            f.write(f"| detections compared (score >= {CONF}) | {n} in {len(frames)} frames | > 0 |\n")
            f.write(f"| worst box IoU | {worst_iou:.6f} | >= {IOU_MIN} |\n")
            f.write(f"| worst score difference | {worst_score:.6f} | <= {SCORE_TOL} |\n")
            f.write(f"| worst score difference, all 300 queries (info only) | {low:.6f} | not asserted |\n")
            f.write(f"| batch of 4 vs the same image alone | {batch_dev:.6f} | <= {SCORE_TOL} |\n")
    assert n > 0, "the fixture frames should contain people; a parity test with no detections proves nothing"
    assert worst_iou >= IOU_MIN and worst_score <= SCORE_TOL and batch_dev <= SCORE_TOL
