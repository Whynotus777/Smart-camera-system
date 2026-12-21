"""RTMPose-m (body7, 256x192) as a PoseBackend: one interface over ONNX Runtime (CPU here) and TensorRT
(an engine built from the same pinned ONNX, on an Orin). Crops in, COCO17 (x, y, conf) in input pixels out.

The ONNX is the OpenMMLab release zip, downloaded and sha256-checked, never committed or trusted unchecked:
    python -m scs.perception.pose_rtmpose fetch
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

ZIP_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip"
)
ZIP_SHA256 = "f7fbb6c5c11a1bb70f3d445e4ddec5d144ea89ad5649c081ef976f9b24a0b741"
ONNX_MEMBER = (
    "20230831/rtmpose_onnx/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504/end2end.onnx"
)
ONNX_SHA256 = "5c0a4bf67953e6d2ac43ce15e77dc9d5d354ae18430a47d2c5963a7bc5683e3c"
MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "rtmpose" / "rtmpose-m_body7_256x192.onnx"

INPUT_WH = (192, 256)
SIMCC_SPLIT = 2.0  # the model's x and y heads have 2 bins per input pixel
MEAN = np.array([123.675, 116.28, 103.53], np.float32).reshape(1, 3, 1, 1)  # RGB, as the frames are
STD = np.array([58.395, 57.12, 57.375], np.float32).reshape(1, 3, 1, 1)


def fetch_model(
    path: Path = MODEL_PATH,
    *,
    url: str = ZIP_URL,
    zip_sha256: str = ZIP_SHA256,
    member: str = ONNX_MEMBER,
    onnx_sha256: str = ONNX_SHA256,
) -> Path:
    """The pinned ONNX at `path`, downloaded when absent or damaged. Both the zip and the ONNX inside it must
    match their pinned hashes or this raises OSError and writes nothing (fail closed)."""
    from scs.site.blur import fetch_pinned

    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == onnx_sha256:
        return path
    with tempfile.TemporaryDirectory() as tmp:
        archive = fetch_pinned(Path(tmp) / "rtmpose.zip", url, zip_sha256)
        with zipfile.ZipFile(archive) as z:
            data = z.read(member)
    if hashlib.sha256(data).hexdigest() != onnx_sha256:
        raise OSError(f"{member} in {url} does not match the pinned sha256")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(data)
    part.replace(path)
    return path


def normalise(crops: Any) -> np.ndarray:
    """(N, 3, 256, 192) RGB crops in 0..255 -> the model's mean/std-normalised float32 input."""
    arr = crops.detach().cpu().numpy() if hasattr(crops, "detach") else np.asarray(crops)
    return (arr.astype(np.float32) - MEAN) / STD


def decode(simcc_x: np.ndarray, simcc_y: np.ndarray) -> np.ndarray:
    """SimCC heads (N, 17, 384) and (N, 17, 512) -> (N, 17, 3): each axis's peak bin over SIMCC_SPLIT is the
    keypoint, and the weaker of the two peaks is its confidence (mmpose SimCCLabel decode)."""
    xy = np.stack([simcc_x.argmax(-1), simcc_y.argmax(-1)], -1) / SIMCC_SPLIT
    conf = np.minimum(simcc_x.max(-1), simcc_y.max(-1))
    return np.concatenate([xy, conf[..., None]], -1).astype(np.float32)


class RTMPoseOnnx:
    """RTMPose-m on ONNX Runtime; `providers` picks the device (CPU by default)."""

    input_wh = INPUT_WH

    def __init__(
        self,
        model_path: Path | None = None,
        model_id: str = "rtmpose-m-body7@onnx-fp32",
        providers: tuple[str, ...] = ("CPUExecutionProvider",),
        max_batch: int = 8,
        session: Any = None,
    ) -> None:
        if session is None:
            import onnxruntime as ort

            session = ort.InferenceSession(str(model_path or fetch_model()), providers=list(providers))
        self.session, self.model_id, self.max_batch = session, model_id, max_batch
        self.runtime = "onnxruntime"

    def infer(self, crops: Any) -> np.ndarray:
        simcc_x, simcc_y = self.session.run(["simcc_x", "simcc_y"], {"input": normalise(crops)})
        return decode(simcc_x, simcc_y)


class RTMPoseTRT:
    """RTMPose-m on a TensorRT engine built from the pinned ONNX (scripts/build_rtmpose_engine.sh); crops are
    normalised on their own device and only the small SimCC heads come back to the host."""

    input_wh = INPUT_WH
    runtime = "tensorrt"

    def __init__(
        self, engine_path: str | Path, model_id: str = "rtmpose-m-body7@trt-fp16", runner: Any = None
    ) -> None:
        if runner is None:
            from scs.perception.detect_trt import TrtRunner

            runner = TrtRunner(Path(engine_path))
        self.runner, self.model_id, self.max_batch = runner, model_id, runner.max_batch

    def infer(self, crops: Any) -> np.ndarray:
        import torch

        x = torch.as_tensor(crops).float()
        mean, std = (torch.as_tensor(a, device=x.device) for a in (MEAN, STD))
        out = self.runner((x - mean) / std)
        return decode(*(out[k].float().cpu().numpy() for k in ("simcc_x", "simcc_y")))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["fetch"])
    ap.add_argument("--path", type=Path, default=MODEL_PATH)
    print(fetch_model(ap.parse_args(argv).path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
