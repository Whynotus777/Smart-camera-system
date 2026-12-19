"""Runs D-FINE on the best backend the box has (TensorRT, ONNX Runtime, PyTorch) behind one call, so a Jetson
without an engine or a CPU-only CI runner still gets the same outputs.

Every runner returns CPU float32 tensors with the shape the engine has: scores (B, Q), boxes (B, Q, 4) in
input pixels. `pick_runner` tries the backends in order and says why each skipped one was skipped, so a box
that quietly lands on PyTorch is visible in the log rather than discovered in the latency numbers.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor

log = logging.getLogger(__name__)
ORDER = ("trt", "onnx", "torch")


class OrtRunner:
    """ONNX Runtime on the CUDA provider when the build has it, else CPU; `provider` says which one it got."""

    def __init__(self, onnx_path: Path, device: str = "cuda") -> None:
        import onnxruntime as ort

        want = ["CUDAExecutionProvider"] if device.startswith("cuda") else []
        have = [p for p in want if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(onnx_path), providers=[*have, "CPUExecutionProvider"])
        self.provider = self.session.get_providers()[0]
        self.input = self.session.get_inputs()[0].name

    def __call__(self, x: Tensor) -> dict[str, Tensor]:
        import torch

        scores, boxes = self.session.run(["scores", "boxes"], {self.input: x.float().cpu().numpy()})
        return {"scores": torch.from_numpy(scores), "boxes": torch.from_numpy(boxes)}


class TorchRunner:
    """The HF checkpoint in PyTorch, wrapped exactly like the ONNX export so the outputs are comparable."""

    def __init__(self, hf_id: str, revision: str | None, person: int, size: int, device: str = "cpu") -> None:
        from transformers import DFineForObjectDetection

        from scs.perception.detect_dfine import _export_module

        model = DFineForObjectDetection.from_pretrained(hf_id, revision=revision or "main").eval().to(device)
        self.module, self.device = _export_module(model, size, person), device

    def __call__(self, x: Tensor) -> dict[str, Tensor]:
        import torch

        with torch.no_grad():
            scores, boxes = self.module(x.to(self.device).float())
        return {"scores": scores.float().cpu(), "boxes": boxes.float().cpu()}


def pick_runner(
    makers: dict[str, Callable[[], Any]], order: tuple[str, ...] = ORDER
) -> tuple[Any, str]:
    """First backend in `order` whose maker succeeds → (runner, name); raises with every reason if none do."""
    why: list[str] = []
    for name in order:
        try:
            return makers[name](), name
        except (ImportError, OSError, RuntimeError, ValueError) as e:  # no package, file or GPU, bad engine
            why.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")
            log.info("detector backend %s unavailable: %s", name, why[-1])
    raise RuntimeError("no detector backend available: " + "; ".join(why))
