"""On the store box: the configured D-FINE engine detects through the live service's own factory.
Skipped cleanly without CUDA, TensorRT or a built engine."""

from __future__ import annotations

from pathlib import Path

import pytest
from site_helpers import STORE_ZERO

from scs.contracts import FrameRef
from scs.site.config import StoreConfig

pytestmark = pytest.mark.gpu


def test_store_detector_engine_runs_a_batch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    cfg = StoreConfig.load(STORE_ZERO)
    engine = Path(cfg.inference.detector_kwargs["engine"])
    if not engine.exists():
        pytest.skip(f"engine not built: {engine}")
    from scs.perception.detect import make_detector

    det = make_detector(cfg.inference.detector, **cfg.inference.detector_kwargs)
    img = torch.zeros((2160, 3840, 3), dtype=torch.uint8, device="cuda")  # as live's convert() yields
    frames = [(FrameRef(camera_id=f"cam{i:02d}", epoch=0, seq=0, ts=0.0), img) for i in range(1, 13)]
    out = det.detect(frames)
    assert len(out) == 12
