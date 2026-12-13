"""Face-detector backend selection: the first GPU backend that really runs wins, a failure on a frame or at
open falls back to the CPU detector with identical boxes, and the ONNX decode matches OpenCV's."""

from __future__ import annotations

import numpy as np
import pytest

from scs.site import hwdetect
from scs.site.blur import MODEL_PATH, YuNetFaces
from scs.site.config import StoreConfig
from scs.site.hwdetect import CPU, DetectorBackend, DetectorSelector, choose, decode, probe
from scs.site.status import collect

needs_model = pytest.mark.skipif(not MODEL_PATH.is_file(), reason="run python -m scs.site fetch-models")


def gpu(name: str, detect=None) -> DetectorBackend:
    return DetectorBackend(name, lambda _m, _f: detect or (lambda _img: None))


def prober(**ok: DetectorBackend):
    seen: list[str] = []

    def p(name, _model):
        seen.append(name)
        return (ok[name], None) if name in ok else (None, f"{name} unavailable")

    p.seen = seen  # type: ignore[attr-defined]
    return p


def test_first_backend_that_runs_wins_and_later_ones_are_not_probed():
    p = prober(**{"opencv-cuda": gpu("opencv-cuda"), "onnxruntime-cuda": gpu("onnxruntime-cuda")})
    backend, report = choose("auto", MODEL_PATH, p)
    assert backend.name == "opencv-cuda" and p.seen == ["opencv-cuda"] and report == {"opencv-cuda": None}
    p = prober(**{"onnxruntime-cuda": gpu("onnxruntime-cuda")})
    backend, report = choose("auto", MODEL_PATH, p)
    assert backend.name == "onnxruntime-cuda" and report["opencv-cuda"] == "opencv-cuda unavailable"


def test_cpu_and_unavailable_preferences_end_on_the_cpu_detector():
    p = prober()
    assert choose("cpu", MODEL_PATH, p)[0] is CPU and p.seen == []
    assert choose("auto", MODEL_PATH, p)[0] is CPU
    assert p.seen == ["opencv-cuda", "onnxruntime-cuda"]
    p = prober()
    assert choose("onnxruntime-cuda", MODEL_PATH, p)[0] is CPU and p.seen == ["onnxruntime-cuda"]


@needs_model
def test_this_box_reports_why_each_gpu_backend_cannot_run():
    """pip OpenCV has no CUDA inside, a CPU-only onnxruntime no CUDA provider: probing must say so."""
    for name in hwdetect.GPU_NAMES:
        backend, why = probe(name, MODEL_PATH)
        if backend is None:
            assert why  # a reason, never a silent CPU run under a GPU name
        else:
            assert backend.gpu  # a real GPU box


def test_selector_demotes_to_cpu_then_probes_again_and_writes_state(tmp_path):
    now, said, p = [1000.0], [], prober(**{"onnxruntime-cuda": gpu("onnxruntime-cuda")})
    state = tmp_path / "state" / "detector.json"
    sel = DetectorSelector(MODEL_PATH, "auto", said.append, p, lambda: now[0], state)
    first = sel.get()
    assert first.name == "onnxruntime-cuda" and "face detector: onnxruntime-cuda" in said[0]
    sel.demote(first, "CUDA out of memory")
    assert sel.get() is CPU and sel.status()["degraded"] and sel.status()["fallbacks"] == 1
    now[0] += hwdetect.RETRY_S + 1
    assert sel.get().name == "onnxruntime-cuda" and not sel.status()["degraded"]
    assert hwdetect.read_state(tmp_path)["backend"] == "onnxruntime-cuda"
    assert hwdetect.read_state(tmp_path / "none") is None


def test_status_shows_the_detector_and_alerts_when_a_requested_gpu_is_not_in_use(cfg: StoreConfig):
    assert collect(cfg)["detector"] is None
    f = cfg.store_dir / "state" / "detector.json"
    DetectorSelector(MODEL_PATH, "onnxruntime-cuda", lambda _: None, prober(), state_file=f).get()
    s = collect(cfg)
    assert s["detector"]["backend"] == "cpu" and "detector" in [a["key"] for a in s["alerts"]]
    DetectorSelector(MODEL_PATH, "auto", lambda _: None, prober(), state_file=f).get()
    assert "detector" not in [a["key"] for a in collect(cfg)["alerts"]]  # no GPU asked for, none missing


@needs_model
def test_a_gpu_backend_that_fails_on_a_frame_gives_the_cpu_detectors_boxes():
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)

    def boom(_img):
        raise RuntimeError("CUDA error")

    seen = []
    flaky = YuNetFaces(0.01, 640, 0.01, backend=gpu("onnxruntime-cuda", boom),
                       on_fallback=lambda b, e: seen.append((b.name, e)))
    plain = YuNetFaces(0.01, 640, 0.01)
    assert flaky.detect(frame) == plain.detect(frame) and flaky.backend is CPU
    assert seen == [("onnxruntime-cuda", "RuntimeError: CUDA error")]
    flaky.detect(frame)
    assert len(seen) == 1  # demoted once, not per frame


@needs_model
def test_a_gpu_backend_that_will_not_open_falls_back_at_construction():
    def refuse(_m, _f):
        raise RuntimeError("no device")

    seen = []
    y = YuNetFaces(backend=DetectorBackend("opencv-cuda", refuse), on_fallback=lambda b, e: seen.append(e))
    assert y.backend is CPU and seen == ["RuntimeError: no device"]


def test_decode_maps_the_grid_outputs_to_boxes_and_suppresses_overlaps():
    """On a 64x64 padded frame (8x8 stride-8 grid) cell (2, 3) holds a 16x24 face, a duplicate beside it."""
    n = {8: 64, 16: 16, 32: 4}
    outs = [np.zeros((1, n[s], c), np.float32) for c in (1, 1, 4, 10) for s in (8, 16, 32)]
    for cell, p in ((2 * 8 + 3, 0.81), (2 * 8 + 4, 0.49)):
        outs[0][0, cell, 0] = outs[3][0, cell, 0] = p
        outs[6][0, cell] = [0.5, 0.5, np.log(2), np.log(3)]
    got = decode(outs, (64, 64), 0.2)
    assert got is not None and len(got) == 1  # the weaker duplicate overlaps >0.3 and is suppressed
    x, y, w, h, score = got[0]
    assert (x, y, w, h) == pytest.approx(((3 + 0.5) * 8 - 8, (2 + 0.5) * 8 - 12, 16, 24))
    assert score == pytest.approx(0.81)
    assert decode(outs, (64, 64), 0.95) is None


@needs_model
def test_onnx_runtime_decode_matches_opencv_on_the_cpu_provider():
    """The GPU box differs only by execution provider, so parity on the CPU provider covers the decode."""
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    ort, why = probe("onnxruntime-cpu", MODEL_PATH)
    assert ort is not None, why
    rng = np.random.default_rng(7)
    for shape in ((360, 640, 3), (720, 1280, 3), (333, 517, 3)):  # incl. sizes that are not multiples of 32
        frame = rng.integers(0, 255, shape, dtype=np.uint8)
        a, b = CPU.make(MODEL_PATH, 0.02)(frame), ort.make(MODEL_PATH, 0.02)(frame)
        assert (a is None) == (b is None)
        if a is not None:
            assert a.shape == b.shape
            assert np.abs(np.sort(a, axis=0) - np.sort(b, axis=0)).max() < 0.05  # per-column multiset match
