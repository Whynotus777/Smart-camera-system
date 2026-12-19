"""The image size gate: layer parsing and the 2% total tolerance, on fixed numbers (no Docker needed)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "image_report", Path(__file__).resolve().parents[2] / "deploy/store/image_report.py")
ir = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ir)

def layers(a: float, b: float) -> list[dict]:
    return [{"mb": a, "by": "COPY libs"}, {"mb": b, "by": "RUN pip install"}]


BASE = {"total_mb": 1000.0, "layers": layers(600.0, 400.0)}


def test_within_two_percent_passes():
    ok, notes = ir.compare(BASE, layers(610.0, 405.0))
    assert ok and "+1.5%" in notes[0]


def test_a_duplicated_library_fails_and_names_the_layer():
    ok, notes = ir.compare(BASE, layers(854.0, 400.0))  # what a symlink-following COPY once added
    assert not ok and any("layer 600.0 -> 854.0 MB: COPY libs" in n for n in notes)


def test_new_and_gone_layers_are_listed():
    other = [{"mb": 600.0, "by": "COPY libs"}, {"mb": 400.0, "by": "RUN other"}]
    ok, notes = ir.compare(BASE, other)
    assert ok
    assert any(n.startswith("new layer") for n in notes) and any(n.startswith("gone layer") for n in notes)
