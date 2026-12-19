"""Tests that the pose benchmark makes one batched backend call per _wrists, falls back to ONNX
only when the configured backend cannot load, and reports the backend it used."""

import json

import numpy as np
import pytest

from scs.site.config import StoreConfig
from scs.site.pose_bench import STORE_ZERO, budget, choose_backend, main, measure, rig


class CountingBackend:
    model_id = "counting@test"
    input_wh = (192, 256)
    max_batch = 16

    def __init__(self) -> None:
        self.calls: list[int] = []

    def infer(self, crops) -> np.ndarray:
        self.calls.append(len(crops))
        return np.full((len(crops), 17, 3), 0.5)


def test_one_batched_backend_call_covers_every_camera():
    cfg = StoreConfig.load(STORE_ZERO)
    be = CountingBackend()
    svc, items = rig(cfg, be, cameras=4, people=2, size=(640, 360))
    out = measure(svc, items, iters=5, warmup=1)
    assert set(be.calls) == {8}  # four cameras x two people, one call per _wrists
    assert len(be.calls) == 6 and out["p50_ms"] <= out["p99_ms"] and out["iters"] == 5


def test_auto_falls_back_to_onnx_only_when_the_configured_backend_cannot_load(monkeypatch):
    cfg = StoreConfig.load(STORE_ZERO)
    monkeypatch.setattr("scs.site.pose_bench.RTMPoseOnnx", lambda: "onnx-stub")
    missing = cfg.model_copy(
        update={"inference": cfg.inference.model_copy(update={"pose_backend": "no.such:Mod"})}
    )
    be, label = choose_backend(missing, "auto")
    assert be == "onnx-stub" and "no.such:Mod unavailable" in label
    with pytest.raises(ImportError):
        choose_backend(missing, "no.such:Mod")


def test_cli_prints_and_writes_the_backend_it_used(tmp_path, capsys):
    out = tmp_path / "pose.json"
    assert main(["--backend", "reference", "--cameras", "2", "--iters", "2", "--out", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out.removeprefix("pose_bench "))
    assert printed == json.loads(out.read_text())
    assert printed["backend"] == "reference" and printed["runtime"] == "numpy-reference"
    assert printed["reference_only"] is True and printed["cameras"] == 2


def test_budget_is_cameras_times_people_times_fps_times_ms_per_crop_against_a_share_of_each_second():
    ok = budget(12, 2, 10, 1.0, 0.3)
    assert ok["need_ms_per_s"] == 240.0 and ok["allowed_ms_per_s"] == 300.0 and ok["within"]
    assert not budget(12, 2, 10, 1.5, 0.3)["within"], "360 ms of pose time per second does not fit in 300"
    assert budget(12, 2, 10, 40.0, 0.3)["need_ms_per_s"] == 9600.0, "CPU ONNX at about 40 ms per crop"


def test_cli_reports_ms_per_crop_and_the_budget_but_only_a_tensorrt_run_can_fail_it(tmp_path, capsys):
    argv = ["--backend", "reference", "--cameras", "2", "--people", "2", "--iters", "2", "--share", "1e-9"]
    assert main(argv) == 0, "a CPU reference run reports the budget and never fails the check"
    printed = json.loads(capsys.readouterr().out.removeprefix("pose_bench "))
    assert (
        printed["p50_ms_per_crop"] == round(printed["p50_ms"] / 4, 2) and printed["budget"]["within"] is False
    )
