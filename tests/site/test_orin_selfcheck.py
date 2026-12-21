"""Tests orin_selfcheck.sh pose-bench: pass, fail or skip on the fleet budget, with a CPU stand-in engine."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def selfcheck(tmp_path: Path, backend: str, ms_per_crop: str = "0") -> tuple[int, dict[str, str]]:
    out = tmp_path / "report.json"
    env = {
        **os.environ,
        "SCS_PYTHON": sys.executable,
        "SCS_MODELS_DIR": str(tmp_path / "models"),
        "SCS_POSE_BACKEND": backend,
        "SCS_FAKE_MS_PER_CROP": ms_per_crop,
        "SCS_FLEET_CAMERAS": "1",  # the rig costs about 10 ms a crop: a 30 ms ceiling
        "SCS_FLEET_PEOPLE": "1",
        "PYTHONPATH": os.pathsep.join(
            [str(REPO / "src"), str(REPO / "tests" / "site"), os.environ.get("PYTHONPATH", "")]
        ),
    }
    run = subprocess.run(  # noqa: S603
        ["/usr/bin/env", "bash", str(REPO / "scripts" / "orin_selfcheck.sh"), "--host", "--out", str(out)],
        env=env,
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    checks = {c["check"]: c["result"] for c in json.loads(out.read_text())["checks"]}
    return run.returncode, checks


def test_an_engine_within_the_fleet_budget_passes_the_pose_bench_step(tmp_path):
    _, checks = selfcheck(tmp_path, "fake_trt_pose:FakeEngine")
    assert checks["pose-bench"] == "PASS"


def test_an_engine_over_the_fleet_budget_fails_it_and_the_whole_check(tmp_path):
    code, checks = selfcheck(tmp_path, "fake_trt_pose:FakeEngine", "40")
    assert checks["pose-bench"] == "FAIL" and code == 1


def test_a_cpu_reference_run_is_skipped_not_passed(tmp_path):
    _, checks = selfcheck(tmp_path, "reference")
    assert checks["pose-bench"] == "SKIP"


@pytest.mark.parametrize("step", ["tensorrt-real"])
def test_without_tensorrt_the_real_driver_check_fails_closed(tmp_path, step):
    _, checks = selfcheck(tmp_path, "reference")
    assert checks[step] == "FAIL"
