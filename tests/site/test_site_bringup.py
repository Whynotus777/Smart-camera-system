"""orin_bringup.sh --dry-run lists every first-day check, runs the offline ones and writes a report."""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_dry_run_reports_every_check(tmp_path: Path):
    bundle = tmp_path / "bundle"
    subprocess.run([sys.executable, str(REPO / "deploy/store/ci_bundle.py"), str(bundle)], check=True)  # noqa: S603, S607
    env = {k: v for k, v in os.environ.items() if not k.startswith("SCS_CAM")}
    env["SCS_BRINGUP_STATE"] = str(tmp_path / "state")
    proc = subprocess.run([str(REPO / "scripts/orin_bringup.sh"), str(bundle), "--dry-run"], env=env,  # noqa: S603
                          capture_output=True, text=True, timeout=120)
    report = json.loads((tmp_path / "state/bringup.json").read_text())
    assert [c["check"] for c in report["checks"]] == [
        "nvidia-runtime", "torch-cuda", "hevc-decode", "detector-engine", "rtsp", "restore-standby",
        "failover-drill",
    ]
    assert report["dry_run"] is True and proc.returncode == 0 and report["passed"]
    assert next(c for c in report["checks"] if c["check"] == "restore-standby")["result"] == "PASS"


def test_a_missing_bundle_is_a_usage_error():
    proc = subprocess.run([str(REPO / "scripts/orin_bringup.sh")], capture_output=True, text=True)  # noqa: S603
    assert proc.returncode == 2
