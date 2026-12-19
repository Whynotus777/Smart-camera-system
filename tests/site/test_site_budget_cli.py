"""GPU budget numbers for Store Zero and the CLI entry points that installers run."""

from __future__ import annotations

from pathlib import Path

import pytest
from site_helpers import STORE_ZERO

from scs.site import blur
from scs.site.budget import estimate
from scs.site.cli import main
from scs.site.config import StoreConfig


def test_store_zero_fits_a_4090_and_a_4070():
    cfg = StoreConfig.load(STORE_ZERO)
    b90, b70 = estimate(cfg, "rtx4090"), estimate(cfg, "rtx4070")
    assert (b90.analytics_cameras, b90.pose_cameras) == (12, 11)
    assert b90.nvdec_pct == b70.nvdec_pct == pytest.approx(43.9, abs=0.1)  # one Ada NVDEC, 12 x 4K15 H.265
    assert b90.compute_pct < 30 < b70.compute_pct < 60 and b70.vram_gb < 12
    assert b90.verdict == b70.verdict == "ok"
    assert b90.disk_tb_for_retention == pytest.approx(2.39, abs=0.01)  # 72 h of 12 x 6 Mbps


def test_more_load_flips_the_verdict():
    cfg = StoreConfig.load(STORE_ZERO)
    heavy = cfg.model_copy(update={"inference": cfg.inference.model_copy(update={"detect_fps": 15,
                                                                                  "people_per_camera": 6})})
    assert estimate(heavy, "rtx4070").verdict == "over" and estimate(heavy, "rtx4090").verdict != "over"


def test_cli_validate_budget_and_errors(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
                                         tmp_path: Path):
    cfg = StoreConfig.load(STORE_ZERO)
    for c in cfg.cameras:
        monkeypatch.delenv(c.rtsp_main_env, raising=False)
    model = tmp_path / "yunet.onnx"
    model.write_bytes(b"x")
    monkeypatch.setattr(blur, "MODEL_PATH", model)  # validate also checks the blur model is installed
    assert main(["validate", str(STORE_ZERO)]) == 1
    for c in cfg.cameras:
        monkeypatch.setenv(c.rtsp_main_env, "rtsp://cam")
    assert main(["validate", str(STORE_ZERO)]) == 0
    assert main(["budget", str(STORE_ZERO), "--gpu", "rtx4070"]) == 0
    out = capsys.readouterr().out
    assert "store-zero: 12 cameras (11 with pose)" in out and "RTX 4070" in out
    with pytest.raises(SystemExit):
        main(["run", "nope", str(STORE_ZERO)])


def test_recommended_boxes_reproduce_the_edge_hardware_report():
    """(decode %, GPU %) at 10 fps for the 12-camera plan, as tabulated in store-zero-edge-hardware.md."""
    from scs.site.budget import estimate

    cfg = StoreConfig.load(STORE_ZERO)
    at10 = {"rtx2000ada": (44, 127), "rtx_a2000": (44, 99), "rtx4000sff": (22, 101), "rtx5060ti": (44, 63),
            "orin_nano": (216, 277), "orin_nx": (136, 277), "agx_orin": (115, 139), "thor": (30, 104)}
    for key, (decode, gpu) in at10.items():
        b = estimate(cfg, key)
        assert (b.nvdec_pct, b.compute_pct) == (pytest.approx(decode, abs=1), pytest.approx(gpu, abs=1)), key
    at5 = cfg.model_copy(update={"inference": cfg.inference.model_copy(update={"detect_fps": 5})})
    assert estimate(at5, "rtx2000ada").compute_pct == pytest.approx(63, abs=1)

