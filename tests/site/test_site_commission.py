"""The commission command end to end on file streams and a fake ONVIF camera: verdicts, exit codes, report."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fake_onvif import FakeCamera
from site_helpers import make_video, store_dict

from scs.contracts import CameraProfile
from scs.site import blur, blur_people, cli, clock
from scs.site.commission import SCHEMA, Deps, commission, summary
from scs.site.config import StoreConfig

pytestmark = pytest.mark.skipif(
    not (blur.MODEL_PATH.is_file() and blur_people.PERSON_MODEL.is_file()),
    reason="run python -m scs.site fetch-models",
)


class FakeS3:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def put_object(self, Bucket: str, Key: str, Body: bytes) -> None:  # noqa: N803
        self.calls.append(("put", Key))

    def delete_object(self, Bucket: str, Key: str) -> None:  # noqa: N803
        self.calls.append(("delete", Key))


def profile() -> CameraProfile:
    return CameraProfile(
        id="t",
        vendor="t",
        model="t",
        hfov_deg=90,
        main_stream={"width": 320, "height": 180, "fps": 10, "codec": "h264"},
    )


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cam = FakeCamera()
    raw = store_dict(
        tmp_path / "data", privacy={"blur_faces_on_export": True}, retention={"segments_hours": 0.1}
    )
    raw["cameras"][0]["onvif_host"] = cam.host
    cfg = StoreConfig.model_validate(raw)
    for env in ("SZT_CAM01", "SZT_CAM02"):
        monkeypatch.setenv(env, str(make_video(tmp_path / f"{env}.mp4", 4)))
    deps = Deps(
        profile=lambda c, k: profile(),
        discover=lambda: [],
        promtool=None,
        clock=lambda c: {
            "ntp_offset_s": 0.001,
            "ntp_synced": True,
            "camera_drift_s": {"cam01": clock.camera_drift(cam.host)},
        },
        seconds=3,
    )
    yield cfg, deps, tmp_path
    cam.close()


def by_id(rep: dict) -> dict[str, dict]:
    return {c["id"]: c for c in rep["checks"]}


def test_a_healthy_store_passes_every_check_and_writes_a_versioned_report(store) -> None:
    cfg, deps, _ = store
    code, rep, path = commission(cfg, deps)
    checks = by_id(rep)
    assert code == 0 and rep["verdict"] == "pass" and rep["schema"] == SCHEMA, summary(rep, path)
    assert list(checks) == [
        "config",
        "cameras",
        "clock",
        "disk",
        "models",
        "blur",
        "upload",
        "metrics",
        "rules",
    ]
    assert checks["upload"]["status"] == "skip" and "upload.backend is off" in checks["upload"]["detail"]
    assert checks["rules"]["status"] == "skip"
    assert [c["status"] for i, c in checks.items() if i not in ("upload", "rules")] == ["pass"] * 7
    assert path is not None and json.loads(path.read_text())["verdict"] == "pass"
    assert checks["cameras"]["data"]["cameras"][0]["decoded_frames"] >= 15


def test_an_s3_store_puts_and_deletes_a_test_key(store) -> None:
    cfg, deps, _ = store
    cfg = cfg.model_copy(update={"upload": cfg.upload.model_copy(update={"backend": "s3", "target": "bkt"})})
    s3 = FakeS3()
    deps.s3 = lambda c: s3
    rep = commission(cfg, deps)[1]
    assert by_id(rep)["upload"]["status"] == "pass"
    assert [c[0] for c in s3.calls] == ["put", "delete"] and s3.calls[0][1] == s3.calls[1][1]
    assert ".commission/" in s3.calls[0][1]


def test_a_dead_camera_fails_the_run_and_no_secret_is_printed(store, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, deps, _ = store
    monkeypatch.setenv("SZT_CAM02", "rtsp://admin:hunter2@127.0.0.1:1/live")
    code, rep, path = commission(cfg, deps)
    assert code == 1 and by_id(rep)["cameras"]["status"] == "fail"
    assert "hunter2" not in json.dumps(rep) and "hunter2" not in summary(rep, path)


def test_a_missing_secret_fails_the_config_check_by_name_only(store, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, deps, _ = store
    monkeypatch.delenv("SZT_CAM01")
    rep = commission(cfg, deps)[1]
    assert (
        by_id(rep)["config"]["status"] == "fail" and "SZT_CAM01 is not set" in by_id(rep)["config"]["detail"]
    )


def test_a_tampered_model_fails_closed(store, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, deps, _ = store
    monkeypatch.setattr(blur_people, "PERSON_SHA256", "0" * 64)
    code, rep, _ = commission(cfg, deps)
    assert code == 1 and "does not match the pinned" in by_id(rep)["models"]["detail"]


def test_a_blur_that_finds_nothing_fails_the_self_test(store, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, deps, _ = store
    monkeypatch.setattr("scs.site.commission.default_blurrer", lambda c: blur.FaceBlurrer(lambda _: []))
    assert by_id(commission(cfg, deps)[1])["blur"]["status"] == "fail"


def test_stores_that_would_leak_faces_are_refused(store) -> None:
    cfg, deps, _ = store
    off = cfg.model_copy(update={"privacy": cfg.privacy.model_copy(update={"blur_people": "off"})})
    code, rep, path = commission(off, deps)
    assert (
        code == 2
        and rep["verdict"] == "refused"
        and path is None
        and "blur_people is off" in summary(rep, path)
    )


def test_the_cli_maps_verdicts_to_exit_codes(store, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["commission", str(tmp_path / "missing.yaml")]) == 2
    assert "REFUSED" in capsys.readouterr().out


def test_the_alert_rules_are_checked_by_promtool_and_a_rejection_fails(store, tmp_path: Path) -> None:
    cfg, deps, _ = store
    bad = tmp_path / "promtool"
    bad.write_text("#!/bin/sh\necho 'FAILED: bad rule'; exit 1\n")
    bad.chmod(0o755)
    deps.promtool = str(bad)
    rule = by_id(commission(cfg, deps)[1])["rules"]
    assert rule["status"] == "fail" and "bad rule" in rule["detail"]
    if real := shutil.which("promtool"):
        deps.promtool = real
        assert by_id(commission(cfg, deps)[1])["rules"]["status"] == "pass"
