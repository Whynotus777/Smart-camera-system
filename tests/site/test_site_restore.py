"""deploy/store/restore.sh against stub commands: it takes a bundle to a started primary or standby, a second
run changes nothing and reinstalls nothing, a dry run touches nothing, and bad bundles are refused."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from site_helpers import REPO, STORE_ZERO

from scs.site.config import StoreConfig

SCRIPT = REPO / "deploy" / "store" / "restore.sh"
STUBS = {  # command -> what it does; every call is appended to $STUB_LOG
    "docker": '[ "$1 $2" = "image inspect" ] && exit $([ -f "$STUB_STATE/image" ] && echo 0 || echo 1)\n'
              'case " $* " in *" build "*|*" load "*) touch "$STUB_STATE/image";; esac',
    "id": '[ -f "$STUB_STATE/user" ]',
    "useradd": 'touch "$STUB_STATE/user"',
    "curl": "printf 200",
    "apt-get": "touch \"$STUB_STATE/apt\"",
    "chronyd": "", "chown": "", "systemctl": "", "nvidia-smi": "", "sleep": "",
}


@pytest.fixture
def box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    for name, body in STUBS.items():
        f = bin_dir / name
        f.write_text(f'#!/bin/bash\necho "{name} $*" >> "$STUB_LOG"\n{body}\n')
        f.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    for k, v in {"STUB_LOG": tmp_path / "calls.log", "STUB_STATE": state, "SCS_ROOT": tmp_path / "root",
                 "SCS_CONFIG_DIR": tmp_path / "configs"}.items():
        monkeypatch.setenv(k, str(v))
    return tmp_path


def bundle(root: Path, standby_yaml: bool = False) -> Path:
    b = root / "bundle"
    b.mkdir(exist_ok=True)
    shutil.copy(STORE_ZERO, b / "store.yaml")
    cams = [c.rtsp_main_env for c in StoreConfig.load(STORE_ZERO).cameras]
    lines = ["SCS_STORE=store-zero", *(f"{c}=https://cam.invalid/{c}" for c in cams)]
    (b / "store.env").write_text("\n".join(lines) + "\n")
    if standby_yaml:
        shutil.copy(STORE_ZERO.with_name("store-zero-standby.yaml"), b / "standby.yaml")
    return b


def restore(*args: str | Path) -> subprocess.CompletedProcess[str]:
    cmd = ["bash", str(SCRIPT), *map(str, args)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60)  # noqa: S603


def calls(box: Path) -> list[str]:
    log = box / "calls.log"
    return log.read_text().splitlines() if log.exists() else []


def test_a_bundle_becomes_a_started_primary_and_a_rerun_changes_nothing(box: Path):
    r = restore(bundle(box))
    assert r.returncode == 0, r.stderr
    assert "live as store-zero in" in r.stdout and "healthz 200" in r.stdout
    env = box / "root/etc/scs/store.env"
    assert oct(env.stat().st_mode & 0o777) == "0o600" and "SCS_STORE=store-zero\n" in env.read_text()
    assert StoreConfig.load(box / "configs/store-zero.yaml").site_id == "store-zero"
    first = calls(box)
    assert any(c.endswith(" build") for c in first) and any(" up -d" in c for c in first)
    assert not any("--profile standby" in c for c in first)
    (box / "calls.log").unlink()
    again = restore(bundle(box))
    assert again.returncode == 0 and again.stdout.count("unchanged:") == 2
    second = calls(box)
    assert not any(w in " ".join(second) for w in (" build", "useradd", "apt-get", "docker load"))
    assert any(" up -d" in c for c in second)  # compose up itself is idempotent: it is always run


def test_a_standby_gets_an_extending_config_and_only_the_standby_services(box: Path):
    r = restore(bundle(box), "--standby", "--peer", "http://store-zero:8780")
    assert r.returncode == 0, r.stderr
    cfg = StoreConfig.load(box / "configs/store-zero-standby.yaml")  # extends the primary's copied beside it
    assert cfg.ha.mode == "standby" and cfg.ha.peer_url == "http://store-zero:8780"
    assert "SCS_STORE=store-zero-standby\n" in (box / "root/etc/scs/store.env").read_text()
    up = [c for c in calls(box) if " up -d" in c]
    assert len(up) == 1 and up[0].endswith("--profile standby up -d standby status")
    assert any("validate configs/stores/store-zero-standby.yaml" in c for c in calls(box))
    assert restore(bundle(box, standby_yaml=True), "--standby").returncode == 0  # the bundle's standby.yaml


def test_a_saved_image_is_loaded_instead_of_built_and_a_tarball_bundle_works(box: Path):
    b = bundle(box)
    (b / "scs-site.tar").write_bytes(b"image")
    tarball = box / "bundle.tar.gz"
    subprocess.run(["tar", "-czf", str(tarball), "-C", str(b), "."], check=True)  # noqa: S603, S607
    assert restore(tarball).returncode == 0
    log = calls(box)
    assert any(" load -i " in c for c in log) and not any(c.endswith(" build") for c in log)


def test_dry_run_prints_the_plan_and_changes_nothing(box: Path):
    r = restore(bundle(box), "--standby", "--peer", "http://store-zero:8780", "--dry-run")
    assert r.returncode == 0 and "dry run: nothing was changed" in r.stdout and "+ docker compose" in r.stdout
    assert not (box / "root").exists() and not (box / "configs").exists()
    assert {c.split()[0] for c in calls(box)} <= {"id", "chronyd"}  # only read-only lookups ran


@pytest.mark.parametrize("what", ["placeholder", "no_env", "standby_without_peer", "ha_in_primary_config"])
def test_bad_bundles_are_refused_before_anything_is_installed(box: Path, what: str):
    b, args = bundle(box), []
    if what == "placeholder":
        (b / "store.env").write_text("SCS_CAM01_RTSP_MAIN=CHANGE_ME\n")
    elif what == "no_env":
        (b / "store.env").unlink()
    elif what == "standby_without_peer":
        args = ["--standby"]
    else:
        (b / "store.yaml").write_text((b / "store.yaml").read_text() + "ha: {mode: standby}\n")
        args = ["--standby", "--peer", "http://p:8780"]
    r = restore(b, *args)
    assert r.returncode == 1 and r.stderr.startswith("ERROR:")
    assert not (box / "root").exists() and calls(box) == []
