"""Deploy files agree with the code: compose roles match the CLI, only live gets the GPU, the env template
covers every Store Zero camera, and the install script parses."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest
import yaml
from site_helpers import REPO, STORE_ZERO

from scs.site.cli import ROLES
from scs.site.config import StoreConfig

DEPLOY = REPO / "deploy" / "store"


def test_compose_runs_every_role_and_only_live_on_the_gpu():
    services = yaml.safe_load((DEPLOY / "compose.yaml").read_text())["services"]
    assert set(services) == set(ROLES)
    for name, svc in services.items():
        assert svc["command"][:2] == ["run", name]
        assert ("deploy" in svc) == (name == "live")


def test_env_template_lists_every_camera_secret():
    keys = set(re.findall(r"^(\w+)=", (DEPLOY / "store.env.example").read_text(), re.M))
    assert keys == {"SCS_STORE"} | {c.rtsp_main_env for c in StoreConfig.load(STORE_ZERO).cameras}


def test_systemd_unit_names_cli_roles():
    unit = (DEPLOY / "scs-site@.service").read_text()
    assert "run %i configs/stores/$SCS_STORE.yaml" in unit and "EnvironmentFile=/etc/scs/store.env" in unit


def test_install_script_parses():
    bash = shutil.which("bash") or pytest.skip("no bash")
    subprocess.run([bash, "-n", str(DEPLOY / "install.sh")], check=True)  # noqa: S603
