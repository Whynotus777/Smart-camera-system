"""Tests opt-in STRICT_ALERTS=1 for the fleet installer: dry run stops before enabling units on persisted
alerts (fresh or stale), passes when clean, and default mode still only warns."""

import json
import os
import time

import pytest
from test_site_fleet_fail_on_alerts import config
from test_site_fleet_install import install


def age(tmp_path, seconds):
    st = tmp_path / "state.json"
    os.utime(st, (time.time() - seconds, time.time() - seconds))


def test_strict_dry_run_exits_0_when_clean(tmp_path):
    r = install(tmp_path, "--dry-run", "--config", str(config(tmp_path, active=False)), STRICT_ALERTS="1")
    assert r.returncode == 0, r.stderr
    assert "enable --now" in r.stdout and "STRICT_ALERTS" not in r.stderr


@pytest.mark.parametrize("age_s", [0, 1200])
def test_strict_dry_run_exits_1_before_enable_on_persisted_alerts(tmp_path, age_s):
    cfg = config(tmp_path, active=True)
    age(tmp_path, age_s)
    r = install(tmp_path, "--dry-run", "--config", str(cfg), STRICT_ALERTS="1")
    assert r.returncode == 1
    assert "! b: unreachable still active" in r.stdout
    assert "STRICT_ALERTS=1: persisted active fleet alerts" in r.stderr
    assert "enable --now" not in r.stdout and not (tmp_path / "units").exists()


@pytest.mark.parametrize("env", [{}, {"STRICT_ALERTS": "0"}])
def test_default_dry_run_still_warns_and_exits_0_with_persisted_alerts(tmp_path, env):
    r = install(tmp_path, "--dry-run", "--config", str(config(tmp_path, active=True)), **env)
    assert r.returncode == 0, r.stderr
    assert "WARNING: 1 active fleet alert(s) persisted" in r.stdout and "enable --now" in r.stdout


def test_strict_dry_run_still_reports_an_invalid_config_as_preflight_failure(tmp_path):
    cfg = config(tmp_path, active=True)
    cfg.write_text(cfg.read_text().replace("poll_s: 30", "poll_s: 0"))
    r = install(tmp_path, "--dry-run", "--config", str(cfg), STRICT_ALERTS="1")
    assert r.returncode == 1 and "fleet-preflight failed" in r.stderr


def test_an_unknown_strict_alerts_value_is_rejected(tmp_path):
    r = install(tmp_path, "--dry-run", "--config", str(config(tmp_path, active=False)), STRICT_ALERTS="yes")
    assert r.returncode == 1 and "STRICT_ALERTS must be 0 or 1" in r.stderr
    assert json.loads((tmp_path / "state.json").read_text())["alerted"] == []
