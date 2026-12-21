"""Tests opt-in fleet-preflight --fail-on-alerts (exit 1 only with active persisted alerts) and the installer
dry-run warning naming the alert source and fresh/stale status before enabling units."""

import json
import os
import time

import pytest
from test_site_fleet_install import install
from test_site_fleet_preflight import write

from scs.site import cli


def config(tmp_path, active):
    st = tmp_path / "state.json"
    st.write_text(
        json.dumps({"since": {"b|unreachable": 1.0}, "alerted": ["b|unreachable"] if active else []})
    )
    paths = {"summary_path": str(tmp_path / "summary.json"), "state_path": str(st)}
    return write(tmp_path, poll_s=30, **paths)


def test_fail_on_alerts_exits_0_when_clean_in_human_and_json(tmp_path):
    p = str(config(tmp_path, active=False))
    assert cli.main(["fleet-preflight", p, "--fail-on-alerts"]) == 0
    assert cli.main(["fleet-preflight", p, "--fail-on-alerts", "--json"]) == 0


@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_fail_on_alerts_exits_1_with_an_active_persisted_alert(tmp_path, extra):
    p = str(config(tmp_path, active=True))
    assert cli.main(["fleet-preflight", p, "--fail-on-alerts", *extra]) == 1


def test_default_mode_still_exits_0_with_active_alerts(tmp_path):
    p = str(config(tmp_path, active=True))
    assert cli.main(["fleet-preflight", p]) == 0
    assert cli.main(["fleet-preflight", p, "--json"]) == 0


def test_fail_on_alerts_still_fails_an_invalid_config_when_clean(tmp_path):
    config(tmp_path, active=False)
    p = write(tmp_path, poll_s=0, state_path=str(tmp_path / "state.json"))
    assert cli.main(["fleet-preflight", str(p), "--fail-on-alerts"]) == 1


@pytest.mark.parametrize(("age_s", "fresh"), [(0, "fresh"), (1200, "stale")])
def test_install_dry_run_warning_names_source_and_freshness_before_enable(tmp_path, age_s, fresh):
    cfg = config(tmp_path, active=True)
    st = tmp_path / "state.json"
    os.utime(st, (time.time() - age_s, time.time() - age_s))
    r = install(tmp_path, "--dry-run", "--config", str(cfg))
    assert r.returncode == 0, r.stderr
    warn = next(line for line in r.stdout.splitlines() if line.startswith("==> WARNING:"))
    assert warn.startswith("==> WARNING: 1 active fleet alert(s) persisted (from state, age ")
    assert warn.endswith(f"s, {fresh}); continuing install")
    assert r.stdout.index(warn) < r.stdout.index("enable --now")
