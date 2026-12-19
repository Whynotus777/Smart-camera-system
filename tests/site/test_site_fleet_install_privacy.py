"""Tests fleet install.sh with a persisted privacy breach and no alert: default dry run warns and continues,
STRICT_ALERTS=1 dry run aborts before enable --now."""

import json
import time

from test_site_fleet_install import install
from test_site_fleet_preflight_age import config


def breach_config(tmp_path):
    at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rows = [{"store_id": "a", "state": "ok", "privacy_ok": True}, {"store_id": "b", "privacy_ok": False}]
    snap = {"schema": "scs.fleet_summary/1", "at": at, "alerts": [], "stores": rows}
    (tmp_path / "summary.json").write_text(json.dumps(snap))
    return str(config(tmp_path))


def test_default_dry_run_warns_about_a_privacy_breach_and_continues(tmp_path):
    r = install(tmp_path, "--dry-run", "--config", breach_config(tmp_path))
    assert r.returncode == 0, r.stderr
    warn = "==> WARNING: privacy breach persisted for store(s) b; continuing install"
    assert warn in r.stdout and "WARNING: 1 active" not in r.stdout
    assert r.stdout.index(warn) < r.stdout.index("enable --now")


def test_strict_dry_run_aborts_before_enable_on_a_privacy_breach(tmp_path):
    r = install(tmp_path, "--dry-run", "--config", breach_config(tmp_path), STRICT_ALERTS="1")
    assert r.returncode == 1
    assert "privacy              breach: b" in r.stdout
    assert "STRICT_ALERTS=1: persisted active fleet alerts or privacy breach" in r.stderr
    assert "enable --now" not in r.stdout and not (tmp_path / "units").exists()
