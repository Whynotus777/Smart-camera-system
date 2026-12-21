"""Tests that the fleet installer's dry run surfaces persisted active alerts before enabling units, without
blocking a valid install, and still fails on an invalid config."""

import json

from test_site_fleet_install import fleet_config, install

WARNING = "active fleet alert(s) persisted"


def with_paths(tmp_path):
    cfg = fleet_config(tmp_path)
    cfg.write_text(cfg.read_text() + f"summary_path: {tmp_path}/summary.json\n")
    return cfg


def before_enable(out, needle):
    return needle in out and out.index(needle) < out.index("enable --now")


def test_dry_run_without_persisted_alerts_prints_none_and_passes(tmp_path):
    r = install(tmp_path, "--dry-run", "--config", str(with_paths(tmp_path)))
    assert r.returncode == 0, r.stderr
    assert "alerts               0 active" in r.stdout and WARNING not in r.stdout


def test_dry_run_surfaces_an_alert_persisted_in_the_state_file(tmp_path):
    (tmp_path / "state.json").write_text(
        json.dumps({"since": {"b|unreachable": 1.0}, "alerted": ["b|unreachable"]})
    )
    r = install(tmp_path, "--dry-run", "--config", str(with_paths(tmp_path)))
    assert r.returncode == 0, r.stderr
    assert before_enable(r.stdout, "! b: unreachable still active")
    assert before_enable(r.stdout, "WARNING: 1 " + WARNING)
    assert not (tmp_path / "units").exists()


def test_dry_run_surfaces_alerts_persisted_in_the_snapshot(tmp_path):
    alerts = [
        {"store_id": "b", "key": "unreachable", "since": 1.0},
        {"store_id": "c", "key": "disk", "since": 1.0},
    ]
    (tmp_path / "summary.json").write_text(json.dumps({"schema": "scs.fleet_summary/1", "alerts": alerts}))
    r = install(tmp_path, "--dry-run", "--config", str(with_paths(tmp_path)))
    assert r.returncode == 0, r.stderr
    assert before_enable(r.stdout, "! c: disk still active") and "WARNING: 2 " + WARNING in r.stdout


def test_dry_run_still_fails_on_an_invalid_config_with_persisted_alerts(tmp_path):
    (tmp_path / "state.json").write_text(json.dumps({"since": {}, "alerted": ["b|unreachable"]}))
    bad = fleet_config(tmp_path, "ftp://a")
    r = install(tmp_path, "--dry-run", "--config", str(bad))
    assert r.returncode == 1 and "fleet-preflight failed" in r.stderr
    assert "! b: unreachable still active" in r.stdout and "enable --now" not in r.stdout
