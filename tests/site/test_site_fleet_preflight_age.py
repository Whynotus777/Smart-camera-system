"""Tests fleet-preflight reporting where persisted alerts came from and how old they are, fresh or stale,
without blocking preflight, and the installer's dry run showing that before enabling units."""

import json
import os
import time

from test_site_fleet_install import install
from test_site_fleet_preflight import write

from scs.site import cli
from scs.site.fleet_preflight import fleet_preflight

ALERT = {"store_id": "b", "key": "unreachable", "since": 1000.0}


def config(tmp_path, **kw):
    paths = {"summary_path": str(tmp_path / "summary.json"), "state_path": str(tmp_path / "state.json")}
    return write(tmp_path, poll_s=30, **paths, **kw)


def snapshot(tmp_path, alerts, age_s=0.0):
    at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - age_s))
    (tmp_path / "summary.json").write_text(
        json.dumps({"schema": "scs.fleet_summary/1", "at": at, "alerts": alerts})
    )


def test_no_persisted_file_reports_source_none_and_null_age(tmp_path, capsys):
    p = config(tmp_path)
    rep = fleet_preflight(p)
    assert (rep["alerts"], rep["alerts_source"], rep["snapshot_age_s"], rep["snapshot_stale"]) == (
        [],
        "none",
        None,
        None,
    )
    assert cli.main(["fleet-preflight", str(p)]) == 0
    assert "0 active (from none: no persisted snapshot or state)" in capsys.readouterr().out


def test_a_fresh_snapshot_alert_reports_summary_fresh(tmp_path, capsys):
    snapshot(tmp_path, [ALERT], age_s=5)
    p = config(tmp_path)
    rep = fleet_preflight(p)
    assert rep["alerts"] == [ALERT] and rep["alerts_source"] == "summary" and rep["passed"]
    assert 4 <= rep["snapshot_age_s"] <= 8 and rep["snapshot_stale"] is False
    assert cli.main(["fleet-preflight", str(p), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["alerts_source"] == "summary"
    cli.main(["fleet-preflight", str(p)])
    assert "1 active (from summary, age " in capsys.readouterr().out


def test_a_stale_snapshot_alert_is_flagged_stale_and_does_not_block(tmp_path, capsys):
    snapshot(tmp_path, [ALERT], age_s=600)  # older than 2 * poll_s (60 s)
    p = config(tmp_path)
    rep = fleet_preflight(p)
    assert rep["snapshot_stale"] is True and rep["snapshot_age_s"] >= 599 and rep["passed"]
    assert cli.main(["fleet-preflight", str(p)]) == 0
    assert "stale):" in capsys.readouterr().out


def test_state_fallback_uses_the_state_file_age(tmp_path):
    st = tmp_path / "state.json"
    st.write_text(json.dumps({"since": {"b|unreachable": 1000.0}, "alerted": ["b|unreachable"]}))
    os.utime(st, (time.time() - 940, time.time() - 940))
    rep = fleet_preflight(config(tmp_path))
    assert rep["alerts"] == [ALERT] and rep["alerts_source"] == "state"
    assert 939 <= rep["snapshot_age_s"] <= 942 and rep["snapshot_stale"] is True and rep["passed"]


def test_install_dry_run_shows_stale_persisted_state_before_enable(tmp_path):
    cfg = config(tmp_path)
    st = tmp_path / "state.json"
    st.write_text(json.dumps({"since": {"b|unreachable": 1000.0}, "alerted": ["b|unreachable"]}))
    old = time.time() - 940
    os.utime(st, (old, old))
    r = install(tmp_path, "--dry-run", "--config", str(cfg))
    assert r.returncode == 0, r.stderr
    line = "(from state, age 940s, stale):"
    assert line in r.stdout and r.stdout.index(line) < r.stdout.index("enable --now")
    assert "! b: unreachable still active" in r.stdout
