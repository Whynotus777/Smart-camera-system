"""Tests the fleet-preflight alerts section: empty with no snapshot or a clean one, and an active
unreachable-store alert surfaced in JSON and human output without failing a valid config."""

import json

from test_site_fleet_preflight import write

from scs.site import cli
from scs.site.fleet_preflight import fleet_preflight

ALERT = {"store_id": "b", "key": "unreachable", "since": 1000.0}


def paths(tmp_path):
    return {"summary_path": str(tmp_path / "summary.json"), "state_path": str(tmp_path / "state.json")}


def test_no_snapshot_reports_no_alerts(tmp_path):
    rep = fleet_preflight(write(tmp_path, **paths(tmp_path)))
    assert rep["alerts"] == [] and rep["passed"]


def test_a_fresh_clean_snapshot_reports_no_alerts(tmp_path, capsys):
    (tmp_path / "summary.json").write_text(json.dumps({"schema": "scs.fleet_summary/1", "alerts": []}))
    p = write(tmp_path, **paths(tmp_path))
    assert fleet_preflight(p)["alerts"] == []
    assert cli.main(["fleet-preflight", str(p)]) == 0
    assert "alerts               0 active" in capsys.readouterr().out


def test_an_active_unreachable_alert_is_surfaced_and_preflight_still_passes(tmp_path, capsys):
    (tmp_path / "summary.json").write_text(json.dumps({"schema": "scs.fleet_summary/1", "alerts": [ALERT]}))
    p = write(tmp_path, **paths(tmp_path))
    rep = fleet_preflight(p)
    assert rep["alerts"] == [ALERT] and rep["passed"]
    assert cli.main(["fleet-preflight", str(p), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["alerts"] == [ALERT]
    assert cli.main(["fleet-preflight", str(p)]) == 0
    out = capsys.readouterr().out
    assert "alerts               1 active (from summary, age 0s, fresh):" in out
    assert "! b: unreachable still active" in out


def test_alerts_fall_back_to_the_monitor_state_when_the_snapshot_is_absent(tmp_path):
    (tmp_path / "state.json").write_text(
        json.dumps({"since": {"b|unreachable": 1000.0, "fleet-backlog": 900.0}, "alerted": ["b|unreachable"]})
    )
    assert fleet_preflight(write(tmp_path, **paths(tmp_path)))["alerts"] == [ALERT]


def test_an_active_alert_does_not_rescue_an_invalid_config(tmp_path):
    (tmp_path / "summary.json").write_text(json.dumps({"alerts": [ALERT]}))
    rep = fleet_preflight(write(tmp_path, poll_s=0, **paths(tmp_path)))
    assert rep["alerts"] == [ALERT] and not rep["passed"]
