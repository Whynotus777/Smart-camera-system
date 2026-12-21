"""Tests fleet-preflight reporting persisted privacy breaches (stores with privacy_ok False in the snapshot)
as additive privacy_breach list, and --fail-on-alerts exiting 1 on a breach even when no alert is listed."""

import json

import pytest
from test_site_fleet_preflight_age import config, snapshot

from scs.site import cli
from scs.site.fleet_preflight import fleet_preflight

ROWS = [
    {"store_id": "a", "state": "ok", "open": 3, "privacy_ok": True},
    {"store_id": "b", "state": "ok", "open": 2, "privacy_ok": False},
]


def with_rows(tmp_path, rows):
    snapshot(tmp_path, [], 0.0)
    snap = json.loads((tmp_path / "summary.json").read_text())
    (tmp_path / "summary.json").write_text(json.dumps(snap | {"stores": rows}))
    return str(config(tmp_path))


def test_breach_is_listed_in_json_and_human_output_without_failing_by_default(tmp_path, capsys):
    p = with_rows(tmp_path, ROWS)
    assert fleet_preflight(p)["privacy_breach"] == ["b"]
    assert cli.main(["fleet-preflight", p, "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["privacy_breach"] == ["b"] and rep["alerts"] == [] and rep["passed"] is True
    assert cli.main(["fleet-preflight", p]) == 0
    assert "privacy              breach: b" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_fail_on_alerts_exits_1_on_a_breach_with_no_alert_listed(tmp_path, extra):
    assert cli.main(["fleet-preflight", with_rows(tmp_path, ROWS), "--fail-on-alerts", *extra]) == 1


def test_clean_missing_and_partial_snapshots_report_no_breach(tmp_path, capsys):
    p = with_rows(tmp_path, [ROWS[0], {"store_id": "b", "state": "older"}])  # older row lacks privacy_ok
    assert cli.main(["fleet-preflight", p, "--fail-on-alerts", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["privacy_breach"] == []
    (tmp_path / "summary.json").unlink()
    assert cli.main(["fleet-preflight", p, "--fail-on-alerts"]) == 0
    assert "breach" not in capsys.readouterr().out


def test_unreadable_config_json_still_has_privacy_breach(tmp_path):
    assert fleet_preflight(tmp_path / "missing.yaml")["privacy_breach"] == []
