"""Tests fleet-status: per-store rows, active alerts and freshness read from the persisted snapshot or state
on disk, with no network, in human and JSON output."""

import json
import os
import time

from test_site_fleet_preflight_age import ALERT, config, snapshot

from scs.site import cli
from scs.site import fleet_status as fs


def full_snapshot(tmp_path, rows, alerts, age_s=0.0):
    snapshot(tmp_path, alerts, age_s)
    snap = json.loads((tmp_path / "summary.json").read_text())
    (tmp_path / "summary.json").write_text(json.dumps(snap | {"stores": rows}))


OK = {"store_id": "a", "state": "ok", "open": 3}
DOWN = {"store_id": "b", "state": "unreachable", "open": None}


def test_fresh_clean_snapshot_lists_stores_and_exits_0(tmp_path, capsys):
    full_snapshot(tmp_path, [OK, DOWN | {"state": "ok", "open": 1}], [])
    p = str(config(tmp_path))
    assert cli.main(["fleet-status", p]) == 0
    out = capsys.readouterr().out
    assert "snapshot: from summary, age " in out and "fresh" in out
    assert "a                ok           open 3" in out and "active alerts: 0" in out


def test_unreachable_store_with_active_alert_is_shown_and_exits_1(tmp_path, capsys):
    full_snapshot(tmp_path, [OK, DOWN], [ALERT])
    p = str(config(tmp_path))
    assert cli.main(["fleet-status", p, "--json"]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["schema"] == fs.SCHEMA and rep["unreachable"] == ["b"] and rep["alerts"] == [ALERT]
    assert cli.main(["fleet-status", p]) == 1
    out = capsys.readouterr().out
    assert "b                unreachable  open -" in out and "! b: unreachable" in out


def test_stale_snapshot_is_flagged_and_exits_1(tmp_path, capsys):
    full_snapshot(tmp_path, [OK], [], age_s=600)
    assert cli.main(["fleet-status", str(config(tmp_path)), "--json"]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["snapshot_stale"] is True and rep["snapshot_age_s"] >= 599


def test_state_only_reports_alerts_without_store_rows(tmp_path, capsys):
    st = tmp_path / "state.json"
    st.write_text(json.dumps({"since": {"b|unreachable": 1.0}, "alerted": ["b|unreachable"]}))
    os.utime(st, (time.time(), time.time()))
    assert cli.main(["fleet-status", str(config(tmp_path))]) == 1
    out = capsys.readouterr().out
    assert "from state" in out and "no store rows" in out and "! b: unreachable" in out


def test_nothing_persisted_and_unreadable_config(tmp_path, capsys):
    assert cli.main(["fleet-status", str(config(tmp_path))]) == 1
    assert "snapshot: none persisted" in capsys.readouterr().out
    assert cli.main(["fleet-status", str(tmp_path / "missing.yaml"), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"].startswith("cannot read config")


def down_with_alert(tmp_path):
    full_snapshot(tmp_path, [OK, DOWN], [ALERT])
    return str(config(tmp_path))


def test_store_filter_on_a_healthy_store_exits_0(tmp_path, capsys):
    full_snapshot(tmp_path, [OK], [])
    assert cli.main(["fleet-status", str(config(tmp_path)), "--store", "a"]) == 0
    assert "a                ok" in capsys.readouterr().out


def test_store_filter_on_a_down_store_with_alert_exits_1(tmp_path, capsys):
    p = down_with_alert(tmp_path)
    assert cli.main(["fleet-status", p, "--store", "b", "--json"]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["store"] == "b" and [s["store_id"] for s in rep["stores"]] == ["b"]
    assert rep["unreachable"] == ["b"] and rep["alerts"] == [ALERT]


def test_store_filter_on_a_healthy_sibling_exits_0_while_another_store_alerts(tmp_path, capsys):
    p = down_with_alert(tmp_path)
    assert cli.main(["fleet-status", p]) == 1  # whole fleet sees b's alert
    capsys.readouterr()
    assert cli.main(["fleet-status", p, "--store", "a", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert (
        [s["store_id"] for s in rep["stores"]] == ["a"] and rep["alerts"] == [] and rep["unreachable"] == []
    )
    assert cli.main(["fleet-status", p, "--store", "a"]) == 0
    assert "b " not in capsys.readouterr().out


def test_unknown_store_filter_exits_2(tmp_path, capsys):
    full_snapshot(tmp_path, [OK], [])
    assert cli.main(["fleet-status", str(config(tmp_path)), "--store", "nope"]) == 2
    assert "unknown store nope" in capsys.readouterr().out
