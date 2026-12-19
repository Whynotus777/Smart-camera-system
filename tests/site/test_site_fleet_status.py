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


FULL_A = {
    "store_id": "a",
    "state": "warn",
    "open": 12,
    "cap_share": 0.8,
    "oldest_open_age_s": 90000.0,
    "privacy_ok": True,
}
BREACH_B = {
    "store_id": "b",
    "state": "ok",
    "open": 2,
    "cap_share": 0.25,
    "oldest_open_age_s": 3600.0,
    "privacy_ok": False,
}


def test_queue_and_privacy_figures_in_json_and_human_output(tmp_path, capsys):
    full_snapshot(tmp_path, [FULL_A, BREACH_B], [])
    p = str(config(tmp_path))
    assert cli.main(["fleet-status", p, "--json"]) == 1  # b has privacy_ok False
    rows = {s["store_id"]: s for s in json.loads(capsys.readouterr().out)["stores"]}
    assert rows["a"] == FULL_A and rows["b"] == BREACH_B
    assert rows["a"]["open"] == 12  # existing keys unchanged
    cli.main(["fleet-status", p])
    out = capsys.readouterr().out
    assert "a                warn         open 12  fullest cap 80%  oldest 1.0d  privacy ok" in out
    assert "b                ok           open 2  fullest cap 25%  oldest 1.0h  privacy BREACH" in out


def test_store_filter_keeps_that_stores_figures(tmp_path, capsys):
    full_snapshot(tmp_path, [FULL_A, BREACH_B], [])
    p = str(config(tmp_path))
    assert cli.main(["fleet-status", p, "--store", "b", "--json"]) == 1  # b has privacy_ok False
    rep = json.loads(capsys.readouterr().out)
    assert rep["stores"] == [BREACH_B]
    cli.main(["fleet-status", p, "--store", "a"])
    out = capsys.readouterr().out
    assert "fullest cap 80%" in out and "privacy BREACH" not in out


def test_unreachable_and_partial_snapshot_rows_show_dashes_without_crashing(tmp_path, capsys):
    partial = {"store_id": "a", "state": "older", "open": None}  # older snapshot without the optional keys
    unreachable = {
        "store_id": "b",
        "state": "unreachable",
        "open": None,
        "cap_share": None,
        "oldest_open_age_s": None,
        "privacy_ok": None,
    }
    full_snapshot(tmp_path, [partial, unreachable], [])
    p = str(config(tmp_path))
    assert cli.main(["fleet-status", p, "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["stores"]
    assert all(r["cap_share"] is None and r["privacy_ok"] is None for r in rows)
    cli.main(["fleet-status", p])
    out = capsys.readouterr().out
    assert out.count("fullest cap -  oldest -  privacy unknown") == 2
    assert cli.main(["fleet-status", p, "--store", "b"]) == 1  # unreachable store, figures still render


def breach_snapshot(tmp_path):
    full_snapshot(tmp_path, [FULL_A, BREACH_B], [])  # no alert listed yet for the breach
    return str(config(tmp_path))


def test_privacy_breach_without_alert_exits_1_fleet_wide_and_for_that_store(tmp_path, capsys):
    p = breach_snapshot(tmp_path)
    assert cli.main(["fleet-status", p, "--json"]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["alerts"] == [] and rep["privacy_breach"] == ["b"]
    assert cli.main(["fleet-status", p]) == 1
    assert "privacy breach: b (exit 1)" in capsys.readouterr().out
    assert cli.main(["fleet-status", p, "--store", "b", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["privacy_breach"] == ["b"]
    assert cli.main(["fleet-status", p, "--store", "b"]) == 1
    assert "privacy breach: b (exit 1)" in capsys.readouterr().out


def test_privacy_breach_leaves_unaffected_sibling_store_exit_0(tmp_path, capsys):
    p = breach_snapshot(tmp_path)
    assert cli.main(["fleet-status", p, "--store", "a", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["privacy_breach"] == [] and [s["store_id"] for s in rep["stores"]] == ["a"]
    assert cli.main(["fleet-status", p, "--store", "a"]) == 0
    assert "privacy breach" not in capsys.readouterr().out


def test_clean_snapshot_reports_no_privacy_breach(tmp_path, capsys):
    full_snapshot(tmp_path, [FULL_A, BREACH_B | {"privacy_ok": True}], [])
    assert cli.main(["fleet-status", str(config(tmp_path)), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["privacy_breach"] == []


def test_max_age_tightens_staleness_to_exit_1(tmp_path, capsys):
    full_snapshot(tmp_path, [OK], [], age_s=10)  # poll_s 30: fresh under the default 60 s budget
    p = str(config(tmp_path))
    assert cli.main(["fleet-status", p, "--json"]) == 0
    assert "max_age_s" not in json.loads(capsys.readouterr().out)  # default output unchanged
    assert cli.main(["fleet-status", p, "--max-age", "5", "--json"]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["max_age_s"] == 5.0 and rep["snapshot_stale"] is True
    assert cli.main(["fleet-status", p, "--max-age", "5", "--store", "a"]) == 1
    assert ", stale" in capsys.readouterr().out
    assert cli.main(["fleet-status", p, "--max-age", "3600"]) == 0


def test_invalid_max_age_exits_2(tmp_path, capsys):
    full_snapshot(tmp_path, [OK], [])
    p = str(config(tmp_path))
    for bad in ("0", "-5", "nan", "inf", "soon"):
        try:
            rc = cli.main(["fleet-status", p, "--max-age", bad])
        except SystemExit as e:  # argparse rejects a non-numeric value
            rc = e.code
        assert rc == 2, bad
