"""Tests the fleet queue and privacy summary: healthy, flagged, older, null-queue and unreachable stores."""

import json

from scs.site import fleet_summary as fs
from scs.site.fleet import FleetConfig, FleetStore, Monitor

Q_OK = {"open": 2, "cap_share": 0.1, "oldest_open_age_s": 3600.0, "cap": "ok", "backlog": "ok"}


def health(queue=Q_OK, privacy=True, **extra):
    return {"healthy": True, "down": [], "queue": queue, "privacy_ok": privacy, **extra}


def test_rows_classify_each_kind_of_store():
    assert fs.row("a", health())["state"] == "ok"
    assert fs.row("b", health({**Q_OK, "cap": "warn"}))["state"] == "warn"
    assert fs.row("c", health({**Q_OK, "backlog": "warn"}))["state"] == "warn"
    assert fs.row("d", health({**Q_OK, "cap": "critical"}))["state"] == "critical"
    assert fs.row("e", {"healthy": True, "down": []})["state"] == "older"
    assert fs.row("f", health(None, privacy=None))["state"] == "unknown"
    assert fs.row("g", None)["state"] == "unreachable"


def test_totals_count_open_only_where_reported_and_keep_the_rest_apart():
    rows = [
        fs.row("a", health()),
        fs.row("b", health({**Q_OK, "open": 40, "backlog": "warn"})),
        fs.row("c", health({**Q_OK, "open": 9, "cap": "critical"}, privacy=False)),
        fs.row("d", {"healthy": True}),
        fs.row("e", health(None, privacy=None)),
        fs.row("f", None),
    ]
    s = fs.summarize(rows, "t")
    assert s["schema"] == fs.SCHEMA and s["total_open"] == 51
    assert (
        s["stores_backlog_flagged"] == 2
        and s["stores_privacy_breach"] == 1
        and s["stores_not_reporting"] == 3
    )
    text = fs.table(s)
    assert "BREACH" in text and "unreachable" in text and "older" in text and "total open 51" in text


def test_the_table_and_json_carry_no_paths_or_ids_beyond_the_store_id():
    s = fs.summarize([fs.row("store-a", health())], "t")
    blob = json.dumps(s) + fs.table(s)
    assert "labelling/" not in blob and "thumb" not in blob


def monitor(tmp_path, bodies):
    stores = [FleetStore(store_id=k, url=f"http://{k}") for k in bodies]

    def fetch(url):
        host = url.split("//")[1].split("/")[0]
        body = bodies[host]
        if body is None:
            raise OSError("down")
        return 200, body if url.endswith("/healthz") else {"disk": {"used_pct": 1}, "alerts": []}

    cfg = FleetConfig(
        stores=stores, state_path=tmp_path / "f/state.json", alert_log=tmp_path / "f/alerts.jsonl"
    )
    return Monitor(cfg, fetch=fetch, send=lambda a: None), cfg


def test_a_monitor_step_prints_the_table_and_saves_the_summary_in_its_state(tmp_path, capsys):
    mon, cfg = monitor(
        tmp_path, {"a": health(), "b": health({**Q_OK, "open": 7, "cap": "critical"}), "c": None}
    )
    mon.step(1000.0)
    out = capsys.readouterr().out
    assert "total open 9" in out and "unreachable" in out
    saved = json.loads(cfg.state_path.read_text())["summary"]
    assert saved["schema"] == fs.SCHEMA and saved["total_open"] == 9 and saved["stores_not_reporting"] == 1
    assert Monitor(cfg, fetch=mon.fetch, send=lambda a: None).summary == saved


def test_the_summary_does_not_change_which_alerts_a_step_sends(tmp_path):
    mon, _ = monitor(tmp_path, {"a": health()})
    assert mon.step(1000.0) == [] and mon.step(1100.0) == []
