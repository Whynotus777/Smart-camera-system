"""Tests the fleet watchdog: queue backlog, stale heartbeats, privacy failure, verdicts."""

import json
import os
import sqlite3

import yaml
from site_helpers import store_dict

from scs.site import preflight
from scs.site import watchdog as wd

NOW = 1_800_000_000.0


def cfg_file(tmp_path, blur=True):
    d = store_dict(tmp_path / "data")
    d["privacy"] = {"blur_faces_on_export": blur}
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(d))
    return p, tmp_path / "data" / "store-test"


def queue(store, cam, n, labelled=0, ts=NOW - 60):
    q = store / "labelling" / "never_cleared" / cam
    q.mkdir(parents=True, exist_ok=True)
    rows = [
        {"event_id": f"{cam}-{i}", "camera": cam, "zone": "s1", "ts": ts, "thumbnail": None} for i in range(n)
    ]
    (q / "queue.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if labelled:
        with (store / "labelling" / "never_cleared" / "labels.jsonl").open("a") as f:
            f.writelines(
                json.dumps({"event_id": f"{cam}-{i}", "label": "no"}) + "\n" for i in range(labelled)
            )


def keys(store):
    return {f["key"]: f["level"] for f in store["findings"]}


def live(store, age):
    p = store / "state" / "live.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{}")
    os.utime(p, (NOW - age, NOW - age))


def test_a_store_that_never_started_is_reported_not_failed(tmp_path):
    p, _ = cfg_file(tmp_path)
    s = wd.store(p, NOW)
    assert keys(s)["live"] == "info" and s["freshness"]["live_age_s"] is None
    assert s["result"] in ("ok", "warn") and s["queue"]["open"] == 0


def test_a_stale_live_snapshot_is_critical(tmp_path):
    p, store = cfg_file(tmp_path)
    live(store, 120)
    s = wd.store(p, NOW)
    assert keys(s)["live"] == "critical" and s["result"] == "critical"
    live(store, 5)
    assert "live" not in keys(wd.store(p, NOW))


def test_queue_backlog_counts_open_candidates_cap_share_and_oldest_age(tmp_path):
    p, store = cfg_file(tmp_path)
    queue(store, "cam01", 40, labelled=5, ts=NOW - 10 * 86400)
    s = wd.store(p, NOW)
    q = s["queue"]
    assert q["queued"] == 40 and q["open"] == 35 and q["oldest_open_age_s"] == 10 * 86400
    k = keys(s)
    assert k["queue_open"] == "warn" and k["queue_age"] == "warn"


def test_a_camera_queue_at_the_cap_is_critical_and_near_it_is_a_warning(tmp_path):
    p, store = cfg_file(tmp_path)
    queue(store, "cam01", preflight.QUEUE_CAP, labelled=preflight.QUEUE_CAP)
    assert keys(wd.store(p, NOW))["queue_cap"] == "critical"
    queue(store, "cam01", int(preflight.QUEUE_CAP * 0.85), labelled=int(preflight.QUEUE_CAP * 0.85))
    assert keys(wd.store(p, NOW))["queue_cap"] == "warn"


def test_clip_time_candidates_have_no_wall_age(tmp_path):
    p, store = cfg_file(tmp_path)
    queue(store, "cam01", 3, ts=56.2)
    assert wd.store(p, NOW)["queue"]["oldest_open_age_s"] is None


def test_privacy_off_is_critical(tmp_path):
    p, _ = cfg_file(tmp_path, blur=False)
    s = wd.store(p, NOW)
    assert keys(s)["privacy"] == "critical" and s["result"] == "critical"


def test_event_log_freshness_and_an_unreadable_config(tmp_path):
    p, store = cfg_file(tmp_path)
    db = store / "db" / "events.sqlite"
    db.parent.mkdir(parents=True)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE events (event_id TEXT, ts REAL)")
    con.execute("INSERT INTO events VALUES ('a', ?)", (NOW - 7200,))
    con.commit()
    con.close()
    s = wd.store(p, NOW)
    assert s["freshness"]["event_age_s"] == 7200 and keys(s)["events"] == "warn"
    bad = tmp_path / "bad.yaml"
    bad.write_text("site_id: [")
    rep = wd.watchdog([p, bad], NOW)
    assert rep["schema"] == wd.SCHEMA and rep["critical"] == 1 and "bad.yaml" in wd.table(rep)
