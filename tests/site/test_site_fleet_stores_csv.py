"""Tests the fleet dashboard GET /fleet/stores.csv: RFC-4180 CSV of every store's state, queue figures,
privacy and active alert count, linked from /fleet, formula-injection neutralization of store ids,
503 when the snapshot is missing, and 200 for a stale snapshot."""

import csv
import io
import json

from test_site_fleet_healthz import write_rows
from test_site_fleet_snapshot import get, health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

FS = fleet_view.fleet_summary
HEADER = "store_id,state,open,cap_share,oldest_open_age_s,privacy_ok,active_alerts"


def snap_with(tmp_path, rows, alert_list):
    snap = write_rows(tmp_path, rows)
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"alerts": alert_list}))
    return snap


def rows_of(body):
    return list(csv.reader(io.StringIO(body, newline="")))


def test_stores_csv_lists_each_store_with_figures_privacy_and_alert_counts(view, tmp_path):
    rows = [FS.row("a", health()), FS.row("b", None), FS.row("c", health(privacy=False))]
    alerts = [
        {"store_id": "b", "key": "unreachable", "since": 1.0},
        {"store_id": "c", "key": "privacy", "since": 2},
    ]
    base, _ = view({"a": health()}, snap=snap_with(tmp_path, rows, alerts))
    code, body = get(base + "/fleet/stores.csv")
    assert code == 200 and "\r\n" in body
    got = rows_of(body)
    assert ",".join(got[0]) == HEADER and [r[0] for r in got[1:]] == ["a", "b", "c"]
    assert got[1] == ["a", "ok", "2", "0.1", "60.0", "True", "0"]
    assert got[2][:2] == ["b", "unreachable"] and got[2][6] == "1"
    assert got[3][1] == "ok" and got[3][5] == "False" and got[3][6] == "1"


def test_fleet_page_links_to_stores_csv(view, tmp_path):
    base, _ = view({"a": health()}, snap=write_rows(tmp_path, [FS.row("a", health())]))
    code, page = get(base + "/fleet")
    assert code == 200 and '<a href="/fleet/stores.csv">stores CSV</a>' in page


def test_store_ids_are_formula_neutralized_and_quoted(view, tmp_path):
    rows = [FS.row("=HYPERLINK(1)", health()), FS.row('@x,"y"', health())]
    base, _ = view({"a": health()}, snap=snap_with(tmp_path, rows, []))
    code, body = get(base + "/fleet/stores.csv")
    got = rows_of(body)
    assert code == 200 and got[1][0] == "'=HYPERLINK(1)" and got[2][0] == """'@x,"y\""""
    assert '''"'@x,""y"""''' in body


def test_missing_snapshot_is_503(view, tmp_path):
    code, body = get(view({"a": health()}, snap=tmp_path / "missing.json")[0] + "/fleet/stores.csv")
    assert code == 503 and "store_id" not in body


def test_stale_snapshot_is_200(view, tmp_path):
    snap = write_rows(tmp_path, [FS.row("a", health())])
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"at": "2020-01-01T00:00:00Z"}))
    code, body = get(view({"a": health()}, snap=snap)[0] + "/fleet/stores.csv")
    assert code == 200 and rows_of(body)[1][0] == "a"
