"""Tests the fleet dashboard GET /fleet/alerts.csv: RFC-4180 CSV of active alerts, linked from /fleet/alerts,
URL-decoded ?store= filter, formula-injection neutralization of leading =, +, - and @, quoting of commas and
quotes, 503 when the snapshot is missing, and 200 for a stale snapshot."""

import csv
import io
import json
from urllib.parse import quote

from test_site_fleet_healthz import write_rows
from test_site_fleet_snapshot import get, health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

FS = fleet_view.fleet_summary
A_ALERT = {"store_id": "a", "key": "disk", "since": 1.0}
B_ALERT = {"store_id": "b", "key": "unreachable", "since": 2.0}


def snap_with(tmp_path, rows, alert_list):
    snap = write_rows(tmp_path, rows)
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"alerts": alert_list}))
    return snap


def rows_of(body):
    return list(csv.reader(io.StringIO(body, newline="")))


def test_csv_lists_all_alerts_with_header_and_crlf(view, tmp_path):
    rows = [FS.row("a", health()), FS.row("b", health())]
    base, _ = view({"a": health()}, snap=snap_with(tmp_path, rows, [A_ALERT, B_ALERT]))
    code, body = get(base + "/fleet/alerts.csv")
    assert code == 200 and body == "store_id,key,since\r\na,disk,1.0\r\nb,unreachable,2.0\r\n"


def test_alerts_page_links_to_csv_keeping_the_store_filter(view, tmp_path):
    snap = snap_with(tmp_path, [FS.row("a b", health())], [])
    base, _ = view({"a b": health()}, snap=snap)
    assert '<a href="/fleet/alerts.csv">CSV</a>' in get(base + "/fleet/alerts")[1]
    page = get(base + "/fleet/alerts?store=" + quote("a b"))[1]
    assert '<a href="/fleet/alerts.csv?store=a%20b">CSV</a>' in page


def test_store_filter_is_url_decoded(view, tmp_path):
    rows = [FS.row("a b", health()), FS.row("b", health())]
    snap = snap_with(tmp_path, rows, [A_ALERT | {"store_id": "a b"}, B_ALERT])
    base, _ = view({"a b": health(), "b": health()}, snap=snap)
    code, body = get(base + "/fleet/alerts.csv?store=" + quote("a b"))
    assert code == 200 and rows_of(body) == [["store_id", "key", "since"], ["a b", "disk", "1.0"]]
    assert rows_of(get(base + "/fleet/alerts.csv?store=nobody")[1]) == [["store_id", "key", "since"]]


def test_formula_injection_is_neutralized_and_csv_quoting_holds(view, tmp_path):
    alerts = [
        {"store_id": "=cmd|' /C calc'!A0", "key": "+disk", "since": "-1"},
        {"store_id": "@SUM(1)", "key": 'a,b "q"', "since": 3.0},
    ]
    base, _ = view({"a": health()}, snap=snap_with(tmp_path, [FS.row("a", health())], alerts))
    code, body = get(base + "/fleet/alerts.csv")
    assert code == 200
    assert rows_of(body) == [
        ["store_id", "key", "since"],
        ["'=cmd|' /C calc'!A0", "'+disk", "'-1"],
        ["'@SUM(1)", 'a,b "q"', "3.0"],
    ]
    assert '"a,b ""q"""' in body


def test_missing_snapshot_is_503(view, tmp_path):
    code, body = get(view({"a": health()}, snap=tmp_path / "missing.json")[0] + "/fleet/alerts.csv")
    assert code == 503 and "store_id" not in body


def test_stale_snapshot_is_200(view, tmp_path):
    snap = snap_with(tmp_path, [FS.row("a", health())], [A_ALERT])
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"at": "2020-01-01T00:00:00Z"}))
    code, body = get(view({"a": health()}, snap=snap)[0] + "/fleet/alerts.csv")
    assert code == 200 and rows_of(body)[1] == ["a", "disk", "1.0"]
