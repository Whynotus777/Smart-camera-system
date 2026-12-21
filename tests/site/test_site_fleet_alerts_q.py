"""Tests the optional ?q= alert search (case-insensitive substring of store_id or key) on GET /fleet/alerts,
GET /api/fleet/alerts and GET /fleet/alerts.csv: matching alerts only, combined with ?store= and ?severity=,
kept in CSV, JSON and severity-strip links and the search box, blank q ignored, and search text escaped."""

import csv
import io
import json
from urllib.parse import quote

from test_site_fleet_alerts_page import snap_with
from test_site_fleet_snapshot import get, health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

FS = fleet_view.fleet_summary
ALERTS = [
    {"store_id": "alpha", "key": "disk", "since": 1.0},
    {"store_id": "beta", "key": "unreachable", "since": 2.0},
    {"store_id": "beta", "key": "upload", "since": 3.0},
    {"store_id": "gamma", "key": "queue-cap", "since": 4.0},
]


def base_of(view, tmp_path):
    rows = [FS.row(x, health()) for x in ("alpha", "beta", "gamma")]
    return view({"alpha": health()}, snap=snap_with(tmp_path, rows, ALERTS))[0]


def keys(body):
    return [(a["store_id"], a["key"]) for a in json.loads(body)["alerts"]]


def csv_keys(body):
    return [tuple(r[:2]) for r in list(csv.reader(io.StringIO(body, newline="")))[1:]]


def test_q_matches_store_id_or_key_case_insensitively_on_all_three(view, tmp_path):
    base = base_of(view, tmp_path)
    code, body = get(base + "/api/fleet/alerts?q=BETA")
    assert code == 200 and keys(body) == [("beta", "unreachable"), ("beta", "upload")]
    assert json.loads(body)["count"] == 2 and json.loads(body)["q_filter"] == "BETA"
    assert csv_keys(get(base + "/fleet/alerts.csv?q=unreachable")[1]) == [("beta", "unreachable")]
    code, body = get(base + "/fleet/alerts?q=%20disk%20")
    table = body.split("<table>")[1]
    assert code == 200 and '/fleet/stores/alpha">alpha</a>' in table and "beta" not in table
    assert keys(get(base + "/api/fleet/alerts?q=zzz")[1]) == []


def test_q_combines_with_store_and_severity_and_is_kept_in_links(view, tmp_path):
    base = base_of(view, tmp_path)
    assert keys(get(base + "/api/fleet/alerts?store=beta&q=upload")[1]) == [("beta", "upload")]
    code, body = get(base + "/api/fleet/alerts?severity=critical&q=beta")
    d = json.loads(body)
    assert keys(body) == [("beta", "unreachable")] and d["severity_all"] == 2
    assert d["severity_counts"] == {"critical": 1, "warn": 0}
    assert csv_keys(get(base + "/fleet/alerts.csv?severity=warn&q=a")[1]) == [("gamma", "queue-cap")]
    code, body = get(base + "/fleet/alerts?store=beta&severity=critical&q=beta")
    assert code == 200
    assert '<a href="/api/fleet/alerts?store=beta&amp;severity=critical&amp;q=beta">JSON</a>' in body
    assert '<a href="/fleet/alerts.csv?store=beta&amp;severity=critical&amp;q=beta">CSV</a>' in body
    assert '<a href="/fleet/alerts?store=beta&amp;q=beta">all 2</a>' in body
    assert '<a href="/fleet/alerts?store=beta&amp;q=beta&amp;severity=warn">warn 0</a>' in body
    assert 'value="beta">' in body and '<input type="hidden" name="store" value="beta">' in body
    assert '<input type="hidden" name="severity" value="critical">' in body
    assert '<a href="/fleet/alerts?store=beta&amp;severity=critical">clear search</a>' in body


def test_blank_q_is_ignored_search_text_is_escaped_and_errors_unchanged(view, tmp_path):
    base = base_of(view, tmp_path)
    for path in ("/fleet/alerts", "/api/fleet/alerts", "/fleet/alerts.csv"):
        assert get(base + path + "?q=")[0] == 200
    assert len(keys(get(base + "/api/fleet/alerts?q=%20")[1])) == 4
    code, body = get(base + "/fleet/alerts?q=" + quote('"><script>'))
    assert code == 200 and "<script>" not in body and "&lt;script&gt;" in body
    assert get(base + "/fleet/alerts?severity=bogus&q=beta")[0] == 400
    missing = view({"alpha": health()}, snap=tmp_path / "missing.json")[0]
    assert get(missing + "/api/fleet/alerts?q=beta")[0] == 503
