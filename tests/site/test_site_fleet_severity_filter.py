"""Tests the optional ?severity= filter (critical, warn) on GET /fleet/alerts, GET /api/fleet/alerts and
GET /fleet/alerts.csv: combines with ?store=, keeps active filters in the CSV and JSON links on /fleet/alerts,
400 on an unknown or empty severity like ?state=, and unfiltered output unchanged when absent."""

import csv
import io
import json
from urllib.parse import quote

from test_site_fleet_healthz import write_rows
from test_site_fleet_snapshot import get, health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

FS = fleet_view.fleet_summary
ALERTS = [
    {"store_id": "a", "key": "privacy", "since": 1.0},
    {"store_id": "a", "key": "queue-backlog", "since": 2.0},
    {"store_id": "b", "key": "unreachable", "since": 3.0},
    {"store_id": "b", "key": "upload", "since": 4.0},
]


def setup(view, tmp_path):
    snap = write_rows(tmp_path, [FS.row("a", health()), FS.row("b", health())])
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"alerts": ALERTS}))
    return view({"a": health()}, snap=snap)[0]


def api(base, q):
    code, body = get(base + "/api/fleet/alerts" + q)
    return code, json.loads(body)


def keys(alerts):
    return [a["key"] for a in alerts]


def test_api_filters_by_severity_and_combines_with_store(view, tmp_path):
    base = setup(view, tmp_path)
    code, d = api(base, "?severity=critical")
    assert code == 200 and keys(d["alerts"]) == ["privacy", "unreachable"] and d["count"] == 2
    assert d["severity"] == "critical"
    code, d = api(base, "?severity=warn")
    assert code == 200 and keys(d["alerts"]) == ["queue-backlog"] and d["count"] == 1
    code, d = api(base, "?store=b&severity=critical")
    assert code == 200 and keys(d["alerts"]) == ["unreachable"] and d["store"] == "b"
    code, d = api(base, "")
    assert code == 200 and d["count"] == 4 and "severity" not in d


def test_csv_filters_by_severity(view, tmp_path):
    base = setup(view, tmp_path)
    code, body = get(base + "/fleet/alerts.csv?severity=critical&store=a")
    rows = list(csv.reader(io.StringIO(body, newline="")))
    assert code == 200 and [r[:2] for r in rows[1:]] == [["a", "privacy"]]


def test_alerts_page_filters_and_keeps_filters_in_links(view, tmp_path):
    base = setup(view, tmp_path)
    code, body = get(base + "/fleet/alerts?store=a&severity=warn")
    assert code == 200 and "<td>queue-backlog</td>" in body and "privacy" not in body.split("<table>")[1]
    assert '<a href="/api/fleet/alerts?store=a&amp;severity=warn">JSON</a>' in body
    assert '<a href="/fleet/alerts.csv?store=a&amp;severity=warn">CSV</a>' in body
    body = get(base + "/fleet/alerts?severity=critical")[1]
    assert '<a href="/fleet/alerts.csv?severity=critical">CSV</a>' in body
    body = get(base + "/fleet/alerts")[1]
    assert '<a href="/fleet/alerts.csv">CSV</a>' in body and '<a href="/api/fleet/alerts">JSON</a>' in body


def test_unknown_or_empty_severity_is_400(view, tmp_path):
    base = setup(view, tmp_path)
    for q in ("?severity=bogus", "?severity=", "?severity=" + quote("<b>")):
        code, d = api(base, q)
        assert code == 400 and d["allowed"] == ["critical", "warn"]
        code, body = get(base + "/fleet/alerts" + q)
        assert code == 400 and "<b>" not in body.replace("<body", "") and "unknown severity" in body
        assert get(base + "/fleet/alerts.csv" + q)[0] == 400


def test_alerts_page_severity_strip_links_with_counts_and_keeps_store(view, tmp_path):
    base = setup(view, tmp_path)
    code, body = get(base + "/fleet/alerts")
    assert code == 200 and "filter by severity:" in body
    assert '<a href="/fleet/alerts">all 4</a>' in body
    assert '<a href="/fleet/alerts?severity=critical">critical 2</a>' in body
    assert '<a href="/fleet/alerts?severity=warn">warn 1</a>' in body
    body = get(base + "/fleet/alerts?store=a&severity=warn")[1]
    assert '<a href="/fleet/alerts?store=a">all 2</a>' in body
    assert '<a href="/fleet/alerts?store=a&amp;severity=critical">critical 1</a>' in body
    assert '<a href="/fleet/alerts?store=a&amp;severity=warn">warn 1</a>' in body
    assert "filter by severity:" not in get(base + "/fleet/alerts?severity=bogus")[1]
