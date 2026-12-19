"""Tests the HTML per-store alerts triage GET /fleet/stores/<store_id>/alerts: severity strip with counts,
links to the store, JSON and CSV (keeping ?severity=), ?severity= filtering, 400 on bad or empty severity,
404 unknown store, 503 missing, 200 stale, escaping, and the link from the store page."""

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
    {"store_id": "a", "key": "upload", "since": 3.0},
    {"store_id": "b", "key": "unreachable", "since": 4.0},
]


def setup(view, tmp_path, ids=("a", "b"), alerts=ALERTS, privacy=True):
    snap = write_rows(tmp_path, [FS.row(i, health(privacy=privacy if i == "a" else True)) for i in ids])
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"alerts": alerts}))
    return view({i: health() for i in ids}, snap=snap)[0], snap


def test_store_alerts_page_strip_counts_links_and_table(view, tmp_path):
    base, _ = setup(view, tmp_path)
    code, body = get(base + "/fleet/stores/a/alerts")
    assert code == 200 and "<h1>Alerts: a</h1>" in body
    assert '<a href="/fleet/stores/a">back to store</a>' in body
    assert '<a href="/api/fleet/stores/a/alerts">JSON</a>' in body
    assert '<a href="/fleet/stores/a/alerts.csv">CSV</a>' in body
    assert '<a href="/fleet/stores/a/alerts">all 3</a>' in body
    assert '<a href="/fleet/stores/a/alerts?severity=critical">critical 1</a>' in body
    assert '<a href="/fleet/stores/a/alerts?severity=warn">warn 1</a>' in body
    assert "<td>privacy</td>" in body and "<td>unreachable</td>" not in body
    store_page = get(base + "/fleet/stores/a")[1]
    assert '<a href="/fleet/stores/a/alerts">store alerts</a>' in store_page


def test_severity_filter_keeps_links_and_strip_counts(view, tmp_path):
    base, _ = setup(view, tmp_path)
    code, body = get(base + "/fleet/stores/a/alerts?severity=warn")
    assert code == 200 and "<td>queue-backlog</td>" in body and "<td>privacy</td>" not in body
    assert '<a href="/api/fleet/stores/a/alerts?severity=warn">JSON</a>' in body
    assert '<a href="/fleet/stores/a/alerts.csv?severity=warn">CSV</a>' in body
    assert '<a href="/fleet/stores/a/alerts">all 3</a>' in body and "active alerts: 1" in body


def test_breach_banner_escaping_and_url_decoding(view, tmp_path):
    weird = "<b>x&y"
    alerts = [{"store_id": weird, "key": "<img src=x>", "since": 1.0}]
    base, _ = setup(view, tmp_path, ("a", weird), alerts, privacy=False)
    code, body = get(base + "/fleet/stores/" + quote(weird, safe="") + "/alerts")
    assert code == 200 and "<b>x" not in body and "&lt;b&gt;x&amp;y" in body
    assert "<img" not in body and "&lt;img src=x&gt;" in body
    assert f'href="/fleet/stores/{quote(weird, safe="")}/alerts.csv"' in body
    assert "<b>PRIVACY BREACH</b>" in get(base + "/fleet/stores/a/alerts")[1]


def test_error_states(view, tmp_path):
    base, snap = setup(view, tmp_path)
    assert get(base + "/fleet/stores/a/alerts?severity=bogus")[0] == 400
    assert get(base + "/fleet/stores/a/alerts?severity=")[0] == 400
    code, body = get(base + "/fleet/stores/nobody/alerts")
    assert code == 404 and "unknown store" in body
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"at": "2020-01-01T00:00:00Z"}))
    code, body = get(base + "/fleet/stores/a/alerts")
    assert code == 200 and "STALE" in body
    missing, _ = view({"a": health()}, snap=tmp_path / "missing.json")
    assert get(missing + "/fleet/stores/a/alerts")[0] == 503
