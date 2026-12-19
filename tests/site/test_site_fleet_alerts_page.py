"""Tests the fleet dashboard HTML alerts triage page GET /fleet/alerts: linked from /fleet, clean vs active
alerts, privacy breach banner then recovery, URL-decoded ?store= filter, strict HTML escaping of store ids and
alert fields, 503 when the snapshot is missing, and 200 with a stale banner for a stale snapshot."""

import json
from urllib.parse import quote

from test_site_fleet_healthz import write_rows
from test_site_fleet_snapshot import get, health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

FS = fleet_view.fleet_summary
BANNER = "<b>PRIVACY BREACH</b>"
A_ALERT = {"store_id": "a", "key": "disk", "since": 1.0}
B_ALERT = {"store_id": "b", "key": "unreachable", "since": 2.0}


def snap_with(tmp_path, rows, alert_list):
    snap = write_rows(tmp_path, rows)
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"alerts": alert_list}))
    return snap


def page(view, snap, query=""):
    return get(view({"a": health()}, snap=snap)[0] + "/fleet/alerts" + query)


def test_fleet_page_links_to_the_alerts_triage_page(view, tmp_path):
    snap = snap_with(tmp_path, [FS.row("a", health())], [])
    code, body = get(view({"a": health()}, snap=snap)[0] + "/fleet")
    assert code == 200 and '<a href="/fleet/alerts">alerts triage</a>' in body


def test_clean_page_has_back_and_json_links_and_says_no_active_alerts(view, tmp_path):
    code, body = page(view, snap_with(tmp_path, [FS.row("a", health())], []))
    assert code == 200 and body.startswith("<!doctype html>")
    assert '<a href="/fleet">back to fleet</a>' in body and '<a href="/api/fleet/alerts">JSON</a>' in body
    assert "<p>no active alerts</p>" in body and "<table>" not in body and BANNER not in body
    assert "active alerts: 0" in body and "STALE" not in body


def test_active_alerts_render_a_flat_table_with_linked_store_ids(view, tmp_path):
    rows = [FS.row("a", health()), FS.row("b", health())]
    code, body = page(view, snap_with(tmp_path, rows, [A_ALERT, B_ALERT]))
    assert code == 200 and "active alerts: 2" in body and "no active alerts" not in body
    assert "<tr><th>store</th><th>alert</th><th>since</th></tr>" in body
    assert '<a href="/fleet/stores/a">a</a></td><td>disk</td><td>1.0</td>' in body
    assert '<a href="/fleet/stores/b">b</a></td><td>unreachable</td><td>2.0</td>' in body


def test_privacy_breach_banner_then_recovery(view, tmp_path):
    alert = {"store_id": "a", "key": "privacy", "since": 3.0}
    code, body = page(view, snap_with(tmp_path, [FS.row("a", health(privacy=False))], [alert]))
    assert code == 200 and f"{BANNER}: a</p>" in body and "background:#ffebe9" in body
    assert "<td>privacy</td>" in body
    code, body = page(view, snap_with(tmp_path, [FS.row("a", health())], []))
    assert code == 200 and BANNER not in body and "<p>no active alerts</p>" in body


def test_store_filter_is_url_decoded_and_kept_in_the_json_link(view, tmp_path):
    rows = [FS.row("a b", health()), FS.row("b", health())]
    both = [A_ALERT | {"store_id": "a b"}, B_ALERT]
    snap = snap_with(tmp_path, rows, both)
    code, body = page(view, snap, "?store=" + quote("a b"))
    assert code == 200 and "<h1>Fleet alerts: a b</h1>" in body
    assert '<a href="/api/fleet/alerts?store=a%20b">JSON</a>' in body
    assert '<a href="/fleet/stores/a%20b">a b</a>' in body and ">b</a>" not in body
    assert "active alerts: 1" in body
    code, body = page(view, snap, "?store=nobody")
    assert code == 200 and "<p>no active alerts</p>" in body


def test_breach_filter_scopes_the_banner_to_the_store(view, tmp_path):
    rows = [FS.row("a", health(privacy=False)), FS.row("b", health())]
    snap = snap_with(tmp_path, rows, [])
    assert f"{BANNER}: a</p>" in page(view, snap)[1]
    assert BANNER not in page(view, snap, "?store=b")[1]


def test_store_ids_and_alert_fields_are_strictly_escaped(view, tmp_path):
    evil = '<script>alert("x")</script>'
    rows = [FS.row(evil, health(privacy=False)), FS.row("b", health())]
    alert = {"store_id": evil, "key": '"><img src=x onerror=alert(1)>', "since": "<b>&</b>"}
    snap = snap_with(tmp_path, rows, [alert])
    for query in ("", "?store=" + quote(evil)):
        code, body = page(view, snap, query)
        assert code == 200
        assert "<script>" not in body and "<img" not in body and "<b>&</b>" not in body
        assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in body
        assert "&quot;&gt;&lt;img src=x onerror=alert(1)&gt;" in body and "&lt;b&gt;&amp;&lt;/b&gt;" in body
        assert f'href="/fleet/stores/{quote(evil, safe="")}"' in body
    body = page(view, snap, "?store=" + quote(evil))[1]
    assert f'<a href="/api/fleet/alerts?store={quote(evil, safe="")}">JSON</a>' in body


def test_missing_snapshot_is_503_html(view, tmp_path):
    code, body = page(view, tmp_path / "missing.json")
    assert code == 503 and "<p>snapshot unavailable</p>" in body
    assert '<a href="/fleet">back to fleet</a>' in body and BANNER not in body


def test_stale_snapshot_is_200_with_stale_banner(view, tmp_path):
    snap = snap_with(tmp_path, [FS.row("a", health())], [A_ALERT])
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"at": "2020-01-01T00:00:00Z"}))
    code, body = page(view, snap)
    assert code == 200 and "STALE: the monitor has not written recently" in body and "<td>disk</td>" in body
