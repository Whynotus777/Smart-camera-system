"""Tests the fleet dashboard HTML drilldown GET /fleet/stores/<store_id>: linked from each /fleet row,
escaped store ids and alerts, privacy breach banner then recovery, 404 for unknown stores, 503 when the
snapshot is missing, and 200 with a stale banner for a stale snapshot."""

import json
from urllib.parse import quote

from test_site_fleet_healthz import write_rows
from test_site_fleet_snapshot import get, health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

FS = fleet_view.fleet_summary
BANNER = "<b>PRIVACY BREACH</b>"


def href(store):
    return "/fleet/stores/" + quote(store, safe="")


def test_fleet_page_links_each_store_row_to_its_drilldown(view, tmp_path):
    rows = [FS.row("a", health()), FS.row("b", health())]
    page = get(view({"a": health()}, snap=write_rows(tmp_path, rows))[0] + "/fleet")[1]
    assert '<a href="/fleet/stores/a">a</a>' in page and '<a href="/fleet/stores/b">b</a>' in page


def test_drilldown_shows_state_figures_links_and_no_breach_banner_when_clean(view, tmp_path):
    base, _ = view({"a": health()}, snap=write_rows(tmp_path, [FS.row("a", health())]))
    code, page = get(base + "/fleet/stores/a")
    assert code == 200 and "<h1>a</h1>" in page and BANNER not in page
    assert '<a href="/fleet">back to fleet</a>' in page and '<a href="/api/fleet/stores/a">JSON</a>' in page
    assert "<th>state</th><td>ok</td>" in page and "<th>up</th><td>yes</td>" in page
    assert "<th>open</th><td>2</td>" in page and "<th>fullest cap</th><td>10%</td>" in page
    assert "snapshot age" in page and "no active alerts" in page and "STALE" not in page


def test_privacy_breach_banner_then_recovery(view, tmp_path):
    base, _ = view({"a": health()}, snap=write_rows(tmp_path, [FS.row("a", health(privacy=False))]))
    code, page = get(base + "/fleet/stores/a")
    assert code == 200 and BANNER in page and "<th>privacy</th><td>BREACH</td>" in page
    base, _ = view({"a": health()}, snap=write_rows(tmp_path, [FS.row("a", health())]))
    code, page = get(base + "/fleet/stores/a")
    assert code == 200 and BANNER not in page and "<th>privacy</th><td>ok</td>" in page


def test_store_ids_and_alert_text_are_html_escaped_and_links_url_encoded(view, tmp_path):
    weird = '<b>"x"&/y'
    snap = write_rows(tmp_path, [FS.row(weird, health())])
    body = json.loads(snap.read_text())
    body["alerts"] = [{"store_id": weird, "key": "<script>x</script>", "since": 1.0}]
    snap.write_text(json.dumps(body))
    base, _ = view({weird: health()}, snap=snap)
    fleet = get(base + "/fleet")[1]
    assert f'<a href="{href(weird)}">' in fleet and '<b>"x"' not in fleet
    code, page = get(base + href(weird))
    assert code == 200 and "&lt;b&gt;&quot;x&quot;&amp;/y" in page and '<b>"x"' not in page
    assert "&lt;script&gt;x&lt;/script&gt;" in page and "<script>" not in page
    assert f'<a href="/api/fleet/stores/{quote(weird, safe="")}">JSON</a>' in page


def test_unknown_store_is_404_html(view, tmp_path):
    base, _ = view({"a": health()}, snap=write_rows(tmp_path, [FS.row("a", health())]))
    code, page = get(base + "/fleet/stores/nope")
    assert code == 404 and "Unknown store" in page and "unknown store nope" in page
    code, page = get(base + "/fleet/stores/%3Cimg%3E")
    assert code == 404 and "<img>" not in page and "&lt;img&gt;" in page


def test_missing_snapshot_is_503_html_for_known_store(view, tmp_path):
    base, _ = view({"a": health()}, snap=tmp_path / "missing.json")
    code, page = get(base + "/fleet/stores/a")
    assert code == 503 and "snapshot unavailable" in page and "<h1>a</h1>" in page
    assert get(base + "/fleet/stores/nope")[0] == 404


def test_stale_snapshot_returns_200_with_stale_banner(view, tmp_path):
    snap = write_rows(tmp_path, [FS.row("a", health())])
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"at": "2020-01-01T00:00:00Z"}))
    code, page = get(view({"a": health()}, snap=snap)[0] + "/fleet/stores/a")
    assert code == 200 and "STALE" in page


def _with_alerts(snap, alerts):
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"alerts": alerts}))
    return snap


def test_drilldown_links_to_its_alerts_triage_with_a_count_badge_only_when_alerts_are_active(view, tmp_path):
    rows = [FS.row("a", health()), FS.row("b", health())]
    snap = _with_alerts(write_rows(tmp_path, rows), [{"store_id": "a", "key": "disk", "since": 1.0}])
    base, _ = view({"a": health(), "b": health()}, snap=snap)
    code, page = get(base + "/fleet/stores/a")
    assert code == 200 and '<a href="/fleet/alerts?store=a">alerts triage (1 active)</a>' in page
    code, page = get(base + "/fleet/stores/b")
    assert code == 200 and '<a href="/fleet/alerts?store=b">alerts triage</a>' in page
    assert "active)</a>" not in page
    code, triage = get(base + "/fleet/alerts?store=a")
    assert code == 200 and "<h1>Fleet alerts: a</h1>" in triage and "<td>disk</td>" in triage


def test_alerts_triage_link_url_encodes_the_store_id(view, tmp_path):
    weird = '<b>"x"&/y'
    base, _ = view({weird: health()}, snap=write_rows(tmp_path, [FS.row(weird, health())]))
    code, page = get(base + href(weird))
    assert code == 200 and f'<a href="/fleet/alerts?store={quote(weird, safe="")}">alerts triage</a>' in page
    assert get(base + "/fleet/alerts?store=" + quote(weird, safe=""))[1].count("&lt;b&gt;") >= 1


def test_alerts_triage_link_is_present_when_the_snapshot_is_missing(view, tmp_path):
    base, _ = view({"a": health()}, snap=tmp_path / "missing.json")
    code, page = get(base + "/fleet/stores/a")
    assert code == 503 and '<a href="/fleet/alerts?store=a">alerts triage</a>' in page
