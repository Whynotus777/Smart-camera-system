"""Tests the optional ?key= exact alert-key filter on GET /fleet/alerts, GET /api/fleet/alerts and
GET /fleet/alerts.csv: exact (not substring, case-sensitive) matches on all three, combined with ?store=,
?severity=, ?q= and ?sort=, kept in links and the search form with a clear-key link, unknown key gives no
rows, and 400 on an empty key."""

import json

from test_site_fleet_alerts_q import base_of, csv_keys, keys
from test_site_fleet_alerts_sort import html_keys
from test_site_fleet_snapshot import get

pytest_plugins = ["test_site_fleet_snapshot"]

A_DISK = ("alpha", "disk")
B_DOWN = ("beta", "unreachable")
B_UP = ("beta", "upload")
G_CAP = ("gamma", "queue-cap")


def test_key_filters_exactly_on_all_three_routes(view, tmp_path):
    base = base_of(view, tmp_path)
    code, body = get(base + "/api/fleet/alerts?key=disk")
    assert code == 200 and keys(body) == [A_DISK] and json.loads(body)["key_filter"] == "disk"
    assert csv_keys(get(base + "/fleet/alerts.csv?key=upload")[1]) == [B_UP]
    assert html_keys(get(base + "/fleet/alerts?key=queue-cap")[1]) == [G_CAP]
    for q in ("key=dis", "key=DISK", "key=queue"):
        assert keys(get(base + "/api/fleet/alerts?" + q)[1]) == [], q
    assert keys(get(base + "/api/fleet/alerts?key=nomatch")[1]) == []


def test_key_combines_with_other_filters_and_is_kept_in_links(view, tmp_path):
    base = base_of(view, tmp_path)
    assert keys(get(base + "/api/fleet/alerts?store=beta&key=upload")[1]) == [B_UP]
    assert keys(get(base + "/api/fleet/alerts?severity=warn&key=disk")[1]) == []
    d = json.loads(get(base + "/api/fleet/alerts?key=disk&severity=critical")[1])
    assert d["severity_all"] == 1 and d["severity_counts"] == {"critical": 1, "warn": 0}
    assert keys(get(base + "/api/fleet/alerts?q=beta&key=unreachable&sort=newest")[1]) == [B_DOWN]
    code, body = get(base + "/fleet/alerts?store=beta&severity=critical&q=beta&key=unreachable&sort=newest")
    assert code == 200 and html_keys(body) == [B_DOWN]
    keep = "store=beta&amp;severity=critical&amp;q=beta&amp;key=unreachable&amp;sort=newest"
    assert f'<a href="/api/fleet/alerts?{keep}">JSON</a>' in body
    assert f'<a href="/fleet/alerts.csv?{keep}">CSV</a>' in body
    assert (
        '<a href="/fleet/alerts?store=beta&amp;q=beta&amp;key=unreachable&amp;sort=newest">all 1</a>' in body
    )
    assert '<input type="hidden" name="key" value="unreachable">' in body
    no_key = "store=beta&amp;severity=critical&amp;q=beta&amp;sort=newest"
    assert f'<a href="/fleet/alerts?{no_key}">clear key</a>' in body
    no_q = "store=beta&amp;severity=critical&amp;key=unreachable&amp;sort=newest"
    assert f'<a href="/fleet/alerts?{no_q}">clear search</a>' in body
    sort_link = "store=beta&amp;severity=critical&amp;q=beta&amp;key=unreachable&amp;sort=oldest"
    assert f'<a href="/fleet/alerts?{sort_link}">oldest</a>' in body


def test_empty_key_is_400_and_other_errors_unchanged(view, tmp_path):
    base = base_of(view, tmp_path)
    for path in ("/fleet/alerts", "/api/fleet/alerts", "/fleet/alerts.csv"):
        assert get(base + path + "?key=")[0] == 400, path
    code, body = get(base + "/api/fleet/alerts?key=")
    assert json.loads(body)["error"] == "empty key"
    assert get(base + "/fleet/alerts?key=")[1] == "empty key\n"
    assert "unknown severity" in get(base + "/fleet/alerts?severity=bogus&key=")[1]
    code, body = get(base + "/fleet/alerts?key=" + "%3Cscript%3E")
    assert code == 200 and "<script>" not in body
