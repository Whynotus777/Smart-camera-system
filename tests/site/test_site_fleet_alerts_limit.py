"""Tests the optional ?limit= positive-integer cap on GET /fleet/alerts, GET /api/fleet/alerts and
GET /fleet/alerts.csv: keeps the first N alerts after ?store=, ?severity=, ?key=, ?q= and ?sort=, severity
strip counts taken before truncation, kept in links, strips and the search form with a limit strip and a
clear-limit link, and 400 on empty, zero, negative or non-integer values."""

import json

from test_site_fleet_alerts_q import base_of, csv_keys, keys
from test_site_fleet_alerts_sort import html_keys
from test_site_fleet_snapshot import get

pytest_plugins = ["test_site_fleet_snapshot"]

A_DISK = ("alpha", "disk")
B_DOWN = ("beta", "unreachable")
B_UP = ("beta", "upload")
G_CAP = ("gamma", "queue-cap")
ROUTES = (("/fleet/alerts", html_keys), ("/api/fleet/alerts", keys), ("/fleet/alerts.csv", csv_keys))


def test_limit_caps_all_three_routes_after_filters_and_sort(view, tmp_path):
    base = base_of(view, tmp_path)
    for path, ks in ROUTES:
        assert ks(get(base + path + "?limit=2")[1]) == [A_DISK, B_DOWN], path
        assert ks(get(base + path + "?limit=9")[1]) == [A_DISK, B_DOWN, B_UP, G_CAP], path
        assert ks(get(base + path + "?limit=1&sort=newest")[1]) == [G_CAP], path
        assert ks(get(base + path + "?limit=1&store=beta")[1]) == [B_DOWN], path
        assert ks(get(base + path + "?limit=5&q=beta&sort=newest")[1]) == [B_UP, B_DOWN], path
        assert ks(get(base + path + "?limit=1&key=upload")[1]) == [B_UP], path
        assert ks(get(base + path + "?limit=1&severity=warn")[1]) == [G_CAP], path
    d = json.loads(get(base + "/api/fleet/alerts?limit=2")[1])
    assert d["count"] == 2 and d["limit"] == 2 and d["limit_total"] == 4


def test_severity_counts_before_truncation_and_limit_kept_in_links(view, tmp_path):
    base = base_of(view, tmp_path)
    d = json.loads(get(base + "/api/fleet/alerts?limit=1")[1])
    assert d["severity_all"] == 4 and d["severity_counts"] == {"critical": 2, "warn": 1}
    q = "store=beta&severity=critical&q=beta&key=unreachable&sort=newest&limit=1"
    code, body = get(base + "/fleet/alerts?" + q)
    assert code == 200 and html_keys(body) == [B_DOWN]
    keep = q.replace("&", "&amp;")
    assert f'<a href="/api/fleet/alerts?{keep}">JSON</a>' in body
    assert f'<a href="/fleet/alerts.csv?{keep}">CSV</a>' in body
    assert '<input type="hidden" name="limit" value="1">' in body
    pre = "store=beta&amp;severity=critical&amp;q=beta&amp;key=unreachable"
    assert f'<a href="/fleet/alerts?{pre}&amp;limit=1&amp;sort=oldest">oldest</a>' in body
    no_sev = "store=beta&amp;q=beta&amp;key=unreachable"
    assert f'<a href="/fleet/alerts?{no_sev}&amp;sort=newest&amp;limit=1">all 1</a>' in body
    no_lim = "store=beta&amp;severity=critical&amp;q=beta&amp;key=unreachable&amp;sort=newest"
    assert f'<a href="/fleet/alerts?{no_lim}">clear limit</a>' in body
    assert "showing at most 1 alerts of 1" in body
    only = get(base + "/fleet/alerts?limit=1")[1]
    assert '<a href="/fleet/alerts?limit=1"><b>1</b></a>' in only
    assert '<p>limit: <a href="/fleet/alerts?limit=1">1</a>' in get(base + "/fleet/alerts")[1]
    assert '<a href="/fleet/alerts.csv?limit=1">CSV</a>' in only


def test_invalid_limit_is_400_on_all_three(view, tmp_path):
    base = base_of(view, tmp_path)
    for q in ("?limit=", "?limit=0", "?limit=-1", "?limit=2.5", "?limit=x"):
        code, body = get(base + "/fleet/alerts" + q)
        assert code == 400 and body == "invalid limit\n", q
        code, body = get(base + "/api/fleet/alerts" + q)
        assert code == 400 and json.loads(body)["error"] == "invalid limit", q
        code, body = get(base + "/fleet/alerts.csv" + q)
        assert code == 400 and body == "invalid limit\n", q
