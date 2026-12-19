"""Tests the optional ?offset= non-negative integer skip on GET /fleet/alerts, GET /api/fleet/alerts and
GET /fleet/alerts.csv: applied after ?store=, ?severity=, ?key=, ?q= and ?sort= and before ?limit=, severity
counts pre-pagination, kept in the CSV/JSON links and search form, reset by severity, sort and limit links,
an alerts X-Y of N line with prev/next when ?limit= is active or the offset is positive, an offset past the
end gives no alerts, and 400 on empty, negative or non-integer values."""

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


def test_offset_skips_after_filters_and_sort_before_limit(view, tmp_path):
    base = base_of(view, tmp_path)
    for path, ks in ROUTES:
        assert ks(get(base + path + "?offset=1")[1]) == [B_DOWN, B_UP, G_CAP], path
        assert ks(get(base + path + "?offset=0")[1]) == [A_DISK, B_DOWN, B_UP, G_CAP], path
        assert ks(get(base + path + "?offset=1&limit=2")[1]) == [B_DOWN, B_UP], path
        assert ks(get(base + path + "?offset=1&sort=newest&limit=1")[1]) == [B_UP], path
        assert ks(get(base + path + "?offset=1&store=beta")[1]) == [B_UP], path
        assert ks(get(base + path + "?offset=1&severity=critical")[1]) == [B_DOWN], path
        code, body = get(base + path + "?offset=9")
        assert code == 200 and ("no active alerts" in body if path == "/fleet/alerts" else ks(body) == []), (
            path
        )
    d = json.loads(get(base + "/api/fleet/alerts?offset=1&limit=1")[1])
    assert d["offset"] == 1 and d["count"] == 1
    assert d["severity_all"] == 4 and d["severity_counts"] == {"critical": 2, "warn": 1}


def test_offset_kept_in_csv_json_and_form_reset_by_links_prev_next(view, tmp_path):
    base = base_of(view, tmp_path)
    code, body = get(base + "/fleet/alerts?sort=newest&limit=2&offset=1")
    assert code == 200 and html_keys(body) == [B_UP, B_DOWN]
    assert '<a href="/api/fleet/alerts?sort=newest&amp;limit=2&amp;offset=1">JSON</a>' in body
    assert '<a href="/fleet/alerts.csv?sort=newest&amp;limit=2&amp;offset=1">CSV</a>' in body
    assert '<input type="hidden" name="offset" value="1">' in body
    assert '<a href="/fleet/alerts?limit=2&amp;sort=oldest">oldest</a>' in body
    assert '<a href="/fleet/alerts?sort=newest&amp;limit=2&amp;severity=critical">critical' in body
    assert '<a href="/fleet/alerts?sort=newest&amp;limit=5">5</a>' in body
    assert "alerts 2-3 of 4" in body
    assert '<a href="/fleet/alerts?sort=newest&amp;limit=2">prev</a>' in body
    assert '<a href="/fleet/alerts?sort=newest&amp;limit=2&amp;offset=3">next</a>' in body
    first = get(base + "/fleet/alerts?limit=2")[1]
    assert '<a href="/fleet/alerts?limit=2&amp;offset=2">next</a>' in first and ">prev</a>" not in first
    assert ">next</a>" not in get(base + "/fleet/alerts")[1]


def test_invalid_offset_is_400_on_all_three_alerts_routes(view, tmp_path):
    base = base_of(view, tmp_path)
    for q in ("?offset=", "?offset=-1", "?offset=1.5", "?offset=x"):
        code, body = get(base + "/fleet/alerts" + q)
        assert code == 400 and "invalid offset" in body and "empty key" not in body, q
        code, body = get(base + "/api/fleet/alerts" + q)
        assert code == 400 and json.loads(body)["error"] == "invalid offset", q
        code, body = get(base + "/fleet/alerts.csv" + q)
        assert code == 400 and body == "invalid offset\n", q
