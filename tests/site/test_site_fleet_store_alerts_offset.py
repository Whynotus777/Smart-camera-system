"""Tests the optional ?offset= non-negative integer skip on the per-store alerts routes
/fleet/stores/<id>/alerts, /api/fleet/stores/<id>/alerts and /fleet/stores/<id>/alerts.csv: applied after
?severity=, ?key=, ?q= and ?sort= and before ?limit=, severity counts pre-pagination, kept in the CSV/JSON
links and search form, reset by severity, sort and limit links, an alerts X-Y of N line with prev/next when
?limit= is active or the offset is positive, an offset past the end gives no alerts, and 400 on empty,
negative or non-integer values."""

import json

from test_site_fleet_snapshot import get
from test_site_fleet_store_alerts_page import setup
from test_site_fleet_store_alerts_q_sort import ROUTES, keys_of

pytest_plugins = ["test_site_fleet_snapshot"]


def test_offset_skips_after_filters_and_sort_before_limit(view, tmp_path):
    base, _ = setup(view, tmp_path)
    for path in ROUTES:
        assert keys_of(path, get(base + path + "?offset=1")[1]) == ["queue-backlog", "upload"], path
        assert keys_of(path, get(base + path + "?offset=0")[1]) == ["privacy", "queue-backlog", "upload"], (
            path
        )
        assert keys_of(path, get(base + path + "?offset=1&limit=1")[1]) == ["queue-backlog"], path
        assert keys_of(path, get(base + path + "?offset=1&sort=newest")[1]) == ["queue-backlog", "privacy"]
        assert keys_of(path, get(base + path + "?offset=1&severity=warn")[1]) == [], path
        code, body = get(base + path + "?offset=9")
        assert code == 200, path
        assert "no active alerts" in body if path == ROUTES[0] else keys_of(path, body) == [], path
    d = json.loads(get(base + "/api/fleet/stores/a/alerts?offset=1&limit=1")[1])
    assert d["offset"] == 1 and d["count"] == 1 and d["severity_all"] == 3


def test_offset_kept_in_csv_json_and_form_reset_by_links_prev_next(view, tmp_path):
    base, _ = setup(view, tmp_path)
    code, body = get(base + "/fleet/stores/a/alerts?sort=newest&limit=1&offset=1")
    assert code == 200 and keys_of(ROUTES[0], body) == ["queue-backlog"]
    keep = "sort=newest&amp;limit=1&amp;offset=1"
    assert f'<a href="/api/fleet/stores/a/alerts?{keep}">JSON</a>' in body
    assert f'<a href="/fleet/stores/a/alerts.csv?{keep}">CSV</a>' in body
    assert '<input type="hidden" name="offset" value="1">' in body
    assert '<a href="/fleet/stores/a/alerts?limit=1&amp;sort=oldest">oldest</a>' in body
    assert '<a href="/fleet/stores/a/alerts?severity=warn&amp;sort=newest&amp;limit=1">warn' in body
    assert '<a href="/fleet/stores/a/alerts?sort=newest&amp;limit=5">5</a>' in body
    assert "alerts 2-2 of 3" in body
    assert '<a href="/fleet/stores/a/alerts?sort=newest&amp;limit=1">prev</a>' in body
    assert '<a href="/fleet/stores/a/alerts?sort=newest&amp;limit=1&amp;offset=2">next</a>' in body
    first = get(base + "/fleet/stores/a/alerts?limit=1")[1]
    assert '<a href="/fleet/stores/a/alerts?limit=1&amp;offset=1">next</a>' in first
    assert ">prev</a>" not in first
    assert ">next</a>" not in get(base + "/fleet/stores/a/alerts")[1]


def test_invalid_offset_is_400_on_all_three_per_store_routes(view, tmp_path):
    base, _ = setup(view, tmp_path)
    for q in ("?offset=", "?offset=-1", "?offset=1.5", "?offset=x"):
        code, body = get(base + "/fleet/stores/a/alerts" + q)
        assert code == 400 and body == "<p>invalid offset</p>", q
        code, body = get(base + "/api/fleet/stores/a/alerts" + q)
        assert code == 400 and json.loads(body)["error"] == "invalid offset", q
        code, body = get(base + "/fleet/stores/a/alerts.csv" + q)
        assert code == 400 and body == "invalid offset\n", q
