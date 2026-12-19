"""Tests the optional ?limit= positive-integer cap on the per-store alerts routes
/fleet/stores/<id>/alerts, /api/fleet/stores/<id>/alerts and /fleet/stores/<id>/alerts.csv: keeps the first N
alerts after ?severity=, ?key=, ?q= and ?sort=, severity strip counts taken before truncation, kept in links,
strips and the search form with a limit strip and a clear-limit link, and 400 on empty, zero, negative or
non-integer values."""

import json

from test_site_fleet_snapshot import get
from test_site_fleet_store_alerts_page import setup
from test_site_fleet_store_alerts_q_sort import ROUTES, keys_of

pytest_plugins = ["test_site_fleet_snapshot"]


def test_limit_caps_all_three_per_store_routes_after_filters_and_sort(view, tmp_path):
    base, _ = setup(view, tmp_path)
    for path in ROUTES:
        assert keys_of(path, get(base + path + "?limit=2")[1]) == ["privacy", "queue-backlog"], path
        assert keys_of(path, get(base + path + "?limit=9")[1]) == ["privacy", "queue-backlog", "upload"], path
        assert keys_of(path, get(base + path + "?limit=1&sort=newest")[1]) == ["upload"], path
        assert keys_of(path, get(base + path + "?limit=1&severity=warn")[1]) == ["queue-backlog"], path
        assert keys_of(path, get(base + path + "?limit=1&q=p")[1]) == ["privacy", "upload"][:1], path
    d = json.loads(get(base + "/api/fleet/stores/a/alerts?limit=2")[1])
    assert d["count"] == 2 and d["limit"] == 2 and d["limit_total"] == 3


def test_severity_counts_before_truncation_and_limit_kept_in_links(view, tmp_path):
    base, _ = setup(view, tmp_path)
    d = json.loads(get(base + "/api/fleet/stores/a/alerts?limit=1")[1])
    assert d["severity_all"] == 3
    code, body = get(base + "/fleet/stores/a/alerts?severity=warn&q=backlog&sort=newest&limit=1")
    assert code == 200 and keys_of(ROUTES[0], body) == ["queue-backlog"]
    keep = "severity=warn&amp;q=backlog&amp;sort=newest&amp;limit=1"
    assert f'<a href="/api/fleet/stores/a/alerts?{keep}">JSON</a>' in body
    assert f'<a href="/fleet/stores/a/alerts.csv?{keep}">CSV</a>' in body
    assert '<input type="hidden" name="limit" value="1">' in body
    assert '<a href="/fleet/stores/a/alerts?q=backlog&amp;sort=newest&amp;limit=1">all 1</a>' in body
    assert '<a href="/fleet/stores/a/alerts?severity=warn&amp;q=backlog&amp;limit=1&amp;sort=oldest">' in body
    assert (
        '<a href="/fleet/stores/a/alerts?severity=warn&amp;q=backlog&amp;sort=newest">clear limit</a>' in body
    )
    assert "showing at most 1 alerts of 1" in body
    assert '<a href="/fleet/stores/a/alerts?limit=5">5</a>' in get(base + "/fleet/stores/a/alerts")[1]
    assert (
        '<a href="/fleet/stores/a/alerts?limit=1"><b>1</b></a>'
        in get(base + "/fleet/stores/a/alerts?limit=1")[1]
    )


def test_invalid_limit_is_400_on_all_three_per_store_routes(view, tmp_path):
    base, _ = setup(view, tmp_path)
    for q in ("?limit=", "?limit=0", "?limit=-1", "?limit=1.5", "?limit=x"):
        code, body = get(base + "/fleet/stores/a/alerts" + q)
        assert code == 400 and body == "<p>invalid limit</p>", q
        code, body = get(base + "/api/fleet/stores/a/alerts" + q)
        assert code == 400 and json.loads(body)["error"] == "invalid limit", q
        code, body = get(base + "/fleet/stores/a/alerts.csv" + q)
        assert code == 400 and body == "invalid limit\n", q
