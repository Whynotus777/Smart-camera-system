"""Tests the RFC 8288 relative Link pagination header on the six paginated CSV and JSON endpoints: rel="next"
when ?limit= is set and more rows follow, rel="prev" when ?limit= is set and the offset is positive (stepping
back by the limit, clamped at 0), filters and sort kept in the links, and no Link without ?limit=, on the last
page, or on 400 and 404 responses."""

import urllib.error
import urllib.request

from test_site_fleet_alerts_q import base_of
from test_site_fleet_sort import setup
from test_site_fleet_store_alerts_page import setup as store_setup

pytest_plugins = ["test_site_fleet_snapshot"]


def link(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:  # noqa: S310 (local test server)
            return r.status, r.headers.get("Link")
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Link")


def test_store_endpoints_links(view, tmp_path):
    base = setup(view, tmp_path)
    for path in ("/api/fleet", "/fleet/stores.csv"):
        assert link(base + path) == (200, None)
        assert link(base + path + "?offset=2") == (200, None)
        assert link(base + path + "?limit=2") == (200, f'<{path}?limit=2&offset=2>; rel="next"')
        both = f'<{path}?limit=2&offset=0>; rel="prev", <{path}?limit=2&offset=3>; rel="next"'
        assert link(base + path + "?limit=2&offset=1") == (200, both)
        assert link(base + path + "?limit=2&offset=2") == (200, f'<{path}?limit=2&offset=0>; rel="prev"')
        kept = f'<{path}?min_alerts=1&sort=alerts&limit=1&offset=1>; rel="next"'
        assert link(base + path + "?min_alerts=1&sort=alerts&limit=1") == (200, kept)
        assert link(base + path + "?limit=2&offset=-1") == (400, None)


def test_alerts_endpoints_links(view, tmp_path):
    base = base_of(view, tmp_path)
    for path in ("/api/fleet/alerts", "/fleet/alerts.csv"):
        assert link(base + path) == (200, None)
        assert link(base + path + "?limit=3") == (200, f'<{path}?limit=3&offset=3>; rel="next"')
        both = f'<{path}?limit=1&offset=0>; rel="prev", <{path}?limit=1&offset=2>; rel="next"'
        assert link(base + path + "?limit=1&offset=1") == (200, both)
        assert link(base + path + "?limit=1&offset=3") == (200, f'<{path}?limit=1&offset=2>; rel="prev"')
        kept = f'<{path}?store=beta&sort=newest&limit=1&offset=1>; rel="next"'
        assert link(base + path + "?store=beta&sort=newest&limit=1") == (200, kept)
        assert link(base + path + "?limit=0") == (400, None)


def test_store_alerts_endpoints_links(view, tmp_path):
    base, _ = store_setup(view, tmp_path)
    for path in ("/api/fleet/stores/a/alerts", "/fleet/stores/a/alerts.csv"):
        assert link(base + path) == (200, None)
        assert link(base + path + "?limit=2") == (200, f'<{path}?limit=2&offset=2>; rel="next"')
        assert link(base + path + "?limit=2&offset=1") == (200, f'<{path}?limit=2&offset=0>; rel="prev"')
        assert link(base + path + "?severity=warn&limit=1") == (200, None)
        assert link(base + path + "?offset=x") == (400, None)
    assert link(base + "/fleet/stores/nope/alerts.csv?limit=1") == (404, None)
