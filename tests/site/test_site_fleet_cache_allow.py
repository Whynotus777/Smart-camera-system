"""Tests HTTP caching and method hygiene on the six paginated CSV and JSON endpoints: 200 and 304 responses
(GET and HEAD) carry Cache-Control: no-cache, other responses keep no-store, and POST, PUT, DELETE and PATCH
on the six read-only endpoints answer 405 with Allow: GET, HEAD, OPTIONS,
while other paths keep answering 501."""

import urllib.error
import urllib.request

from test_site_fleet_alerts_q import base_of
from test_site_fleet_sort import setup
from test_site_fleet_store_alerts_page import setup as store_setup

pytest_plugins = ["test_site_fleet_snapshot"]


def fetch(url, method="GET", inm=None):
    req = urllib.request.Request(url, method=method)  # noqa: S310 (local test server)
    if inm is not None:
        req.add_header("If-None-Match", inm)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310 (local test server)
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def check(base, paths, errors):
    for path in paths:
        for method in ("GET", "HEAD"):
            code, h, _ = fetch(base + path, method)
            assert code == 200 and h.get("Cache-Control") == "no-cache", (path, method)
            etag = h.get("ETag")
            for _ in range(50):  # snapshot_age_s moves; retry until the body held still
                code, h, body = fetch(base + path, method, etag)
                if code == 304:
                    break
                etag = h.get("ETag")
            assert code == 304 and h.get("Cache-Control") == "no-cache" and body == b""
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            code, h, _ = fetch(base + path, method)
            assert code == 405 and h.get("Allow") == "GET, HEAD, OPTIONS", (path, method)
    for url, code in errors:
        got, h, _ = fetch(base + url)
        assert got == code and h.get("Cache-Control") == "no-store"
    code, h, _ = fetch(base + "/fleet", "POST")
    assert code == 501 and h.get("Allow") is None


def test_store_endpoints_cache_and_methods(view, tmp_path):
    base = setup(view, tmp_path)
    check(base, ["/api/fleet", "/fleet/stores.csv"], [("/api/fleet?limit=0", 400)])


def test_alerts_endpoints_cache_and_methods(view, tmp_path):
    base = base_of(view, tmp_path)
    check(base, ["/api/fleet/alerts", "/fleet/alerts.csv"], [("/fleet/alerts.csv?offset=-1", 400)])


def test_store_alerts_endpoints_cache_and_methods(view, tmp_path):
    base, _ = store_setup(view, tmp_path)
    paths = ["/api/fleet/stores/a/alerts", "/fleet/stores/a/alerts.csv"]
    check(base, paths, [("/fleet/stores/a/alerts.csv?limit=x", 400), ("/fleet/stores/nope/alerts.csv", 404)])
