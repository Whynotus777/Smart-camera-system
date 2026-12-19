"""Tests OPTIONS and X-Content-Type-Options on the fleet dashboard: OPTIONS on the six paginated CSV and
JSON endpoints answers 204 with Allow: GET, HEAD, OPTIONS and an empty body, OPTIONS elsewhere stays 501, and
every response (200, 204, 304, 400, 404, 405, 501) carries X-Content-Type-Options: nosniff."""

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


def nosniff(url, code, method="GET", inm=None):
    got, h, _ = fetch(url, method, inm)
    assert (got, h.get("X-Content-Type-Options")) == (code, "nosniff"), (url, method, got)


def check(base, paths, missing, missing_code=400):
    for path in paths:
        code, h, body = fetch(base + path, "OPTIONS")
        assert (code, h.get("Allow"), body) == (204, "GET, HEAD, OPTIONS", b"")
        nosniff(base + path, 204, "OPTIONS")
        nosniff(base + path, 200)
        nosniff(base + path, 200, "HEAD")
        etag = h and fetch(base + path)[1].get("ETag")
        for _ in range(50):  # snapshot_age_s moves; retry until the body held still
            code, hh, _ = fetch(base + path, "GET", etag)
            if code == 304:
                break
            etag = hh.get("ETag")
        assert code == 304 and hh.get("X-Content-Type-Options") == "nosniff"
        nosniff(base + path, 405, "POST")
    nosniff(base + missing, missing_code)
    nosniff(base + "/fleet", 501, "OPTIONS")
    nosniff(base + "/no-such-route", 404)


def test_store_endpoints_options_and_nosniff(view, tmp_path):
    base = setup(view, tmp_path)
    check(base, ["/api/fleet", "/fleet/stores.csv"], "/api/fleet?limit=0")
    nosniff(base + "/api/fleet?limit=0", 400)
    nosniff(base + "/fleet", 200)
    nosniff(base + "/healthz", 200)


def test_alerts_endpoints_options_and_nosniff(view, tmp_path):
    base = base_of(view, tmp_path)
    check(base, ["/api/fleet/alerts", "/fleet/alerts.csv"], "/fleet/alerts.csv?offset=-1")
    nosniff(base + "/fleet/alerts.csv?offset=-1", 400)


def test_store_alerts_endpoints_options_and_nosniff(view, tmp_path):
    base, _ = store_setup(view, tmp_path)
    paths = ["/api/fleet/stores/a/alerts", "/fleet/stores/a/alerts.csv"]
    check(base, paths, "/fleet/stores/nope/alerts.csv", 404)
    nosniff(base + "/fleet/stores/a/alerts.csv?limit=x", 400)
