"""Tests HEAD on the six paginated CSV and JSON endpoints (/fleet/stores.csv, /fleet/alerts.csv,
/fleet/stores/<id>/alerts.csv, /api/fleet, /api/fleet/alerts, /api/fleet/stores/<id>/alerts): the same status
(200, 400, 404) and the same headers, including the pagination and Link headers, as GET, with an empty body,
while GET still returns its body and HEAD on other paths stays unsupported."""

import urllib.error
import urllib.request

from test_site_fleet_alerts_q import base_of
from test_site_fleet_sort import setup
from test_site_fleet_store_alerts_page import setup as store_setup

pytest_plugins = ["test_site_fleet_snapshot"]

NAMES = ("Content-Type", "Content-Length", "X-Total-Count", "X-Offset", "X-Has-More", "X-Limit", "Link")


def fetch(url, method="GET"):
    req = urllib.request.Request(url, method=method)  # noqa: S310 (local test server)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310 (local test server)
            code, headers, body = r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        code, headers, body = e.code, e.headers, e.read()
    return code, tuple(headers.get(n) for n in NAMES), body


def same_as_get(url, code):
    g_code, g_headers, g_body = fetch(url)
    h_code, h_headers, h_body = fetch(url, "HEAD")
    assert g_code == code and g_body
    assert (h_code, h_headers, h_body) == (g_code, g_headers, b"")


def test_store_endpoints_head(view, tmp_path):
    base = setup(view, tmp_path)
    for path in ("/api/fleet", "/fleet/stores.csv"):
        same_as_get(base + path, 200)
        same_as_get(base + path + "?limit=2", 200)
        same_as_get(base + path + "?limit=2&offset=1", 200)
        same_as_get(base + path + "?limit=0", 400)
    assert fetch(base + "/api/fleet?limit=2", "HEAD")[1][6]


def test_alerts_endpoints_head(view, tmp_path):
    base = base_of(view, tmp_path)
    for path in ("/api/fleet/alerts", "/fleet/alerts.csv"):
        same_as_get(base + path, 200)
        same_as_get(base + path + "?limit=1&offset=1", 200)
        same_as_get(base + path + "?offset=-1", 400)


def test_store_alerts_endpoints_head(view, tmp_path):
    base, _ = store_setup(view, tmp_path)
    for path in ("/api/fleet/stores/a/alerts", "/fleet/stores/a/alerts.csv"):
        same_as_get(base + path, 200)
        same_as_get(base + path + "?limit=1&offset=1", 200)
        same_as_get(base + path + "?limit=x", 400)
    for path in ("/api/fleet/stores/nope/alerts", "/fleet/stores/nope/alerts.csv"):
        same_as_get(base + path, 404)
    assert fetch(base + "/fleet", "HEAD")[0] == 501
    assert fetch(base + "/api/fleet", "GET")[2]
