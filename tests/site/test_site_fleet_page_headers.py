"""Tests the pagination headers X-Total-Count, X-Offset and X-Has-More (plus X-Limit when ?limit= is set) on
200 responses of the six paginated CSV and JSON endpoints, that they match the JSON metadata across pages and
filters, and that they are absent on 400 errors and on endpoints that are not paginated."""

import json
import urllib.error
import urllib.request

from test_site_fleet_alerts_q import base_of
from test_site_fleet_sort import setup
from test_site_fleet_store_alerts_page import setup as store_setup

pytest_plugins = ["test_site_fleet_snapshot"]

NAMES = ("X-Total-Count", "X-Offset", "X-Has-More", "X-Limit")


def fetch(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:  # noqa: S310 (local test server)
            code, headers, body = r.status, r.headers, r.read().decode()
    except urllib.error.HTTPError as e:
        code, headers, body = e.code, e.headers, e.read().decode()
    return code, tuple(headers.get(n) for n in NAMES), body


def test_store_endpoints_headers(view, tmp_path):
    base = setup(view, tmp_path)
    for path in ("/api/fleet", "/fleet/stores.csv"):
        assert fetch(base + path)[1] == ("4", "0", "false", None)
        assert fetch(base + path + "?limit=2")[1] == ("4", "0", "true", "2")
        assert fetch(base + path + "?limit=2&offset=2")[1] == ("4", "2", "false", "2")
        assert fetch(base + path + "?offset=9")[1] == ("4", "9", "false", None)
        assert fetch(base + path + "?min_alerts=1&limit=1")[1] == ("2", "0", "true", "1")
        code, hdrs, _ = fetch(base + path + "?offset=-1")
        assert code == 400 and hdrs == (None, None, None, None)
    code, _, body = fetch(base + "/api/fleet?limit=2&offset=1")
    d = json.loads(body)
    assert code == 200 and (d["total"], d["offset"], d["has_more"], d["limit"]) == (4, 1, True, 2)


def test_alerts_endpoints_headers(view, tmp_path):
    base = base_of(view, tmp_path)
    for path in ("/api/fleet/alerts", "/fleet/alerts.csv"):
        assert fetch(base + path)[1] == ("4", "0", "false", None)
        assert fetch(base + path + "?limit=1&offset=1")[1] == ("4", "1", "true", "1")
        assert fetch(base + path + "?store=beta&limit=1")[1] == ("2", "0", "true", "1")
        assert fetch(base + path + "?offset=3")[1] == ("4", "3", "false", None)
        code, hdrs, _ = fetch(base + path + "?limit=0")
        assert code == 400 and hdrs == (None, None, None, None)


def test_store_alerts_endpoints_headers(view, tmp_path):
    base, _ = store_setup(view, tmp_path)
    for path in ("/api/fleet/stores/a/alerts", "/fleet/stores/a/alerts.csv"):
        assert fetch(base + path)[1] == ("3", "0", "false", None)
        assert fetch(base + path + "?limit=2")[1] == ("3", "0", "true", "2")
        assert fetch(base + path + "?limit=2&offset=1")[1] == ("3", "1", "false", "2")
        assert fetch(base + path + "?severity=warn&limit=1")[1] == ("1", "0", "false", "1")
        code, hdrs, _ = fetch(base + path + "?offset=x")
        assert code == 400 and hdrs == (None, None, None, None)
    code, hdrs, _ = fetch(base + "/fleet/stores/nope/alerts.csv")
    assert code == 404 and hdrs == (None, None, None, None)
    assert fetch(base + "/fleet/alerts")[1] == (None, None, None, None)
