"""Tests CSV Content-Disposition and the browser security headers: the three paginated CSV endpoints
(/fleet/stores.csv, /fleet/alerts.csv, /fleet/stores/<id>/alerts.csv) send attachment filenames stores.csv,
alerts.csv and <store>-alerts.csv on 200 GET and HEAD, but not on errors or 304, and JSON endpoints send none;
every fleet_view.py response carries X-Frame-Options: DENY and Referrer-Policy: no-referrer alongside
X-Content-Type-Options: nosniff."""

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
            return r.status, r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.headers


def secured(url, code, method="GET"):
    got, h = fetch(url, method)
    want = (code, "nosniff", "DENY", "no-referrer")
    assert (got, h.get("X-Content-Type-Options"), h.get("X-Frame-Options"), h.get("Referrer-Policy")) == want


def disposition(base, path, name, bad, bad_code=400):
    for method in ("GET", "HEAD"):
        code, h = fetch(base + path, method)
        assert (code, h.get("Content-Disposition")) == (200, f'attachment; filename="{name}"'), (path, method)
        secured(base + path, 200, method)
    code, h = fetch(base + bad)
    assert code == bad_code and h.get("Content-Disposition") is None
    etag = fetch(base + path)[1].get("ETag")
    for _ in range(50):  # snapshot_age_s moves; retry until the body held still
        code, h = fetch(base + path, "GET", etag)
        if code == 304:
            break
        etag = h.get("ETag")
    assert code == 304 and h.get("Content-Disposition") is None


def test_csv_disposition(view, tmp_path):
    base = setup(view, tmp_path)
    disposition(base, "/fleet/stores.csv", "stores.csv", "/fleet/stores.csv?limit=0")
    alerts = base_of(view, tmp_path / "alerts")
    disposition(alerts, "/fleet/alerts.csv", "alerts.csv", "/fleet/alerts.csv?offset=-1")
    stores, _ = store_setup(view, tmp_path / "store")
    disposition(stores, "/fleet/stores/a/alerts.csv", "a-alerts.csv", "/fleet/stores/nope/alerts.csv", 404)
    for url in ("/api/fleet", "/api/fleet/alerts", "/api/fleet/stores/a/alerts", "/fleet", "/fleet/alerts"):
        code, h = fetch(stores + url)
        assert code == 200 and h.get("Content-Disposition") is None, url


def test_security_headers_on_other_responses(view, tmp_path):
    base, _ = store_setup(view, tmp_path)
    secured(base + "/fleet", 200)
    secured(base + "/healthz", 200)
    secured(base + "/api/fleet?limit=0", 400)
    secured(base + "/no-such-route", 404)
    secured(base + "/fleet", 501, "POST")
    secured(base + "/api/fleet", 204, "OPTIONS")
    secured(base + "/api/fleet", 405, "DELETE")
