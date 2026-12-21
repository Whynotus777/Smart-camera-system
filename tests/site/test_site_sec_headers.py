"""Tests site-wide browser security headers: the store status server (/, /api/status, /healthz, /metrics,
404 and 501) and the fleet dashboard (pages, JSON, CSV, 400, 404, 405, 501 and OPTIONS 204) all send
X-Content-Type-Options: nosniff, X-Frame-Options: DENY and Referrer-Policy: no-referrer."""

import threading
import urllib.error
import urllib.request

from test_site_fleet_sort import setup
from test_site_status import fresh_store

from scs.site.config import StoreConfig
from scs.site.status import serve

pytest_plugins = ["test_site_fleet_snapshot"]

WANT = ("nosniff", "DENY", "no-referrer")


def secured(url, method="GET"):
    req = urllib.request.Request(url, method=method)  # noqa: S310 (local test server)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310 (local test server)
            got, h = r.status, r.headers
    except urllib.error.HTTPError as e:
        got, h = e.code, e.headers
    assert got < 600
    assert (h.get("X-Content-Type-Options"), h.get("X-Frame-Options"), h.get("Referrer-Policy")) == WANT, (
        url,
        method,
    )


def test_status_server_security_headers(cfg: StoreConfig):
    fresh_store(cfg)
    srv = serve(cfg, threading.Event(), port=0)
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        for path in ("/", "/api/status", "/healthz", "/metrics"):
            secured(base + path)
        secured(base + "/no-such-route")
        secured(base + "/", "POST")
        secured(base + "/", "HEAD")
    finally:
        srv.shutdown()
        srv.server_close()


def test_fleet_dashboard_security_headers(view, tmp_path):
    base = setup(view, tmp_path)
    for path in ("/fleet", "/api/fleet", "/fleet/stores.csv", "/healthz"):
        secured(base + path)
        secured(base + path, "HEAD")
    secured(base + "/api/fleet?limit=0")
    secured(base + "/no-such-route")
    secured(base + "/fleet", "POST")
    secured(base + "/api/fleet", "DELETE")
    secured(base + "/api/fleet", "OPTIONS")
