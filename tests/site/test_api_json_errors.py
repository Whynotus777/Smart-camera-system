"""Tests structured JSON errors on /api/ routes of the fleet dashboard, store status server and review web
server: unknown /api/ routes answer 404, unsupported methods answer 405 or 501, each as application/json
with an "error" message, Cache-Control: no-store and the three security headers, while non-API routes keep
their existing HTML or plain-text error bodies."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from test_site_fleet_sort import setup
from test_site_status import fresh_store

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler
from scs.site.config import StoreConfig
from scs.site.status import serve

pytest_plugins = ["test_site_fleet_snapshot"]

WANT = ("nosniff", "DENY", "no-referrer")


def fetch(base, path, method="GET"):
    req = urllib.request.Request(base + path, method=method)  # noqa: S310 (local test server)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310 (local test server)
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def json_error(base, path, method, code):
    got, h, body = fetch(base, path, method)
    assert got == code, (path, method, got)
    assert h.get("Content-Type") == "application/json", (path, method, h.get("Content-Type"))
    if method != "HEAD":
        assert isinstance(json.loads(body)["error"], str) and json.loads(body)["error"], (path, method)
    else:
        assert body == b""
    assert h.get("Cache-Control") == "no-store" and h.get("ETag") is None, (path, method)
    assert (h.get("X-Content-Type-Options"), h.get("X-Frame-Options"), h.get("Referrer-Policy")) == WANT


def test_fleet_api_json_errors(view, tmp_path):
    base = setup(view, tmp_path)
    json_error(base, "/api/nope", "GET", 404)
    json_error(base, "/api/fleet/stores/a/nope", "GET", 404)
    for method in ("POST", "PUT", "DELETE", "PATCH"):
        json_error(base, "/api/fleet", method, 405)
        json_error(base, "/api/nope", method, 501)
    code, h, body = fetch(base, "/nope")
    assert code == 404 and h.get("Content-Type", "").startswith("text/html") and body.startswith(b"<!DOCTYPE")
    for path in ("/fleet/stores.csv", "/fleet/alerts.csv", "/fleet/stores/a/alerts.csv"):
        json_error(base, path, "POST", 405)
        code, h, _ = fetch(base, path, "DELETE")
        assert code == 405 and h.get("Allow") == "GET, HEAD, OPTIONS", path


def test_status_api_json_errors(cfg: StoreConfig):
    fresh_store(cfg)
    srv = serve(cfg, threading.Event(), port=0)
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        json_error(base, "/api/nope", "GET", 404)
        json_error(base, "/api/nope", "HEAD", 404)
        code, h, body = fetch(base, "/nope")
        assert code == 404 and body.startswith(b"<!DOCTYPE")
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_web_api_json_errors(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        json_error(base, "/api/nope", "GET", 404)
        for method in ("PUT", "DELETE", "PATCH"):
            json_error(base, "/api/alerts", method, 501)
        code, h, body = fetch(base, "/", "PUT")
        assert (code, body) == (501, b"")
    finally:
        srv.shutdown()
        srv.server_close()
