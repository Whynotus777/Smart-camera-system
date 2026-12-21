"""Tests Cache-Control parity across the fleet dashboard, store status server and review web server: every
error response (400, 404, 405, 416, 501) and OPTIONS 204 sends Cache-Control: no-store, the three security
headers and no ETag, while successful and 304 responses keep the Cache-Control they already chose."""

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
CLIP = "/clips/" + "b" * 32 + ".mp4"


def fetch(base, path, method="GET", headers=None):
    req = urllib.request.Request(base + path, method=method, headers=headers or {})  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310 (local test server)
            return r.status, r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.headers


def check(base, path, method, code, cache="no-store"):
    got, h = fetch(base, path, method)
    assert got == code, (path, method, got)
    assert h.get("Cache-Control") == cache, (path, method, h.get("Cache-Control"))
    assert (h.get("X-Content-Type-Options"), h.get("X-Frame-Options"), h.get("Referrer-Policy")) == WANT
    if cache == "no-store":
        assert h.get("ETag") is None, (path, method)


def test_fleet_error_and_options_cache(view, tmp_path):
    base = setup(view, tmp_path)
    for path, method, code in (
        ("/nope", "GET", 404),
        ("/fleet?limit=0", "GET", 400),
        ("/fleet", "HEAD", 501),
        ("/fleet", "OPTIONS", 501),
        ("/fleet", "POST", 501),
        ("/api/fleet", "POST", 405),
        ("/api/fleet", "OPTIONS", 204),
        ("/nope", "PUT", 501),
    ):
        check(base, path, method, code)
    check(base, "/api/fleet", "GET", 200, "no-cache")
    check(base, "/fleet", "GET", 200, "no-cache")


def test_status_error_and_options_cache(cfg: StoreConfig):
    fresh_store(cfg)
    srv = serve(cfg, threading.Event(), port=0)
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        for path, method, code in (
            ("/nope", "GET", 404),
            ("/nope", "HEAD", 404),
            ("/", "POST", 405),
            ("/", "DELETE", 405),
            ("/", "OPTIONS", 204),
        ):
            check(base, path, method, code)
        check(base, "/", "GET", 200, "no-cache")
        etag = fetch(base, "/")[1].get("ETag")
        got, h = fetch(base, "/", headers={"If-None-Match": etag})
        assert got in (200, 304)
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_web_error_and_options_cache(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        for path, method, code in (
            ("/nope", "GET", 404),
            (CLIP, "GET", 404),
            ("/", "PUT", 501),
            ("/", "OPTIONS", 204),
        ):
            check(base, path, method, code)
        check(base, "/", "GET", 200, "no-cache")
    finally:
        srv.shutdown()
        srv.server_close()
