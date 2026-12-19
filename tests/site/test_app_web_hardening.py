"""Tests HTTP hardening on the review web server (src/scs/app/web.py): the page, /api/alerts and /healthz
send Cache-Control: no-cache while clips, clip ranges and errors keep no-store; OPTIONS answers 204 with
Allow: GET, HEAD, POST, OPTIONS and an empty body; unimplemented methods keep 501 and now send the same
Allow; every one of these responses carries the three browser security headers."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler

CLIP = "/clips/" + "a" * 32 + ".mp4"
ALLOW = "GET, HEAD, POST, OPTIONS"
WANT = ("nosniff", "DENY", "no-referrer")


@pytest.fixture
def base(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clips = clip_dir(tmp_path)
    clips.mkdir(parents=True)
    (clips / ("a" * 32 + ".mp4")).write_bytes(bytes(range(256)) * 4)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()
    srv.server_close()


def fetch(url, method="GET", headers=None):
    req = urllib.request.Request(url, method=method, headers=headers or {})  # noqa: S310 (local server)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310 (local test server)
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def secured(h):
    return (h.get("X-Content-Type-Options"), h.get("X-Frame-Options"), h.get("Referrer-Policy")) == WANT


def test_cache_control(base):
    for path in ("/", "/index.html", "/api/alerts", "/healthz"):
        for method in ("GET", "HEAD"):
            code, h, _ = fetch(base + path, method)
            assert (code, h.get("Cache-Control")) == (200, "no-cache"), (path, method)
            assert secured(h)
    for path, headers, want in (
        (CLIP, {}, 200),
        (CLIP, {"Range": "bytes=0-9"}, 206),
        (CLIP, {"Range": "bytes=9999-"}, 416),
        ("/clips/" + "b" * 32 + ".mp4", {}, 404),
        ("/no-such-route", {}, 404),
    ):
        code, h, _ = fetch(base + path, headers=headers)
        assert (code, h.get("Cache-Control")) == (want, "no-store"), path


def test_options_and_unimplemented_methods(base):
    for path in ("/", "/api/alerts", CLIP):
        code, h, body = fetch(base + path, "OPTIONS")
        assert (code, h.get("Allow"), body) == (204, ALLOW, b""), path
        assert secured(h)
    for method in ("PUT", "DELETE", "PATCH"):
        code, h, _ = fetch(base + "/api/alerts", method)
        assert (code, h.get("Allow")) == (501, ALLOW), method
        assert secured(h)
