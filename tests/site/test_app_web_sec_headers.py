"""Tests browser security headers on the review web server (src/scs/app/web.py): the page, JSON, health,
clips with and without Range, and error responses (400, 404, 416, 501) all send X-Content-Type-Options:
nosniff, X-Frame-Options: DENY and Referrer-Policy: no-referrer."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler

WANT = ("nosniff", "DENY", "no-referrer")


def secured(url, method="GET", body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310 (local test server)
            got, h = r.status, r.headers
    except urllib.error.HTTPError as e:
        got, h = e.code, e.headers
    assert (h.get("X-Content-Type-Options"), h.get("X-Frame-Options"), h.get("Referrer-Policy")) == WANT, (
        url,
        method,
        got,
    )
    return got


def test_review_web_security_headers(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clips = clip_dir(tmp_path)
    clips.mkdir(parents=True)
    (clips / "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.mp4").write_bytes(bytes(range(256)) * 4)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        for path in (
            "/",
            "/index.html",
            "/api/alerts",
            "/healthz",
            "/clips/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.mp4",
        ):
            assert secured(base + path) == 200, path
            assert secured(base + path, "HEAD") == 200, path
        assert (
            secured(base + "/clips/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.mp4", headers={"Range": "bytes=0-9"})
            == 206
        )
        assert (
            secured(base + "/clips/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.mp4", headers={"Range": "bytes=9999-"})
            == 416
        )
        assert secured(base + "/clips/missing.mp4") == 404
        assert secured(base + "/no-such-route") == 404
        assert (
            secured(
                base + "/api/alerts/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/review", "POST", {"decision": "maybe"}
            )
            == 400
        )
        assert (
            secured(
                base + "/api/alerts/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/review",
                "POST",
                {"decision": "confirmed"},
            )
            == 404
        )
        assert secured(base + "/", "POST", {}) == 404
        assert secured(base + "/", "PUT") == 501
    finally:
        srv.shutdown()
        srv.server_close()
