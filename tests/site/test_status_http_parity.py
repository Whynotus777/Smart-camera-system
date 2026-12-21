"""Tests HTTP parity on the store status server (src/scs/site/status.py): /, /api/status, /healthz and
/metrics send Cache-Control: no-cache and a quoted SHA-256 ETag on GET and HEAD (HEAD has no body), answer
304 Not Modified with an empty body, the ETag, no-cache and the security headers to an exact, weak W/,
comma-separated or * If-None-Match, and answer 200 or 503 to a mismatch; OPTIONS answers 204 with
Allow: GET, HEAD, OPTIONS; POST, PUT, DELETE and PATCH answer 405 with the same Allow."""

import http.client
import json
import threading
import time

import pytest
from test_site_status import fresh_store

from scs.site.config import StoreConfig
from scs.site.status import serve

PATHS = ("/", "/api/status", "/healthz", "/metrics")
ALLOW = "GET, HEAD, OPTIONS"
WANT = ("nosniff", "DENY", "no-referrer")


@pytest.fixture
def clock(monkeypatch):
    now = [FIXED]
    monkeypatch.setattr(time, "time", lambda: now[0])
    return now


@pytest.fixture
def base(cfg: StoreConfig, clock):
    fresh_store(cfg)
    srv = serve(cfg, threading.Event(), port=0)
    yield f"127.0.0.1:{srv.server_port}"
    srv.shutdown()
    srv.server_close()


def fetch(base, path, method="GET", inm=None):
    c = http.client.HTTPConnection(base, timeout=5)
    c.request(method, path, headers={"If-None-Match": inm} if inm is not None else {})
    r = c.getresponse()
    out = (r.status, {k.lower(): v for k, v in r.getheaders()}, r.read())
    c.close()
    return out


def secured(h):
    return (h.get("x-content-type-options"), h.get("x-frame-options"), h.get("referrer-policy")) == WANT


FIXED = time.time()


def test_head_cache_and_etag(base):
    for path in PATHS:
        code, h, body = fetch(base, path)
        assert code in (200, 503) and h.get("cache-control") == "no-cache", path
        assert h.get("etag", "").startswith('"') and len(h["etag"]) == 18 and body, path
        head = fetch(base, path, "HEAD")
        assert (head[0], head[2], head[1].get("cache-control")) == (code, b"", "no-cache"), path
        assert secured(h) and secured(head[1])


def test_conditional_requests(base):
    for path in PATHS:
        for method in ("GET", "HEAD"):
            for _ in range(50):
                etag = fetch(base, path)[1].get("etag")
                results = [
                    fetch(base, path, method, inm)
                    for inm in (etag, "W/" + etag, f'"0000000000000000", {etag}', "*")
                ]
                if all(r[0] == 304 for r in results):
                    break
            for code, h, body in results:
                assert (code, body, h.get("etag"), h.get("cache-control")) == (304, b"", etag, "no-cache")
                assert secured(h)
            code, h, body = fetch(base, path, method, '"0000000000000000"')
            assert code in (200, 503) and h.get("etag") and (body == b"") == (method == "HEAD"), path


def test_options_and_unsupported_methods(base):
    for path in (*PATHS, "/no-such-route"):
        code, h, body = fetch(base, path, "OPTIONS")
        assert (code, h.get("allow"), body) == (204, ALLOW, b""), path
        assert secured(h)
    for method in ("POST", "PUT", "DELETE", "PATCH"):
        code, h, body = fetch(base, "/", method)
        assert (code, h.get("allow"), body) == (405, ALLOW, b""), method
        assert secured(h)
    assert fetch(base, "/no-such-route")[0] == 404


def test_etag_ignores_advancing_clock_but_tracks_state(base, clock, cfg):
    before = {p: fetch(base, p) for p in PATHS}
    clock[0] += 5.0  # wall clock and ts advance, store state unchanged
    for path in PATHS:
        code, h, body = fetch(base, path)
        assert h.get("etag") == before[path][1].get("etag"), path
        assert body != before[path][2] or path in ("/healthz", "/metrics"), path
        for method in ("GET", "HEAD"):
            got = fetch(base, path, method, h["etag"])
            assert (got[0], got[2], got[1].get("etag")) == (304, b"", h["etag"]), (path, method)
    api = fetch(base, "/api/status")[2]
    assert json.loads(api)["ts"] == clock[0]
    (cfg.store_dir / "state" / "live.json").unlink()  # a real change: the live role stops reporting
    for path in PATHS:
        code, h, _ = fetch(base, path, inm=before[path][1].get("etag"))
        assert code == (503 if path == "/healthz" else 200), path
        assert h.get("etag") != before[path][1].get("etag"), path
