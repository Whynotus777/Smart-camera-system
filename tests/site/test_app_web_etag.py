"""Tests ETag and If-None-Match on the review web server (src/scs/app/web.py): /, /index.html,
/api/alerts and /healthz send a quoted SHA-256 ETag on 200 GET and HEAD, answer 304 Not Modified with an
empty body, the same ETag, Cache-Control: no-cache and the security headers to an exact, weak W/,
comma-separated or * match, answer 200 to a mismatch, and change the ETag once alerts change; clips and
errors send no ETag."""

import hashlib
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler
from scs.contracts import Alert, Event, EventType

CLIP = "/clips/" + "a" * 32 + ".mp4"
PAGES = ("/", "/index.html", "/api/alerts", "/healthz")
WANT = ("nosniff", "DENY", "no-referrer")


@pytest.fixture
def server(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clips = clip_dir(tmp_path)
    clips.mkdir(parents=True)
    (clips / ("a" * 32 + ".mp4")).write_bytes(bytes(range(256)) * 4)
    app = App(tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", app
    srv.shutdown()
    srv.server_close()


def fetch(url, method="GET", inm=None):
    req = urllib.request.Request(url, method=method)  # noqa: S310 (local test server)
    if inm is not None:
        req.add_header("If-None-Match", inm)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310 (local test server)
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def add_alert(app, n):
    ev = Event(
        event_id=f"{n:032x}", type=EventType.ZONE_ENTER, camera_id="cam01", ts=100.0 + n, source="test"
    )
    al = Alert(
        alert_id=f"{n + 1000:032x}",
        site_id="s",
        ts_open=100.0 + n,
        camera_ids=["cam01"],
        score=1.0,
        reason_codes=["t"],
        event_ids=[ev.event_id],
    )
    app.store.inject(ev, al, (85.0, 110.0))


def test_etag_and_conditional_get(server):
    base, _ = server
    for path in PAGES:
        code, h, body = fetch(base + path)
        etag = h.get("ETag")
        assert code == 200 and etag == '"' + hashlib.sha256(body).hexdigest()[:16] + '"', path
        head = fetch(base + path, "HEAD")
        assert (head[0], head[1].get("ETag"), head[2]) == (200, etag, b""), path
        for method in ("GET", "HEAD"):
            for inm in (etag, "W/" + etag, f'"0000000000000000", {etag}', "*"):
                code, h, body = fetch(base + path, method, inm)
                assert (code, body, h.get("ETag"), h.get("Cache-Control")) == (304, b"", etag, "no-cache"), (
                    path,
                    method,
                    inm,
                )
                assert (
                    h.get("X-Content-Type-Options"),
                    h.get("X-Frame-Options"),
                    h.get("Referrer-Policy"),
                ) == (WANT)
            code, h, body = fetch(base + path, method, '"0000000000000000"')
            assert (code, h.get("ETag")) == (200, etag) and (body == b"") == (method == "HEAD"), path


def test_etag_changes_after_data_update(server):
    base, app = server
    before = {p: fetch(base + p)[1].get("ETag") for p in PAGES}
    add_alert(app, 1)
    after = {p: fetch(base + p)[1].get("ETag") for p in PAGES}
    for path in ("/", "/index.html", "/api/alerts"):
        assert before[path] != after[path], path
        assert fetch(base + path, inm=before[path])[0] == 200, path
        assert fetch(base + path, inm=after[path])[0] == 304, path
    assert before["/healthz"] == after["/healthz"]


def test_clips_and_errors_have_no_etag(server):
    base, _ = server
    for path, headers_range, want in ((CLIP, None, 200), ("/no-such-route", None, 404)):
        code, h, _ = fetch(base + path, inm="*")
        assert (code, h.get("ETag")) == (want, None), (path, headers_range)
