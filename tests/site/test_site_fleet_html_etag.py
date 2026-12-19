"""Tests ETag and If-None-Match on fleet HTML pages (/, /fleet, /fleet/alerts, store and store alerts
pages): 200 pages carry a quoted ETag and Cache-Control: no-cache, advancing the clock changes the shown
snapshot age but not the ETag, so a matching If-None-Match (exact, weak, list or *) answers 304 with an
empty body, and a real state change returns 200 with a new ETag; HTML errors carry no ETag."""

import json
import time
import urllib.error
import urllib.request

from test_site_fleet_sort import setup

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

PAGES = ("/", "/fleet", "/fleet/alerts", "/fleet/stores/a", "/fleet/stores/a/alerts")


def get(base, path, inm=None):
    req = urllib.request.Request(base + path)  # noqa: S310 (local test server)
    if inm is not None:
        req.add_header("If-None-Match", inm)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310 (local test server)
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def test_fleet_html_etag_stable_across_clock(view, tmp_path, monkeypatch):
    base = setup(view, tmp_path)
    now = [time.time()]
    monkeypatch.setattr(fleet_view.time, "time", lambda: now[0])
    before = {}
    for path in PAGES:
        code, h, body = get(base, path)
        assert code == 200 and h.get("Content-Type", "").startswith("text/html"), path
        assert h.get("ETag") and h.get("Cache-Control") == "no-cache", path
        before[path] = (h.get("ETag"), body)
    now[0] += 5.0
    for path in PAGES:
        code, h, body = get(base, path)
        etag = before[path][0]
        assert (code, h.get("ETag")) == (200, etag), path
        if b"snapshot age" in before[path][1]:
            assert body != before[path][1], path
        for inm in (etag, "W/" + etag, f'"0000000000000000", {etag}', "*"):
            code, h, body = get(base, path, inm)
            assert (code, body, h.get("ETag"), h.get("Cache-Control")) == (304, b"", etag, "no-cache"), (
                path,
                inm,
            )
            assert h.get("X-Frame-Options") == "DENY"
        assert get(base, path, '"0000000000000000"')[0] == 200, path


def test_fleet_html_etag_tracks_state(view, tmp_path):
    base = setup(view, tmp_path)
    etag = get(base, "/fleet/alerts")[1].get("ETag")
    snap = next(tmp_path.rglob("*.json"))
    data = json.loads(snap.read_text())
    data["alerts"] = data["alerts"][:1]
    snap.write_text(json.dumps(data))
    code, h, _ = get(base, "/fleet/alerts", etag)
    assert code == 200 and h.get("ETag") != etag


def test_fleet_html_errors_have_no_etag(view, tmp_path):
    base = setup(view, tmp_path)
    for path in ("/fleet?limit=0", "/fleet/stores/nope"):
        code, h, _ = get(base, path, "*")
        assert code in (400, 404) and h.get("ETag") is None, path
