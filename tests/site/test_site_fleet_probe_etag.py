"""Tests ETag and If-None-Match on fleet /healthz and /metrics: both carry a quoted ETag and
Cache-Control: no-cache, advancing the clock changes the reported snapshot age but not the ETag, so a
matching If-None-Match (exact, weak, list or *) answers 304 with an empty body, a mismatch returns the full
body, and a real state change or the snapshot going stale returns a full response with a new ETag."""

import json
import time
import urllib.error
import urllib.request

from test_site_fleet_sort import setup

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

PROBES = ("/healthz", "/metrics")


def get(base, path, inm=None):
    req = urllib.request.Request(base + path)  # noqa: S310 (local test server)
    if inm is not None:
        req.add_header("If-None-Match", inm)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310 (local test server)
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def test_probe_etag_stable_across_clock(view, tmp_path, monkeypatch):
    base = setup(view, tmp_path)
    now = [time.time()]
    monkeypatch.setattr(fleet_view.time, "time", lambda: now[0])
    before = {p: get(base, p) for p in PROBES}
    for path in PROBES:
        code, h, _ = before[path]
        assert code == 200 and h.get("ETag") and h.get("Cache-Control") == "no-cache", path
    now[0] += 5.0
    for path in PROBES:
        code, h, body = get(base, path)
        etag = before[path][1].get("ETag")
        assert (code, h.get("ETag")) == (200, etag) and body != before[path][2], path
        for inm in (etag, "W/" + etag, f'"0000000000000000", {etag}', "*"):
            code, h, body = get(base, path, inm)
            assert (code, body, h.get("ETag"), h.get("Cache-Control")) == (304, b"", etag, "no-cache"), (
                path,
                inm,
            )
            assert h.get("X-Frame-Options") == "DENY"
        code, h, body = get(base, path, '"0000000000000000"')
        assert code == 200 and body and h.get("ETag") == etag, path


def test_probe_etag_tracks_state_and_stale(view, tmp_path, monkeypatch):
    base = setup(view, tmp_path)
    now = [time.time()]
    monkeypatch.setattr(fleet_view.time, "time", lambda: now[0])
    before = {p: get(base, p)[1].get("ETag") for p in PROBES}
    snap = next(tmp_path.rglob("*.json"))
    data = json.loads(snap.read_text())
    data["alerts"] = data["alerts"][:1]
    snap.write_text(json.dumps(data))
    changed = {}
    for path in PROBES:
        code, h, body = get(base, path, before[path])
        assert code == 200 and body and h.get("ETag") != before[path], path
        changed[path] = h.get("ETag")
    now[0] += 86400.0  # the snapshot is now older than the stale threshold
    code, h, body = get(base, "/healthz", changed["/healthz"])
    assert code == 503 and body and json.loads(body)["stale"] and h.get("ETag") != changed["/healthz"]
    code, h, body = get(base, "/metrics", changed["/metrics"])
    assert code == 200 and b"scs_fleet_snapshot_stale 1" in body and h.get("ETag") != changed["/metrics"]
