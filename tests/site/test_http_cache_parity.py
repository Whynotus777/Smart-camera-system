"""Tests stable fleet ETags and shared If-None-Match parity: fleet JSON ETags ignore the volatile
snapshot_age_s, so advancing the clock with unchanged fleet state keeps the ETag and answers 304 while a
real state change returns 200 with a new ETag; fleet_view.py, status.py and app/web.py all match
If-None-Match through the one http_cache.etag_matches helper for exact, weak W/, comma-separated and *
forms, and reject non-matching tags."""

import json
import time

import pytest
from test_site_fleet_sort import setup

from scs.app import web
from scs.site import fleet_view, http_cache, status

pytest_plugins = ["test_site_fleet_snapshot"]

JSON_PATHS = ("/api/fleet", "/api/fleet/alerts", "/api/fleet/stores/a/alerts")


def get(base, path, inm=None):
    import urllib.error
    import urllib.request

    req = urllib.request.Request(base + path)  # noqa: S310 (local test server)
    if inm is not None:
        req.add_header("If-None-Match", inm)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310 (local test server)
            return r.status, r.headers.get("ETag"), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("ETag"), e.read()


def test_fleet_json_etag_ignores_snapshot_age(view, tmp_path, monkeypatch):
    base = setup(view, tmp_path)
    now = [time.time()]
    monkeypatch.setattr(fleet_view.time, "time", lambda: now[0])
    before = {p: get(base, p) for p in JSON_PATHS}
    now[0] += 5.0
    for path in JSON_PATHS:
        code, etag, body = get(base, path)
        assert code == 200 and etag == before[path][1], path
        assert json.loads(body)["snapshot_age_s"] != json.loads(before[path][2])["snapshot_age_s"], path
        assert get(base, path, etag)[0] == 304, path
    snap = next(tmp_path.rglob("*.json"))
    data = json.loads(snap.read_text())
    data["alerts"] = data["alerts"][:1]
    snap.write_text(json.dumps(data))
    for path in ("/api/fleet/alerts",):
        code, etag, _ = get(base, path, before[path][1])
        assert code == 200 and etag != before[path][1], path


@pytest.mark.parametrize("module", [fleet_view, status, web])
def test_shared_if_none_match(module):
    assert module.etag_matches is http_cache.etag_matches
    etag = '"0123456789abcdef"'
    for header in (etag, "W/" + etag, f'"ffffffffffffffff", {etag}', f'W/"ffffffffffffffff", W/{etag}', "*"):
        assert http_cache.etag_matches(header, etag), header
    for header in (
        None,
        "",
        '"ffffffffffffffff"',
        'W/"ffffffffffffffff"',
        '"0123456789abcde"',
        "0123456789abcdef",
    ):
        assert not http_cache.etag_matches(header, etag), header
