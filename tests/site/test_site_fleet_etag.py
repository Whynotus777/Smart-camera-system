"""Tests ETag and If-None-Match on the six paginated CSV and JSON endpoints: 200 responses carry a quoted
16-hex-digit SHA-256 ETag of the body, a matching If-None-Match (exact, weak W/, comma-separated list or *)
gives 304 with the ETag and pagination headers and no body for GET and HEAD, a non-matching one gives 200,
and 400/404 responses carry no ETag. Bodies include snapshot_age_s, which moves over time, so conditional
checks retry until the ETag shows the body held still between the two requests."""

import hashlib
import re
import urllib.error
import urllib.request

from test_site_fleet_alerts_q import base_of
from test_site_fleet_sort import setup
from test_site_fleet_store_alerts_page import setup as store_setup

from scs.site.http_cache import fleet_etag_basis

pytest_plugins = ["test_site_fleet_snapshot"]

NAMES = ("ETag", "X-Total-Count", "X-Offset", "X-Has-More", "X-Limit", "Link")


def fetch(url, inm=None, method="GET"):
    req = urllib.request.Request(url, method=method)  # noqa: S310 (local test server)
    if inm is not None:
        req.add_header("If-None-Match", inm)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310 (local test server)
            code, headers, body = r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        code, headers, body = e.code, e.headers, e.read()
    return code, tuple(headers.get(n) for n in NAMES), body


def quoted(body):
    """Expected ETag: SHA-256 of the body, or of JSON without its volatile snapshot_age_s."""
    ctype = "application/json" if body.lstrip().startswith(b"{") else "text/csv"
    return '"' + hashlib.sha256(fleet_etag_basis(body.decode(), ctype)).hexdigest()[:16] + '"'


def check_endpoint(url, bad):
    code, hdrs, body = fetch(url)
    assert code == 200 and body and re.fullmatch(r'"[0-9a-f]{16}"', hdrs[0]) and hdrs[0] == quoted(body)
    for form in ("{e}", "W/{e}", '"0000000000000000", {e}'):
        for method in ("GET", "HEAD"):
            for _ in range(50):
                _, fresh, _ = fetch(url)
                got = fetch(url, form.format(e=fresh[0]), method)
                if got[1][0] == fresh[0]:
                    break
            assert got == (304, fresh, b""), (url, form, method, got)
    for method in ("GET", "HEAD"):
        got = fetch(url, "*", method)
        assert got[0] == 304 and got[2] == b"" and got[1][0]
    code, h2, body2 = fetch(url, '"0000000000000000"')
    assert code == 200 and body2 and h2[1:] == hdrs[1:] and h2[0] == quoted(body2)
    code, hbad, _ = fetch(bad)
    assert code in (400, 404) and hbad[0] is None


def test_store_endpoints_etag(view, tmp_path):
    base = setup(view, tmp_path)
    for path in ("/api/fleet", "/fleet/stores.csv"):
        check_endpoint(base + path + "?limit=2", base + path + "?limit=0")


def test_alerts_endpoints_etag(view, tmp_path):
    base = base_of(view, tmp_path)
    for path in ("/api/fleet/alerts", "/fleet/alerts.csv"):
        check_endpoint(base + path + "?limit=1&offset=1", base + path + "?offset=-1")


def test_store_alerts_endpoints_etag(view, tmp_path):
    base, _ = store_setup(view, tmp_path)
    for path in ("/api/fleet/stores/a/alerts", "/fleet/stores/a/alerts.csv"):
        check_endpoint(base + path + "?limit=2", base + path + "?limit=x")
        code, hdrs, _ = fetch(base + path.replace("/a/", "/nope/"))
        assert code == 404 and hdrs[0] is None
