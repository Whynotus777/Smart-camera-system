"""Tests the pagination metadata (offset, limit, total, has_more) added to the JSON endpoints /api/fleet,
/api/fleet/alerts and /api/fleet/stores/<id>/alerts: present without paging, correct across ?offset= and
?limit= pages including the last page and an offset past the end, total counted after filters, existing keys
unchanged, and error responses carry no metadata."""

import json

from test_site_fleet_alerts_q import base_of
from test_site_fleet_snapshot import get
from test_site_fleet_sort import setup
from test_site_fleet_store_alerts_page import setup as store_setup

pytest_plugins = ["test_site_fleet_snapshot"]

META = ("offset", "limit", "total", "has_more")


def meta(body):
    d = json.loads(body)
    return tuple(d[k] for k in META)


def test_api_fleet_metadata_across_pages(view, tmp_path):
    base = setup(view, tmp_path)
    d = json.loads(get(base + "/api/fleet")[1])
    assert meta(json.dumps(d)) == (0, None, 4, False) and len(d["stores"]) == 4 and "total_open" in d
    assert meta(get(base + "/api/fleet?limit=2")[1]) == (0, 2, 4, True)
    assert meta(get(base + "/api/fleet?limit=2&offset=2")[1]) == (2, 2, 4, False)
    assert meta(get(base + "/api/fleet?offset=3")[1]) == (3, None, 4, False)
    assert meta(get(base + "/api/fleet?offset=9&limit=2")[1]) == (9, 2, 4, False)
    assert meta(get(base + "/api/fleet?min_alerts=1&limit=1")[1]) == (0, 1, 2, True)
    code, body = get(base + "/api/fleet?offset=-1")
    assert code == 400 and not any(k in json.loads(body) for k in META)


def test_alerts_metadata_across_pages(view, tmp_path):
    base = base_of(view, tmp_path)
    d = json.loads(get(base + "/api/fleet/alerts")[1])
    assert meta(json.dumps(d)) == (0, None, 4, False) and d["count"] == 4
    assert meta(get(base + "/api/fleet/alerts?limit=3&offset=1")[1]) == (1, 3, 4, False)
    assert meta(get(base + "/api/fleet/alerts?limit=1&offset=1")[1]) == (1, 1, 4, True)
    assert meta(get(base + "/api/fleet/alerts?store=beta&limit=1")[1]) == (0, 1, 2, True)
    assert meta(get(base + "/api/fleet/alerts?offset=9")[1]) == (9, None, 4, False)
    code, body = get(base + "/api/fleet/alerts?limit=0")
    assert code == 400 and not any(k in json.loads(body) for k in META)


def test_store_alerts_metadata_across_pages(view, tmp_path):
    base, _ = store_setup(view, tmp_path)
    api = base + "/api/fleet/stores/a/alerts"
    d = json.loads(get(api)[1])
    assert meta(json.dumps(d)) == (0, None, 3, False) and d["count"] == 3
    assert meta(get(api + "?limit=2")[1]) == (0, 2, 3, True)
    assert meta(get(api + "?limit=2&offset=1")[1]) == (1, 2, 3, False)
    assert meta(get(api + "?severity=warn&limit=1")[1]) == (0, 1, 1, False)
    code, body = get(api + "?offset=x")
    assert code == 400 and not any(k in json.loads(body) for k in META)
