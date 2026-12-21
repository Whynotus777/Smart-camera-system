"""Tests the optional ?offset= non-negative integer skip on GET /fleet, GET /api/fleet and
GET /fleet/stores.csv: applied after ?state=, ?min_alerts=, ?q= and ?sort= and before ?limit=, kept in the
CSV/JSON links and search form, reset by filter, sort and limit links, prev/next links when ?limit= is active
or the offset is positive, and 400 on empty, negative or non-integer values."""

import json

from test_site_fleet_snapshot import get
from test_site_fleet_sort import ids_csv, ids_html, ids_json, setup

pytest_plugins = ["test_site_fleet_snapshot"]

ROUTES = ("/fleet", "/api/fleet", "/fleet/stores.csv")
IDS = (ids_html, ids_json, ids_csv)


def test_offset_skips_after_sort_and_before_limit_on_all_three(view, tmp_path):
    base = setup(view, tmp_path)
    for path, ids in zip(ROUTES, IDS, strict=True):
        assert ids(get(base + path + "?offset=1")[1]) == ["b", "c", "d"], path
        assert ids(get(base + path + "?offset=0")[1]) == ["a", "b", "c", "d"], path
        assert ids(get(base + path + "?offset=1&limit=2")[1]) == ["b", "c"], path
        assert ids(get(base + path + "?offset=1&sort=store_id&limit=1")[1]) == ["b"], path
        assert ids(get(base + path + "?offset=1&sort=alerts")[1]) == ["b", "a", "c"], path
        assert ids(get(base + path + "?offset=1&min_alerts=1")[1]) == ["d"], path
        code, body = get(base + path + "?offset=9")
        assert code == 200 and ids(body) == [], path
    d = json.loads(get(base + "/api/fleet?offset=2&limit=1")[1])
    assert d["offset"] == 2 and d["limit"] == 1


def test_offset_kept_in_csv_json_and_form_reset_by_links_prev_next(view, tmp_path):
    base = setup(view, tmp_path)
    code, body = get(base + "/fleet?sort=store_id&limit=2&offset=1")
    assert code == 200 and ids_html(body) == ["b", "c"]
    assert '<a href="/fleet/stores.csv?sort=store_id&amp;limit=2&amp;offset=1">stores CSV</a>' in body
    assert '<a href="/api/fleet?sort=store_id&amp;limit=2&amp;offset=1">JSON</a>' in body
    assert '<input type="hidden" name="offset" value="1">' in body
    assert '<a href="/fleet?sort=alerts&amp;limit=2">alerts</a>' in body
    assert '<a href="/fleet?sort=store_id&amp;limit=5">5</a>' in body
    assert '<a href="/fleet?sort=store_id&amp;limit=2">prev</a>' in body
    assert '<a href="/fleet?sort=store_id&amp;limit=2&amp;offset=3">next</a>' in body
    first = get(base + "/fleet?limit=2")[1]
    assert '<a href="/fleet?limit=2&amp;offset=2">next</a>' in first and ">prev</a>" not in first
    last = get(base + "/fleet?offset=3")[1]
    assert '<a href="/fleet">prev</a>' in last and ">next</a>" not in last
    plain = get(base + "/fleet")[1]
    assert ">next</a>" not in plain and ">prev</a>" not in plain
    state = get(base + "/fleet?state=ok&offset=1")[1]
    assert 'offset=1">state' not in state


def test_invalid_offset_is_400_on_all_three(view, tmp_path):
    base = setup(view, tmp_path)
    for q in ("?offset=", "?offset=-1", "?offset=1.5", "?offset=x"):
        code, body = get(base + "/fleet" + q)
        assert code == 400 and "invalid offset" in body, q
        code, body = get(base + "/api/fleet" + q)
        assert code == 400 and json.loads(body)["error"] == "invalid offset", q
        code, body = get(base + "/fleet/stores.csv" + q)
        assert code == 400 and body == "invalid offset\r\n", q
