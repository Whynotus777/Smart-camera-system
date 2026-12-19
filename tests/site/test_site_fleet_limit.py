"""Tests the optional ?limit= positive-integer cap on stores shown on GET /fleet, GET /api/fleet and
GET /fleet/stores.csv (built instead of ?min_age_s=: store rows carry no heartbeat age): the cap applies
after ?state=, ?min_alerts=, ?q= and ?sort=, is kept in links, strips and the search form with a clear-limit
link and a limit strip, a cap above the store count returns every store, and 400 on empty, zero, negative or
non-integer values."""

import json

from test_site_fleet_snapshot import get
from test_site_fleet_sort import ids_csv, ids_html, ids_json, setup

pytest_plugins = ["test_site_fleet_snapshot"]

ROUTES = ("/fleet", "/api/fleet", "/fleet/stores.csv")
IDS = (ids_html, ids_json, ids_csv)


def test_limit_caps_all_three_routes_after_sorting(view, tmp_path):
    base = setup(view, tmp_path)
    for path, ids in zip(ROUTES, IDS, strict=True):
        assert ids(get(base + path + "?limit=2")[1]) == ["a", "b"], path
        assert ids(get(base + path + "?limit=9")[1]) == ["a", "b", "c", "d"], path
        assert ids(get(base + path + "?limit=1&sort=alerts")[1]) == ["d"], path
        assert ids(get(base + path + "?limit=1&min_alerts=1&sort=store_id")[1]) == ["b"], path
        assert ids(get(base + path + "?limit=1&state=offline")[1]) == ["c"], path
    d = json.loads(get(base + "/api/fleet?limit=2")[1])
    assert d["limit"] == 2 and d["limit_total"] == 4


def test_limit_is_kept_in_links_strips_and_form(view, tmp_path):
    base = setup(view, tmp_path)
    code, body = get(base + "/fleet?state=ok&q=d&sort=alerts&min_alerts=1&limit=1")
    assert code == 200 and ids_html(body) == ["d"]
    keep = "state=ok&amp;q=d&amp;sort=alerts&amp;min_alerts=1&amp;limit=1"
    assert f'<a href="/fleet/stores.csv?{keep}">stores CSV</a>' in body
    assert f'<a href="/api/fleet?{keep}">JSON</a>' in body
    assert '<input type="hidden" name="limit" value="1">' in body
    assert '<a href="/fleet?state=ok&amp;q=d&amp;sort=state&amp;min_alerts=1&amp;limit=1">state</a>' in body
    assert '<a href="/fleet?state=breach&amp;q=d&amp;sort=alerts&amp;min_alerts=1&amp;limit=1">breach' in body
    assert '<a href="/fleet?state=ok&amp;q=d&amp;sort=alerts&amp;min_alerts=2&amp;limit=1">2+</a>' in body
    assert '<a href="/fleet?state=ok&amp;sort=alerts&amp;min_alerts=1&amp;limit=1">clear search</a>' in body
    assert '<a href="/fleet?q=d&amp;sort=alerts&amp;min_alerts=1&amp;limit=1">all stores</a>' in body
    clear_ma = "/fleet?state=ok&amp;q=d&amp;sort=alerts&amp;limit=1"
    assert f'<a href="{clear_ma}">clear min alerts</a>' in body
    assert '<a href="/fleet?state=ok&amp;q=d&amp;sort=alerts&amp;min_alerts=1">clear limit</a>' in body
    assert '<a href="/fleet?limit=5">5</a>' in get(base + "/fleet")[1]
    assert (
        '<a href="/fleet?state=ok&amp;q=d&amp;sort=alerts&amp;min_alerts=1&amp;limit=1"><b>1</b></a>' in body
    )
    assert "showing at most 1 stores of 1" in body
    only_limit = get(base + "/fleet?limit=2")[1]
    assert '<a href="/fleet/stores.csv?limit=2">stores CSV</a>' in only_limit


def test_invalid_limit_is_400_on_all_three(view, tmp_path):
    base = setup(view, tmp_path)
    for q in ("?limit=", "?limit=0", "?limit=-1", "?limit=1.5", "?limit=x"):
        code, body = get(base + "/fleet" + q)
        assert code == 400 and "invalid limit" in body, q
        code, body = get(base + "/api/fleet" + q)
        assert code == 400 and json.loads(body)["error"] == "invalid limit", q
        code, body = get(base + "/fleet/stores.csv" + q)
        assert code == 400 and body == "invalid limit\r\n", q
