"""Tests the optional ?min_alerts= store triage filter (stores with at least N active monitor alerts) on
GET /fleet, GET /api/fleet and GET /fleet/stores.csv: filtering on all three, combined with ?state=, ?q= and
?sort=, kept in links, the sort and state strips and the search form with a clear link, a valid value matching
no stores gives an empty list, and 400 on empty, negative or non-integer values."""

import json

from test_site_fleet_snapshot import get
from test_site_fleet_sort import ids_csv, ids_html, ids_json, setup

pytest_plugins = ["test_site_fleet_snapshot"]

ROUTES = ("/fleet", "/api/fleet", "/fleet/stores.csv")
IDS = (ids_html, ids_json, ids_csv)


def test_min_alerts_filters_all_three_routes(view, tmp_path):
    base = setup(view, tmp_path)
    for path, ids in zip(ROUTES, IDS, strict=True):
        assert ids(get(base + path + "?min_alerts=1")[1]) == ["b", "d"], path
        assert ids(get(base + path + "?min_alerts=2")[1]) == ["d"], path
        assert ids(get(base + path + "?min_alerts=0")[1]) == ["a", "b", "c", "d"], path
        code, body = get(base + path + "?min_alerts=5")
        assert code == 200 and ids(body) == [], path
    assert json.loads(get(base + "/api/fleet?min_alerts=2")[1])["min_alerts_filter"] == 2


def test_min_alerts_combines_with_state_q_sort_and_is_kept_in_links(view, tmp_path):
    base = setup(view, tmp_path)
    assert ids_json(get(base + "/api/fleet?min_alerts=1&sort=alerts")[1]) == ["d", "b"]
    assert ids_csv(get(base + "/fleet/stores.csv?min_alerts=1&state=degraded")[1]) == ["b"]
    assert ids_json(get(base + "/api/fleet?min_alerts=1&q=d")[1]) == ["d"]
    code, body = get(base + "/fleet?state=ok&q=d&sort=alerts&min_alerts=1")
    assert code == 200 and ids_html(body) == ["d"]
    keep = "state=ok&amp;q=d&amp;sort=alerts&amp;min_alerts=1"
    assert f'<a href="/fleet/stores.csv?{keep}">stores CSV</a>' in body
    assert f'<a href="/api/fleet?{keep}">JSON</a>' in body
    assert '<input type="hidden" name="min_alerts" value="1">' in body
    assert '<a href="/fleet?state=ok&amp;q=d&amp;sort=state&amp;min_alerts=1">state</a>' in body
    assert '<a href="/fleet?state=breach&amp;q=d&amp;sort=alerts&amp;min_alerts=1">breach 1</a>' in body
    assert '<a href="/fleet?state=ok&amp;sort=alerts&amp;min_alerts=1">clear search</a>' in body
    assert '<a href="/fleet?q=d&amp;sort=alerts&amp;min_alerts=1">all stores</a>' in body
    assert '<a href="/fleet?state=ok&amp;q=d&amp;sort=alerts">clear min alerts</a>' in body
    assert '<a href="/fleet?state=ok&amp;q=d&amp;sort=alerts&amp;min_alerts=1"><b>1+</b></a>' in body
    assert "showing stores with at least 1 active alerts" in body
    assert "min alerts:" in get(base + "/fleet")[1]


def test_invalid_min_alerts_is_400_on_all_three(view, tmp_path):
    base = setup(view, tmp_path)
    for q in ("?min_alerts=", "?min_alerts=-1", "?min_alerts=1.5", "?min_alerts=x", "?min_alerts=%C2%B2"):
        code, body = get(base + "/fleet" + q)
        assert code == 400 and "invalid min_alerts" in body, q
        code, body = get(base + "/api/fleet" + q)
        assert code == 400 and json.loads(body)["error"] == "invalid min_alerts", q
        code, body = get(base + "/fleet/stores.csv" + q)
        assert code == 400 and body == "invalid min_alerts\r\n", q
