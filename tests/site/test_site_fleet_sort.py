"""Tests the optional ?sort= ordering (store_id, state worst-first, alerts most-first, age oldest-open-first)
on GET /fleet, GET /api/fleet and GET /fleet/stores.csv: order on all three, combined with ?state= and ?q=,
sort kept in links and the search form, and 400 on unknown or empty sort."""

import csv
import io
import json

from test_site_fleet_healthz import write_rows
from test_site_fleet_snapshot import get, health
from test_site_fleet_state_filter import warn_health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

FS = fleet_view.fleet_summary


def aged(h, age):
    return h | {"queue": h["queue"] | {"oldest_open_age_s": age}}


def setup(view, tmp_path):
    rows = [
        FS.row("a", aged(health(), 10)),
        FS.row("b", aged(warn_health(), 900)),
        FS.row("c", None),
        FS.row("d", aged(health(privacy=False), 50)),
    ]
    snap = write_rows(tmp_path, rows)
    alerts = [{"store_id": s, "key": "disk", "since": 1.0} for s in ("d", "d", "b")]
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"alerts": alerts}))
    return view({"a": health()}, snap=snap)[0]


def ids_json(body):
    return [r["store_id"] for r in json.loads(body)["stores"]]


def ids_csv(body):
    return [r[0] for r in list(csv.reader(io.StringIO(body, newline="")))[1:]]


def ids_html(body):
    table = body.split("<table>")[1]
    return [seg.split('">')[0] for seg in table.split("/fleet/stores/")[1:]]


ORDER = {"store_id": ["a", "b", "c", "d"], "state": ["c", "b", "d", "a"], "alerts": ["d", "b", "a", "c"]}


def test_sort_orders_all_three_routes(view, tmp_path):
    base = setup(view, tmp_path)
    assert ids_json(get(base + "/api/fleet")[1]) == ["a", "b", "c", "d"]
    for sort, ids in ORDER.items():
        assert ids_json(get(base + "/api/fleet?sort=" + sort)[1]) == ids, sort
        assert ids_csv(get(base + "/fleet/stores.csv?sort=" + sort)[1]) == ids, sort
        assert ids_html(get(base + "/fleet?sort=" + sort)[1]) == ids, sort
    age = ids_json(get(base + "/api/fleet?sort=age")[1])
    assert age == ["b", "d", "a", "c"]
    assert json.loads(get(base + "/api/fleet?sort=age")[1])["sort"] == "age"


def test_sort_combines_with_state_and_q_and_is_kept_in_links(view, tmp_path):
    base = setup(view, tmp_path)
    assert ids_json(get(base + "/api/fleet?state=ok&sort=alerts")[1]) == ["d", "a"]
    assert ids_csv(get(base + "/fleet/stores.csv?q=b&sort=state")[1]) == ["b"]
    code, body = get(base + "/fleet?state=ok&q=a&sort=state")
    assert code == 200
    assert '<a href="/fleet/stores.csv?state=ok&amp;q=a&amp;sort=state">stores CSV</a>' in body
    assert '<a href="/api/fleet?state=ok&amp;q=a&amp;sort=state">JSON</a>' in body
    assert '<input type="hidden" name="sort" value="state">' in body
    assert '<a href="/fleet?state=breach&amp;q=a&amp;sort=state">breach 0</a>' in body
    assert '<a href="/fleet?state=ok&amp;q=a&amp;sort=alerts">alerts</a>' in body
    assert '<a href="/fleet?state=ok&amp;q=a&amp;sort=state"><b>state</b></a>' in body
    assert '<a href="/fleet?state=ok&amp;sort=state">clear search</a>' in body
    assert '<a href="/fleet?q=a&amp;sort=state">all stores</a>' in body


def test_unknown_or_empty_sort_is_400_on_all_three(view, tmp_path):
    base = setup(view, tmp_path)
    for q in ("?sort=bogus", "?sort=", "?sort=%3Cscript%3E"):
        code, body = get(base + "/fleet" + q)
        assert code == 400 and "<script>" not in body and "unknown sort" in body
        code, body = get(base + "/api/fleet" + q)
        assert code == 400 and json.loads(body)["error"] == "unknown sort"
        code, body = get(base + "/fleet/stores.csv" + q)
        assert code == 400 and body == "unknown sort\r\n"
