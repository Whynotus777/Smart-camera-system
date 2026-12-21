"""Tests the optional ?q= store search (case-insensitive store_id substring) on GET /fleet, GET /api/fleet
and GET /fleet/stores.csv: matching rows only, combined with ?state=, kept in links and the search box,
blank q ignored, and search text escaped."""

import csv
import io
import json
from urllib.parse import quote

from test_site_fleet_healthz import write_rows
from test_site_fleet_snapshot import get, health
from test_site_fleet_state_filter import setup, warn_health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

FS = fleet_view.fleet_summary


def ids_html(body):
    return [x for x in ("a", "b", "c", "d", "A2") if f'/fleet/stores/{x}">{x}</a>' in body]


def ids_json(body):
    return [r["store_id"] for r in json.loads(body)["stores"]]


def ids_csv(body):
    return [r[0] for r in list(csv.reader(io.StringIO(body, newline="")))[1:]]


def test_q_filters_all_three_case_insensitively(view, tmp_path):
    rows = [FS.row(x, health()) for x in ("a", "b", "A2")]
    base = view({"a": health()}, snap=write_rows(tmp_path, rows))[0]
    assert ids_html(get(base + "/fleet?q=A")[1]) == ["a", "A2"]
    assert ids_json(get(base + "/api/fleet?q=a2")[1]) == ["A2"]
    assert ids_csv(get(base + "/fleet/stores.csv?q=%20a2%20")[1]) == ["A2"]
    assert ids_json(get(base + "/api/fleet?q=zzz")[1]) == []


def test_q_combines_with_state_and_is_kept_in_links_and_search_box(view, tmp_path):
    base = setup(view, tmp_path)
    code, body = get(base + "/fleet?state=ok&q=d")
    assert code == 200 and ids_html(body) == ["d"]
    assert '<a href="/fleet/stores.csv?state=ok&amp;q=d">stores CSV</a>' in body
    assert '<a href="/api/fleet?state=ok&amp;q=d">JSON</a>' in body
    assert 'value="d">' in body and '<input type="hidden" name="state" value="ok">' in body
    assert '<a href="/fleet?state=breach&amp;q=d">breach 1</a>' in body
    assert '<a href="/fleet?state=ok">clear search</a>' in body
    assert ids_json(get(base + "/api/fleet?state=ok&q=a")[1]) == ["a"]
    assert ids_csv(get(base + "/fleet/stores.csv?state=offline&q=c")[1]) == ["c"]
    assert ids_csv(get(base + "/fleet/stores.csv?state=offline&q=a")[1]) == []


def test_blank_q_is_ignored_and_search_text_is_escaped(view, tmp_path):
    base = setup(view, tmp_path)
    for path in ("/fleet", "/api/fleet", "/fleet/stores.csv"):
        assert get(base + path + "?q=")[0] == 200 and get(base + path + "?q=%20")[0] == 200
    assert len(ids_json(get(base + "/api/fleet?q=")[1])) == 4
    code, body = get(base + "/fleet?q=" + quote('"><script>'))
    assert code == 200 and "<script>" not in body and "&lt;script&gt;" in body
    assert warn_health()["queue"]["backlog"] == "warn"
