"""Tests the optional ?state= filter (ok, degraded, offline, breach) on GET /fleet, GET /api/fleet and
GET /fleet/stores.csv: matching rows only, filter kept in the CSV and JSON links on /fleet, 400 on an
unknown or empty state value, and unfiltered output unchanged when the parameter is absent."""

import csv
import io
import json

from test_site_fleet_healthz import write_rows
from test_site_fleet_snapshot import get, health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

FS = fleet_view.fleet_summary


def warn_health():
    h = health()
    h["queue"] = h["queue"] | {"backlog": "warn"}
    return h


def setup(view, tmp_path):
    rows = [
        FS.row("a", health()),
        FS.row("b", warn_health()),
        FS.row("c", None),
        FS.row("d", health(privacy=False)),
    ]
    snap = write_rows(tmp_path, rows)
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"alerts": []}))
    return view({"a": health()}, snap=snap)[0]


def ids_html(body):
    return [x for x in ("a", "b", "c", "d") if f'/fleet/stores/{x}">{x}</a>' in body]


def test_fleet_page_filters_by_state_and_keeps_it_in_links(view, tmp_path):
    base = setup(view, tmp_path)
    expected = {"ok": ["a", "d"], "degraded": ["b"], "offline": ["c"], "breach": ["d"]}
    for state, ids in expected.items():
        code, body = get(base + "/fleet?state=" + state)
        assert code == 200 and ids_html(body) == ids, (state, ids_html(body))
        assert f"showing state: {state}" in body and '<a href="/fleet">all stores</a>' in body
        assert f'<a href="/fleet/stores.csv?state={state}">stores CSV</a>' in body
        assert f'<a href="/api/fleet?state={state}">JSON</a>' in body


def test_api_fleet_filters_rows_and_names_the_filter(view, tmp_path):
    base = setup(view, tmp_path)
    code, body = get(base + "/api/fleet?state=offline")
    d = json.loads(body)
    assert code == 200 and [r["store_id"] for r in d["stores"]] == ["c"] and d["state_filter"] == "offline"
    code, body = get(base + "/api/fleet")
    d = json.loads(body)
    assert code == 200 and len(d["stores"]) == 4 and "state_filter" not in d


def test_stores_csv_filters_by_state(view, tmp_path):
    base = setup(view, tmp_path)
    for state, ids in {"ok": ["a", "d"], "degraded": ["b"], "offline": ["c"], "breach": ["d"]}.items():
        code, body = get(base + "/fleet/stores.csv?state=" + state)
        rows = list(csv.reader(io.StringIO(body, newline="")))
        assert code == 200 and [r[0] for r in rows[1:]] == ids


def test_unknown_or_empty_state_is_400_on_all_three(view, tmp_path):
    base = setup(view, tmp_path)
    for q in ("?state=bogus", "?state=", "?state=%3Cscript%3E"):
        code, body = get(base + "/fleet" + q)
        assert code == 400 and "<script>" not in body and "unknown state" in body
        code, body = get(base + "/api/fleet" + q)
        assert code == 400 and json.loads(body)["allowed"] == ["ok", "degraded", "offline", "breach"]
        assert get(base + "/fleet/stores.csv" + q)[0] == 400


def test_unfiltered_fleet_page_links_csv_and_json_without_a_filter(view, tmp_path):
    base = setup(view, tmp_path)
    code, body = get(base + "/fleet")
    assert code == 200 and ids_html(body) == ["a", "b", "c", "d"] and "showing state" not in body
    assert '<a href="/fleet/stores.csv">stores CSV</a>' in body and '<a href="/api/fleet">JSON</a>' in body


def test_fleet_summary_strip_links_each_state_filter_with_its_count(view, tmp_path):
    base = setup(view, tmp_path)
    code, body = get(base + "/fleet")
    assert code == 200
    for state, n in {"ok": 2, "degraded": 1, "offline": 1, "breach": 1}.items():
        assert f'<a href="/fleet?state={state}">{state} {n}</a>' in body
        assert get(base + "/fleet?state=" + state)[0] == 200
    # a filtered page counts only the rows it shows
    filtered = get(base + "/fleet?state=breach")[1]
    assert (
        '<a href="/fleet?state=ok">ok 1</a>' in filtered
        and '<a href="/fleet?state=degraded">degraded 0</a>' in filtered
    )
