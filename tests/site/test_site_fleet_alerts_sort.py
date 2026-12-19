"""Tests the optional ?sort= ordering on GET /fleet/alerts, GET /api/fleet/alerts and GET /fleet/alerts.csv
(severity worst-first, oldest, newest, store_id; ties by store id and key): order on all three, combined with
?store=, ?severity= and ?q=, sort kept in links and the search form, default order when absent, and 400 on
unknown or empty sort."""

import json

from test_site_fleet_alerts_q import base_of, csv_keys, keys
from test_site_fleet_snapshot import get

pytest_plugins = ["test_site_fleet_snapshot"]

A_DISK = ("alpha", "disk")
B_DOWN = ("beta", "unreachable")
B_UP = ("beta", "upload")
G_CAP = ("gamma", "queue-cap")
ORDER = {
    None: [A_DISK, B_DOWN, B_UP, G_CAP],
    "severity": [A_DISK, B_DOWN, G_CAP, B_UP],
    "oldest": [A_DISK, B_DOWN, B_UP, G_CAP],
    "newest": [G_CAP, B_UP, B_DOWN, A_DISK],
    "store_id": [A_DISK, B_DOWN, B_UP, G_CAP],
}


def html_keys(body):
    rows = body.split("<table>")[1].split("</table>")[0].split("<tr>")[2:]
    out = []
    for row in rows:
        cells = [
            c.split("</a>")[0].split(">")[-1] if i == 0 else c.split("<")[0]
            for i, c in enumerate(row.split("<td>")[1:])
        ]
        out.append((cells[0], cells[1]))
    return out


def test_sort_orders_all_three_routes_and_default_is_unchanged(view, tmp_path):
    base = base_of(view, tmp_path)
    for sort, want in ORDER.items():
        qs = "" if sort is None else "?sort=" + sort
        assert keys(get(base + "/api/fleet/alerts" + qs)[1]) == want, sort
        assert csv_keys(get(base + "/fleet/alerts.csv" + qs)[1]) == want, sort
        assert html_keys(get(base + "/fleet/alerts" + qs)[1]) == want, sort
    assert "sort" not in json.loads(get(base + "/api/fleet/alerts")[1])
    assert json.loads(get(base + "/api/fleet/alerts?sort=newest")[1])["sort"] == "newest"


def test_sort_combines_with_filters_and_is_kept_in_links_and_form(view, tmp_path):
    base = base_of(view, tmp_path)
    got = keys(get(base + "/api/fleet/alerts?store=beta&sort=newest")[1])
    assert got == [B_UP, B_DOWN]
    assert keys(get(base + "/api/fleet/alerts?severity=critical&sort=newest")[1]) == [B_DOWN, A_DISK]
    assert csv_keys(get(base + "/fleet/alerts.csv?q=beta&sort=newest")[1]) == [B_UP, B_DOWN]
    code, body = get(base + "/fleet/alerts?store=beta&severity=critical&q=beta&sort=newest")
    assert code == 200 and html_keys(body) == [B_DOWN]
    keep = "store=beta&amp;severity=critical&amp;q=beta&amp;sort=newest"
    assert f'<a href="/api/fleet/alerts?{keep}">JSON</a>' in body
    assert f'<a href="/fleet/alerts.csv?{keep}">CSV</a>' in body
    assert '<a href="/fleet/alerts?store=beta&amp;q=beta&amp;sort=newest">all 2</a>' in body
    assert '<input type="hidden" name="sort" value="newest">' in body
    clear = '<a href="/fleet/alerts?store=beta&amp;severity=critical&amp;sort=newest">clear search</a>'
    assert clear in body
    assert (
        '<a href="/fleet/alerts?store=beta&amp;severity=critical&amp;q=beta&amp;sort=oldest">oldest</a>'
        in body
    )
    assert 'sort=newest"><b>newest</b></a>' in body


def test_unknown_or_empty_sort_is_400(view, tmp_path):
    base = base_of(view, tmp_path)
    for q in ("?sort=bogus", "?sort=", "?sort=since"):
        code, body = get(base + "/api/fleet/alerts" + q)
        assert code == 400 and json.loads(body)["error"] == "unknown sort"
        assert get(base + "/fleet/alerts" + q)[0] == 400
        code, body = get(base + "/fleet/alerts.csv" + q)
        assert code == 400 and body == "unknown sort\n"
    assert get(base + "/fleet/alerts?severity=bogus&sort=bogus")[0] == 400
