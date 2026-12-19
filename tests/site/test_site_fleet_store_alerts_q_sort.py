"""Tests optional ?q= (case-insensitive alert key substring) and ?sort= (severity, oldest, newest) on the
per-store alerts routes /fleet/stores/<id>/alerts, /api/fleet/stores/<id>/alerts and
/fleet/stores/<id>/alerts.csv: filtering and order on all three, combined with ?severity=, kept in links and
the search form, blank q ignored, and 400 on unknown or empty sort."""

import csv
import io
import json

from test_site_fleet_snapshot import get
from test_site_fleet_store_alerts_page import setup

pytest_plugins = ["test_site_fleet_snapshot"]

ROUTES = ("/fleet/stores/a/alerts", "/api/fleet/stores/a/alerts", "/fleet/stores/a/alerts.csv")


def keys_of(path, body):
    if path.startswith("/api/"):
        return [a["key"] for a in json.loads(body)["alerts"]]
    if path.endswith(".csv"):
        return [r[1] for r in list(csv.reader(io.StringIO(body, newline="")))[1:]]
    table = body.split("<table>")[1] if "<table>" in body else ""
    return [r.split("</td>")[0].split("<td>")[-1] for r in table.split("<tr>")[2:]]


def test_q_matches_key_and_sort_orders_on_all_three(view, tmp_path):
    base, _ = setup(view, tmp_path)
    for path in ROUTES:
        assert keys_of(path, get(base + path)[1]) == ["privacy", "queue-backlog", "upload"], path
        assert keys_of(path, get(base + path + "?q=QUEUE")[1]) == ["queue-backlog"], path
        assert keys_of(path, get(base + path + "?q=backlog")[1]) == ["queue-backlog"], path
        assert keys_of(path, get(base + path + "?sort=newest")[1]) == ["upload", "queue-backlog", "privacy"]
        assert keys_of(path, get(base + path + "?sort=oldest")[1]) == ["privacy", "queue-backlog", "upload"]
        assert keys_of(path, get(base + path + "?sort=severity")[1]) == ["privacy", "queue-backlog", "upload"]
        assert keys_of(path, get(base + path + "?q=")[1]) == ["privacy", "queue-backlog", "upload"]
    d = json.loads(get(base + "/api/fleet/stores/a/alerts?q=backlog&sort=newest")[1])
    assert d["q_filter"] == "backlog" and d["sort"] == "newest" and d["count"] == 1


def test_q_and_sort_combine_with_severity_and_are_kept_in_links(view, tmp_path):
    base, _ = setup(view, tmp_path)
    got = keys_of(ROUTES[1], get(base + "/api/fleet/stores/a/alerts?severity=warn&q=backlog&sort=newest")[1])
    assert got == ["queue-backlog"]
    code, body = get(base + "/fleet/stores/a/alerts?severity=warn&q=backlog&sort=newest")
    assert code == 200 and keys_of(ROUTES[0], body) == ["queue-backlog"]
    assert '<a href="/api/fleet/stores/a/alerts?severity=warn&amp;q=backlog&amp;sort=newest">JSON</a>' in body
    assert '<a href="/fleet/stores/a/alerts.csv?severity=warn&amp;q=backlog&amp;sort=newest">CSV</a>' in body
    assert '<a href="/fleet/stores/a/alerts?q=backlog&amp;sort=newest">all 1</a>' in body
    assert (
        '<a href="/fleet/stores/a/alerts?severity=critical&amp;q=backlog&amp;sort=newest">critical 0</a>'
        in body
    )
    assert '<form method="get" action="/fleet/stores/a/alerts">' in body and 'value="backlog">' in body
    assert '<input type="hidden" name="severity" value="warn">' in body
    assert '<input type="hidden" name="sort" value="newest">' in body
    assert '<a href="/fleet/stores/a/alerts?severity=warn&amp;sort=newest">clear search</a>' in body
    assert '<a href="/fleet/stores/a/alerts?severity=warn&amp;q=backlog&amp;sort=oldest">oldest</a>' in body
    assert 'sort=newest"><b>newest</b></a>' in body and "store_id</a>" not in body


def test_unknown_or_empty_sort_is_400_on_per_store_routes(view, tmp_path):
    base, _ = setup(view, tmp_path)
    for path in ROUTES:
        for q in ("?sort=bogus", "?sort=", "?sort=store_id"):
            code, body = get(base + path + q)
            assert code == 400 and "unknown sort" in body, (path, q)
    assert get(base + "/api/fleet/stores/nope/alerts?sort=bogus")[0] == 400
    assert get(base + "/api/fleet/stores/nope/alerts?sort=newest")[0] == 404
