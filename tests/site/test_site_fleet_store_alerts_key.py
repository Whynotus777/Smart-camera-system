"""Tests the optional ?key= exact case-sensitive alert-key filter on the per-store alerts routes
/fleet/stores/<id>/alerts, /api/fleet/stores/<id>/alerts and /fleet/stores/<id>/alerts.csv: exact matches on
all three, combined with ?severity=, ?q= and ?sort=, kept in links and the search form with a clear-key link,
unmatched key gives no rows, and 400 on an empty key."""

import json

from test_site_fleet_snapshot import get
from test_site_fleet_store_alerts_page import setup
from test_site_fleet_store_alerts_q_sort import ROUTES, keys_of

pytest_plugins = ["test_site_fleet_snapshot"]


def test_key_filters_exactly_on_all_three_per_store_routes(view, tmp_path):
    base, _ = setup(view, tmp_path)
    for path in ROUTES:
        assert keys_of(path, get(base + path + "?key=queue-backlog")[1]) == ["queue-backlog"], path
        for q in ("key=queue", "key=QUEUE-BACKLOG", "key=nomatch"):
            code, body = get(base + path + "?" + q)
            assert code == 200 and keys_of(path, body) == [], (path, q)
    d = json.loads(get(base + "/api/fleet/stores/a/alerts?key=upload")[1])
    assert d["key_filter"] == "upload" and d["count"] == 1


def test_key_combines_with_severity_q_sort_and_is_kept_in_links(view, tmp_path):
    base, _ = setup(view, tmp_path)
    api = base + "/api/fleet/stores/a/alerts"
    assert keys_of(ROUTES[1], get(api + "?severity=warn&key=queue-backlog")[1]) == ["queue-backlog"]
    assert keys_of(ROUTES[1], get(api + "?severity=critical&key=queue-backlog")[1]) == []
    assert keys_of(ROUTES[1], get(api + "?q=backlog&key=queue-backlog&sort=newest")[1]) == ["queue-backlog"]
    code, body = get(base + "/fleet/stores/a/alerts?severity=warn&q=backlog&key=queue-backlog&sort=newest")
    assert code == 200 and keys_of(ROUTES[0], body) == ["queue-backlog"]
    keep = "severity=warn&amp;q=backlog&amp;key=queue-backlog&amp;sort=newest"
    assert f'<a href="/api/fleet/stores/a/alerts?{keep}">JSON</a>' in body
    assert f'<a href="/fleet/stores/a/alerts.csv?{keep}">CSV</a>' in body
    assert (
        '<a href="/fleet/stores/a/alerts?q=backlog&amp;key=queue-backlog&amp;sort=newest">all 1</a>' in body
    )
    sev_link = "/fleet/stores/a/alerts?severity=critical&amp;q=backlog&amp;key=queue-backlog&amp;sort=newest"
    assert f'<a href="{sev_link}">critical 0</a>' in body
    sort_link = "/fleet/stores/a/alerts?severity=warn&amp;q=backlog&amp;key=queue-backlog&amp;sort=oldest"
    assert f'<a href="{sort_link}">oldest</a>' in body
    assert '<input type="hidden" name="key" value="queue-backlog">' in body
    no_key = "/fleet/stores/a/alerts?severity=warn&amp;q=backlog&amp;sort=newest"
    assert f'<a href="{no_key}">clear key</a>' in body
    no_q = "/fleet/stores/a/alerts?severity=warn&amp;key=queue-backlog&amp;sort=newest"
    assert f'<a href="{no_q}">clear search</a>' in body


def test_empty_key_is_400_on_per_store_routes(view, tmp_path):
    base, _ = setup(view, tmp_path)
    for path in ROUTES:
        assert get(base + path + "?key=")[0] == 400, path
    assert json.loads(get(base + "/api/fleet/stores/a/alerts?key=")[1])["error"] == "empty key"
    assert get(base + "/fleet/stores/a/alerts?key=")[1] == "<p>empty key</p>"
    assert get(base + "/fleet/stores/a/alerts.csv?key=")[1] == "empty key\n"
