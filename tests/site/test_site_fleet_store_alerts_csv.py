"""Tests the per-store alerts CSV GET /fleet/stores/<store_id>/alerts.csv: RFC-4180 CSV scoped to the store,
formula-injection neutralization, optional ?severity= (400 on unknown or empty), 404 plain text for a store
not in the snapshot or config, 503 when the snapshot is missing, and a link from /fleet/stores/<store_id>."""

import csv
import io
import json
from urllib.parse import quote

from test_site_fleet_healthz import write_rows
from test_site_fleet_snapshot import get, health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

FS = fleet_view.fleet_summary
ALERTS = [
    {"store_id": "a", "key": "privacy", "since": 1.0},
    {"store_id": "a", "key": "queue-backlog", "since": 2.0},
    {"store_id": "b", "key": "unreachable", "since": 3.0},
]


def setup(view, tmp_path, alerts=ALERTS, ids=("a", "b")):
    snap = write_rows(tmp_path, [FS.row(i, health()) for i in ids])
    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"alerts": alerts}))
    return view({i: health() for i in ids}, snap=snap)[0]


def rows_of(body):
    return list(csv.reader(io.StringIO(body, newline="")))


def test_store_csv_is_scoped_to_the_store_and_filters_by_severity(view, tmp_path):
    base = setup(view, tmp_path)
    code, body = get(base + "/fleet/stores/a/alerts.csv")
    assert code == 200 and body == "store_id,key,since\r\na,privacy,1.0\r\na,queue-backlog,2.0\r\n"
    assert rows_of(get(base + "/fleet/stores/a/alerts.csv?severity=critical")[1])[1:] == [
        ["a", "privacy", "1.0"]
    ]
    assert rows_of(get(base + "/fleet/stores/a/alerts.csv?severity=warn")[1])[1:] == [
        ["a", "queue-backlog", "2.0"]
    ]
    assert rows_of(get(base + "/fleet/stores/b/alerts.csv?severity=warn")[1]) == [
        ["store_id", "key", "since"]
    ]


def test_store_page_links_to_its_alerts_csv(view, tmp_path):
    base = setup(view, tmp_path)
    code, page = get(base + "/fleet/stores/a")
    assert code == 200 and '<a href="/fleet/stores/a/alerts.csv">alerts CSV</a>' in page
    assert '<a href="/fleet/alerts?store=a">alerts triage' in page


def test_formula_injection_is_neutralized_and_store_id_url_decoded(view, tmp_path):
    weird = "=a b"
    alerts = [{"store_id": weird, "key": "@cmd", "since": 1.0}]
    base = setup(view, tmp_path, alerts, ("a", weird))
    code, body = get(base + "/fleet/stores/" + quote(weird, safe="") + "/alerts.csv")
    assert code == 200 and rows_of(body)[1] == ["'=a b", "'@cmd", "1.0"]


def test_unknown_store_is_404_plain_text(view, tmp_path):
    base = setup(view, tmp_path)
    code, body = get(base + "/fleet/stores/nobody/alerts.csv")
    assert code == 404 and body.strip() == "unknown store"


def test_missing_snapshot_is_503(view, tmp_path):
    base, _ = view({"a": health()}, snap=tmp_path / "missing.json")
    assert get(base + "/fleet/stores/a/alerts.csv")[0] == 503


def test_unknown_or_empty_severity_is_400(view, tmp_path):
    base = setup(view, tmp_path)
    assert get(base + "/fleet/stores/a/alerts.csv?severity=bogus")[0] == 400
    assert get(base + "/fleet/stores/a/alerts.csv?severity=")[0] == 400
