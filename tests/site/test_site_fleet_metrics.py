"""Tests the fleet dashboard GET /metrics: Prometheus 0.0.4 text with fleet and per-store gauges, escaped
store labels, missing and stale snapshots, and privacy breach then recovery values."""

import json
import math
import urllib.request
from pathlib import Path

from test_site_fleet_healthz import write_rows
from test_site_fleet_snapshot import health

from scs.site import fleet_view

pytest_plugins = ["test_site_fleet_snapshot"]

FS = fleet_view.fleet_summary


def metrics(base):
    with urllib.request.urlopen(base + "/metrics", timeout=5) as r:  # noqa: S310 (local test server)
        return r.status, r.headers["Content-Type"], r.read().decode()


def samples(text):
    """Parse exposition text into {sample: value}; fails on malformed lines or bad HELP/TYPE placement."""
    out, declared = {}, set()
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            declared.add(line.split()[2])
            continue
        if line.startswith("# HELP "):
            continue
        name, _, value = line.rpartition(" ")
        assert name.split("{")[0] in declared, line
        out[name] = float(value)
    return out


def check_format(text):
    assert text.endswith("\n") and "\n\n" not in text
    names = [line.split()[2] for line in text.splitlines() if line.startswith("# TYPE ")]
    assert len(names) == len(set(names))
    helps = [line.split()[2] for line in text.splitlines() if line.startswith("# HELP ")]
    assert helps == names


def test_metrics_serves_prometheus_text_for_a_fresh_snapshot(view, tmp_path):
    rows = [FS.row("a", health()), FS.row("b", health())]
    base, calls = view({"a": health()}, snap=write_rows(tmp_path, rows))
    code, ctype, text = metrics(base)
    assert code == 200 and ctype == "text/plain; version=0.0.4; charset=utf-8" and calls == []
    check_format(text)
    m = samples(text)
    assert m["scs_fleet_snapshot_present"] == 1 and m["scs_fleet_snapshot_stale"] == 0
    assert m["scs_fleet_stores_total"] == 2 and m["scs_fleet_stores_up"] == 2
    assert m["scs_fleet_privacy_breach_count"] == 0 and m["scs_fleet_active_alerts"] == 0
    assert m['scs_store_up{store="a"}'] == 1 and m['scs_store_privacy_ok{store="b"}'] == 1
    assert m['scs_store_queue_open{store="a"}'] == 2
    assert math.isclose(m['scs_store_queue_cap_share{store="a"}'], 0.1)
    assert m['scs_store_oldest_open_age_seconds{store="a"}'] == 60


def test_store_label_values_are_escaped(view, tmp_path):
    weird = 'q"uote\\back\nline'
    base, _ = view({"a": health()}, snap=write_rows(tmp_path, [FS.row(weird, health())]))
    text = metrics(base)[2]
    assert 'scs_store_up{store="q\\"uote\\\\back\\nline"} 1' in text
    assert len([line for line in text.splitlines() if line.startswith("scs_store_up")]) == 1


def test_missing_and_stale_snapshots(view, tmp_path):
    base, _ = view({"a": health()}, snap=tmp_path / "missing.json")
    code, _, text = metrics(base)
    m = samples(text)
    assert code == 200 and m["scs_fleet_snapshot_present"] == 0 and m["scs_fleet_snapshot_stale"] == 1
    assert "scs_fleet_snapshot_age_seconds" not in m and m["scs_fleet_stores_total"] == 0
    assert "scs_store_up" not in text
    base, _ = view({"a": health()}, snap=write_rows(tmp_path, [FS.row("a", health())]))
    snap = tmp_path / "snap.json"
    import json

    snap.write_text(json.dumps(json.loads(snap.read_text()) | {"at": "2020-01-01T00:00:00Z"}))
    base, _ = view({"a": health()}, snap=snap)
    m = samples(metrics(base)[2])
    assert m["scs_fleet_snapshot_present"] == 1 and m["scs_fleet_snapshot_stale"] == 1
    assert m["scs_fleet_snapshot_age_seconds"] > 1000 and m['scs_store_up{store="a"}'] == 1


def test_unreachable_store_and_active_alerts_per_store(view, tmp_path):
    import json

    snap = write_rows(tmp_path, [FS.row("a", health()), FS.row("b", None)])
    body = json.loads(snap.read_text())
    body["alerts"] = [{"store_id": "b", "key": "unreachable", "since": 1.0}]
    snap.write_text(json.dumps(body))
    m = samples(metrics(view({"a": health()}, snap=snap)[0])[2])
    assert m["scs_fleet_stores_up"] == 1 and m["scs_fleet_active_alerts"] == 1
    assert m['scs_store_up{store="b"}'] == 0 and m['scs_store_active_alerts{store="b"}'] == 1
    assert m['scs_store_active_alerts{store="a"}'] == 0
    assert 'scs_store_privacy_ok{store="b"}' not in m and 'scs_store_queue_open{store="b"}' not in m


def test_privacy_breach_then_recovery_values(view, tmp_path):
    breach = [FS.row("a", health()), FS.row("b", health(privacy=False))]
    m = samples(metrics(view({"a": health()}, snap=write_rows(tmp_path, breach))[0])[2])
    assert m["scs_fleet_privacy_breach_count"] == 1 and m['scs_store_privacy_ok{store="b"}'] == 0
    assert m['scs_store_privacy_ok{store="a"}'] == 1
    clean = [FS.row("a", health()), FS.row("b", health())]
    m = samples(metrics(view({"a": health()}, snap=write_rows(tmp_path, clean))[0])[2])
    assert m["scs_fleet_privacy_breach_count"] == 0 and m['scs_store_privacy_ok{store="b"}'] == 1


def test_live_mode_scrape_has_no_snapshot_age(view):
    m = samples(metrics(view({"a": health(), "b": health(privacy=False)})[0])[2])
    assert "scs_fleet_snapshot_age_seconds" not in m and m["scs_fleet_snapshot_stale"] == 0
    assert m["scs_fleet_privacy_breach_count"] == 1


def test_unknown_paths_still_404(view, tmp_path):
    import urllib.error

    base, _ = view({"a": health()}, snap=tmp_path / "missing.json")
    try:
        urllib.request.urlopen(base + "/metric", timeout=5)  # noqa: S310 (local test server)
        raise AssertionError("expected 404")
    except urllib.error.HTTPError as e:
        assert e.code == 404


RULES = Path(__file__).resolve().parents[2] / "deploy/fleet/prometheus-alerts.yml"
EXPECTED = {
    "ScsFleetSnapshotMissing": "scs_fleet_snapshot_present == 0",
    "ScsFleetSnapshotStale": None,
    "ScsStoreDown": "scs_store_up == 0",
    "ScsStorePrivacyBreach": "scs_store_privacy_ok == 0",
    "ScsStoreQueueHigh": "scs_store_queue_cap_share >= 0.8",
    "ScsStoreQueueBacklogOld": "scs_store_oldest_open_age_seconds > 3600",
    "ScsStoreActiveAlerts": "scs_store_active_alerts > 0",
}


def rules():
    import yaml

    return [r for g in yaml.safe_load(RULES.read_text())["groups"] for r in g["rules"]]


def test_alert_rules_are_complete_and_well_formed():
    import re

    rs = rules()
    assert {r["alert"] for r in rs} == set(EXPECTED) and len(rs) == len(EXPECTED)
    for r in rs:
        assert isinstance(r["expr"], str) and r["expr"]
        assert re.fullmatch(r"\d+[smh]", str(r["for"])), r
        assert r["labels"]["severity"] in ("warning", "critical"), r
        assert isinstance(r["annotations"]["summary"], str) and r["annotations"]["summary"], r
        if EXPECTED[r["alert"]]:
            assert r["expr"] == EXPECTED[r["alert"]]
    breach = next(r for r in rs if r["alert"] == "ScsStorePrivacyBreach")
    assert breach["labels"]["severity"] == "critical" and breach["for"] == "0m"
    text = RULES.read_text().lower()
    assert "http://" not in text and "https://" not in text


def test_every_metric_named_in_alert_rules_is_emitted_by_metrics(view, tmp_path):
    import re

    rows = [FS.row("a", health()), FS.row("b", health(privacy=False))]
    emitted = set(
        re.findall(r"^(scs_\w+)", metrics(view({"a": health()}, snap=write_rows(tmp_path, rows))[0])[2], re.M)
    )
    for r in rules():
        named = set(re.findall(r"\bscs_\w+", r["expr"]))
        assert named and named <= emitted, (r["alert"], named - emitted)


DASHBOARD = Path(__file__).resolve().parents[2] / "deploy/fleet/grafana-dashboard.json"


def test_grafana_dashboard_is_valid_url_free_and_matches_emitted_metrics(view, tmp_path):
    import re

    text = DASHBOARD.read_text()
    dash = json.loads(text)
    assert "http://" not in text.lower() and "https://" not in text.lower()
    assert dash["title"] and dash["schemaVersion"] >= 1 and isinstance(dash["panels"], list)
    ids = [p["id"] for p in dash["panels"]]
    assert len(ids) == len(set(ids))
    titles = " | ".join(p["title"] for p in dash["panels"])
    for want in (
        "Stores Up",
        "Stores Total",
        "Privacy Breach",
        "Snapshot Age",
        "Stale",
        "Active Alerts",
        "Per-Store Up and Privacy OK",
        "Queue Cap Share",
        "Oldest Open Age",
        "Per-Store Active Alerts",
    ):
        assert want in titles, want
    exprs = [t["expr"] for p in dash["panels"] for t in p.get("targets", [])]
    assert all(p.get("targets") for p in dash["panels"]) and all(isinstance(e, str) and e for e in exprs)
    rows = [FS.row("a", health()), FS.row("b", health(privacy=False))]
    rendered = metrics(view({"a": health()}, snap=write_rows(tmp_path, rows))[0])[2]
    emitted = set(re.findall(r"^(scs_\w+)", rendered, re.M))
    for e in exprs:
        named = set(re.findall(r"\bscs_\w+", e))
        assert named and named <= emitted, (e, named - emitted)


def test_state_and_severity_breakdowns(view, tmp_path):
    snap = write_rows(
        tmp_path, [FS.row("a", health()), FS.row("b", None), FS.row("c", health(privacy=False))]
    )
    body = json.loads(snap.read_text())
    body["alerts"] = [
        {"store_id": "b", "key": "unreachable", "since": 1.0},
        {"store_id": "c", "key": "privacy", "since": 1.0},
        {"store_id": "a", "key": "queue-cap", "since": 1.0},
        {"store_id": "a", "key": "upload", "since": 1.0},
    ]
    snap.write_text(json.dumps(body))
    text = metrics(view({"a": health()}, snap=snap)[0])[2]
    check_format(text)
    m = samples(text)
    assert m['scs_fleet_stores_by_state{state="offline"}'] == 1
    assert m['scs_fleet_stores_by_state{state="breach"}'] == 1
    assert m['scs_fleet_alerts_by_severity{severity="critical"}'] == 2
    assert m['scs_fleet_alerts_by_severity{severity="warning"}'] == 1
    assert m['scs_fleet_alerts_by_severity{severity="notice"}'] == 1
    assert (
        sum(m[f'scs_fleet_alerts_by_severity{{severity="{k}"}}'] for k in ("critical", "warning", "notice"))
        == m["scs_fleet_active_alerts"]
    )


def test_breakdowns_report_zeros_when_snapshot_missing(view, tmp_path):
    m = samples(metrics(view({"a": health()}, snap=tmp_path / "missing.json")[0])[2])
    for f in ("ok", "degraded", "offline", "breach"):
        assert m[f'scs_fleet_stores_by_state{{state="{f}"}}'] == 0
    for k in ("critical", "warning", "notice"):
        assert m[f'scs_fleet_alerts_by_severity{{severity="{k}"}}'] == 0


def test_alerts_by_key_counts_known_keys_with_zeros(view, tmp_path):
    snap = write_rows(tmp_path, [FS.row("a", health()), FS.row("b", health())])
    body = json.loads(snap.read_text())
    body["alerts"] = [
        {"store_id": "a", "key": "disk", "since": 1.0},
        {"store_id": "b", "key": "disk", "since": 1.0},
        {"store_id": "b", "key": "upload", "since": 1.0},
    ]
    snap.write_text(json.dumps(body))
    text = metrics(view({"a": health()}, snap=snap)[0])[2]
    check_format(text)
    m = samples(text)
    assert m['scs_fleet_alerts_by_key{key="disk"}'] == 2 and m['scs_fleet_alerts_by_key{key="upload"}'] == 1
    assert (
        m['scs_fleet_alerts_by_key{key="privacy"}'] == 0 and m['scs_fleet_alerts_by_key{key="standby"}'] == 0
    )
    by_key = [v for k, v in m.items() if k.startswith("scs_fleet_alerts_by_key{")]
    assert sum(by_key) == m["scs_fleet_active_alerts"] == 3
    m = samples(metrics(view({"a": health()}, snap=tmp_path / "missing.json")[0])[2])
    assert m['scs_fleet_alerts_by_key{key="disk"}'] == 0
