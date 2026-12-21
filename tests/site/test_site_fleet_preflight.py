"""Tests central-box fleet-preflight checks and the deploy/fleet monitor and dashboard service templates."""

import json
import os
import threading
from pathlib import Path

import pytest
import yaml

from scs.site import cli
from scs.site.config import StoreConfig
from scs.site.fleet_preflight import fleet_preflight
from scs.site.status import serve

DEPLOY = Path(__file__).resolve().parents[2] / "deploy/fleet"
SNAP = "/var/lib/scs-fleet/summary.json"


def write(tmp_path, **over):
    cfg = {
        "stores": [
            {"store_id": "a", "url": "http://127.0.0.1:9"},
            {"store_id": "b", "url": "https://b.vpn:8780"},
        ]
    }
    cfg |= over
    p = tmp_path / "fleet.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def result(rep, name):
    return next(c["result"] for c in rep["checks"] if c["check"] == name)


def test_a_valid_fleet_config_passes_with_the_typed_schema(tmp_path):
    rep = fleet_preflight(
        write(tmp_path, poll_s=15, fleet_backlog_warn=None, summary_path=str(tmp_path / "s.json"))
    )
    assert rep["schema"] == "scs.fleet_preflight/1" and rep["passed"]
    assert {c["result"] for c in rep["checks"]} == {"pass"}
    assert cli.main(["fleet-preflight", str(write(tmp_path)), "--out", str(tmp_path / "o.json")]) == 0
    assert json.loads((tmp_path / "o.json").read_text())["passed"] is True


@pytest.mark.parametrize(
    ("over", "name"),
    [
        (
            {"stores": [{"store_id": "a", "url": "http://a"}, {"store_id": "a", "url": "http://b"}]},
            "store_ids",
        ),
        ({"stores": [{"store_id": " ", "url": "http://a"}]}, "store_ids"),
        ({"stores": [{"store_id": "a", "url": "ftp://a"}]}, "urls"),
        ({"stores": [{"store_id": "a", "url": "http://"}]}, "urls"),
        ({"stores": [{"store_id": "a", "url": "http://a", "standby_url": "a:8780"}]}, "urls"),
        ({"poll_s": 0}, "poll_s"),
        ({"fleet_backlog_warn": 0}, "fleet_backlog_warn"),
        ({"fleet_backlog_warn": 2.5}, "fleet_backlog_warn"),
        ({"summary_path": "/nonexistent-fp/dir/s.json"}, "summary_path"),
    ],
)
def test_each_bad_setting_fails_its_check_and_the_command_exits_1(tmp_path, over, name):
    p = write(tmp_path, **over)
    rep = fleet_preflight(p)
    assert result(rep, name) == "fail" and not rep["passed"]
    assert cli.main(["fleet-preflight", str(p)]) == 1


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write a read-only directory")
def test_an_unwritable_snapshot_directory_fails(tmp_path):
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o555)
    try:
        assert (
            result(fleet_preflight(write(tmp_path, summary_path=str(ro / "s.json"))), "summary_path")
            == "fail"
        )
    finally:
        ro.chmod(0o755)


def test_an_unreadable_config_fails_cleanly(tmp_path):
    rep = fleet_preflight(tmp_path / "missing.yaml")
    assert not rep["passed"] and rep["checks"][0]["check"] == "config"


def test_live_probes_each_store_once_and_only_warns_when_unreachable(tmp_path, cfg):
    stop = threading.Event()
    srv = serve(cfg, stop, port=0)
    up = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        ok = fleet_preflight(write(tmp_path, stores=[{"store_id": "a", "url": up}]), live=True)
        down = write(
            tmp_path, stores=[{"store_id": "a", "url": up}, {"store_id": "b", "url": "http://127.0.0.1:9"}]
        )
        bad = fleet_preflight(down, live=True)
    finally:
        stop.set()
        srv.server_close()
    assert result(ok, "live") == "pass" and ok["passed"]
    live = next(c for c in bad["checks"] if c["check"] == "live")
    assert live["result"] == "warn" and live["detail"] == "unreachable: b" and bad["passed"]
    assert isinstance(cfg, StoreConfig)


def unit(name):
    sections: dict[str, dict[str, str]] = {}
    for line in (DEPLOY / name).read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if line.startswith("["):
            sections[line.strip("[]")] = {}
        else:
            k, v = line.split("=", 1)
            sections[next(reversed(sections))][k] = v
    return sections


def test_the_systemd_units_are_hardened_and_share_one_snapshot_path():
    mon = unit("scs-fleet-monitor.service")["Service"]
    dash = unit("scs-fleet-dashboard.service")["Service"]
    for svc in (mon, dash):
        assert (
            svc["NoNewPrivileges"] == "yes" and svc["PrivateTmp"] == "yes" and svc["Restart"] == "on-failure"
        )
    assert f"--summary-out {SNAP}" in mon["ExecStart"] and " fleet " in mon["ExecStart"]
    assert f"--snapshot {SNAP}" in dash["ExecStart"] and "--host 127.0.0.1 --port 8090" in dash["ExecStart"]


def test_the_compose_stack_shares_the_snapshot_and_mounts_it_read_only_for_the_dashboard():
    c = yaml.safe_load((DEPLOY / "docker-compose.fleet.yml").read_text())
    mon, dash = c["services"]["fleet-monitor"]["command"], c["services"]["fleet-dashboard"]["command"]
    assert mon[mon.index("--summary-out") + 1] == SNAP and dash[dash.index("--snapshot") + 1] == SNAP
    assert dash[dash.index("--host") + 1] == "127.0.0.1" and dash[dash.index("--port") + 1] == "8090"
    assert "fleet-state:/var/lib/scs-fleet:ro" in c["services"]["fleet-dashboard"]["volumes"]
    assert "fleet-state:/var/lib/scs-fleet" in c["services"]["fleet-monitor"]["volumes"]


def test_the_templates_carry_no_store_urls_or_secrets():
    for f in [*DEPLOY.glob("*.service"), *DEPLOY.glob("*.yml"), DEPLOY / "install.sh"]:  # templates only
        text = f.read_text().lower()
        assert "http://" not in text and "https://" not in text and "tailnet" not in text
        assert "webhook" not in text and "password" not in text and "token" not in text
