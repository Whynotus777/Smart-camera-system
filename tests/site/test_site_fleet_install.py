"""Tests the fleet installer dry run, and a live monitor and snapshot dashboard running as two processes."""

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
INSTALL = REPO / "deploy/fleet/install.sh"
SNAP = "/var/lib/scs-fleet/summary.json"
HEALTH = {
    "healthy": True,
    "down": [],
    "privacy_ok": True,
    "queue": {"open": 7, "cap_share": 0.25, "oldest_open_age_s": 3600.0, "cap": "ok", "backlog": "ok"},
}


def install(tmp_path, *args, **env):
    units, state = tmp_path / "units", tmp_path / "state"
    e = (
        os.environ
        | {"SCS_UNIT_DIR": str(units), "SCS_STATE_DIR": str(state), "SCS_PYTHON": sys.executable}
        | env
    )
    return subprocess.run(["bash", str(INSTALL), *args], capture_output=True, text=True, env=e, timeout=60)  # noqa: S603, S607


def fleet_config(tmp_path, url="http://127.0.0.1:9"):
    p = tmp_path / "fleet.yaml"
    p.write_text(
        f"stores:\n  - store_id: a\n    url: {url}\n"
        f"state_path: {tmp_path}/state.json\nalert_log: {tmp_path}/alerts.jsonl\npoll_s: 1\n"
    )
    return p


def test_the_installer_parses_and_its_dry_run_changes_nothing(tmp_path):
    assert subprocess.run(["bash", "-n", str(INSTALL)]).returncode == 0  # noqa: S603, S607
    r = install(tmp_path, "--dry-run", "--config", str(fleet_config(tmp_path)))
    assert r.returncode == 0, r.stderr
    assert f"install -d -o scs -g scs -m 0750 {tmp_path}/state" in r.stdout
    for unit in ("scs-fleet-monitor.service", "scs-fleet-dashboard.service"):
        assert f"{unit} {tmp_path}/units/{unit}" in r.stdout
    assert "enable --now scs-fleet-monitor.service scs-fleet-dashboard.service" in r.stdout
    assert not (tmp_path / "units").exists() and not (tmp_path / "state").exists()


def test_the_installer_refuses_a_missing_or_invalid_config_and_unknown_options(tmp_path):
    missing = install(tmp_path, "--dry-run", "--config", str(tmp_path / "missing.yaml"))
    assert missing.returncode == 1 and "no fleet config" in missing.stderr
    bad = fleet_config(tmp_path, "ftp://a")
    invalid = install(tmp_path, "--dry-run", "--config", str(bad))
    assert invalid.returncode == 1 and "fleet-preflight failed" in invalid.stderr
    assert install(tmp_path, "--bogus").returncode == 2


def test_the_installer_paths_match_the_units_it_installs():
    script = INSTALL.read_text()
    assert "UNIT_DIR=" in script and "STATE_DIR=" in script and SNAP.rsplit("/", 1)[0] in script
    for unit in ("scs-fleet-monitor.service", "scs-fleet-dashboard.service"):
        text = (INSTALL.parent / unit).read_text()
        assert SNAP in text and "/etc/scs/fleet.yaml" in text
    assert "CONFIG=/etc/scs/fleet.yaml" in script


class Store(BaseHTTPRequestHandler):
    hits: list[str] = []

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        Store.hits.append(self.path)
        body = json.dumps(
            HEALTH if self.path == "/healthz" else {"disk": {"used_pct": 1}, "alerts": []}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_) -> None:
        pass


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(cond, timeout=30.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.1)
    return False


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:  # noqa: S310 (local test server)
        return r.status, r.read().decode()


def stop(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
    try:
        return proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        return proc.wait()


def test_the_monitor_snapshot_feeds_the_dashboard_without_extra_store_scrapes(tmp_path):
    Store.hits = []
    store = ThreadingHTTPServer(("127.0.0.1", 0), Store)
    threading.Thread(target=store.serve_forever, daemon=True).start()
    cfg = fleet_config(tmp_path, f"http://127.0.0.1:{store.server_address[1]}")
    snap, port = tmp_path / "snap/summary.json", free_port()
    env = os.environ | {"PYTHONPATH": str(REPO / "src")}
    procs = []
    try:
        mon = subprocess.Popen(  # noqa: S603
            [sys.executable, "-m", "scs.site", "fleet", str(cfg), "--summary-out", str(snap)],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        procs.append(mon)
        assert wait_for(snap.exists), mon.stderr.read() if mon.poll() is not None else "no snapshot"
        written = json.loads(snap.read_text())
        assert written["schema"] == "scs.fleet_summary/1" and written["stores"][0]["open"] == 7
        assert not snap.with_suffix(".tmp").exists()
        dash = subprocess.Popen(  # noqa: S603
            [
                sys.executable,
                "-m",
                "scs.site",
                "fleet-serve",
                str(cfg),
                "--snapshot",
                str(snap),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        procs.append(dash)
        base = f"http://127.0.0.1:{port}"
        assert wait_for(lambda: dash.poll() is None and _up(base)), "dashboard did not start"
        before = len(Store.hits)
        code, body = get(base + "/api/fleet")
        rep = json.loads(body)
        assert code == 200 and rep["schema"] == "scs.fleet_summary/1" and rep["stale"] is False
        assert rep["stores"][0] | {} == written["stores"][0] and rep["total_open"] == 7
        code, page = get(base + "/fleet")
        linked = '<a href="/fleet/stores/a">a</a></td>' in page
        assert code == 200 and linked and "fleet backlog: 7 open across all stores" in page
        assert len(Store.hits) == before
    finally:
        codes = [stop(p) for p in reversed(procs)]
        store.shutdown()
        store.server_close()
    assert all(c == 0 for c in codes) and all(p.poll() is not None for p in procs)


def _up(base):
    try:
        return get(base + "/api/fleet")[0] == 200
    except OSError:
        return False
