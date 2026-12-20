"""Tests that the fleet dashboard, store status server and review web server send Server: scs, without the
Python or BaseHTTP version, on normal, error, 405, 501 and OPTIONS responses."""

import json
import threading
from http.server import ThreadingHTTPServer

from test_api_json_errors import fetch
from test_site_fleet_sort import setup
from test_site_status import fresh_store

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler
from scs.site.config import StoreConfig
from scs.site.sec_headers import SERVER_NAME
from scs.site.status import serve

pytest_plugins = ["test_site_fleet_snapshot"]


def quiet(base, reqs):
    for path, method in reqs:
        code, h, _ = fetch(base, path, method)
        assert h.get("Server") == SERVER_NAME, (path, method, code, h.get("Server"))


def test_fleet_server_header(view, tmp_path):
    base = setup(view, tmp_path)
    quiet(
        base,
        [
            ("/", "GET"),
            ("/api/fleet", "GET"),
            ("/fleet/stores.csv", "HEAD"),
            ("/nope", "GET"),
            ("/api/nope", "GET"),
            ("/api/fleet", "POST"),
            ("/fleet/stores.csv", "DELETE"),
            ("/fleet", "POST"),
            ("/api/fleet", "OPTIONS"),
        ],
    )


def test_status_server_header(cfg: StoreConfig):
    fresh_store(cfg)
    srv = serve(cfg, threading.Event(), port=0)
    try:
        quiet(
            f"http://127.0.0.1:{srv.server_port}",
            [("/", "GET"), ("/api/status", "HEAD"), ("/nope", "GET"), ("/api/nope", "GET")]
            + [("/api/status", "POST"), ("/", "OPTIONS")],
        )
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_web_server_header(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        quiet(
            f"http://127.0.0.1:{srv.server_port}",
            [("/", "GET"), ("/api/alerts", "GET"), ("/nope", "GET"), ("/", "PUT"), ("/", "OPTIONS")],
        )
    finally:
        srv.shutdown()
        srv.server_close()
