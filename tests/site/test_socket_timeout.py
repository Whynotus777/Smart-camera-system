"""Tests that the fleet dashboard, store status server and review web server give each connection a 30 s
socket timeout, so a client that stalls mid-request is disconnected instead of holding its handler thread."""

import json
import socket
import threading
import time
from http.server import ThreadingHTTPServer
from urllib.parse import urlsplit

from test_site_fleet_sort import setup
from test_site_status import fresh_store

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler
from scs.site import fleet_view
from scs.site.config import StoreConfig
from scs.site.sec_headers import QuietServer
from scs.site.status import serve

pytest_plugins = ["test_site_fleet_snapshot"]
STALL_S = 1.0


def stalled_client_dropped(base, srv):
    handler = srv.RequestHandlerClass
    assert handler.timeout == 30
    handler.timeout = STALL_S
    host, port = urlsplit(base).hostname, urlsplit(base).port
    with socket.create_connection((host, port), timeout=10) as c:
        c.sendall(b"GET / HTTP/1.1\r\nHost: localhost\r\n")  # headers never finished
        t0 = time.monotonic()
        c.settimeout(10)
        assert c.recv(100) == b""
        assert STALL_S <= time.monotonic() - t0 < 8
    with socket.create_connection((host, port), timeout=10) as c:
        c.sendall(b"GET /healthz HTTP/1.0\r\n\r\n")
        assert c.recv(100).startswith(b"HTTP/1.0 ")


def fleet_server(monkeypatch):
    got = []
    real = fleet_view.ThreadingHTTPServer

    def capture(*a, **kw):
        got.append(real(*a, **kw))
        return got[-1]

    monkeypatch.setattr(fleet_view, "ThreadingHTTPServer", capture)
    return got


def test_fleet_stalled_client_dropped(view, tmp_path, monkeypatch):
    servers = fleet_server(monkeypatch)
    base = setup(view, tmp_path)
    stalled_client_dropped(base, servers[-1])


def test_status_stalled_client_dropped(cfg: StoreConfig):
    fresh_store(cfg)
    srv = serve(cfg, threading.Event(), port=0)
    try:
        stalled_client_dropped(f"http://127.0.0.1:{srv.server_port}", srv)
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_web_stalled_client_dropped(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        stalled_client_dropped(f"http://127.0.0.1:{srv.server_port}", srv)
    finally:
        srv.shutdown()
        srv.server_close()


def test_quiet_server_timeout_is_generous():
    assert QuietServer.timeout == 30
