"""Parse errors (bad HTTP version, garbage request line) carry an HTTP status line, not a bare HTML body."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_parse_errors_have_status_line(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def send(raw):
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(raw)
            out = b""
            while d := c.recv(65536):
                out += d
        return out

    try:
        assert send(b"GET / HTTP/9.9\r\n\r\n").startswith(b"HTTP/1.0 505 ")
        assert send(b"GET / HTTP/2.0\r\n\r\n").startswith(b"HTTP/1.0 505 ")
        assert send(b"\x16\x03\x01\x00\r\n\r\n").startswith(b"HTTP/1.0 400 ")
        assert send(b"GET / HTTP/1.x\r\n\r\n").startswith(b"HTTP/1.0 400 ")
        assert send(b"\r\nGET / HTTP/9.9\r\n\r\n").startswith(b"HTTP/1.0 505 ")
        assert send(b"GET /\r\n\r\n").startswith(b"<!doctype html>")  # real HTTP/0.9 keeps its bare body
        assert send(b"GET /healthz HTTP/1.0\r\n\r\n").startswith(b"HTTP/1.0 200 ")
    finally:
        srv.shutdown()
        srv.server_close()
