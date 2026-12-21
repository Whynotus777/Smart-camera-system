"""A line of only spaces or tabs before the request line gets a 400 with a status line, not a silent close."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_whitespace_only_request_line_gets_400(tmp_path):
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

    req = b"GET /healthz HTTP/1.0\r\n\r\n"
    try:
        assert send(b"   \r\n" + req).startswith(b"HTTP/1.0 400 ")
        assert send(b"\t\r\n" + req).startswith(b"HTTP/1.0 400 ")
        assert send(b"  \n" + req).startswith(b"HTTP/1.0 400 ")
        assert send(b"\r\n \r\n" + req).startswith(b"HTTP/1.0 400 ")
        assert send(b" \r\n").startswith(b"HTTP/1.0 400 ")
        assert send(b"\r\n" + req).startswith(b"HTTP/1.0 200 ")
        assert send(req).startswith(b"HTTP/1.0 200 ")
        assert send(b"GET /\r\n\r\n").startswith(b"<!doctype html>")
    finally:
        srv.shutdown()
        srv.server_close()
