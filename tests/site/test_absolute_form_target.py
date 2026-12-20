"""Absolute-form request targets (GET http://host/path) route like origin-form on the review web server."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_absolute_form_targets(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clips = clip_dir(tmp_path)
    clips.mkdir(parents=True)
    aid = "a" * 32
    (clips / f"{aid}.mp4").write_bytes(bytes(range(100)))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def send(line, extra=""):
        req = f"{line} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n{extra}\r\n".encode()
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(req)
            out = b""
            while d := c.recv(65536):
                out += d
        head, _, body = out.partition(b"\r\n\r\n")
        return int(head.split()[1]), body

    try:
        assert send("GET http://x/healthz")[0] == 200
        assert send("GET http://x/")[1].startswith(b"<!doctype html>")
        assert send(f"GET https://x/clips/{aid}.mp4", "Range: bytes=0-9\r\n") == (206, bytes(range(10)))
        assert send("GET http://x/api/alerts")[0] == 200
        assert send("GET http://x/nope")[0] == 404
        assert send("GET /healthz")[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()
