"""Clip Range positions and review Content-Length with thousands of digits must get a response, not drop."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_huge_digit_range_and_content_length(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    aid = "a" * 32
    (clip_dir(tmp_path) / f"{aid}.mp4").write_bytes(bytes(range(100)))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def send(req):
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(req.encode())
            out = b""
            while d := c.recv(65536):
                out += d
        head, _, body = out.partition(b"\r\n\r\n")
        lines = head.decode().split("\r\n")
        cr = next((ln.split(": ", 1)[1] for ln in lines if ln.lower().startswith("content-range:")), None)
        return int(lines[0].split()[1]), cr, len(body)

    def clip(rng):
        return send(f"GET /clips/{aid}.mp4 HTTP/1.0\r\nRange: {rng}\r\n\r\n")

    big = "9" * 5000
    try:
        assert clip(f"bytes={big}-") == (416, "bytes */100", 0)
        assert clip(f"bytes=0-{big}") == (206, "bytes 0-99/100", 100)
        assert clip(f"bytes=-{big}") == (206, "bytes 0-99/100", 100)
        assert clip("bytes=" + "0" * 5000 + "5-9") == (206, "bytes 5-9/100", 5)
        assert clip("bytes=0-9") == (206, "bytes 0-9/100", 10)
        req = f"POST /api/alerts/{aid}/review HTTP/1.0\r\nContent-Length: {big}\r\n\r\n"
        assert send(req)[0] == 413
        body = b'{"decision": "confirmed"}'
        req = f"POST /api/alerts/{aid}/review HTTP/1.0\r\nContent-Length: {'0' * 5000}{len(body)}\r\n\r\n"
        assert send(req + body.decode())[0] == 404  # zero-padded length still read: unknown alert
    finally:
        srv.shutdown()
        srv.server_close()
