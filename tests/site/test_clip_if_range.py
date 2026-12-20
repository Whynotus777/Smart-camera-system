"""A clip Range sent with If-Range gets the full clip: clips carry no validator that If-Range could match."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_clip_if_range_sends_full_clip(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    d = clip_dir(tmp_path)
    d.mkdir(parents=True)
    cid = "c" * 32
    (d / f"{cid}.mp4").write_bytes(bytes(range(100)))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def get(extra):
        req = f"GET /clips/{cid}.mp4 HTTP/1.0\r\n{extra}\r\n".encode()
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(req)
            out = b""
            while chunk := c.recv(65536):
                out += chunk
        head, body = out.split(b"\r\n\r\n", 1)
        return int(head.split()[1]), len(body)

    try:
        assert get('Range: bytes=0-9\r\nIf-Range: "stale"\r\n') == (200, 100)
        assert get("Range: bytes=-10\r\nIf-Range: Sun, 20 Dec 2026 00:00:00 GMT\r\n") == (200, 100)
        assert get('Range: bytes=500-\r\nIf-Range: "stale"\r\n') == (200, 100)
        assert get("Range: bytes=0-9\r\n") == (206, 10)
        assert get('If-Range: "stale"\r\n') == (200, 100)
    finally:
        srv.shutdown()
        srv.server_close()
