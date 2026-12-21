"""Trailing whitespace after a clip Range value is ignored, so bytes=0-9 plus spaces still returns 206."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_range_trailing_whitespace(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    aid = "a" * 32
    (clip_dir(tmp_path) / f"{aid}.mp4").write_bytes(bytes(range(100)))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def get(rng):
        req = f"GET /clips/{aid}.mp4 HTTP/1.0\r\nRange: {rng}\r\n\r\n".encode()
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(req)
            out = b""
            while d := c.recv(65536):
                out += d
        head, _, body = out.partition(b"\r\n\r\n")
        lines = head.decode().split("\r\n")
        cr = next((ln.split(": ", 1)[1] for ln in lines if ln.lower().startswith("content-range:")), None)
        return int(lines[0].split()[1]), cr, body

    try:
        assert get("bytes=0-9  ") == (206, "bytes 0-9/100", bytes(range(10)))
        assert get("bytes=-5\t") == (206, "bytes 95-99/100", bytes(range(95, 100)))
        assert get("bytes=90- ") == (206, "bytes 90-99/100", bytes(range(90, 100)))
        assert get("bytes=0-9") == (206, "bytes 0-9/100", bytes(range(10)))
        assert get("   ") == (200, None, bytes(range(100)))
    finally:
        srv.shutdown()
        srv.server_close()
