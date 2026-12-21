"""Malformed clip Range values such as bytes=- must not crash; they are ignored and serve the full clip."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_malformed_and_suffix_ranges(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    aid = "a" * 32
    (clip_dir(tmp_path) / f"{aid}.mp4").write_bytes(bytes(range(100)))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def get(header):
        req = f"GET /clips/{aid}.mp4 HTTP/1.0\r\n{header}\r\n\r\n".encode()
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(req)
            out = b""
            while d := c.recv(65536):
                out += d
        head, _, body = out.partition(b"\r\n\r\n")
        lines = head.decode().split("\r\n")
        cr = next((ln.split(": ", 1)[1] for ln in lines if ln.lower().startswith("content-range:")), None)
        return int(lines[0].split()[1]), cr, len(body)

    try:
        assert get("Range: bytes=-") == (200, None, 100)
        assert get("Range: bytes=") == (200, None, 100)
        assert get("Range: bytes=-10") == (206, "bytes 90-99/100", 10)
        assert get("Range: bytes=-500") == (206, "bytes 0-99/100", 100)
        assert get("Range: bytes=-0") == (416, "bytes */100", 0)
        assert get("Range: bytes=0-9") == (206, "bytes 0-9/100", 10)
        assert get("Range: bytes=90-") == (206, "bytes 90-99/100", 10)
        for header in ("Range: bytes=a-b", "Range:", "Range: bytes=0-9,20-29", "Range: items=0-9"):
            assert get(header) == (200, None, 100), header
        assert get("Range: bytes=5-2") == (416, "bytes */100", 0)
    finally:
        srv.shutdown()
        srv.server_close()
