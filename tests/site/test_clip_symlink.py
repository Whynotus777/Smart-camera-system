"""A clip path that is a symlink is not served, even when it points at a readable file."""

import json
import os
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_symlinked_clip_is_not_served(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    d = clip_dir(tmp_path)
    d.mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside the clip directory")
    (d / "real.mp4").write_bytes(bytes(range(100)))
    os.symlink(outside, d / ("b" * 32 + ".mp4"))
    os.symlink(d / "real.mp4", d / ("c" * 32 + ".mp4"))
    (d / ("e" * 32 + ".mp4")).write_bytes(bytes(range(100)))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def get(cid):
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(f"GET /clips/{cid}.mp4 HTTP/1.0\r\n\r\n".encode())
            out = b""
            while chunk := c.recv(65536):
                out += chunk
        head, _, body = out.partition(b"\r\n\r\n")
        return int(head.split()[1]), body

    try:
        assert get("b" * 32) == (404, b'{"error": "clip not ready"}')
        assert get("c" * 32) == (404, b'{"error": "clip not ready"}')
        assert get("e" * 32) == (200, bytes(range(100)))
    finally:
        srv.shutdown()
        srv.server_close()
