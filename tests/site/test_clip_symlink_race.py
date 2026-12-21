"""A clip replaced by a symlink after the symlink check is still not served."""

import json
import os
import socket
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_clip_swapped_for_symlink_after_check(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    d = clip_dir(tmp_path)
    d.mkdir(parents=True)
    cid = "b" * 32
    clip = d / f"{cid}.mp4"
    clip.write_bytes(bytes(range(100)))
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside the clip directory")
    real_is_file = Path.is_file

    def swap_after_check(self):
        result = real_is_file(self)
        if self == clip and result:  # the window between the check and the read
            clip.unlink()
            os.symlink(outside, clip)
        return result

    monkeypatch.setattr(Path, "is_file", swap_after_check)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(f"GET /clips/{cid}.mp4 HTTP/1.0\r\n\r\n".encode())
            out = b""
            while chunk := c.recv(65536):
                out += chunk
        head, _, body = out.partition(b"\r\n\r\n")
        assert int(head.split()[1]) == 404, body
        assert body == b'{"error": "clip not ready"}'
    finally:
        srv.shutdown()
        srv.server_close()
