"""A clip path that is a directory answers the existing 404 JSON error instead of dropping the connection."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_clip_path_is_directory(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clips = clip_dir(tmp_path)
    clips.mkdir(parents=True)
    (clips / ("a" * 32 + ".mp4")).mkdir()
    (clips / ("b" * 32 + ".mp4")).write_bytes(b"0123456789")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def get(aid, extra=""):
        req = f"GET /clips/{aid}.mp4 HTTP/1.0\r\n{extra}\r\n".encode()
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(req)
            out = b""
            while d := c.recv(65536):
                out += d
        head, _, body = out.partition(b"\r\n\r\n")
        return (int(head.split()[1]) if out else None), body

    try:
        code, body = get("a" * 32)
        assert code == 404 and json.loads(body) == {"error": "clip not ready"}
        assert get("a" * 32, "Range: bytes=0-1\r\n")[0] == 404
        assert get("b" * 32) == (200, b"0123456789")
        assert get("c" * 32)[0] == 404
    finally:
        srv.shutdown()
        srv.server_close()
