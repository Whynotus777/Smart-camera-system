"""The 400 for a whitespace-only request line includes the error body its Content-Length announces."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_whitespace_request_line_400_has_body(tmp_path):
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
        head, _, body = out.partition(b"\r\n\r\n")
        lines = head.split(b"\r\n")
        length = next(int(x.split(b":", 1)[1]) for x in lines if x.lower().startswith(b"content-length"))
        return lines[0], length, len(body)

    try:
        for prefix in (b"   \r\n", b"\t\r\n", b"  \n"):
            status, length, got = send(prefix + b"GET /healthz HTTP/1.0\r\n\r\n")
            assert status.startswith(b"HTTP/1.0 400 "), status
            assert length > 0 and got == length, (prefix, length, got)
    finally:
        srv.shutdown()
        srv.server_close()
