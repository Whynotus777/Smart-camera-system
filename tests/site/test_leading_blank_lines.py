"""Empty lines before the request line are skipped, so a leading CRLF no longer closes without a response."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_leading_blank_lines_skipped(tmp_path):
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
        return int(out.split()[1]) if out else None

    req = b"GET /healthz HTTP/1.0\r\n\r\n"
    try:
        assert send(b"\r\n" + req) == 200
        assert send(b"\n" + req) == 200
        assert send(b"\r\n\r\n" + req) == 200
        assert send(req) == 200
        body = b"{}"
        post = b"POST /api/alerts/" + b"a" * 32 + b"/review HTTP/1.0\r\nContent-Length: 2\r\n\r\n" + body
        assert send(b"\r\n" + post) == 400  # body still read after the skipped line: bad decision
    finally:
        srv.shutdown()
        srv.server_close()
