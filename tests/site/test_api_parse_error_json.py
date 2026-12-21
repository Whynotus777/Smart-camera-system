"""Parser errors (431 header limits, 505, 414) on /api/ targets answer JSON like other /api/ errors."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_api_parse_errors_are_json(tmp_path):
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
        ctype = next(
            (x.split(b":", 1)[1].strip() for x in lines if x.lower().startswith(b"content-type")), b""
        )
        return int(lines[0].split()[1]), ctype, body

    post = b"POST /api/alerts/" + b"b" * 32 + b"/review HTTP/1.0\r\n"
    try:
        for raw, code in [
            (post + b"X: " + b"a" * 70000 + b"\r\n\r\n", 431),
            (post + b"X: 1\r\n" * 200 + b"\r\n", 431),
            (post[:-10] + b"HTTP/9.9\r\n\r\n", 505),
            (b"POST http://h/api/alerts/" + b"b" * 32 + b"/review HTTP/9.9\r\n\r\n", 505),
            (b"GET /api/" + b"a" * 70000 + b" HTTP/1.0\r\n\r\n", 414),
        ]:
            got, ctype, body = send(raw)
            assert got == code, (got, code)
            assert ctype == b"application/json", (code, ctype)
            assert isinstance(json.loads(body)["error"], str)
        got, ctype, body = send(b"GET / HTTP/1.0\r\nX: " + b"a" * 70000 + b"\r\n\r\n")
        assert (got, ctype) == (431, b"text/html;charset=utf-8")  # non-API keeps the HTML error page
        assert send(b"GET /api/alerts HTTP/1.0\r\n\r\n")[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()
