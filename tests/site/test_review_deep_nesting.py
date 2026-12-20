"""A review POST whose JSON nests arrays or objects about 1000 deep must answer 400, not drop."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_deeply_nested_review_body(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def post(body):
        req = f"POST /api/alerts/{'c' * 32}/review HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n".encode()
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(req + body)
            out = b""
            while d := c.recv(65536):
                out += d
        return int(out.split()[1]) if out else None

    def nested(depth, obj):
        o, c = (b"[", b"]") if not obj else (b'{"k":', b"}")
        return b'{"decision": "confirmed", "x": ' + o * depth + b"1" + c * depth + b"}"

    try:
        for obj in (False, True):
            assert post(nested(2000, obj)) == 400
            assert post(nested(100, obj)) == 404  # shallow unknown key still parsed: unknown alert
        assert post(b'{"decision": "confirmed"}') == 404
    finally:
        srv.shutdown()
        srv.server_close()
