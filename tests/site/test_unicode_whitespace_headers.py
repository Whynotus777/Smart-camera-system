"""Only SP and HTAB are trimmed around clip Range and review Content-Length; NBSP, VT or NEL is not OWS."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_unicode_whitespace_is_not_ows(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    d = clip_dir(tmp_path)
    d.mkdir(parents=True)
    cid = "b" * 32
    (d / f"{cid}.mp4").write_bytes(bytes(range(100)))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def send(raw):
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(raw)
            out = b""
            while chunk := c.recv(65536):
                out += chunk
        return int(out.split()[1])

    clip = f"GET /clips/{cid}.mp4 HTTP/1.0\r\n".encode()
    post = b"POST /api/alerts/" + b"c" * 32 + b"/review HTTP/1.0\r\n"
    body = b'{"decision": "dismissed"}'
    latin = "latin-1"
    try:
        assert send(clip + "Range: \u00a0bytes=0-9\r\n\r\n".encode(latin)) == 200
        assert send(clip + "Range: bytes=0-9\u00a0\r\n\r\n".encode(latin)) == 200
        assert send(clip + b"Range: \tbytes=0-9 \r\n\r\n") == 206
        for pad in ("\u00a0", "\x0b", "\x85"):
            raw = post + f"Content-Length: {pad}{len(body)}\r\n\r\n".encode(latin) + body
            assert send(raw) == 400, repr(pad)
        ok = post + b"Content-Length: " + str(len(body)).encode() + b" \r\n\r\n" + body
        assert send(ok) == 404  # ASCII OWS still trimmed; unknown alert
    finally:
        srv.shutdown()
        srv.server_close()
