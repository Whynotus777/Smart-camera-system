"""Uppercase-scheme absolute-form targets route like origin-form; a malformed authority gets 404."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_absolute_form_scheme_case_and_bad_authority(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def send(target):
        req = f"GET {target} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n".encode()
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(req)
            out = b""
            while d := c.recv(65536):
                out += d
        return int(out.split()[1]) if out else None

    try:
        assert send("HTTP://x/healthz") == 200
        assert send("Https://x/healthz") == 200
        assert send("http://x/healthz") == 200
        assert send("http://[x/healthz") == 404
        assert send("/healthz") == 200
    finally:
        srv.shutdown()
        srv.server_close()
