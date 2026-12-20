"""HEAD on a clip answers like GET (status, length, range headers) but sends no body."""

import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir
from scs.app.web import App, make_handler


def test_clip_head(tmp_path):
    (tmp_path / "config.json").write_text('{"source": "none.mp4"}')
    clip_dir(tmp_path).mkdir(parents=True)
    aid = "a" * 32
    data = bytes(range(100))
    (clip_dir(tmp_path) / f"{aid}.mp4").write_bytes(data)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def send(method, path, extra=""):
        req = f"{method} {path} HTTP/1.0\r\n{extra}\r\n".encode()
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(req)
            out = b""
            while d := c.recv(65536):
                out += d
        h, _, body = out.partition(b"\r\n\r\n")
        lines = h.decode().split("\r\n")
        hdr = {k.lower(): v.strip() for k, v in (ln.split(":", 1) for ln in lines[1:])}
        return int(lines[0].split()[1]), hdr, body

    try:
        clip = f"/clips/{aid}.mp4"
        for path, extra, want in (
            (clip, "", 200),
            (clip, "Range: bytes=10-19\r\n", 206),
            (clip, "Range: bytes=500-\r\n", 416),
            ("/clips/" + "b" * 32 + ".mp4", "", 404),
        ):
            g_code, g_hdr, g_body = send("GET", path, extra)
            h_code, h_hdr, h_body = send("HEAD", path, extra)
            assert g_code == h_code == want, (path, extra, g_code, h_code)
            for k in ("content-type", "content-length", "content-range", "accept-ranges", "cache-control"):
                assert g_hdr.get(k) == h_hdr.get(k), (path, extra, k)
            assert h_body == b"" and len(g_body) == int(g_hdr["content-length"]), (path, extra)
            if want == 200:
                assert g_body == data and h_hdr["content-length"] == "100"
            if want == 206:
                assert g_body == data[10:20] and h_hdr["content-range"] == "bytes 10-19/100"
    finally:
        srv.shutdown()
        srv.server_close()
