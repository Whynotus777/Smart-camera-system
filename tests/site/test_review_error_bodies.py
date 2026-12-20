"""Review POST errors are JSON: 409 names the stored decision on conflict, 404 for an unknown alert."""

import json
import socket
import sqlite3
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir, db_path
from scs.app.store import Store
from scs.app.web import App, make_handler
from scs.contracts import Alert


def test_review_error_bodies(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    confirmed, dismissed = [f"{i:032x}" for i in (1, 2)]
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for i, aid in enumerate((confirmed, dismissed)):
            a = Alert(
                alert_id=aid, site_id="s", ts_open=1.0, camera_ids=["cam01"], score=0.5, reason_codes=["x"]
            )
            c.execute("INSERT INTO events VALUES (?,?,?,?,?)", (f"e{i}", "cam01", 1.0, "{}", 1.0))
            c.execute(
                "INSERT INTO alerts VALUES (?,?,?,?,?,?)",
                (aid, f"e{i}", "cam01", 1.0, a.model_dump_json(), 1.0),
            )
    st._db.close()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def call(method, path, obj=None):
        body = b"" if obj is None else json.dumps(obj).encode()
        head = f"{method} {path} HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(head.encode() + body)
            out = b""
            while d := c.recv(65536):
                out += d
        h, _, resp = out.partition(b"\r\n\r\n")
        hdr = {
            k.lower(): v.strip()
            for k, v in (ln.split(":", 1) for ln in h.decode().split("\r\n")[1:] if ":" in ln)
        }
        return int(h.split()[1]), hdr, resp

    def review(aid, decision):
        return call("POST", f"/api/alerts/{aid}/review", {"decision": decision})

    try:
        unknown = "f" * 32
        code, hdr, resp = review(unknown, "confirmed")
        assert (code, json.loads(resp)) == (404, {"error": "unknown alert"})
        assert hdr["content-type"] == "application/json"

        assert review(confirmed, "confirmed")[0] == 200
        assert review(dismissed, "dismissed")[0] == 200
        code, hdr, resp = review(confirmed, "dismissed")
        assert (code, json.loads(resp)) == (409, {"error": f"{confirmed} already confirmed"})
        assert hdr["content-type"] == "application/json" and hdr["cache-control"] == "no-store"
        code, _, resp = review(dismissed, "confirmed")
        assert (code, json.loads(resp)) == (409, {"error": f"{dismissed} already dismissed"})

        listed = {it["alert"]["alert_id"]: it for it in json.loads(call("GET", "/api/alerts")[2])}
        assert listed[confirmed]["review"]["decision"] == "confirmed"
        assert listed[dismissed]["review"]["decision"] == "dismissed"
    finally:
        srv.shutdown()
        srv.server_close()
    db = sqlite3.connect(db_path(tmp_path))
    assert db.execute("SELECT alert_id, decision FROM reviews ORDER BY alert_id").fetchall() == [
        (confirmed, "confirmed"),
        (dismissed, "dismissed"),
    ]
