"""Stored reviews are recalled by GET /api/alerts and the page; retries and conflicts leave them unchanged."""

import json
import socket
import sqlite3
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir, db_path
from scs.app.store import Store
from scs.app.web import App, make_handler
from scs.contracts import Alert


def test_review_recall_listing(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    ids = [f"{i:032x}" for i in (1, 2)]
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for i, aid in enumerate(ids):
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
        return int(h.split()[1]), resp

    def listed():
        code, resp = call("GET", "/api/alerts")
        assert code == 200
        return {it["alert"]["alert_id"]: it for it in json.loads(resp)}

    a1, a2 = ids
    try:
        assert all(it["review"] is None for it in listed().values())
        first = {"decision": "confirmed", "reason": "seen", "reviewer": "alice", "request_id": "q1"}
        code, resp = call("POST", f"/api/alerts/{a1}/review", first)
        assert code == 200 and json.loads(resp)["created"] is True
        stored = json.loads(resp)["review"]

        item = listed()[a1]
        assert item["review"] == stored
        assert (stored["reason"], stored["reviewer"], stored["request_id"]) == ("seen", "alice", "q1")
        assert item["alert"]["status"] == "confirmed"
        assert listed()[a2]["review"] is None
        code, page = call("GET", "/")
        assert code == 200 and b"<b>confirmed</b> seen" in page

        retry = {"decision": "confirmed", "reason": "other", "reviewer": "bob", "request_id": "q2"}
        code, resp = call("POST", f"/api/alerts/{a1}/review", retry)
        assert code == 200 and json.loads(resp) == {"review": stored, "created": False}
        code, resp = call("POST", f"/api/alerts/{a1}/review", {"decision": "dismissed"})
        assert code == 409
        assert listed()[a1]["review"] == stored and listed()[a1]["alert"]["status"] == "confirmed"

        code, resp = call("POST", f"/api/alerts/{a2}/review", {"decision": "dismissed", "request_id": "q3"})
        assert code == 200
        assert listed()[a2]["review"]["decision"] == "dismissed"
        assert listed()[a2]["alert"]["status"] == "dismissed"
    finally:
        srv.shutdown()
        srv.server_close()
    db = sqlite3.connect(db_path(tmp_path))
    assert db.execute("SELECT alert_id, decision, reason FROM reviews ORDER BY alert_id").fetchall() == [
        (a1, "confirmed", "seen"),
        (a2, "dismissed", None),
    ]
