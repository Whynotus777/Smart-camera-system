"""A review without a request_id (absent, null or empty) is stored with a generated UUID, kept on retry."""

import json
import socket
import sqlite3
import threading
import uuid
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir, db_path
from scs.app.store import Store
from scs.app.web import App, make_handler
from scs.contracts import Alert


def test_review_generated_request_id(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    ids = [f"{i:032x}" for i in (1, 2, 3, 4)]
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

    bodies = [{"decision": "confirmed"}, {"decision": "confirmed", "request_id": None}]
    bodies += [{"decision": "dismissed", "request_id": ""}, {"decision": "confirmed", "request_id": "mine"}]
    stored = {}
    try:
        for aid, body in zip(ids, bodies, strict=True):
            code, resp = call("POST", f"/api/alerts/{aid}/review", body)
            assert code == 200 and json.loads(resp)["created"] is True
            stored[aid] = json.loads(resp)["review"]
        generated = [stored[aid]["request_id"] for aid in ids[:3]]
        for rid in generated:
            assert isinstance(rid, str) and str(uuid.UUID(rid)) == rid, rid
        assert len(set(generated)) == 3
        assert stored[ids[3]]["request_id"] == "mine"

        for aid in ids[:3]:  # a retry keeps the generated id instead of making a new one
            code, resp = call("POST", f"/api/alerts/{aid}/review", {"decision": stored[aid]["decision"]})
            assert code == 200 and json.loads(resp) == {"review": stored[aid], "created": False}
        got = listed()
        assert all(got[aid]["review"] == stored[aid] for aid in ids)
    finally:
        srv.shutdown()
        srv.server_close()
    db = sqlite3.connect(db_path(tmp_path))
    rows = dict(db.execute("SELECT alert_id, request_id FROM reviews").fetchall())
    assert rows == {aid: stored[aid]["request_id"] for aid in ids}
