"""Remaining default-ignorable characters in reviewer or request_id answer 400 and store nothing."""

import json
import socket
import sqlite3
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir, db_path
from scs.app.store import Store
from scs.app.web import App, make_handler
from scs.contracts import Alert


def test_review_post_remaining_ignorables(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    ids = [f"{i:032x}" for i in range(1, 9)]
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

    def send(aid, obj):
        body = json.dumps(obj).encode()
        head = f"POST /api/alerts/{aid}/review HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(head.encode() + body)
            out = b""
            while d := c.recv(65536):
                out += d
        return int(out.split()[1])

    try:
        bad = [
            {"reviewer": "a" + chr(0x1BCA0) + "b"},
            {"request_id": "r" + chr(0x1BCA3)},
            {"reviewer": "a" + chr(0xE0080) + "b"},
            {"request_id": "r" + chr(0xE00FF)},
            {"reviewer": "a" + chr(0xE01F0)},
            {"request_id": "r" + chr(0xE0FFF)},
        ]
        for aid, extra in zip(ids, bad, strict=False):
            assert send(aid, {"decision": "confirmed"} | extra) == 400, extra
        db = sqlite3.connect(db_path(tmp_path))
        assert db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 0
        assert send(ids[6], {"decision": "confirmed", "reason": "a" + chr(0x1BCA0)}) == 200
        assert send(ids[7], {"decision": "confirmed", "reviewer": "José"}) == 200
    finally:
        srv.shutdown()
        srv.server_close()
