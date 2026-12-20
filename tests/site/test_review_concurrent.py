"""Concurrent review POSTs on one alert store exactly one review: one created, retries, or 409."""

import json
import socket
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir, db_path
from scs.app.store import Store
from scs.app.web import App, make_handler
from scs.contracts import Alert


def test_review_concurrent(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    same, mixed = [f"{i:032x}" for i in (1, 2)]
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for i, aid in enumerate((same, mixed)):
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
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=10) as c:
            c.sendall(head.encode() + body)
            out = b""
            while d := c.recv(65536):
                out += d
        h, _, resp = out.partition(b"\r\n\r\n")
        return int(h.split()[1]), resp

    def burst(aid, bodies):
        gate = threading.Barrier(len(bodies))

        def one(body):
            gate.wait()
            return call("POST", f"/api/alerts/{aid}/review", body)

        with ThreadPoolExecutor(len(bodies)) as ex:
            return list(ex.map(one, bodies))

    try:
        res = burst(same, [{"decision": "confirmed", "request_id": f"r{k}"} for k in range(8)])
        assert all(code == 200 for code, _ in res)
        replies = [json.loads(r) for _, r in res]
        assert sum(r["created"] for r in replies) == 1
        assert len({json.dumps(r["review"], sort_keys=True) for r in replies}) == 1  # all see one review

        res = burst(mixed, [{"decision": "confirmed" if k % 2 else "dismissed"} for k in range(8)])
        codes = [code for code, _ in res]
        assert set(codes) <= {200, 409}
        winners = [json.loads(r) for code, r in res if code == 200]
        assert sum(w["created"] for w in winners) == 1
        decided = winners[0]["review"]["decision"]
        assert all(w["review"]["decision"] == decided for w in winners)

        listed = {it["alert"]["alert_id"]: it for it in json.loads(call("GET", "/api/alerts")[1])}
        assert listed[same]["review"] == replies[0]["review"]
        assert listed[same]["alert"]["status"] == "confirmed"
        assert listed[mixed]["review"]["decision"] == decided and listed[mixed]["alert"]["status"] == decided
    finally:
        srv.shutdown()
        srv.server_close()
    db = sqlite3.connect(db_path(tmp_path))
    assert db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 2
