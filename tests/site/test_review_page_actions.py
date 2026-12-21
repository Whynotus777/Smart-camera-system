"""The review page offers Confirm and Dismiss only for unreviewed alerts, and says so when there are none."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir, db_path
from scs.app.store import Store
from scs.app.web import App, make_handler
from scs.contracts import Alert


def start(tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def call(srv, method, path, obj=None):
    body = b"" if obj is None else json.dumps(obj).encode()
    head = f"{method} {path} HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
    with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
        c.sendall(head.encode() + body)
        out = b""
        while d := c.recv(65536):
            out += d
    h, _, resp = out.partition(b"\r\n\r\n")
    return int(h.split()[1]), resp


def test_review_page_empty(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    Store(db_path(tmp_path))._db.close()
    srv = start(tmp_path)
    try:
        code, page = call(srv, "GET", "/")
        assert code == 200 and b"No alerts yet. This page refreshes itself." in page
        assert b"<section>" not in page and b"Confirm</button>" not in page
        assert call(srv, "GET", "/api/alerts") == (200, b"[]")
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_page_actions(tmp_path):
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
    srv = start(tmp_path)
    a1, a2 = ids

    def card(page, aid):
        return next(sec for sec in page.decode().split("<section>")[1:] if aid in sec)

    try:
        page = call(srv, "GET", "/")[1]
        for aid in ids:
            c = card(page, aid)
            assert f"review('{aid}','confirmed')" in c and f"review('{aid}','dismissed')" in c
            assert f'id="r-{aid}"' in c and "status pending_review" in c

        code, _ = call(srv, "POST", f"/api/alerts/{a1}/review", {"decision": "dismissed", "reason": "staff"})
        assert code == 200
        page = call(srv, "GET", "/")[1]
        c1 = card(page, a1)
        assert "<b>dismissed</b> staff" in c1 and "<button" not in c1 and f'id="r-{a1}"' not in c1
        assert "status dismissed" in c1
        c2 = card(page, a2)  # the other alert is still open for review
        assert f"review('{a2}','confirmed')" in c2 and "<b>" not in c2
    finally:
        srv.shutdown()
        srv.server_close()
