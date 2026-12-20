"""GET /api/alerts and the review page list alerts oldest first by alert time, whatever the insert order."""

import json
import re
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir, db_path
from scs.app.store import Store
from scs.app.web import App, make_handler
from scs.contracts import Alert


def test_alert_listing_order(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    rows = [(3, 30.0), (1, 10.0), (2, 20.0)]  # inserted out of time order
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for i, ts in rows:
            aid = f"{i:032x}"
            a = Alert(
                alert_id=aid, site_id="s", ts_open=ts, camera_ids=["cam01"], score=0.5, reason_codes=["x"]
            )
            c.execute("INSERT INTO events VALUES (?,?,?,?,?)", (f"e{i}", "cam01", ts, "{}", 1.0))
            c.execute(
                "INSERT INTO alerts VALUES (?,?,?,?,?,?)",
                (aid, f"e{i}", "cam01", ts, a.model_dump_json(), 1.0),
            )
    st._db.close()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def get(path):
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(f"GET {path} HTTP/1.0\r\n\r\n".encode())
            out = b""
            while d := c.recv(65536):
                out += d
        h, _, body = out.partition(b"\r\n\r\n")
        assert h.split()[1] == b"200"
        return body

    try:
        listed = json.loads(get("/api/alerts"))
        assert [(it["alert"]["alert_id"][-1], it["alert"]["ts_open"]) for it in listed] == [
            ("1", 10.0),
            ("2", 20.0),
            ("3", 30.0),
        ]
        page = get("/").decode()
        assert [m[-1] for m in re.findall(r"<code>([0-9a-f]{32})</code>", page)] == ["1", "2", "3"]
    finally:
        srv.shutdown()
        srv.server_close()
