"""An alert whose clip failed is listed as failed, with no clip link and no video on the review page."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir, db_path
from scs.app.store import Store
from scs.app.web import App, make_handler
from scs.contracts import Alert


def test_alert_clip_failed(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    aid = "0" * 31 + "1"
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        a = Alert(
            alert_id=aid, site_id="s", ts_open=100.0, camera_ids=["cam01"], score=0.5, reason_codes=["x"]
        )
        c.execute("INSERT INTO events VALUES (?,?,?,?,?)", ("e0", "cam01", 100.0, "{}", 1.0))
        c.execute(
            "INSERT INTO alerts VALUES (?,?,?,?,?,?)", (aid, "e0", "cam01", 100.0, a.model_dump_json(), 1.0)
        )
        c.execute(
            "INSERT INTO clips (alert_id,camera_id,t0,t1,status,updated) VALUES (?,?,?,?,?,?)",
            (aid, "cam01", 85.0, 110.0, "failed", 1.0),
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
        return int(h.split()[1]), body

    try:
        code, body = get("/api/alerts")
        assert code == 200
        (item,) = json.loads(body)
        assert item["clip"] == {"status": "failed", "clip_start": None, "clip_end": None, "event_ts": 100.0}
        assert item["alert"]["clip_uris"] == []

        code, page = get("/")
        assert code == 200
        assert b"<p>clip failed\xe2\x80\xa6</p>" in page and b"<video" not in page
        assert f"review('{aid}','confirmed')".encode() in page  # still reviewable

        assert get(f"/clips/{aid}.mp4") == (404, b'{"error": "clip not ready"}')
    finally:
        srv.shutdown()
        srv.server_close()
