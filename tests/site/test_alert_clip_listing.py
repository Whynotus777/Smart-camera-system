"""GET /api/alerts and the page report each alert clip state: done (clip_uris, video), pending, missing."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir, db_path
from scs.app.store import Store
from scs.app.web import App, make_handler
from scs.contracts import Alert


def test_alert_clip_listing(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    done, pending, missing = [f"{i:032x}" for i in (1, 2, 3)]
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for i, aid in enumerate((done, pending, missing)):
            a = Alert(
                alert_id=aid, site_id="s", ts_open=100.0, camera_ids=["cam01"], score=0.5, reason_codes=["x"]
            )
            c.execute("INSERT INTO events VALUES (?,?,?,?,?)", (f"e{i}", "cam01", 100.0, "{}", 1.0))
            c.execute(
                "INSERT INTO alerts VALUES (?,?,?,?,?,?)",
                (aid, f"e{i}", "cam01", 100.0, a.model_dump_json(), 1.0),
            )
        path = str(clip_dir(tmp_path) / f"{done}.mp4")
        c.execute(
            "INSERT INTO clips (alert_id,camera_id,t0,t1,status,path,clip_start,clip_end,updated)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (done, "cam01", 85.0, 110.0, "done", path, 85.0, 110.0, 1.0),
        )
        c.execute(
            "INSERT INTO clips (alert_id,camera_id,t0,t1,status,updated) VALUES (?,?,?,?,?,?)",
            (pending, "cam01", 85.0, 110.0, "pending", 1.0),
        )
    st._db.close()
    (clip_dir(tmp_path) / f"{done}.mp4").write_bytes(b"x" * 10)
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
        items = {it["alert"]["alert_id"]: it for it in json.loads(get("/api/alerts"))}
        assert items[done]["clip"] == {
            "status": "done",
            "clip_start": 85.0,
            "clip_end": 110.0,
            "event_ts": 100.0,
        }
        assert items[done]["alert"]["clip_uris"] == [f"/clips/{done}.mp4"]
        assert items[pending]["clip"] == {
            "status": "pending",
            "clip_start": None,
            "clip_end": None,
            "event_ts": 100.0,
        }
        assert items[pending]["alert"]["clip_uris"] == []
        assert items[missing]["clip"] is None and items[missing]["alert"]["clip_uris"] == []

        page = get("/").decode()
        cards = {
            aid: sec for sec in page.split("<section>")[1:] for aid in (done, pending, missing) if aid in sec
        }
        assert (
            f'<video controls preload="metadata" width="480" src="/clips/{done}.mp4"></video>' in cards[done]
        )
        assert "pre-roll 15.0s · post-roll 10.0s" in cards[done]
        assert "<p>clip pending…</p>" in cards[pending] and "<video" not in cards[pending]
        assert "<p>clip missing…</p>" in cards[missing] and "<video" not in cards[missing]
    finally:
        srv.shutdown()
        srv.server_close()
