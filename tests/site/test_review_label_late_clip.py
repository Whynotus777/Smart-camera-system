"""An alert reviewed before its clip was done gets its label when a later retry finds the clip done."""

import json
import socket
import subprocess
import threading
from http.server import ThreadingHTTPServer

from site_helpers import need_ffmpeg

from scs.app.labels import label_dir
from scs.app.roles import clip_dir, db_path
from scs.app.store import Store
from scs.app.web import App, make_handler
from scs.contracts import Alert, Event


def test_review_label_late_clip(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    aid = "0" * 31 + "1"
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        ev = Event(event_id="e0", type="conceal_candidate", camera_id="cam01", ts=100.0, source="detector")
        a = Alert(
            alert_id=aid,
            site_id="s",
            ts_open=100.0,
            camera_ids=["cam01"],
            score=0.5,
            reason_codes=["x"],
            event_ids=["e0"],
        )
        c.execute("INSERT INTO events VALUES (?,?,?,?,?)", ("e0", "cam01", 100.0, ev.model_dump_json(), 1.0))
        c.execute(
            "INSERT INTO alerts VALUES (?,?,?,?,?,?)", (aid, "e0", "cam01", 100.0, a.model_dump_json(), 1.0)
        )
        c.execute(
            "INSERT INTO clips (alert_id,camera_id,t0,t1,status,updated) VALUES (?,?,?,?,?,?)",
            (aid, "cam01", 85.0, 110.0, "pending", 1.0),
        )
    st._db.close()
    app = App(tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    labels = label_dir(tmp_path / "labels", app.cfg.label_dataset_id)

    def post(decision):
        body = json.dumps({"decision": decision}).encode()
        head = f"POST /api/alerts/{aid}/review HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=10) as c:
            c.sendall(head.encode() + body)
            out = b""
            while d := c.recv(65536):
                out += d
        h, _, resp = out.partition(b"\r\n\r\n")
        return int(h.split()[1]), json.loads(resp)

    label = labels / f"{aid}.json"
    try:
        code, resp = post("confirmed")
        assert code == 200 and resp["created"] is True
        assert not label.exists()  # no finished clip yet, so no label

        path = clip_dir(tmp_path) / f"{aid}.mp4"
        subprocess.run(  # noqa: S603
            [need_ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10", "-t", "1",
             "-pix_fmt", "yuv420p", str(path)],
            check=True,
        )  # fmt: skip
        st = Store(db_path(tmp_path))
        with st.tx() as c:
            c.execute(
                "UPDATE clips SET status='done', path=?, clip_start=85.0, clip_end=110.0 WHERE alert_id=?",
                (str(path), aid),
            )
        st._db.close()
        assert not label.exists()

        code, resp = post("confirmed")  # the client's retry, once the clip exists
        assert code == 200 and resp["created"] is False
        lab = json.loads(label.read_text())
        assert lab["clip_id"] == aid and lab["extra"]["review"]["decision"] == "confirmed"
        assert [(e["event_id"], e["t_start"], e["t_end"]) for e in lab["events"]] == [("e0", 15.0, 15.0)]
    finally:
        srv.shutdown()
        srv.server_close()
