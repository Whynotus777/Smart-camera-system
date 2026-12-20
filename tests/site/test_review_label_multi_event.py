"""A confirmed alert with several events gets one label entry per event, in alert order."""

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


def test_review_label_multi_event(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    aid = "0" * 31 + "1"
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for eid, ts, tid in (("e_b", 104.0, 7), ("e_a", 96.0, 3)):  # stored out of time order
            ev = Event(
                event_id=eid,
                type="conceal_candidate",
                camera_id="cam01",
                ts=ts,
                source="detector",
                track_id=tid,
            )
            c.execute("INSERT INTO events VALUES (?,?,?,?,?)", (eid, "cam01", ts, ev.model_dump_json(), 1.0))
        a = Alert(
            alert_id=aid,
            site_id="s",
            ts_open=100.0,
            camera_ids=["cam01"],
            score=0.5,
            reason_codes=["x"],
            event_ids=["e_b", "e_a"],
        )
        path = clip_dir(tmp_path) / f"{aid}.mp4"
        c.execute(
            "INSERT INTO alerts VALUES (?,?,?,?,?,?)", (aid, "e_b", "cam01", 100.0, a.model_dump_json(), 1.0)
        )
        c.execute(
            "INSERT INTO clips (alert_id,camera_id,t0,t1,status,path,clip_start,clip_end,updated)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (aid, "cam01", 85.0, 110.0, "done", str(path), 85.0, 110.0, 1.0),
        )
    st._db.close()
    subprocess.run(  # noqa: S603
        [need_ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10", "-t", "1",
         "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )  # fmt: skip
    app = App(tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        body = json.dumps({"decision": "confirmed"}).encode()
        head = f"POST /api/alerts/{aid}/review HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=10) as c:
            c.sendall(head.encode() + body)
            out = b""
            while d := c.recv(65536):
                out += d
        assert out.split(b"\r\n")[0].split()[1] == b"200"
    finally:
        srv.shutdown()
        srv.server_close()
    lab = json.loads((label_dir(tmp_path / "labels", app.cfg.label_dataset_id) / f"{aid}.json").read_text())
    assert [(e["event_id"], e["track_id"], e["t_start"], e["t_end"]) for e in lab["events"]] == [
        ("e_b", 7, 19.0, 19.0),
        ("e_a", 3, 11.0, 11.0),
    ]
    assert (lab["fps"], lab["camera_id"], lab["site_id"]) == (10.0, "cam01", "s")
