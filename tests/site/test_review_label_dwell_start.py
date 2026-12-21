"""A confirmed review label starts its event at dwell_start_ts when present, else at the event time."""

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


def test_review_label_dwell_start(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    dwell, plain = [f"{i:032x}" for i in (1, 2)]
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for i, (aid, data) in enumerate(((dwell, {"dwell_start_ts": 92.5}), (plain, {}))):
            ev = Event(
                event_id=f"e{i}",
                type="conceal_candidate",
                camera_id="cam01",
                ts=100.0,
                source="detector",
                data=data,
            )
            a = Alert(
                alert_id=aid,
                site_id="s",
                ts_open=100.0,
                camera_ids=["cam01"],
                score=0.5,
                reason_codes=["x"],
                event_ids=[f"e{i}"],
            )
            path = str(clip_dir(tmp_path) / f"{aid}.mp4")
            c.execute(
                "INSERT INTO events VALUES (?,?,?,?,?)", (f"e{i}", "cam01", 100.0, ev.model_dump_json(), 1.0)
            )
            c.execute(
                "INSERT INTO alerts VALUES (?,?,?,?,?,?)",
                (aid, f"e{i}", "cam01", 100.0, a.model_dump_json(), 1.0),
            )
            c.execute(
                "INSERT INTO clips (alert_id,camera_id,t0,t1,status,path,clip_start,clip_end,updated)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (aid, "cam01", 85.0, 110.0, "done", path, 85.0, 110.0, 1.0),
            )
    st._db.close()
    for aid in (dwell, plain):
        subprocess.run(  # noqa: S603
            [need_ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10", "-t", "1",
             "-pix_fmt", "yuv420p", str(clip_dir(tmp_path) / f"{aid}.mp4")],
            check=True,
        )  # fmt: skip
    app = App(tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def post(aid):
        body = json.dumps({"decision": "confirmed"}).encode()
        head = f"POST /api/alerts/{aid}/review HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=10) as c:
            c.sendall(head.encode() + body)
            out = b""
            while d := c.recv(65536):
                out += d
        return int(out.partition(b"\r\n\r\n")[0].split()[1])

    labels = label_dir(tmp_path / "labels", app.cfg.label_dataset_id)
    try:
        assert post(dwell) == 200 and post(plain) == 200
    finally:
        srv.shutdown()
        srv.server_close()
    got = {
        aid: [
            (e["event_id"], e["t_start"], e["t_end"])
            for e in json.loads((labels / f"{aid}.json").read_text())["events"]
        ]
        for aid in (dwell, plain)
    }
    assert got[dwell] == [("e0", 7.5, 15.0)]  # 92.5 - clip_start 85.0
    assert got[plain] == [("e1", 15.0, 15.0)]  # no dwell start: the event time, 100.0 - 85.0
