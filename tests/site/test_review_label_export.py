"""A review POST exports the alert's label when its clip is done: events if confirmed, none if dismissed."""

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


def test_review_label_export(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    confirmed, dismissed, noclip = [f"{i:032x}" for i in (1, 2, 3)]
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for i, aid in enumerate((confirmed, dismissed, noclip)):
            ev = Event(
                event_id=f"e{i}", type="conceal_candidate", camera_id="cam01", ts=100.0, source="detector"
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
            c.execute(
                "INSERT INTO events VALUES (?,?,?,?,?)", (f"e{i}", "cam01", 100.0, ev.model_dump_json(), 1.0)
            )
            c.execute(
                "INSERT INTO alerts VALUES (?,?,?,?,?,?)",
                (aid, f"e{i}", "cam01", 100.0, a.model_dump_json(), 1.0),
            )
            if aid != noclip:
                path = str(clip_dir(tmp_path) / f"{aid}.mp4")
                c.execute(
                    "INSERT INTO clips (alert_id,camera_id,t0,t1,status,path,clip_start,clip_end,updated)"
                    " VALUES (?,?,?,?,?,?,?,?,?)",
                    (aid, "cam01", 85.0, 110.0, "done", path, 85.0, 110.0, 1.0),
                )
    st._db.close()
    for aid in (confirmed, dismissed):
        subprocess.run(  # noqa: S603
            [need_ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10", "-t", "1",
             "-pix_fmt", "yuv420p", str(clip_dir(tmp_path) / f"{aid}.mp4")],
            check=True,
        )  # fmt: skip
    app = App(tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def post(aid, obj):
        body = json.dumps(obj).encode()
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=10) as c:
            head = f"POST /api/alerts/{aid}/review HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
            c.sendall(head.encode())
            c.sendall(body)
            out = b""
            while d := c.recv(65536):
                out += d
        h, _, resp = out.partition(b"\r\n\r\n")
        return int(h.split()[1]), json.loads(resp)

    labels = label_dir(tmp_path / "labels", app.cfg.label_dataset_id)

    def label(aid):
        p = labels / f"{aid}.json"
        return json.loads(p.read_text()) if p.exists() else None

    try:
        assert label(confirmed) is None
        code, resp = post(confirmed, {"decision": "confirmed", "reason": "seen", "request_id": "q1"})
        assert code == 200 and resp["created"] is True
        lab = label(confirmed)
        assert lab["clip_id"] == confirmed and lab["label_source"] == "human"
        assert [(e["event_id"], e["type"], e["t_start"], e["t_end"]) for e in lab["events"]] == [
            ("e0", "conceal_candidate", 15.0, 15.0)
        ]
        rev = lab["extra"]["review"]
        assert (rev["decision"], rev["reason"], rev["request_id"]) == ("confirmed", "seen", "q1")
        assert (lab["t0"], lab["duration_s"]) == (85.0, 25.0)

        code, _ = post(dismissed, {"decision": "dismissed", "request_id": "q2"})
        assert code == 200
        lab = label(dismissed)
        assert lab["events"] == [] and lab["extra"]["review"]["decision"] == "dismissed"

        code, _ = post(noclip, {"decision": "confirmed"})
        assert code == 200 and label(noclip) is None  # no finished clip, so no label yet

        before = (labels / f"{confirmed}.json").read_bytes()
        code, resp = post(confirmed, {"decision": "confirmed", "reason": "other", "request_id": "q9"})
        assert code == 200 and resp["created"] is False
        assert post(confirmed, {"decision": "dismissed"})[0] == 409
        assert (labels / f"{confirmed}.json").read_bytes() == before  # a retry or conflict never rewrites it
    finally:
        srv.shutdown()
        srv.server_close()
