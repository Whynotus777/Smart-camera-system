"""A label extra.review carries the stored reviewer, reason, request_id, review time and reason codes."""

import json
import socket
import sqlite3
import subprocess
import threading
from http.server import ThreadingHTTPServer

from site_helpers import need_ffmpeg

from scs.app.labels import label_dir
from scs.app.roles import clip_dir, db_path
from scs.app.store import Store
from scs.app.web import App, make_handler
from scs.contracts import Alert, Event


def test_review_label_review_fields(tmp_path):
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
            reason_codes=["dwell", "conceal"],
            event_ids=["e0"],
        )
        path = clip_dir(tmp_path) / f"{aid}.mp4"
        c.execute("INSERT INTO events VALUES (?,?,?,?,?)", ("e0", "cam01", 100.0, ev.model_dump_json(), 1.0))
        c.execute(
            "INSERT INTO alerts VALUES (?,?,?,?,?,?)", (aid, "e0", "cam01", 100.0, a.model_dump_json(), 1.0)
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
        body = json.dumps(
            {"decision": "dismissed", "reason": "staff", "reviewer": "alice", "request_id": "q1"}
        ).encode()
        head = f"POST /api/alerts/{aid}/review HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=10) as c:
            c.sendall(head.encode() + body)
            out = b""
            while d := c.recv(65536):
                out += d
        h, _, resp = out.partition(b"\r\n\r\n")
        assert h.split()[1] == b"200"
        stored = json.loads(resp)["review"]
    finally:
        srv.shutdown()
        srv.server_close()
    db = sqlite3.connect(db_path(tmp_path))
    assert db.execute("SELECT ts FROM reviews WHERE alert_id=?", (aid,)).fetchone()[0] == stored["ts"]
    lab = json.loads((label_dir(tmp_path / "labels", app.cfg.label_dataset_id) / f"{aid}.json").read_text())
    rev = lab["extra"]["review"]
    assert (rev["alert_id"], rev["decision"]) == (aid, "dismissed")
    assert (rev["reason"], rev["reviewer"], rev["request_id"]) == ("staff", "alice", "q1")
    assert rev["reviewed_ts"] == stored["ts"]
    assert rev["reason_codes"] == ["dwell", "conceal"]
    assert isinstance(rev["contracts_version"], str) and rev["contracts_version"]
    assert lab["events"] == []
