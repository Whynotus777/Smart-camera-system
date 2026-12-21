"""Review labels use the configured label_dataset_id for their folder and dataset, and the camera_profile."""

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


def test_review_label_config(tmp_path):
    cfg = {"source": "none.mp4", "label_dataset_id": "store_zero_review", "camera_profile": "cam_1080p"}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    clip_dir(tmp_path).mkdir(parents=True)
    aid = "0" * 31 + "1"
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        ev = Event(event_id="e0", type="conceal_candidate", camera_id="cam01", ts=100.0, source="detector")
        a = Alert(
            alert_id=aid, site_id="s", ts_open=100.0, camera_ids=["cam01"], score=0.5, reason_codes=["x"]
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
    label = label_dir(tmp_path / "labels", "store_zero_review") / f"{aid}.json"
    assert label.exists(), "label not written under the configured dataset id"
    assert not label_dir(tmp_path / "labels", "scs_review").exists()  # not the default dataset folder
    lab = json.loads(label.read_text())
    assert (lab["dataset"], lab["camera_profile"], lab["video"]) == (
        "store_zero_review",
        "cam_1080p",
        str(path),
    )
