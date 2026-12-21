"""Review-server startup writes labels missing after a crash between a committed review and its export."""

import json
import socket
import subprocess
import threading
import time

from site_helpers import need_ffmpeg

from scs.app.labels import export_labels, label_dir
from scs.app.roles import clip_dir, db_path
from scs.app.store import Store
from scs.app.web import App, run_web
from scs.contracts import Alert, Event


def test_review_label_startup_repair(tmp_path):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4", "port": port}))
    clip_dir(tmp_path).mkdir(parents=True)
    lost, kept = [f"{i:032x}" for i in (1, 2)]
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for i, aid in enumerate((lost, kept)):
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
        # both reviews committed, but the process died before exporting the first one's label
        for aid in (lost, kept):
            c.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?)", (aid, "confirmed", "seen", None, "q", 1.0))
    st._db.close()
    for aid in (lost, kept):
        subprocess.run(  # noqa: S603
            [need_ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10", "-t", "1",
             "-pix_fmt", "yuv420p", str(clip_dir(tmp_path) / f"{aid}.mp4")],
            check=True,
        )  # fmt: skip
    cfg = App(tmp_path).cfg
    labels = label_dir(tmp_path / "labels", cfg.label_dataset_id)
    st = Store(db_path(tmp_path))
    export_labels(st, tmp_path / "labels", cfg.label_dataset_id, cfg.camera_profile, only=kept)
    st._db.close()
    assert not (labels / f"{lost}.json").exists() and (labels / f"{kept}.json").exists()
    kept_bytes = (labels / f"{kept}.json").read_bytes()
    kept_mtime = (labels / f"{kept}.json").stat().st_mtime_ns

    threading.Thread(target=run_web, args=(tmp_path,), daemon=True).start()
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            break
        except OSError:
            time.sleep(0.1)
    repaired = labels / f"{lost}.json"
    assert repaired.exists(), "startup did not export the missing label"
    lab = json.loads(repaired.read_text())
    assert lab["clip_id"] == lost and lab["extra"]["review"]["decision"] == "confirmed"
    assert [e["event_id"] for e in lab["events"]] == ["e0"]
    assert (labels / f"{kept}.json").read_bytes() == kept_bytes
    assert (labels / f"{kept}.json").stat().st_mtime_ns == kept_mtime  # existing labels are not rewritten
