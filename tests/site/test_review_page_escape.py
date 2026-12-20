"""The review page HTML-escapes stored review reasons, reason codes and camera ids."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from scs.app.roles import clip_dir, db_path
from scs.app.store import Store
from scs.app.web import App, make_handler
from scs.contracts import Alert


def test_review_page_escape(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    aid = "0" * 31 + "1"
    alert = Alert(
        alert_id=aid,
        site_id="s",
        ts_open=1.0,
        camera_ids=['cam<"1">'],
        score=0.5,
        reason_codes=["<script>x</script>"],
    )
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        c.execute("INSERT INTO events VALUES (?,?,?,?,?)", ("e0", "cam01", 1.0, "{}", 1.0))
        c.execute(
            "INSERT INTO alerts VALUES (?,?,?,?,?,?)",
            (aid, "e0", "cam01", 1.0, alert.model_dump_json(), 1.0),
        )
    st._db.close()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def call(method, path, obj=None):
        body = b"" if obj is None else json.dumps(obj).encode()
        head = f"{method} {path} HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(head.encode() + body)
            out = b""
            while d := c.recv(65536):
                out += d
        h, _, resp = out.partition(b"\r\n\r\n")
        return int(h.split()[1]), resp

    reason = "<img src=x onerror=alert(1)> & 'q'"
    try:
        code, page = call("GET", "/")
        assert code == 200
        assert b"&lt;script&gt;x&lt;/script&gt;" in page and b"<script>x</script>" not in page
        assert b"cam&lt;&quot;1&quot;&gt;" in page

        code, resp = call("POST", f"/api/alerts/{aid}/review", {"decision": "confirmed", "reason": reason})
        assert code == 200 and json.loads(resp)["review"]["reason"] == reason  # stored as sent
        code, page = call("GET", "/")
        assert code == 200
        assert b"<b>confirmed</b> &lt;img src=x onerror=alert(1)&gt; &amp;" in page
        assert b"<img" not in page
        code, resp = call("GET", "/api/alerts")
        assert json.loads(resp)[0]["review"]["reason"] == reason  # JSON keeps the raw text
    finally:
        srv.shutdown()
        srv.server_close()
