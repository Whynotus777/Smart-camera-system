"""Tests that the review web server rejects a review POST whose Content-Length is negative or non-numeric
(400) or over 64 KiB (413) with a JSON error before reading the body, while a normal review POST still
reaches the store (404 unknown alert for an id that was never raised)."""

import json
import socket
import threading
from http.server import ThreadingHTTPServer

from test_api_json_errors import WANT

from scs.app.roles import clip_dir
from scs.app.web import MAX_REVIEW_BODY, App, make_handler

PATH = "/api/alerts/" + "a" * 32 + "/review"
BODY = b'{"decision": "confirmed"}'


def post(port, length, body=BODY):
    head = f"POST {PATH} HTTP/1.0\r\n" + (f"Content-Length: {length}\r\n" if length is not None else "")
    with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
        c.sendall(head.encode() + b"\r\n" + body)
        c.shutdown(socket.SHUT_WR)
        out = b""
        while d := c.recv(65536):
            out += d
    head, _, body = out.partition(b"\r\n\r\n")
    lines = head.decode().split("\r\n")
    headers = dict(line.split(": ", 1) for line in lines[1:])
    return int(lines[0].split()[1]), headers, body


def test_review_post_body_limit(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_port
    try:
        code, _, body = post(port, str(len(BODY)))
        assert (code, json.loads(body)) == (404, {"error": "unknown alert"})
        code, _, body = post(port, None)  # no Content-Length: the body is not read, as before
        assert code == 400 and "decision" in json.loads(body)["error"]
        for length in ("-1", "abc", "", "1e3", "+5"):
            code, h, body = post(port, length)
            assert (code, json.loads(body)) == (400, {"error": "invalid Content-Length"}), length
            assert h["Content-Type"] == "application/json" and h["Cache-Control"] == "no-store"
            assert (h["X-Content-Type-Options"], h["X-Frame-Options"], h["Referrer-Policy"]) == WANT
        for length in (str(MAX_REVIEW_BODY + 1), "99999999999"):
            code, h, body = post(port, length)  # body never sent in full: answered from the header alone
            assert code == 413 and "error" in json.loads(body), length
            assert h["Content-Type"] == "application/json" and h["Cache-Control"] == "no-store"
        big = b'{"decision": "confirmed", "reason": "' + b"x" * (MAX_REVIEW_BODY - 40) + b'"}'
        assert post(port, str(len(big)), big)[0] == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_post_incomplete_body(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        for sent in (BODY, BODY[:5], b""):
            code, h, body = post(srv.server_port, str(len(BODY) + 10), sent)
            assert (code, json.loads(body)) == (400, {"error": "incomplete body"}), sent
            assert h["Content-Type"] == "application/json" and h["Cache-Control"] == "no-store"
            assert (h["X-Content-Type-Options"], h["X-Frame-Options"], h["Referrer-Policy"]) == WANT
        assert post(srv.server_port, str(len(BODY)), BODY)[0] == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_post_non_object_body(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        for sent in (b'["confirmed"]', b'"confirmed"', b"5", b"null", b"true"):
            code, h, body = post(srv.server_port, str(len(sent)), sent)
            assert code == 400 and "decision" in json.loads(body)["error"], sent
            assert h["Content-Type"] == "application/json" and h["Cache-Control"] == "no-store"
            assert (h["X-Content-Type-Options"], h["X-Frame-Options"], h["Referrer-Policy"]) == WANT
        assert post(srv.server_port, str(len(BODY)), BODY)[0] == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_post_non_string_fields(tmp_path):
    import sqlite3

    from scs.app.roles import db_path
    from scs.app.store import Store
    from scs.contracts import Alert

    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    ids = [f"{i:032x}" for i in range(1, 12)]
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for i, aid in enumerate(ids):
            a = Alert(
                alert_id=aid, site_id="s", ts_open=1.0, camera_ids=["cam01"], score=0.5, reason_codes=["x"]
            )
            c.execute("INSERT INTO events VALUES (?,?,?,?,?)", (f"e{i}", "cam01", 1.0, "{}", 1.0))
            c.execute(
                "INSERT INTO alerts VALUES (?,?,?,?,?,?)",
                (aid, f"e{i}", "cam01", 1.0, a.model_dump_json(), 1.0),
            )
    st._db.close()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def send(aid, extra):
        body = json.dumps({"decision": "confirmed"} | extra).encode()
        head = f"POST /api/alerts/{aid}/review HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(head.encode() + body)
            out = b""
            while d := c.recv(65536):
                out += d
        head, _, resp = out.partition(b"\r\n\r\n")
        return int(head.split()[1]), resp

    bad = [
        {"reason": 5},
        {"reason": ["a"]},
        {"reason": {"a": 1}},
        {"reason": True},
        {"reviewer": 7},
        {"reviewer": ["x"]},
        {"request_id": 9},
        {"request_id": ["r"]},
        {"request_id": {"r": 1}},
    ]
    try:
        for aid, extra in zip(ids, bad, strict=False):
            code, resp = send(aid, extra)
            assert code == 400 and "decision" in json.loads(resp)["error"], extra
        db = sqlite3.connect(db_path(tmp_path))
        assert db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 0
        code, resp = send(ids[9], {"reason": "ok", "reviewer": "web", "request_id": "r1"})
        assert code == 200 and json.loads(resp)["review"]["request_id"] == "r1"
        assert send(ids[10], {"reason": None, "reviewer": None, "request_id": None})[0] == 200
        assert db.execute(
            "SELECT reason, reviewer, request_id FROM reviews ORDER BY alert_id"
        ).fetchall() == [
            ("ok", "web", "r1"),
            (
                None,
                None,
                db.execute("SELECT request_id FROM reviews WHERE alert_id=?", (ids[10],)).fetchone()[0],
            ),
        ]
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_post_duplicate_content_length(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    n = len(BODY)

    def send(lengths):
        head = f"POST {PATH} HTTP/1.0\r\n" + "".join(f"Content-Length: {v}\r\n" for v in lengths)
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(head.encode() + b"\r\n" + BODY)
            out = b""
            while d := c.recv(65536):
                out += d
        head, _, resp = out.partition(b"\r\n\r\n")
        return int(head.split()[1]), head, resp

    try:
        for lengths in ([n, 3], [3, n], [n, n + 1, n]):
            code, head, resp = send(lengths)
            assert (code, json.loads(resp)) == (400, {"error": "conflicting Content-Length"}), lengths
            assert b"Content-Type: application/json" in head and b"Cache-Control: no-store" in head
        assert send([n, n])[0] == 404  # identical duplicates agree, handled as before
        assert send([n])[0] == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_post_transfer_encoding_rejected(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    n = len(BODY)
    chunked = hex(n)[2:].encode() + b"\r\n" + BODY + b"\r\n0\r\n\r\n"

    def send(extra, body):
        head = f"POST {PATH} HTTP/1.1\r\n" + extra
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(head.encode() + b"\r\n" + body)
            out = b""
            while d := c.recv(65536):
                out += d
        head, _, resp = out.partition(b"\r\n\r\n")
        return int(head.split()[1]), head, resp

    try:
        cases = [
            (f"Transfer-Encoding: chunked\r\nContent-Length: {n}\r\n", BODY),
            (f"Transfer-Encoding: chunked\r\nContent-Length: {n}\r\n", chunked),
            ("Transfer-Encoding: chunked\r\n", chunked),
            ("Transfer-Encoding: chunked\r\nContent-Length: 4\r\n", b"0\r\n\r\n" + BODY),
        ]
        for extra, body in cases:
            code, head, resp = send(extra, body)
            assert (code, json.loads(resp)) == (400, {"error": "Transfer-Encoding not supported"}), extra
            assert b"Content-Type: application/json" in head and b"Cache-Control: no-store" in head
        assert send(f"Content-Length: {n}\r\n", BODY)[0] == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_post_duplicate_json_keys(tmp_path):
    from scs.app.roles import db_path
    from scs.app.store import Store
    from scs.contracts import Alert

    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    ids = [f"{i:032x}" for i in range(1, 6)]
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for i, aid in enumerate(ids):
            a = Alert(
                alert_id=aid, site_id="s", ts_open=1.0, camera_ids=["cam01"], score=0.5, reason_codes=["x"]
            )
            c.execute("INSERT INTO events VALUES (?,?,?,?,?)", (f"e{i}", "cam01", 1.0, "{}", 1.0))
            c.execute(
                "INSERT INTO alerts VALUES (?,?,?,?,?,?)",
                (aid, f"e{i}", "cam01", 1.0, a.model_dump_json(), 1.0),
            )
    st._db.close()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def send(aid, body):
        head = f"POST /api/alerts/{aid}/review HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(head.encode() + body)
            out = b""
            while d := c.recv(65536):
                out += d
        head, _, resp = out.partition(b"\r\n\r\n")
        return int(head.split()[1]), head, resp

    try:
        dups = [
            b'{"decision": "dismissed", "decision": "confirmed"}',
            b'{"decision": "dismissed", "\\u0064ecision": "confirmed"}',
            b'{"decision": "confirmed", "reason": "a", "reason": "b"}',
        ]
        for aid, body in zip(ids, dups, strict=False):
            code, head, resp = send(aid, body)
            assert code == 400 and "decision" in json.loads(resp)["error"], body
            assert b"Content-Type: application/json" in head and b"Cache-Control: no-store" in head
        import sqlite3

        db = sqlite3.connect(db_path(tmp_path))
        assert db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 0
        ok = b'{"decision": "confirmed", "reason": "staff", "reviewer": "web", "request_id": "r1"}'
        assert send(ids[3], ok)[0] == 200
        assert db.execute("SELECT decision, reason FROM reviews").fetchall() == [("confirmed", "staff")]
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_post_lone_surrogate_rejected(tmp_path):
    import sqlite3

    from scs.app.roles import db_path
    from scs.app.store import Store
    from scs.contracts import Alert

    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    ids = [f"{i:032x}" for i in range(1, 6)]
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for i, aid in enumerate(ids):
            a = Alert(
                alert_id=aid, site_id="s", ts_open=1.0, camera_ids=["cam01"], score=0.5, reason_codes=["x"]
            )
            c.execute("INSERT INTO events VALUES (?,?,?,?,?)", (f"e{i}", "cam01", 1.0, "{}", 1.0))
            c.execute(
                "INSERT INTO alerts VALUES (?,?,?,?,?,?)",
                (aid, f"e{i}", "cam01", 1.0, a.model_dump_json(), 1.0),
            )
    st._db.close()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def send(aid, body):
        head = f"POST /api/alerts/{aid}/review HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(head.encode() + body)
            out = b""
            while d := c.recv(65536):
                out += d
        head, _, resp = out.partition(b"\r\n\r\n")
        return int(head.split()[1]), head, resp

    try:
        bad = [
            b'{"decision": "confirmed", "reason": "\\ud800"}',
            b'{"decision": "confirmed", "reviewer": "\\udfff"}',
            b'{"decision": "confirmed", "request_id": "\\ud800"}',
        ]
        for aid, body in zip(ids, bad, strict=False):
            code, head, resp = send(aid, body)
            assert code == 400 and "decision" in json.loads(resp)["error"], body
            assert b"Content-Type: application/json" in head and b"Cache-Control: no-store" in head
        db = sqlite3.connect(db_path(tmp_path))
        assert db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 0
        code, _, resp = send(ids[3], b'{"decision": "confirmed", "reason": "\\ud83d\\ude00"}')
        assert code == 200 and json.loads(resp)["review"]["reason"] == "\U0001f600"
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_post_control_characters_rejected(tmp_path):
    import sqlite3

    from scs.app.roles import db_path
    from scs.app.store import Store
    from scs.contracts import Alert

    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    ids = [f"{i:032x}" for i in range(1, 9)]
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for i, aid in enumerate(ids):
            a = Alert(
                alert_id=aid, site_id="s", ts_open=1.0, camera_ids=["cam01"], score=0.5, reason_codes=["x"]
            )
            c.execute("INSERT INTO events VALUES (?,?,?,?,?)", (f"e{i}", "cam01", 1.0, "{}", 1.0))
            c.execute(
                "INSERT INTO alerts VALUES (?,?,?,?,?,?)",
                (aid, f"e{i}", "cam01", 1.0, a.model_dump_json(), 1.0),
            )
    st._db.close()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def send(aid, obj):
        body = json.dumps(obj).encode()
        head = f"POST /api/alerts/{aid}/review HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(head.encode() + body)
            out = b""
            while d := c.recv(65536):
                out += d
        head, _, resp = out.partition(b"\r\n\r\n")
        return int(head.split()[1]), head, resp

    try:
        bad = [
            {"reason": "a\u0000b"},
            {"reason": "\u001b[31m"},
            {"reason": "a\u007fb"},
            {"reviewer": "r\u0007"},
            {"request_id": "q\u0000"},
            {"reviewer": "a\u000bb"},
        ]
        for aid, extra in zip(ids, bad, strict=False):
            code, head, resp = send(aid, {"decision": "confirmed"} | extra)
            assert code == 400 and "decision" in json.loads(resp)["error"], extra
            assert b"Content-Type: application/json" in head and b"Cache-Control: no-store" in head
        db = sqlite3.connect(db_path(tmp_path))
        assert db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 0
        ok = {"decision": "dismissed", "reason": "line1\nline2\tend\r\n", "reviewer": "web"}
        assert send(ids[6], ok)[0] == 200
        assert db.execute("SELECT reason FROM reviews").fetchall() == [("line1\nline2\tend\r\n",)]
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_post_bidi_controls_rejected(tmp_path):
    import sqlite3

    from scs.app.roles import db_path
    from scs.app.store import Store
    from scs.contracts import Alert

    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    ids = [f"{i:032x}" for i in range(1, 12)]
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for i, aid in enumerate(ids):
            a = Alert(
                alert_id=aid, site_id="s", ts_open=1.0, camera_ids=["cam01"], score=0.5, reason_codes=["x"]
            )
            c.execute("INSERT INTO events VALUES (?,?,?,?,?)", (f"e{i}", "cam01", 1.0, "{}", 1.0))
            c.execute(
                "INSERT INTO alerts VALUES (?,?,?,?,?,?)",
                (aid, f"e{i}", "cam01", 1.0, a.model_dump_json(), 1.0),
            )
    st._db.close()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def send(aid, obj):
        body = json.dumps(obj).encode()
        head = f"POST /api/alerts/{aid}/review HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(head.encode() + body)
            out = b""
            while d := c.recv(65536):
                out += d
        head, _, resp = out.partition(b"\r\n\r\n")
        return int(head.split()[1]), head, resp

    try:
        bad = [{"reason": "ok" + chr(c) + "x"} for c in range(0x202A, 0x202F)]
        bad += [{"reviewer": chr(c) + "web"} for c in range(0x2066, 0x206A)]
        bad += [{"request_id": "r\u202e1"}]
        for aid, extra in zip(ids, bad, strict=False):
            code, head, resp = send(aid, {"decision": "confirmed"} | extra)
            assert code == 400 and "decision" in json.loads(resp)["error"], extra
            assert b"Content-Type: application/json" in head and b"Cache-Control: no-store" in head
        db = sqlite3.connect(db_path(tmp_path))
        assert db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 0
        ok = {
            "decision": "dismissed",
            "reason": "\u0633\u0628\u0628 \u0645\u0648\u0638\u0641",
            "reviewer": "Jos\u00e9",
        }
        assert send(ids[10], ok)[0] == 200
        assert db.execute("SELECT reason, reviewer FROM reviews").fetchall() == [
            ("\u0633\u0628\u0628 \u0645\u0648\u0638\u0641", "Jos\u00e9")
        ]
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_post_invisible_chars_in_reviewer_and_request_id(tmp_path):
    import sqlite3

    from scs.app.roles import db_path
    from scs.app.store import Store
    from scs.contracts import Alert

    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    ids = [f"{i:032x}" for i in range(1, 30)]
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for i, aid in enumerate(ids):
            a = Alert(
                alert_id=aid, site_id="s", ts_open=1.0, camera_ids=["cam01"], score=0.5, reason_codes=["x"]
            )
            c.execute("INSERT INTO events VALUES (?,?,?,?,?)", (f"e{i}", "cam01", 1.0, "{}", 1.0))
            c.execute(
                "INSERT INTO alerts VALUES (?,?,?,?,?,?)",
                (aid, f"e{i}", "cam01", 1.0, a.model_dump_json(), 1.0),
            )
    st._db.close()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def send(aid, obj):
        body = json.dumps(obj).encode()
        head = f"POST /api/alerts/{aid}/review HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(head.encode() + body)
            out = b""
            while d := c.recv(65536):
                out += d
        head, _, resp = out.partition(b"\r\n\r\n")
        return int(head.split()[1]), head, resp

    chars = [chr(c) for c in (0x200E, 0x200F, 0x061C, 0x200B, 0x200C, 0x200D, 0xFEFF)]
    try:
        ids_iter = iter(ids)
        for ch in chars:
            for field in ("reviewer", "request_id"):
                code, head, resp = send(next(ids_iter), {"decision": "confirmed", field: "a" + ch + "b"})
                assert code == 400 and "decision" in json.loads(resp)["error"], (field, ascii(ch))
                assert b"Content-Type: application/json" in head and b"Cache-Control: no-store" in head
        db = sqlite3.connect(db_path(tmp_path))
        assert db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 0
        family = "\U0001f468\u200d\U0001f469\u200d\U0001f467"
        persian = "\u0645\u06cc\u200c\u0631\u0648\u0645"
        for reason in [family, persian] + ["a" + ch + "b" for ch in chars]:
            assert send(next(ids_iter), {"decision": "confirmed", "reason": reason})[0] == 200, ascii(reason)
        assert (
            send(next(ids_iter), {"decision": "dismissed", "reviewer": "Jos\u00e9", "request_id": "r1"})[0]
            == 200
        )
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_post_tag_chars_in_reviewer_and_request_id(tmp_path):
    import sqlite3

    from scs.app.roles import db_path
    from scs.app.store import Store
    from scs.contracts import Alert

    (tmp_path / "config.json").write_text(json.dumps({"source": "none.mp4"}))
    clip_dir(tmp_path).mkdir(parents=True)
    ids = [f"{i:032x}" for i in range(1, 10)]
    st = Store(db_path(tmp_path))
    with st.tx() as c:
        for i, aid in enumerate(ids):
            a = Alert(
                alert_id=aid, site_id="s", ts_open=1.0, camera_ids=["cam01"], score=0.5, reason_codes=["x"]
            )
            c.execute("INSERT INTO events VALUES (?,?,?,?,?)", (f"e{i}", "cam01", 1.0, "{}", 1.0))
            c.execute(
                "INSERT INTO alerts VALUES (?,?,?,?,?,?)",
                (aid, f"e{i}", "cam01", 1.0, a.model_dump_json(), 1.0),
            )
    st._db.close()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def send(aid, obj):
        body = json.dumps(obj).encode()
        head = f"POST /api/alerts/{aid}/review HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
        with socket.create_connection(("127.0.0.1", srv.server_port), timeout=5) as c:
            c.sendall(head.encode() + body)
            out = b""
            while d := c.recv(65536):
                out += d
        head, _, resp = out.partition(b"\r\n\r\n")
        return int(head.split()[1]), head, resp

    tag = chr(0xE0041)
    england = "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f"
    try:
        bad = [{"reviewer": "web" + tag}, {"request_id": "r1" + chr(0xE007F)}, {"reviewer": chr(0xE0001)}]
        for aid, extra in zip(ids, bad, strict=False):
            code, head, resp = send(aid, {"decision": "confirmed"} | extra)
            assert code == 400 and "decision" in json.loads(resp)["error"], extra
            assert b"Content-Type: application/json" in head and b"Cache-Control: no-store" in head
        db = sqlite3.connect(db_path(tmp_path))
        assert db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 0
        assert send(ids[3], {"decision": "confirmed", "reason": england})[0] == 200
        assert db.execute("SELECT reason FROM reviews").fetchall() == [(england,)]
        assert send(ids[4], {"decision": "dismissed", "reviewer": "web", "request_id": "r2"})[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()
