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
