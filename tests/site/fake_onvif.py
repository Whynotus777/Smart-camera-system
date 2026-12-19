"""A stateful fake ONVIF camera for tests: clock, capabilities, video encoder and NTP services, with real
WS-Security digest checking on everything except the clock and capabilities, and a log of every Set call."""

from __future__ import annotations

import base64
import hashlib
import threading
import time
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from scs.site.camconfig import NS, WSSE, WSU

T = NS["tt"]
OPEN = {"GetSystemDateAndTime", "GetCapabilities"}


class FakeCamera:
    def __init__(self, skew_s: float = 0.0, max_bitrate: int | None = None):
        self.skew_s, self.max_bitrate, self.password = skew_s, max_bitrate, "pw"
        self.configs = {  # a wrong-way main stream and a sub stream, like a factory-reset camera
            "main": {"w": 2560, "h": 1440, "fps": 25.0, "kbps": 4096, "gop": 50, "name": "Main"},
            "sub": {"w": 640, "h": 360, "fps": 15.0, "kbps": 512, "gop": 15, "name": "Sub"}}
        self.ntp: str | None = None
        self.calls: list[str] = []
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.host = f"127.0.0.1:{self.srv.server_port}"

    def close(self) -> None:
        self.srv.shutdown()

    @property
    def sets(self) -> list[str]:
        return [c for c in self.calls if c.startswith("Set")]

    def _authed(self, root: ET.Element) -> bool:
        sec = root.find(f".//{{{WSSE}}}UsernameToken")
        if sec is None:
            return False
        get = lambda tag, ns=WSSE: sec.findtext(f"{{{ns}}}{tag}") or ""  # noqa: E731
        want = hashlib.sha1(base64.b64decode(get("Nonce")) + get("Created", WSU).encode()  # noqa: S324
                            + self.password.encode()).digest()
        return base64.b64decode(get("Password")) == want

    def _video(self, token: str, c: dict) -> str:
        return (f'<trt:Configurations token="{token}"><tt:Name>{c["name"]}</tt:Name>'
                "<tt:Encoding>H265</tt:Encoding>"
                f'<tt:Resolution><tt:Width>{c["w"]}</tt:Width><tt:Height>{c["h"]}</tt:Height></tt:Resolution>'
                f'<tt:Quality>5</tt:Quality><tt:RateControl><tt:FrameRateLimit>{c["fps"]:g}</tt:FrameRateLimit>'
                f'<tt:EncodingInterval>1</tt:EncodingInterval><tt:BitrateLimit>{c["kbps"]}</tt:BitrateLimit>'
                f'</tt:RateControl><tt:H265><tt:GovLength>{c["gop"]}</tt:GovLength></tt:H265>'
                "</trt:Configurations>")

    def answer(self, root: ET.Element) -> str:
        action = next(iter(root.find(f"{{{NS['s']}}}Body"))).tag.rsplit("}", 1)[1]  # type: ignore[arg-type]
        self.calls.append(action)
        if action not in OPEN and not self._authed(root):
            return "AUTH"
        body = root.find(f"{{{NS['s']}}}Body")[0]  # type: ignore[index]
        if action == "GetSystemDateAndTime":
            t = time.gmtime(time.time() + self.skew_s)
            return (f"<tt:UTCDateTime><tt:Time><tt:Hour>{t.tm_hour}</tt:Hour>"
                    f"<tt:Minute>{t.tm_min}</tt:Minute><tt:Second>{t.tm_sec}</tt:Second></tt:Time><tt:Date><tt:Year>{t.tm_year}</tt:Year>"
                    f"<tt:Month>{t.tm_mon}</tt:Month><tt:Day>{t.tm_mday}</tt:Day></tt:Date></tt:UTCDateTime>")
        if action == "GetCapabilities":
            return f"<tt:Media><tt:XAddr>http://{self.host}/onvif/media_service</tt:XAddr></tt:Media>"
        if action == "GetVideoEncoderConfigurations":
            return "".join(self._video(k, c) for k, c in self.configs.items())
        if action == "GetNTP":
            if self.ntp is None:
                return "<tds:NTPInformation><tt:FromDHCP>true</tt:FromDHCP></tds:NTPInformation>"
            return ("<tds:NTPInformation><tt:FromDHCP>false</tt:FromDHCP><tt:NTPManual><tt:Type>DNS</tt:Type>"
                    f"<tt:DNSname>{self.ntp}</tt:DNSname></tt:NTPManual></tds:NTPInformation>")
        if action == "SetNTP":
            self.ntp = (body.findtext(f".//{{{T}}}DNSname") or body.findtext(f".//{{{T}}}IPv4Address"))
            return ""
        if action == "SetVideoEncoderConfiguration":
            el = body.find("trt:Configuration", NS)
            c: Any = self.configs[el.get("token")]  # type: ignore[union-attr,index]
            g = lambda path: el.findtext(path, namespaces=NS)  # type: ignore[union-attr]  # noqa: E731
            kbps = int(g("tt:RateControl/tt:BitrateLimit"))
            c.update(w=int(g("tt:Resolution/tt:Width")), h=int(g("tt:Resolution/tt:Height")),
                     fps=float(g("tt:RateControl/tt:FrameRateLimit")), gop=int(g(".//tt:GovLength")),
                     kbps=min(kbps, self.max_bitrate or kbps))  # some cameras clamp the bitrate
            return ""
        raise AssertionError(action)

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        cam = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                root = ET.fromstring(self.rfile.read(int(self.headers["Content-Length"])))  # noqa: S314
                out = cam.answer(root)
                code = 400 if out == "AUTH" else 200
                body = ("" if code == 400 else (
                    f'<s:Envelope xmlns:s="{NS["s"]}" xmlns:tt="{T}" xmlns:trt="{NS["trt"]}" '
                    f'xmlns:tds="{NS["tds"]}">'
                    f"<s:Body><r>{out}</r></s:Body></s:Envelope>")).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_: Any) -> None:
                pass

        return H
