"""ZKTeco face scanner (SpeedFace-V3L and other ZK terminals) on the LAN:
an NG stays on the Monitor until an allowed person shows their face.

Two ways to talk to the terminal (Settings > Relay I/O > Face Scanner):

- "push" (ADMS, recommended): the terminal sends every verification to the
  Jetson. On the terminal: COMM > Cloud Server Setting, server address = the
  Jetson's IP, port = face_push_port (8088), HTTPS off. The app runs a small
  HTTP server for it (the ZK "iclock" push protocol). No extra package.
- "sdk": the app connects to the terminal (TCP 4370, the ZK standalone
  protocol) and listens live. Needs `pip install pyzk`, and the terminal's
  COMM > Ethernet IP, plus its comm key if one is set.

Only fresh scans count (a terminal uploads old records it buffered while the
link was down), and, if face_users lists IDs, only those people. One scanner
serves every station: a scan clears the NG of the station on screen, or the
only station waiting for one.
"""

import os
import socket
import ssl
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from PySide6.QtCore import QObject, Signal

PROTOCOLS = (("push", "ADMS push (the scanner sends to this PC)"), ("sdk", "TCP/IP SDK, port 4370 (pyzk)"))
REPEAT_S = 3.0  # the same face again within this time is the same scan
RETRY_S = 3.0
SEEN_TIMEOUT_S = 120.0  # push: no request for this long = scanner offline
FACE_KEYS = {"face_enabled", "face_protocol", "face_ip", "face_port", "face_push_port", "face_comm_key"}


@dataclass
class FaceScan:
    user_id: str
    when: Optional[datetime]  # the terminal's clock; None = unknown (now)
    name: str = ""
    device: str = ""
    received: float = field(default_factory=time.time)

    @property
    def who(self) -> str:
        return f"{self.name} (ID {self.user_id})" if self.name else f"ID {self.user_id}"


def parse_time(text: str) -> Optional[datetime]:
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text.strip(), fmt)
        except ValueError:
            pass
    return None


def parse_attlog(body: str) -> List[Tuple[str, Optional[datetime]]]:
    """ATTLOG lines "PIN<TAB>2026-11-30 08:01:02<TAB>status<TAB>verify...",
    or access-control rtlog lines "time=...<TAB>pin=...<TAB>event=0...". Only
    verified people (pin not 0 / empty, event 0 or missing)."""
    out = []
    for line in body.replace("\r", "").split("\n"):
        line = line.strip()
        if not line:
            continue
        if "=" in line.split("\t")[0]:
            kv = dict(part.split("=", 1) for part in line.split("\t") if "=" in part)
            pin, when = kv.get("pin", "").strip(), parse_time(kv.get("time", ""))
            if kv.get("event", "0").strip() not in ("0", ""):
                continue  # a refused / alarm event, not a verified person
        else:
            parts = line.split("\t")
            pin, when = parts[0].strip(), parse_time(parts[1]) if len(parts) > 1 else None
        if pin and pin != "0":
            out.append((pin, when))
    return out


def parse_user_names(body: str) -> Dict[str, str]:
    """OPERLOG / USER upload lines "USER PIN=5<TAB>Name=Somchai<TAB>..." -> {pin: name}."""
    names = {}
    for line in body.replace("\r", "").split("\n"):
        line = line.strip()
        if line.startswith("USER "):
            line = line[5:]
        kv = dict(part.split("=", 1) for part in line.split("\t") if "=" in part)
        if kv.get("PIN") and kv.get("Name", "").strip():
            names[kv["PIN"].strip()] = kv["Name"].strip()
    return names


def allowed_ids(text: str) -> Optional[set]:
    """"1, 5 12" -> {"1", "5", "12"}; empty -> None (anyone the scanner knows)."""
    ids = {t for t in str(text).replace(",", " ").replace(";", " ").split() if t}
    return ids or None


def _tz_hours() -> int:
    return round(-(time.altzone if time.localtime().tm_isdst > 0 else time.timezone) / 3600)


# --- Push (ADMS) -----------------------------------------------------------

def _handler(service: "_PushService"):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args) -> None:  # no request log on the console
            pass

        def _reply(self, text: str = "OK") -> None:
            data = text.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()  # Date header included: the terminal sets its clock from it
            self.wfile.write(data)

        def _query(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            return url.path.rstrip("/").lower(), q

        def do_GET(self) -> None:
            path, q = self._query()
            sn = q.get("SN", "")
            service.seen(sn, self.client_address[0])
            if path.endswith("/cdata") and "options" in q:
                self._reply("\r\n".join([
                    f"GET OPTION FROM: {sn}", "ATTLOGStamp=None", "OPERLOGStamp=9999", "ATTPHOTOStamp=None",
                    "ErrorDelay=30", "Delay=2", "TransTimes=00:00;14:05", "TransInterval=1",
                    "TransFlag=TransData AttLog\tOpLog\tEnrollUser", f"TimeZone={_tz_hours()}",
                    "Realtime=1", "Encrypt=None", ""]))
            else:
                self._reply("OK")  # getrequest (no commands for it), ping, ...

        def do_POST(self) -> None:
            path, q = self._query()
            sn = q.get("SN", "")
            service.seen(sn, self.client_address[0])
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length).decode("utf-8", "replace") if length else ""
            table = q.get("table", "").upper()
            if path.endswith("/cdata") and table in ("ATTLOG", "RTLOG"):
                records = parse_attlog(body)
                for pin, when in records:
                    service.emit(FaceScan(pin, when, device=sn))
                self._reply(f"OK: {len(records)}")
            else:
                if table in ("OPERLOG", "USER", "USERINFO"):
                    service.names.update(parse_user_names(body))
                self._reply("OK")

    return Handler


CERT_DIR = os.path.expanduser("~/.local/share/UniversalV1")
TLS_FIRST_BYTE = 0x16  # a TLS handshake record; plain HTTP starts with a letter


def tls_context(cert_dir: Optional[str] = None) -> Optional[ssl.SSLContext]:
    """A server context with a self-signed certificate, made on first use.
    None (plain HTTP only) when openssl is missing or fails."""
    cert_dir = cert_dir or CERT_DIR
    cert, key = os.path.join(cert_dir, "face_push_cert.pem"), os.path.join(cert_dir, "face_push_key.pem")
    try:
        if not (os.path.exists(cert) and os.path.exists(key)):
            os.makedirs(cert_dir, exist_ok=True)
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key,
                            "-out", cert, "-days", "7300", "-subj", "/CN=UniversalV1 face push"],
                           check=True, capture_output=True, timeout=60)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1  # older terminals
        try:
            ctx.set_ciphers("DEFAULT:@SECLEVEL=0")
        except ssl.SSLError:
            pass
        ctx.load_cert_chain(cert, key)
        return ctx
    except (OSError, subprocess.SubprocessError, ssl.SSLError):
        return None


class _PushServer(ThreadingHTTPServer):
    """HTTP and HTTPS on one port: the first byte of each connection decides."""

    tls: Optional[ssl.SSLContext] = None

    def finish_request(self, request, client_address) -> None:  # runs in the request's thread
        if self.tls is not None:
            try:
                request.settimeout(10.0)
                first = request.recv(1, socket.MSG_PEEK)
                if first and first[0] == TLS_FIRST_BYTE:
                    request = self.tls.wrap_socket(request, server_side=True)
                request.settimeout(None)
            except (OSError, ssl.SSLError):
                return
        super().finish_request(request, client_address)


class _PushService:
    def __init__(self, port: int, emit: Callable[[FaceScan], None], report: Callable[[bool, str], None]) -> None:
        self.port, self._emit, self._report = port, emit, report
        self.names: Dict[str, str] = {}
        self.last_seen = 0.0
        self.device = ""
        self._server: Optional[ThreadingHTTPServer] = None
        self._stop = threading.Event()

    def start(self) -> None:
        try:
            self._server = _PushServer(("0.0.0.0", self.port), _handler(self))
        except OSError as exc:
            self._report(False, f"Face scanner: can't listen on port {self.port} ({exc.strerror or exc})")
            return
        self._server.daemon_threads = True
        self._server.tls = tls_context()
        threading.Thread(target=self._server.serve_forever, name="face-push", daemon=True).start()
        threading.Thread(target=self._watch, name="face-push-watch", daemon=True).start()
        self._report(False, f"Face scanner: waiting for the scanner on port {self.port}...")

    def stop(self) -> None:
        self._stop.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def seen(self, sn: str, ip: str) -> None:
        was = self.last_seen and time.monotonic() - self.last_seen < SEEN_TIMEOUT_S
        self.last_seen = time.monotonic()
        self.device = sn or ip
        if not was:
            self._report(True, f"Face scanner: connected ({self.device}, {ip})")

    def emit(self, scan: FaceScan) -> None:
        scan.name = self.names.get(scan.user_id, "")
        self._emit(scan)

    def _watch(self) -> None:
        while not self._stop.wait(5.0):
            if self.last_seen and time.monotonic() - self.last_seen > SEEN_TIMEOUT_S:
                self.last_seen = 0.0
                self._report(False, f"Face scanner: no contact from {self.device}. Check the LAN cable / its Cloud Server setting.")


# --- SDK (pyzk, TCP 4370) ---------------------------------------------------

def _make_zk(ip: str, port: int, comm_key: int):
    from zk import ZK  # pyzk; imported here so the app runs without it
    return ZK(ip, port=port, timeout=5, password=comm_key, force_udp=False, ommit_ping=True)


class _SdkService:
    def __init__(self, ip: str, port: int, comm_key: int, emit, report) -> None:
        self.ip, self.port, self.comm_key = ip, port, comm_key
        self._emit, self._report = emit, report
        self._stop = threading.Event()
        self._conn = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if not self.ip:
            self._report(False, "Face scanner: set its IP address.")
            return
        self._thread = threading.Thread(target=self._run, name="face-sdk", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        conn = self._conn
        if conn is not None:
            conn.end_live_capture = True
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                zk = _make_zk(self.ip, self.port, self.comm_key)
            except ImportError:
                self._report(False, "Face scanner: pyzk is not installed (pip install pyzk), or use ADMS push.")
                return
            self._report(False, f"Face scanner: connecting to {self.ip}:{self.port}...")
            try:
                self._conn = conn = zk.connect()
                names = {str(u.user_id): u.name for u in conn.get_users()}
                self._report(True, f"Face scanner: connected ({self.ip})")
                for att in conn.live_capture(new_timeout=1):
                    if self._stop.is_set():
                        break
                    if att is None:
                        continue  # no scan this second
                    pin = str(att.user_id)
                    self._emit(FaceScan(pin, att.timestamp, names.get(pin, ""), device=self.ip))
                try:
                    conn.disconnect()
                except Exception:  # noqa: BLE001 - already gone
                    pass
            except Exception as exc:  # noqa: BLE001 - any link / protocol error: retry
                self._report(False, f"Face scanner: no connection to {self.ip} ({exc}). Retrying...")
            finally:
                self._conn = None
            self._stop.wait(RETRY_S)


# --- The app's view ---------------------------------------------------------

class FaceScanner(QObject):
    """The face scanner for every station. Stations register what they need
    (is it waiting for a reset, how to reset); a good scan resets one of them.
    Settings come from station 1's file (face_*)."""

    connection_changed = Signal(bool, str)
    message = Signal(str)  # what happened to a scan (status bar)
    scanned = Signal(object)  # a FaceScan that was accepted (any station)
    _received = Signal(object)  # from the service threads to the GUI thread
    _reported = Signal(bool, str)

    def __init__(self, settings, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._settings = settings
        self._service = None
        self.connected = False
        self.text = "Face scanner: off"
        self.current_station = 1
        self._stations: Dict[int, Tuple[Callable[[], bool], Callable[[FaceScan], None]]] = {}
        self._last: Tuple[str, float] = ("", 0.0)
        self._received.connect(self._on_scan)
        self._reported.connect(self._set_connection)
        settings.changed.connect(lambda keys: self.restart() if FACE_KEYS & set(keys) else None)

    @property
    def enabled(self) -> bool:
        return bool(self._settings["face_enabled"])

    @property
    def button_allowed(self) -> bool:
        """The on-screen Confirm NG still works (no face needed)."""
        return not self.enabled or bool(self._settings["face_allow_button"])

    def register(self, station: int, waiting: Callable[[], bool], reset: Callable[[FaceScan], None]) -> None:
        self._stations[station] = (waiting, reset)

    # --- Service --------------------------------------------------------

    def restart(self) -> None:
        self.stop()
        s = self._settings
        if not s["face_enabled"]:
            self._set_connection(False, "Face scanner: off")
            return
        emit, report = self._received.emit, self._reported.emit
        if s["face_protocol"] == "sdk":
            self._service = _SdkService(str(s["face_ip"]).strip(), int(s["face_port"]), int(s["face_comm_key"]), emit, report)
        else:
            self._service = _PushService(int(s["face_push_port"]), emit, report)
        self._service.start()

    def stop(self) -> None:
        service, self._service = self._service, None
        if service is not None:
            service.stop()

    shutdown = stop

    def _set_connection(self, connected: bool, text: str) -> None:
        self.connected, self.text = connected, text
        self.connection_changed.emit(connected, text)

    # --- Scans ----------------------------------------------------------

    def _on_scan(self, scan: FaceScan) -> None:
        """A verified face from the terminal: fresh, allowed, then routed."""
        now = time.time()
        if scan.when is not None:
            age = now - scan.when.timestamp()
            max_age = float(self._settings["face_max_age_s"])
            if abs(age) > max_age:
                if age < 0 or age < 3600:  # a clock that is off, not an old buffered record
                    self.message.emit(f"Face scan of {scan.who} ignored: the scanner's clock is "
                                      f"{abs(age):.0f} s off. Set its date / time.")
                return
        key = scan.user_id
        if self._last[0] == key and now - self._last[1] < REPEAT_S:
            return  # the terminal sends one face twice (ATTLOG + live) or the person stays in front
        self._last = (key, now)
        allowed = allowed_ids(self._settings["face_users"])
        if allowed is not None and scan.user_id not in allowed:
            self.message.emit(f"{scan.who} is not allowed to reset NG.")
            return
        self.route(scan)

    def route(self, scan: FaceScan) -> Optional[int]:
        """Resets the station on screen if it waits, else the only one
        waiting. Returns the station reset, or None."""
        waiting = [n for n, (is_waiting, _) in sorted(self._stations.items()) if is_waiting()]
        if self.current_station in waiting:
            station = self.current_station
        elif len(waiting) == 1:
            station = waiting[0]
        elif not waiting:
            self.message.emit(f"Face scan: {scan.who}. No NG to reset.")
            return None
        else:
            self.message.emit(f"Face scan: {scan.who}. Several stations are NG: show the one to reset, then scan again.")
            self._last = ("", 0.0)  # the same person may scan again at once
            return None
        self._stations[station][1](scan)
        self.scanned.emit(scan)
        return station
