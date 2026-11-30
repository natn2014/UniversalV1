"""ZKTeco face scanner NG reset: the push (ADMS) protocol over real HTTP, the
SDK (pyzk) path with a fake terminal, the fresh / allowed rules, which
station a scan resets, and the Monitor keeping an NG until a face."""

import os
import socket
import ssl
import tempfile
import time
import unittest
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

import app.face_scanner as fs  # noqa: E402
import app.ng_log as ng_log  # noqa: E402
import app.settings as settings_mod  # noqa: E402
from app.face_scanner import FaceScan, FaceScanner, allowed_ids, parse_attlog, parse_user_names  # noqa: E402

APP = QApplication.instance() or QApplication([])


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def pump(until, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not until():
        APP.processEvents()
        time.sleep(0.01)
    APP.processEvents()


def now_text(delta_s=0):
    return (datetime.now() + timedelta(seconds=delta_s)).strftime("%Y-%m-%d %H:%M:%S")


class FakeSettings(dict):
    def __init__(self, **values):
        from PySide6.QtCore import QObject, Signal

        class _S(QObject):
            changed = Signal(list)
        self._sig = _S()
        self.changed = self._sig.changed
        super().__init__(settings_mod.DEFAULT_APP_SETTINGS)
        self.update(values)

    def set(self, **values):
        self.update(values)
        self.changed.emit(list(values))


class Parsing(unittest.TestCase):
    def test_attlog_and_rtlog(self):
        body = "5\t2026-11-30 08:01:02\t0\t15\t\t0\t0\r\n0\t2026-11-30 08:01:03\t0\t15\n"
        self.assertEqual(parse_attlog(body), [("5", datetime(2026, 11, 30, 8, 1, 2))])
        rt = "time=2026-11-30 08:01:02\tpin=7\tcardno=0\tevent=0\tverifytype=15\n" \
             "time=2026-11-30 08:01:05\tpin=0\tevent=27\n"
        self.assertEqual(parse_attlog(rt), [("7", datetime(2026, 11, 30, 8, 1, 2))])

    def test_user_names_and_ids(self):
        self.assertEqual(parse_user_names("USER PIN=5\tName=Somchai\tPri=14\nOPLOG 4\t0\t2026\n"), {"5": "Somchai"})
        self.assertEqual(allowed_ids("1, 5 12"), {"1", "5", "12"})
        self.assertIsNone(allowed_ids("  "))


class Rules(unittest.TestCase):
    def setUp(self):
        self.settings = FakeSettings(face_enabled=True, face_users="5")
        self.face = FaceScanner(self.settings)
        self.messages, self.reset = [], []
        self.face.message.connect(self.messages.append)
        self.waiting = {1: True}
        self.face.register(1, lambda: self.waiting[1], self.reset.append)

    def test_allowed_fresh_scan_resets(self):
        self.face._on_scan(FaceScan("5", datetime.now(), "Somchai"))
        self.assertEqual([s.who for s in self.reset], ["Somchai (ID 5)"])

    def test_not_allowed(self):
        self.face._on_scan(FaceScan("9", datetime.now()))
        self.assertEqual(self.reset, [])
        self.assertIn("not allowed", self.messages[-1])

    def test_old_buffered_record_ignored(self):
        self.face._on_scan(FaceScan("5", datetime.now() - timedelta(hours=3)))
        self.assertEqual(self.reset, [])

    def test_clock_off_is_reported(self):
        self.face._on_scan(FaceScan("5", datetime.now() + timedelta(minutes=10)))
        self.assertEqual(self.reset, [])
        self.assertIn("clock", self.messages[-1])

    def test_repeat_counts_once(self):
        self.face._on_scan(FaceScan("5", datetime.now()))
        self.face._on_scan(FaceScan("5", datetime.now()))
        self.assertEqual(len(self.reset), 1)

    def test_no_ng(self):
        self.waiting[1] = False
        self.face._on_scan(FaceScan("5", datetime.now()))
        self.assertEqual(self.reset, [])
        self.assertIn("No NG", self.messages[-1])


class Routing(unittest.TestCase):
    def setUp(self):
        self.face = FaceScanner(FakeSettings(face_enabled=True))
        self.waiting = {1: False, 2: False}
        self.reset = []
        for n in (1, 2):
            self.face.register(n, lambda n=n: self.waiting[n], lambda scan, n=n: self.reset.append(n))

    def test_station_on_screen_first(self):
        self.waiting.update({1: True, 2: True})
        self.face.current_station = 2
        self.assertEqual(self.face.route(FaceScan("1", None)), 2)

    def test_only_waiting_station(self):
        self.waiting[2] = True
        self.face.current_station = 1
        self.assertEqual(self.face.route(FaceScan("1", None)), 2)

    def test_two_waiting_none_on_screen_is_ambiguous(self):
        self.face.register(3, lambda: False, lambda scan: self.reset.append(3))
        self.waiting.update({1: True, 2: True})
        self.face.current_station = 3
        self.assertIsNone(self.face.route(FaceScan("1", None)))
        self.assertEqual(self.reset, [])


class Push(unittest.TestCase):
    """The terminal's side of ADMS, sent with urllib to the real server."""

    def test_register_user_names_and_scan(self):
        port = free_port()
        face = FaceScanner(FakeSettings(face_enabled=True, face_protocol="push", face_push_port=port))
        got, links = [], []
        face.register(1, lambda: True, got.append)
        face.connection_changed.connect(lambda ok, text: links.append(ok))
        face.restart()
        try:
            base = f"http://127.0.0.1:{port}/iclock"
            reply = urllib.request.urlopen(f"{base}/cdata?SN=CQZ7224460001&options=all&pushver=2.4.1", timeout=3).read().decode()
            self.assertIn("GET OPTION FROM: CQZ7224460001", reply)
            self.assertIn("Realtime=1", reply)
            urllib.request.urlopen(urllib.request.Request(
                f"{base}/cdata?SN=CQZ7224460001&table=OPERLOG", data=b"USER PIN=5\tName=Somchai\tPri=14\n"), timeout=3)
            reply = urllib.request.urlopen(urllib.request.Request(
                f"{base}/cdata?SN=CQZ7224460001&table=ATTLOG&Stamp=1",
                data=f"5\t{now_text()}\t0\t15\t\t0\t0\n".encode()), timeout=3).read().decode()
            self.assertEqual(reply, "OK: 1")
            self.assertEqual(urllib.request.urlopen(f"{base}/getrequest?SN=CQZ7224460001", timeout=3).read(), b"OK")
            pump(lambda: got)
        finally:
            face.stop()
        self.assertEqual([s.who for s in got], ["Somchai (ID 5)"])
        self.assertEqual(got[0].device, "CQZ7224460001")
        self.assertIn(True, links)

    def test_https_and_http_on_one_port(self):
        """Newer SpeedFace firmware always pushes over HTTPS."""
        port = free_port()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(fs, "CERT_DIR", tmp):
            face = FaceScanner(FakeSettings(face_enabled=True, face_protocol="push", face_push_port=port))
            got = []
            face.register(1, lambda: True, got.append)
            face.restart()
            try:
                insecure = ssl.create_default_context()
                insecure.check_hostname = False
                insecure.verify_mode = ssl.CERT_NONE
                reply = urllib.request.urlopen(urllib.request.Request(
                    f"https://127.0.0.1:{port}/iclock/cdata?SN=TLS1&table=ATTLOG&Stamp=1",
                    data=f"7\t{now_text()}\t0\t15\t\t0\t0\n".encode()), timeout=10, context=insecure).read()
                self.assertEqual(reply, b"OK: 1")
                plain = urllib.request.urlopen(f"http://127.0.0.1:{port}/iclock/getrequest?SN=TLS1", timeout=3).read()
                self.assertEqual(plain, b"OK")
                pump(lambda: got)
            finally:
                face.stop()
            self.assertTrue(os.path.exists(os.path.join(tmp, "face_push_cert.pem")))
        self.assertEqual([s.user_id for s in got], ["7"])

    def test_port_in_use(self):
        with socket.socket() as busy:
            busy.bind(("0.0.0.0", 0))
            busy.listen()
            face = FaceScanner(FakeSettings(face_enabled=True, face_push_port=busy.getsockname()[1]))
            face.restart()
            pump(lambda: "can't listen" in face.text, 2)
            face.stop()
        self.assertIn("can't listen", face.text)


class Sdk(unittest.TestCase):
    def test_live_capture(self):
        class Conn:
            end_live_capture = False

            def get_users(self):
                return [SimpleNamespace(user_id="5", name="Somchai")]

            def live_capture(self, new_timeout=1):
                yield None
                yield SimpleNamespace(user_id="5", timestamp=datetime.now())
                while not self.end_live_capture:
                    time.sleep(0.05)
                    yield None

            def disconnect(self):
                pass

        zk = SimpleNamespace(connect=lambda: Conn())
        face = FaceScanner(FakeSettings(face_enabled=True, face_protocol="sdk", face_ip="10.0.0.9"))
        got = []
        face.register(1, lambda: True, got.append)
        with mock.patch.object(fs, "_make_zk", lambda *a: zk):
            face.restart()
            pump(lambda: got)
            face.stop()
        self.assertEqual([s.who for s in got], ["Somchai (ID 5)"])
        self.assertTrue(face.connected)

    def test_no_pyzk(self):
        def missing(*_a):
            raise ImportError("zk")
        face = FaceScanner(FakeSettings(face_enabled=True, face_protocol="sdk", face_ip="10.0.0.9"))
        with mock.patch.object(fs, "_make_zk", missing):
            face.restart()
            pump(lambda: "pyzk" in face.text, 2)
            face.stop()
        self.assertIn("pyzk", face.text)


class MonitorLock(unittest.TestCase):
    """The real Monitor: with the scanner on, an NG waits for a face."""

    def setUp(self):
        from tests.test_stations import Temp
        self.env = Temp()
        self.env.setUp()

    def tearDown(self):
        self.env.tearDown()

    def test_ng_held_until_face(self):
        from app.main_window import MainWindow
        settings_mod.save_app_settings({"face_enabled": True, "face_push_port": free_port()})
        win = MainWindow()
        try:
            ctx, monitor = win.ctx, win.monitor_tab
            cycle = monitor._latch
            cycle.update("RED", 0, confirm_ng=True)
            monitor._show_state("RED")
            self.assertTrue(cycle.awaiting_confirm)
            self.assertFalse(monitor.confirm_button.isVisibleTo(monitor))  # no on-screen bypass
            self.assertIn("scan face", monitor.cycle_label.text())
            monitor.confirm_button.click()
            self.assertTrue(cycle.awaiting_confirm)
            statuses = []
            ctx.status.connect(statuses.append)
            ctx.face._on_scan(FaceScan("5", datetime.now(), "Somchai"))
            self.assertFalse(cycle.awaiting_confirm)
            self.assertIn("NG reset by Somchai (ID 5).", statuses)
            log = (self.env.root / "ng" / ng_log.RESETS_FILE).read_text().splitlines()
            self.assertEqual(log[0], "time,station,job,user_id,name")
            self.assertTrue(log[1].endswith(",1,,5,Somchai"), log[1])
        finally:
            win.shutdown()


if __name__ == "__main__":
    unittest.main()


class TwoStationsOneScanner(unittest.TestCase):
    """Two station pages, one scanner pushing real HTTP: each scan clears the
    right station, station 2 shares station 1's scanner and settings."""

    def setUp(self):
        from tests.test_stations import Temp
        self.env = Temp()
        self.env.setUp()

    def tearDown(self):
        self.env.tearDown()

    def push(self, port, pin, sn="CQZ7224460001"):
        url = f"http://127.0.0.1:{port}/iclock/cdata?SN={sn}&table=ATTLOG"
        body = f"{pin}\t{now_text()}\t0\t15\t\t0\t0\n".encode()
        return urllib.request.urlopen(urllib.request.Request(url, data=body), timeout=3).read().decode()

    def test_one_scanner_two_stations(self):
        from app.main_window import MainWindow, StationsWindow
        port = free_port()
        settings_mod.save_app_settings({"stations": 2, "face_enabled": True, "face_push_port": port,
                                        "face_users": "5, 7"})
        win = StationsWindow(MainWindow(), 2)
        try:
            (p1, p2) = win.pages
            c1, c2 = p1.ctx, p2.ctx
            self.assertIs(c2.face, c1.face)  # one scanner, one HTTP server
            self.assertTrue(c1.owns_face)
            self.assertFalse(c2.owns_face)
            self.assertTrue(c2.face.enabled)  # station 2 follows station 1's face settings
            self.assertFalse(p2.settings_tab.face_card.findChildren(type(p1.settings_tab.face_card.enabled_check)))
            urllib.request.urlopen(f"http://127.0.0.1:{port}/iclock/cdata?SN=CQZ7224460001&options=all", timeout=3)
            pump(lambda: c1.face.connected)
            self.assertTrue(c1.face.connected)

            def ng(page):
                page.monitor_tab._latch.update("RED", 0, confirm_ng=True)
                page.monitor_tab._show_state("RED")
                self.assertTrue(page.monitor_tab._latch.awaiting_confirm)

            waiting = lambda p: p.monitor_tab._latch.awaiting_confirm  # noqa: E731
            # 1. Only station 2 NG while station 1 is on screen: station 2 is reset.
            win.show_station(0)
            ng(p2)
            self.assertEqual(self.push(port, 5), "OK: 1")
            pump(lambda: not waiting(p2))
            self.assertFalse(waiting(p2))
            self.assertIn("STANDBY", win.buttons[1].text())
            # 2. Both NG, station 2 on screen: station 2 first, then station 1.
            ng(p1)
            ng(p2)
            win.show_station(1)
            self.push(port, 7)
            pump(lambda: not waiting(p2))
            self.assertFalse(waiting(p2))
            self.assertTrue(waiting(p1))
            time.sleep(fs.REPEAT_S)  # a new scan, not the same face held in front
            self.push(port, 7)
            pump(lambda: not waiting(p1))
            self.assertFalse(waiting(p1))
            # 3. Not allowed: stays NG.
            ng(p1)
            messages = []
            c1.face.message.connect(messages.append)
            self.push(port, 9)
            pump(lambda: messages)
            self.assertTrue(waiting(p1))
            self.assertIn("ID 9 is not allowed to reset NG.", messages)
            # Log: who reset which station.
            rows = (self.env.root / "ng" / ng_log.RESETS_FILE).read_text().splitlines()[1:]
            self.assertEqual([r.split(",")[1] + ":" + r.split(",")[3] for r in rows], ["2:5", "2:7", "1:7"])
        finally:
            for page in reversed(win.pages):
                page.shutdown()
        self.assertIsNone(c1.face._service)  # the HTTP server was stopped
