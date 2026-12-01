"""IP / CCTV cameras: the Dahua RTSP address, the password kept off the screen,
the latest-frame reader (no lag when inspection is slower than the camera)
and the worker opening / reconnecting a network stream (fake captures)."""

import os
import threading
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import app.camera as camera  # noqa: E402
from app.camera import LatestFrameReader, VideoWorker, dahua_rtsp_url, is_network_source, mask_url  # noqa: E402

APP = QApplication.instance() or QApplication([])


class FakeStream:
    """A camera sending numbered frames every `period` s; `stop_after` frames
    then the stream drops (read() -> False)."""

    def __init__(self, period=0.01, stop_after=None):
        self.period, self.stop_after = period, stop_after
        self.n = 0
        self.released = False

    def read(self):
        time.sleep(self.period)
        if self.released or (self.stop_after is not None and self.n >= self.stop_after):
            return False, None
        self.n += 1
        return True, np.full((4, 6, 3), self.n % 256, np.uint8)

    def get(self, prop):
        return 25.0

    def isOpened(self):
        return not self.released

    def release(self):
        self.released = True


class Urls(unittest.TestCase):
    def test_dahua_main_stream(self):
        self.assertEqual(dahua_rtsp_url("192.168.1.101", "admin", "pw"),
                         "rtsp://admin:pw@192.168.1.101:554/cam/realmonitor?channel=1&subtype=0")

    def test_dahua_sub_stream_channel_and_special_password(self):
        url = dahua_rtsp_url(" 10.0.0.5 ", "admin", "p@ss:1/x", channel=2, subtype=1)
        self.assertEqual(url, "rtsp://admin:p%40ss%3A1%2Fx@10.0.0.5:554/cam/realmonitor?channel=2&subtype=1")

    def test_password_masked(self):
        self.assertEqual(mask_url("rtsp://admin:secret@10.0.0.5:554/cam"), "rtsp://admin:***@10.0.0.5:554/cam")
        self.assertEqual(mask_url("rtsp://10.0.0.5/cam"), "rtsp://10.0.0.5/cam")

    def test_network_source(self):
        self.assertTrue(is_network_source("rtsp://x/y"))
        self.assertTrue(is_network_source(" RTSP://x"))
        self.assertFalse(is_network_source(""))
        self.assertFalse(is_network_source(0))
        self.assertFalse(is_network_source("/dev/video0"))


class Reader(unittest.TestCase):
    def test_slow_reader_gets_newest_frame(self):
        stream = FakeStream(period=0.005)
        reader = LatestFrameReader(stream, timeout=1.0)
        try:
            ok, _ = reader.read()
            self.assertTrue(ok)
            time.sleep(0.2)  # inspection busy: ~40 frames arrive meanwhile
            ok, frame = reader.read()
            self.assertTrue(ok)
            self.assertGreaterEqual(int(frame[0, 0, 0]), (stream.n - 2) % 256)  # newest, not the next queued
        finally:
            reader.release()
        self.assertTrue(stream.released)

    def test_same_frame_not_returned_twice(self):
        stream = FakeStream(period=0.05)
        reader = LatestFrameReader(stream, timeout=1.0)
        try:
            _, a = reader.read()
            _, b = reader.read()
            self.assertNotEqual(int(a[0, 0, 0]), int(b[0, 0, 0]))
        finally:
            reader.release()

    def test_lost_stream_reports_failure(self):
        reader = LatestFrameReader(FakeStream(period=0.001, stop_after=3), timeout=0.5)
        try:
            results = [reader.read()[0] for _ in range(6)]
            self.assertIn(False, results)
            self.assertFalse(results[-1])
        finally:
            reader.release()


class WorkerNetwork(unittest.TestCase):
    def test_source_set_and_cleared(self):
        w = VideoWorker()
        w.set_camera_source("rtsp://cam/1")
        self.assertEqual(w.camera_source, "rtsp://cam/1")
        w.set_camera_source("not a url")
        self.assertEqual(w.camera_source, "")

    def test_streams_then_reconnects_after_drop(self):
        """Frames flow, the stream drops, the worker says so (password
        masked) and opens the URL again."""
        opened = []

        def fake_open(url, transport="tcp"):
            opened.append((url, transport))
            return FakeStream(period=0.01, stop_after=5 if len(opened) == 1 else None)

        w = VideoWorker()
        w.set_camera_source("rtsp://admin:secret@10.0.0.9/cam", "tcp")
        frames, statuses, links = [], [], []
        w.frame_ready.connect(lambda img, d, t: frames.append(img.width()))
        w.status.connect(statuses.append)
        w.camera_connected.connect(links.append)
        with mock.patch.object(camera, "open_network_capture", fake_open), \
                mock.patch.object(camera, "NETWORK_READ_TIMEOUT_MS", 300), \
                mock.patch.object(camera, "RECONNECT_INTERVAL_S", 0.05):
            w.start()
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline and not (len(opened) >= 2 and len(frames) > 8):
                APP.processEvents()
                time.sleep(0.02)
            w.stop()
            w.wait(5000)
            APP.processEvents()
        self.assertGreaterEqual(len(opened), 2, statuses)
        self.assertGreater(len(frames), 8)
        self.assertTrue(any("LAN" in s for s in statuses), statuses)
        self.assertFalse(any("secret" in s for s in statuses), statuses)
        self.assertIn(False, links)
        self.assertEqual(links[-1], True)


if __name__ == "__main__":
    unittest.main()


class ToolsLimitedToRoi(unittest.TestCase):
    """Monitor > Set ROI limits the image tools too, not only the AI model."""

    def test_roi_reaches_the_tools(self):
        from app.camera import VideoWorker
        from app.vision import create
        worker = VideoWorker()
        tool = create("segment")
        worker.set_roi((0.2, 0.0, 0.8, 1.0))
        worker.set_tools([tool])  # tools set after the ROI
        self.assertEqual(tool.limit, (0.2, 0.0, 0.8, 1.0))
        worker.set_roi((0.1, 0.1, 0.9, 0.9))  # ROI changed later
        self.assertEqual(tool.limit, (0.1, 0.1, 0.9, 0.9))
        worker.set_roi(None)
        self.assertIsNone(tool.limit)
