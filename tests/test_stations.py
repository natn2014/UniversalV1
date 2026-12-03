"""Two stations in one app: each has its own settings and last job, both share
one relay board with Station 1 / Station 2 roles, and the station bar shows
each station's result. Offscreen, temp files, hardware mocked."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

import app.jobs as jobs_mod  # noqa: E402
import app.ng_log as ng_log  # noqa: E402
import app.paths as paths_mod  # noqa: E402
import app.settings as settings_mod  # noqa: E402
import app.tabs.settings_tab as settings_tab_mod  # noqa: E402
from app.relay_io import RelayIOController, RelayStation, roles_for, split_role, station_role, DO_ROLES  # noqa: E402

APP = QApplication.instance() or QApplication([])


class Temp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = root = Path(self.tmp.name)
        jobs = root / "jobs"
        self.patches = [
            mock.patch.object(settings_mod, "APP_SETTINGS_FILE", root / "app_settings.json"),
            mock.patch.object(paths_mod, "ROOT_DIR", root),
            mock.patch.object(paths_mod, "PART_CONFIGS_DIR", jobs),
            mock.patch.object(paths_mod, "MARK_MODEL_PATH", root / "missing.pt"),
            mock.patch.object(jobs_mod, "PART_CONFIGS_DIR", jobs),
            mock.patch.object(jobs_mod, "LAST_PART_FILE", jobs / ".last_part"),
            mock.patch.object(ng_log, "NG_LOGS_DIR", root / "ng"),
            mock.patch.object(settings_tab_mod, "find_cameras", return_value=[]),
            mock.patch("app.tower.TowerController.connect_device"),
            mock.patch("app.relay_io.RelayIOController.restart"),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()


class Roles(unittest.TestCase):
    def test_names(self):
        self.assertEqual(station_role("ok", 1), "ok")
        self.assertEqual(station_role("ok", 2), "ok@2")
        self.assertEqual(station_role("none", 2), "none")
        self.assertEqual(split_role("ng@2"), ("ng", 2))
        self.assertEqual(split_role("ng"), ("ng", 1))

    def test_choices(self):
        self.assertEqual(roles_for(DO_ROLES, 1), DO_ROLES)
        values = [v for v, _ in roles_for(DO_ROLES, 2)]
        self.assertIn("ok@2", values)
        self.assertIn("ok", values)
        self.assertEqual(values.count("none"), 1)


class SharedRelay(Temp):
    def test_vacuum_is_a_level_per_station(self):
        s = settings_mod.AppSettings()
        s.set(relay_enabled=True, relay_do_roles={"1": "ok", "2": "ok@2", "3": "vacuum", "4": "vacuum@2"})
        relay = RelayIOController(s)
        writes = []
        relay.write = lambda ch, on: writes.append((ch, on))
        st2 = RelayStation(relay, 2)
        self.assertTrue(relay.has_output("vacuum"))
        self.assertTrue(st2.has_output("vacuum"))
        st2.set_vacuum(True)
        self.assertEqual(writes, [(4, True)])
        relay.update_state("GREEN")
        st2.update_state("RED")  # OK / NG never touch the vacuum channels
        self.assertTrue(relay._wanted[4])
        self.assertNotIn(3, relay._wanted)
        relay.set_vacuum(True)
        st2.set_vacuum(False)
        self.assertEqual(relay._wanted[3], True)
        self.assertEqual(relay._wanted[4], False)
        relay._wanted.clear()
        writes.clear()
        relay._redrive()  # after a reconnect: the vacuum comes back as it was
        self.assertIn((3, True), writes)
        self.assertEqual(relay._wanted[4], False)

    def test_vacuum_role_choices(self):
        values = [v for v, _ in roles_for(DO_ROLES, 2)]
        self.assertIn("vacuum", values)
        self.assertIn("vacuum@2", values)

    def test_each_station_drives_its_own_outputs(self):
        s = settings_mod.AppSettings()
        s.set(relay_enabled=True, relay_do_roles={"1": "ok", "2": "ng", "3": "ok@2", "4": "ng@2"},
              relay_di_roles={"1": "trigger", "2": "trigger@2"})
        relay = RelayIOController(s)
        writes = []
        relay.write = lambda ch, on: writes.append((ch, on))
        st2 = RelayStation(relay, 2)
        relay.update_state("GREEN")  # station 1 OK
        st2.update_state("RED")  # station 2 NG
        self.assertEqual(relay._wanted, {1: True, 2: False, 3: False, 4: True})
        st2.update_state("GREEN")
        self.assertEqual(relay._wanted, {1: True, 2: False, 3: True, 4: False})
        self.assertTrue(st2.has_input("trigger"))
        self.assertFalse(st2.has_input("confirm_ng"))

    def test_trigger_goes_to_its_station(self):
        s = settings_mod.AppSettings()
        relay = RelayIOController(s)
        st2 = RelayStation(relay, 2)
        got = []
        st2.input_pressed.connect(got.append)
        relay.input_pressed.emit("trigger")  # station 1's
        relay.input_pressed.emit("trigger@2")
        self.assertEqual(got, ["trigger"])
        self.assertEqual(st2.text, relay.text)  # the rest is the shared board


class Files(Temp):
    def test_station_files(self):
        from app.context import AppContext
        one, two = AppContext(station=1), AppContext(station=2, relay=None)
        one.settings.set(camera_source="rtsp://a/1")
        one.settings.commit()
        two.settings.set(camera_source="rtsp://b/2")
        two.settings.commit()
        self.assertTrue((self.root / "app_settings.json").exists())
        self.assertTrue((self.root / "app_settings_s2.json").exists())
        self.assertEqual(settings_mod.AppSettings()["camera_source"], "rtsp://a/1")
        self.assertEqual(AppContext(station=2).camera_source, "rtsp://b/2")
        one.set_current_part("D92")
        two.set_current_part("D92-B")
        self.assertEqual(jobs_mod.read_last_part(), "D92")
        self.assertEqual(jobs_mod.read_last_part(two.last_part_file), "D92-B")
        self.assertEqual(two.station_name, "Station 2")


class PerStationRoi(Temp):
    """Both stations run the D92 job with cameras mounted differently: each
    keeps its own ROI in the job ("roi", "roi_s2")."""

    def test_rois_saved_apart(self):
        from app.context import AppContext
        jobs_mod.save_part_config("D92", {"part_no": "D92", "roi": [0.1, 0.1, 0.5, 0.5]})
        one, two = AppContext(station=1), AppContext(station=2, relay=None)
        one.set_current_part("D92")
        two.set_current_part("D92")
        config = jobs_mod.load_part_config("D92")
        self.assertEqual(two.job_roi(config), [0.1, 0.1, 0.5, 0.5])  # not drawn on station 2 yet: the job's
        two.set_roi((0.3, 0.0, 0.9, 1.0), save_to_job=True)
        one.set_roi((0.0, 0.2, 0.6, 0.8), save_to_job=True)
        config = jobs_mod.load_part_config("D92")
        self.assertEqual(config["roi"], [0.0, 0.2, 0.6, 0.8])
        self.assertEqual(config["roi_s2"], [0.3, 0.0, 0.9, 1.0])
        self.assertEqual(one.job_roi(config), [0.0, 0.2, 0.6, 0.8])
        self.assertEqual(two.job_roi(config), [0.3, 0.0, 0.9, 1.0])


class Window(Temp):
    def test_two_stations_share_relay_and_show_results(self):
        from app.main_window import MainWindow, StationsWindow
        settings_mod.save_app_settings({"stations": 2})
        first = MainWindow()
        win = StationsWindow(first, 2)
        try:
            one, two = (p.ctx for p in win.pages)
            self.assertIs(two.relay.controller, one.relay_controller)
            self.assertTrue(one.owns_relay)
            self.assertFalse(two.owns_relay)
            two.result_changed.emit("RED")
            one.result_changed.emit("GREEN")
            self.assertIn("NG", win.buttons[1].text())
            self.assertIn("OK", win.buttons[0].text())
            two.worker.camera_connected.emit(False)
            self.assertIn("NO CAMERA", win.buttons[1].text())
            win.show_station(1)
            self.assertIs(win.stack.currentWidget(), win.pages[1])
        finally:
            for page in win.pages:
                page.shutdown()

    def test_check_rates_are_shared(self):
        """One GPU: the Part Check and OCR rates are one value for every
        station; a change or a Save on either page reaches the other."""
        from app.main_window import MainWindow, StationsWindow
        settings_mod.save_app_settings({"stations": 2, "part_check_hz": 1.0, "slow_tool_hz": 3.0})
        settings_mod.save_app_settings({"part_check_hz": 5.0}, self.root / "app_settings_s2.json")
        win = StationsWindow(MainWindow(), 2)
        try:
            one, two = (p.ctx for p in win.pages)
            self.assertEqual(two.settings["part_check_hz"], 1.0)  # station 1 wins at start
            self.assertEqual(two.worker._part_check_hz, 1.0)
            self.assertEqual(settings_mod.load_app_settings(self.root / "app_settings_s2.json")["part_check_hz"], 1.0)
            win.pages[1].settings_tab.part_check_spinbox.setValue(6.0)  # changed on station 2's page
            self.assertEqual(one.settings["part_check_hz"], 6.0)
            self.assertEqual(one.worker._part_check_hz, 6.0)
            self.assertEqual(win.pages[0].settings_tab.part_check_spinbox.value(), 6.0)
            two.settings.set(camera_ip="10.0.0.9")  # an unrelated unsaved edit stays unsaved
            one.settings.commit()  # Save on station 1 saves the shared rate for station 2 too
            saved2 = settings_mod.load_app_settings(self.root / "app_settings_s2.json")
            self.assertEqual(saved2["part_check_hz"], 6.0)
            self.assertNotEqual(saved2["camera_ip"], "10.0.0.9")
            one.settings.set(slow_tool_hz=2.0)
            one.settings.revert()  # Revert goes back on both
            self.assertEqual(two.settings["slow_tool_hz"], 3.0)
        finally:
            for page in win.pages:
                page.ctx.settings.revert()  # nothing unsaved: closing must not ask
            for page in win.pages:
                page.shutdown()


if __name__ == "__main__":
    unittest.main()
