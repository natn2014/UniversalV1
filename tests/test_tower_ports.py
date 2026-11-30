"""Left / Right tower lights: each station's tower is found by USB port (the
/dev/hidrawN number changes between boots), Auto gives station n the n-th
tower, and a station never borrows another station's tower."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

import app.tower as tower_mod  # noqa: E402
from app.tower_ports import choose, station_choices, tower_ports, usb_port_of  # noqa: E402

APP = QApplication.instance() or QApplication([])

LEFT, RIGHT = ("1-2.1", "/dev/hidraw5"), ("1-2.2", "/dev/hidraw3")


def fake_sysfs(root: Path, links: dict) -> None:
    """links: hidrawN -> USB port; builds /sys/class/hidraw/hidrawN/device."""
    for name, port in links.items():
        dev = root / "devices" / "usb1" / "1-2" / port / f"{port}:1.0" / "0003:191A:8003.0001"
        dev.mkdir(parents=True, exist_ok=True)
        (root / "class" / name).mkdir(parents=True, exist_ok=True)
        os.symlink(dev, root / "class" / name / "device")


class Ports(unittest.TestCase):
    def test_usb_port_of_hidraw(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_sysfs(root, {"hidraw5": "1-2.1", "hidraw3": "1-2.2"})
            sys_root = str(root / "class")
            self.assertEqual(usb_port_of("/dev/hidraw5", sys_root), "1-2.1")
            self.assertEqual(usb_port_of(b"/dev/hidraw3", sys_root), "1-2.2")
            # sorted by port, not by hidraw number
            self.assertEqual(tower_ports(["/dev/hidraw5", "/dev/hidraw3"], sys_root), [LEFT, RIGHT])

    def test_other_paths_unchanged(self):
        self.assertEqual(usb_port_of("0001:0005:00"), "0001:0005:00")

    def test_natural_port_order(self):
        towers = tower_ports(["1-2.10", "1-2.2"])
        self.assertEqual([p for p, _ in towers], ["1-2.2", "1-2.10"])


class Choose(unittest.TestCase):
    def test_auto_is_usb_order(self):
        self.assertEqual(choose(1, ["", ""], [LEFT, RIGHT]), LEFT)
        self.assertEqual(choose(2, ["", ""], [LEFT, RIGHT]), RIGHT)

    def test_auto_with_one_tower_does_not_share(self):
        self.assertEqual(choose(1, ["", ""], [LEFT]), LEFT)
        self.assertIsNone(choose(2, ["", ""], [LEFT]))

    def test_picked_port_wins_and_auto_skips_it(self):
        self.assertEqual(choose(1, ["1-2.2", ""], [LEFT, RIGHT]), RIGHT)
        self.assertEqual(choose(2, ["1-2.2", ""], [LEFT, RIGHT]), LEFT)

    def test_missing_picked_tower_has_no_fallback(self):
        self.assertIsNone(choose(2, ["", "1-2.2"], [LEFT]))

    def test_old_hidraw_value_still_resolves(self):
        self.assertEqual(choose(1, ["/dev/hidraw3"], [LEFT, RIGHT]), RIGHT)

    def test_station_choices_reads_each_file(self):
        files = {1: {"tower_usb_path": "1-2.1"}, 2: {}}
        self.assertEqual(station_choices(2, files.__getitem__), ["1-2.1", ""])
        self.assertEqual(station_choices(2, lambda n: (_ for _ in ()).throw(OSError())), ["", ""])


class Controller(unittest.TestCase):
    """TowerController opens only its own station's tower."""

    def make(self, station, own, other_files, towers):
        settings = {"tower_usb_path": own, "stations": 2, "buzzer_enabled": True, "buzzer_pattern": 2,
                    "ok_beep_enabled": False, "ok_beep_ms": 80}
        patches = [
            mock.patch.object(tower_mod, "hid", object()),
            mock.patch.object(tower_mod, "hid_tower_paths", return_value=[p for _, p in towers]),
            mock.patch.object(tower_mod, "tower_ports", return_value=list(towers)),
            mock.patch.object(tower_mod, "read_station_file", side_effect=lambda n: other_files.get(n, {})),
            mock.patch.object(tower_mod, "device_present", side_effect=lambda path="": bool(towers) if not path
                              else any(p == path for _, p in towers)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return tower_mod.TowerController(settings, station=station)

    def test_right_station_opens_right_tower(self):
        opened = []
        tc = self.make(2, "", {1: {"stations": 2, "tower_usb_path": ""}}, [LEFT, RIGHT])
        with mock.patch.object(tower_mod, "TowerLight", side_effect=lambda **kw: opened.append(kw) or mock.Mock()):
            self.assertTrue(tc._try_open())
        self.assertEqual(opened, [{"backend": "auto", "path": RIGHT[1]}])

    def test_right_station_without_its_tower_stays_disconnected(self):
        tc = self.make(2, "", {1: {"stations": 2}}, [LEFT])
        with mock.patch.object(tower_mod, "TowerLight") as light:
            self.assertFalse(tc._try_open())
        light.assert_not_called()
        self.assertFalse(tc._present())

    def test_identify_flashes_then_restores(self):
        tc = self.make(1, "1-2.1", {1: {"stations": 2}}, [LEFT, RIGHT])
        dev = mock.Mock()
        with mock.patch.object(tower_mod, "TowerLight", return_value=dev):
            tc._try_open()
        tc.update_state("GREEN")
        dev.reset_mock()
        self.assertTrue(tc.identify(seconds=0))
        dev.set_tower.assert_called_with(yellow=tower_mod.LED_FLASH)
        tc._end_identify()
        dev.set_tower.assert_called_with(green=tower_mod.LED_ON)


if __name__ == "__main__":
    unittest.main()
