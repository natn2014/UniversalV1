"""Standard-mark dataset generator and the job's Required Marks (judgement,
Settings card, Monitor "Missing" label), offscreen with settings in a temp dir."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

import app.jobs as jobs_mod  # noqa: E402
import app.paths as paths_mod  # noqa: E402
import app.settings as settings_mod  # noqa: E402
import app.tabs.monitor_tab as monitor_mod  # noqa: E402
from app.context import AppContext  # noqa: E402
from app.judgement import DetectionFilters  # noqa: E402
from app.marking.classes import STANDARD_CLASSES, read_classes_file  # noqa: E402
from app.tabs.monitor_tab import MonitorTab  # noqa: E402
from app.theme import NG_RED, OK_GREEN  # noqa: E402
from app.tabs.settings_tab import SettingsTab  # noqa: E402
from app.yolo_labels import read_yolo_label_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from make_synthetic_mark import make_dataset  # noqa: E402

APP = QApplication.instance() or QApplication([])


def det(cls, conf=0.9):
    return {"class_name": cls, "conf": conf, "x1": 10, "y1": 10, "x2": 40, "y2": 40, "label": cls}


class Dataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "a"
        cls.truth = make_dataset(cls.root, 20, seed=1, size=(640, 360))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_train_tab_layout(self):
        self.assertEqual(read_classes_file(self.root), STANDARD_CLASSES)
        self.assertEqual(len(list((self.root / "images").glob("*.jpg"))), 20)
        self.assertEqual(len(list((self.root / "labels").glob("*.txt"))), 20)

    def test_labels_are_valid_and_match_truth(self):
        for entry in self.truth:
            stem = Path(entry["image"]).stem
            boxes = read_yolo_label_file(self.root / "labels" / f"{stem}.txt")
            for b in boxes:
                self.assertLess(b["cls_id"], len(STANDARD_CLASSES))
                for v in (b["cx"], b["cy"], b["w"], b["h"]):
                    self.assertTrue(0.0 <= v <= 1.0, (stem, b))
                self.assertGreater(b["w"] * b["h"], 0)
            self.assertEqual(sorted({STANDARD_CLASSES[b["cls_id"]] for b in boxes}), entry["present"])
            self.assertFalse(set(entry["present"]) & set(entry["absent"]))

    def test_same_seed_same_labels(self):
        other = Path(self.tmp.name) / "b"
        make_dataset(other, 5, seed=1, size=(640, 360))
        for i in range(1, 6):
            name = f"labels/mark_{i:04d}.txt"
            self.assertEqual((other / name).read_text(), (self.root / name).read_text())

    def test_every_class_is_drawn(self):
        root = Path(self.tmp.name) / "all"
        truth = make_dataset(root, 60, seed=2, size=(640, 360))
        seen = {c for t in truth for c in t["present"]}
        self.assertEqual(seen, set(STANDARD_CLASSES))

    def test_agc_layout_order(self):
        import numpy as np
        import make_synthetic_mark as g
        for seed in range(20):
            rng = np.random.default_rng(seed)
            _, boxes = g.agc_layout(g.Pen(rng), rng)
            top = {}
            for k, (x1, y1, x2, y2) in boxes:
                top.setdefault(k, y1)
            if "logo_agc" in top and "e_mark" in top:
                self.assertLess(top["logo_agc"], top["e_mark"])
            if "e_mark" in top and "date_code" in top:
                self.assertLess(top["e_mark"], top["date_code"])

    def test_background_images_have_an_empty_label_file(self):
        with mock.patch("make_synthetic_mark.BACKGROUND_SHARE", 1.0):
            root = Path(self.tmp.name) / "bg"
            truth = make_dataset(root, 2, seed=3, size=(320, 180))
        self.assertEqual([t["present"] for t in truth], [[], []])
        self.assertEqual((root / "labels" / "mark_0001.txt").read_text(), "")


class Prelabel(unittest.TestCase):
    def test_writes_model_boxes_and_classes(self):
        from types import SimpleNamespace
        from prelabel_marks import prelabel
        box = SimpleNamespace(cls=1, xyxy=[SimpleNamespace(tolist=lambda: [10.0, 20.0, 30.0, 60.0])])
        model = SimpleNamespace(names={0: "e_mark", 1: "dot"},
                                predict=lambda *a, **k: [SimpleNamespace(orig_shape=(100, 200), boxes=[box])])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            for name in ("a.png", "b.png", "notes.txt"):
                (root / "images" / name).write_bytes(b"")
            (root / "labels").mkdir()
            (root / "labels" / "b.txt").write_text("0 0.5 0.5 0.1 0.1\n")
            self.assertEqual(prelabel(model, root), {"a": 1})
            self.assertEqual(read_classes_file(root), ["e_mark", "dot"])
            self.assertEqual(read_yolo_label_file(root / "labels" / "a.txt"),
                             [{"cls_id": 1, "cx": 0.1, "cy": 0.4, "w": 0.1, "h": 0.4}])
            self.assertEqual((root / "labels" / "b.txt").read_text(), "0 0.5 0.5 0.1 0.1\n")  # kept


class Judge(unittest.TestCase):
    def test_required_marks(self):
        f = DetectionFilters(judge_mode="required", required_classes={"e_mark", "tis_mark"})
        self.assertEqual(f.judge([det("e_mark"), det("tis_mark"), det("dot")]), "GREEN")
        self.assertEqual(f.judge([det("e_mark"), det("dot")]), "RED")
        self.assertEqual(f.missing([det("e_mark"), det("dot")]), ["tis_mark"])
        self.assertEqual(f.judge([]), "YELLOW")
        self.assertEqual(f.missing([]), [])

    def test_nothing_required_keeps_target_logic(self):
        f = DetectionFilters(target_class_1="e_mark")
        self.assertEqual(f.judge([det("e_mark")]), "GREEN")
        self.assertEqual(f.judge([det("dot")]), "RED")
        self.assertEqual(f.missing([det("dot")]), [])


class JudgeMode(unittest.TestCase):
    def filters(self, mode="required"):
        return DetectionFilters(judge_mode=mode, confidence_threshold=0.5, selected_classes={"e_mark", "tis_mark", "dot"},
                                required_classes={"e_mark", "tis_mark"}, mark_conf={"e_mark": 0.25, "tis_mark": 0.6})

    def test_detection_mode_ignores_required_marks(self):
        f = self.filters("detection")
        f.target_class_1 = "dot"
        self.assertEqual(f.judge(f.apply([det("dot")])), "GREEN")
        self.assertEqual(f.missing(f.apply([det("dot")])), [])
        self.assertEqual(f.mark_results([det("dot")]), [])
        self.assertEqual(f.apply([det("e_mark", 0.3)]), [])  # the slider's 0.5 for every class

    def test_each_mark_has_its_own_confidence(self):
        f = self.filters()
        self.assertEqual(f.judge(f.apply([det("e_mark", 0.3), det("tis_mark", 0.7)])), "GREEN")
        self.assertEqual(f.judge(f.apply([det("e_mark", 0.3), det("tis_mark", 0.55)])), "RED")
        self.assertEqual(f.missing(f.apply([det("e_mark", 0.3), det("tis_mark", 0.55)])), ["tis_mark"])
        self.assertEqual(f.apply([det("dot", 0.45)]), [])  # not required: the slider's 0.5

    def test_mark_results_rows(self):
        f = self.filters()
        self.assertEqual(f.mark_results([det("e_mark", 0.3), det("e_mark", 0.8), det("tis_mark", 0.55)]), [
            {"class_name": "e_mark", "conf": 0.8, "min_conf": 0.25, "ok": True},
            {"class_name": "tis_mark", "conf": 0.55, "min_conf": 0.6, "ok": False}])
        rows = f.mark_results([det("e_mark", 0.8)])
        self.assertEqual([(r["conf"], r["ok"]) for r in rows], [(0.8, True), (None, False)])
        self.assertEqual([r["ok"] for r in f.mark_results([det("dot", 0.1)])], [None, None])  # no part


class InspectionTypes(unittest.TestCase):
    def test_kinds_from_a_job(self):
        from app.jobs import inspection_types
        model = {"model_path": "weights/standard_marks_v8.pt"}
        self.assertEqual(inspection_types({}), [])
        self.assertEqual(inspection_types(model), ["ai"])
        self.assertEqual(inspection_types({**model, "judge_mode": "required", "required_classes": ["e_mark"]}), ["mark"])
        self.assertEqual(inspection_types({**model, "judge_mode": "required"}), ["ai"])  # none ticked
        self.assertEqual(inspection_types({**model, "required_classes": ["e_mark"]}), ["mark"])  # older job
        self.assertEqual(inspection_types({**model, "judge_mode": "detection", "required_classes": ["e_mark"]}), ["ai"])
        self.assertEqual(inspection_types({"tools": [{"kind": "width"}]}), ["vision"])
        self.assertEqual(inspection_types({**model, "judge_mode": "required", "required_classes": ["e_mark"],
                                           "tools": [{"kind": "width"}]}), ["mark", "vision"])


class TabsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [
            mock.patch.object(settings_mod, "APP_SETTINGS_FILE", Path(self.tmp.name) / "app_settings.json"),
            mock.patch.object(monitor_mod, "save_ng_image", mock.Mock()),
            # No mark model: switching to Required Marks keeps the test's classes.
            mock.patch.object(paths_mod, "MARK_MODEL_PATH", Path(self.tmp.name) / "missing.pt"),
        ]
        for p in self.patches:
            p.start()
        self.ctx = AppContext()
        self.ctx.settings.set(mark_hold_ms=0)  # judged per frame here; MarkHoldMonitor tests the hold
        self.ctx.settings.commit()
        self.settings = SettingsTab(self.ctx)
        self.ctx.model_classes = ["dot", "e_mark", "tis_mark"]
        self.ctx.model_classes_changed.emit(self.ctx.model_classes)

    def tearDown(self):
        self.settings.deleteLater()
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def ticked(self):
        return {c.text() for c in self.settings._required_checkboxes() if c.isChecked()}


class SettingsCard(TabsTest):
    def test_checkboxes_per_class_none_ticked(self):
        self.assertEqual([c.text() for c in self.settings._required_checkboxes()], ["dot", "e_mark", "tis_mark"])
        self.assertEqual(self.ticked(), set())
        self.assertEqual(self.ctx.filters.required_classes, set())

    def test_teach_from_current_part(self):
        self.ctx.last_detections = [det("e_mark"), det("tis_mark"), det("e_mark")]
        with mock.patch.object(QMessageBox, "question", return_value=QMessageBox.Yes) as ask:
            self.settings.teach_required_marks()
        self.assertIn("e_mark, tis_mark", ask.call_args[0][2])
        self.assertEqual(self.ticked(), {"e_mark", "tis_mark"})
        self.assertEqual(self.ctx.filters.required_classes, {"e_mark", "tis_mark"})

    def test_teach_without_a_frame_changes_nothing(self):
        with mock.patch.object(QMessageBox, "information") as info:
            self.settings.teach_required_marks()
        info.assert_called_once()
        self.assertEqual(self.ticked(), set())

    def test_saved_with_the_job(self):
        self.settings.set_required_marks(["dot", "tis_mark"])
        config = self.settings.collect_config()
        self.assertEqual(config["required_classes"], ["dot", "tis_mark"])
        self.settings.set_required_marks([])
        self.settings.apply_config(config)
        self.assertEqual(self.ctx.filters.required_classes, {"dot", "tis_mark"})
        self.settings.apply_config({k: v for k, v in config.items() if k != "required_classes"})
        self.assertEqual(self.ctx.filters.required_classes, set())  # older job: nothing required


class Switch(TabsTest):
    def test_switch_shows_the_controls_of_its_mode(self):
        self.assertEqual(self.ctx.filters.judge_mode, "detection")
        self.assertFalse(self.settings.target_box.isHidden())
        self.assertTrue(self.settings.required_card.isHidden())
        self.settings.judge_mode_buttons["required"].click()
        self.assertEqual(self.ctx.filters.judge_mode, "required")
        self.assertTrue(self.settings.target_box.isHidden())
        self.assertFalse(self.settings.required_card.isHidden())

    def test_min_conf_per_mark(self):
        spin = self.settings._mark_conf_spins["tis_mark"]
        self.assertFalse(spin.isEnabled())
        self.settings.set_required_marks(["tis_mark"])
        self.assertTrue(spin.isEnabled())
        spin.setValue(65)
        self.assertEqual(self.ctx.filters.mark_conf["tis_mark"], 0.65)

    def test_saved_with_the_job(self):
        self.settings.set_judge_mode("required")
        self.settings.set_required_marks(["e_mark", "tis_mark"])
        self.settings.set_mark_conf({"e_mark": 0.3, "tis_mark": 0.7})
        config = self.settings.collect_config()
        self.assertEqual(config["judge_mode"], "required")
        self.assertEqual(config["mark_conf"], {"e_mark": 0.3, "tis_mark": 0.7})
        self.settings.set_judge_mode("detection")
        self.settings.set_mark_conf({"e_mark": 0.9})
        self.settings.apply_config(config)
        self.assertEqual(self.ctx.filters.judge_mode, "required")
        self.assertEqual(self.ctx.filters.mark_conf["e_mark"], 0.3)

    def test_older_job(self):
        old = {"confidence_threshold": 0.45, "required_classes": ["e_mark"]}
        self.settings.apply_config(old)
        self.assertEqual(self.ctx.filters.judge_mode, "required")  # ticked marks decided before
        self.assertEqual(self.ctx.filters.mark_conf["e_mark"], 0.45)  # with the slider's confidence
        self.settings.apply_config({"confidence_threshold": 0.45})
        self.assertEqual(self.ctx.filters.judge_mode, "detection")


class MarkModelAndJobSave(TabsTest):
    def setUp(self):
        super().setUp()
        self.model = Path(self.tmp.name) / "standard_marks_v8.pt"
        self.model.write_bytes(b"")
        self.configs = Path(self.tmp.name) / "part_configs"
        for p in (mock.patch.object(paths_mod, "MARK_MODEL_PATH", self.model),
                  mock.patch.object(jobs_mod, "PART_CONFIGS_DIR", self.configs),
                  mock.patch.object(jobs_mod, "LAST_PART_FILE", self.configs / ".last_part"),
                  mock.patch.object(type(self.ctx), "load_model", autospec=True)):
            self.patches.append(p)
            p.start()

    def test_switch_to_required_marks_loads_the_mark_model(self):
        self.settings.judge_mode_buttons["required"].click()
        self.ctx.load_model.assert_called_once_with(self.ctx, self.model)
        self.settings.judge_mode_buttons["detection"].click()
        self.ctx.load_model.assert_called_once()  # back to AI Detection: no load

    def test_required_marks_job_opens_with_the_mark_model(self):
        self.settings.apply_config({"model_path": "weights/standard_marks_v6.pt", "judge_mode": "required",
                                    "required_classes": ["e_mark"]})
        self.ctx.load_model.assert_called_once_with(self.ctx, self.model)
        self.ctx.load_model.reset_mock()
        self.settings.apply_config({"model_path": None, "required_classes": ["e_mark"]})  # older job
        self.ctx.load_model.assert_called_once_with(self.ctx, self.model)
        self.ctx.load_model.reset_mock()
        self.settings.apply_config({"model_path": None, "judge_mode": "detection"})
        self.ctx.load_model.assert_not_called()

    def test_edits_are_saved_on_save(self):
        self.ctx.set_current_part("MarkTest")
        self.settings.set_judge_mode("required")
        self.settings.set_required_marks(["e_mark", "tis_mark"])
        self.settings._mark_conf_spins["tis_mark"].setValue(70)
        self.assertIsNone(jobs_mod.load_part_config("MarkTest"))  # nothing written before Save
        self.assertIn("required_classes", self.settings.unsaved_changes())
        self.settings.save()
        saved = jobs_mod.load_part_config("MarkTest")
        self.assertEqual((saved["judge_mode"], saved["required_classes"], saved["mark_conf"]["tis_mark"]),
                         ("required", ["e_mark", "tis_mark"], 0.7))
        self.assertEqual(self.settings.unsaved_changes(), [])

    def test_applying_a_job_does_not_save_it(self):
        self.ctx.set_current_part("MarkTest")
        self.settings.apply_config({"judge_mode": "detection", "confidence_threshold": 0.3})
        self.assertEqual(self.settings.unsaved_changes(), [])
        self.assertIsNone(jobs_mod.load_part_config("MarkTest"))


class MonitorMarks(TabsTest):
    def test_mark_table_like_the_tool_table(self):
        tab = MonitorTab(self.ctx)
        image = QImage(200, 100, QImage.Format_RGB888)
        image.fill(QColor("#202020"))
        self.ctx.filters.selected_classes = {"dot", "e_mark", "tis_mark"}
        self.assertFalse(tab.table.isHidden())
        self.assertTrue(tab.mark_table.isHidden())
        self.settings.set_judge_mode("required")
        self.settings.set_required_marks(["e_mark", "tis_mark"])
        self.settings.set_mark_conf({"e_mark": 0.5, "tis_mark": 0.8})
        tab._reset_judgement()
        tab.on_frame(image, [det("e_mark", 0.9), det("tis_mark", 0.6)], [])
        self.assertTrue(tab.table.isHidden())
        self.assertFalse(tab.mark_table.isHidden())
        cells = [[tab.mark_table.item(r, c).text() for c in range(4)] for r in range(tab.mark_table.rowCount())]
        self.assertEqual(cells, [["e_mark", "0.90", "0.50", "OK"], ["tis_mark", "0.60", "0.80", "NG"]])
        self.assertEqual(tab.mark_table.item(1, 3).background().color().name(), QColor(NG_RED).name())
        self.assertEqual(tab.mark_table.item(0, 3).background().color().name(), QColor(OK_GREEN).name())
        self.assertEqual(tab._latch.state, "RED")
        tab.deleteLater()

    def test_vision_only_job_hides_model_and_ai_table(self):
        """D92 Part Check: no AI model, image tools only: no "Model: —" line
        and no empty AI table (room for the image on a 10" screen)."""
        from app.vision import create
        tab = MonitorTab(self.ctx)
        self.assertFalse(tab.model_label.isHidden())
        self.ctx.set_tools([create("segment", model="nowhere.pt")])
        self.assertTrue(tab.model_label.isHidden())
        self.assertTrue(tab.table.isHidden())
        self.assertTrue(tab.ai_header.isHidden())
        self.ctx.set_tools([])
        self.assertFalse(tab.model_label.isHidden())
        tab.deleteLater()

    def test_vacuum_hold_cycle(self):
        """Relay DO "vacuum": grab the glass, trigger judges it, NG keeps it
        held until Confirm NG (or a face), OK lets it go."""
        from app.vacuum import VacuumCycle
        from app.vision.base import ToolResult
        restart = mock.patch("app.relay_io.RelayIOController.restart")  # no real board
        restart.start()
        self.addCleanup(restart.stop)
        self.ctx.settings.set(relay_di_roles={"1": "trigger", "2": "confirm_ng"}, relay_do_roles={"3": "vacuum"})
        self.ctx.settings.set(relay_enabled=True)
        tab = MonitorTab(self.ctx)
        writes = []
        self.ctx.relay.write = lambda ch, on: writes.append((ch, on))
        tab._vacuum = VacuumCycle(grab_s=0.0, rearm_s=0.0)
        image = QImage(200, 100, QImage.Format_RGB888)
        image.fill(QColor("#202020"))

        def part(side, ok, back_done=False, waiting=False):
            return [ToolResult("pc", "segment", 3.0, ok, extra={"side": side, "back_done": back_done,
                                                                 "waiting": waiting})]
        with mock.patch.object(self.ctx.worker, "isRunning", return_value=True):
            tab._on_relay_input("trigger")  # no glass yet: ignored
            self.assertFalse(tab._latch.armed)
            tab.on_frame(image, [], part("back", False))  # glass arrives: vacuum ON
            self.assertEqual(writes[-1], (3, True))
            tab._on_relay_input("trigger")
            tab.on_frame(image, [], part("back", False))  # back NG
            self.assertEqual(tab._latch.state, "RED")
            self.assertTrue(tab._vacuum_on)  # locked
            tab._on_relay_input("confirm_ng")
            self.assertEqual(writes[-1], (3, False))
            tab.on_frame(image, [], part(None, False))  # gone: re-armed (rearm 0 s)
            tab.on_frame(image, [], part("back", False, waiting=True))  # next glass
            self.assertTrue(tab._vacuum_on)
            tab._on_relay_input("trigger")
            tab.on_frame(image, [], part("back", False, back_done=True, waiting=True))  # good back
            self.assertFalse(tab._vacuum_on)  # released to turn over
            tab.on_frame(image, [], part("front", False, back_done=True, waiting=True))
            self.assertTrue(tab._vacuum_on)  # front: held again
            tab._on_relay_input("trigger")
            tab.on_frame(image, [], part("front", True, back_done=True))  # OK
            self.assertEqual(tab._latch.state, "GREEN")
            self.assertFalse(tab._vacuum_on)
        tab.deleteLater()

    def test_inspection_type_in_the_info_strip(self):
        tab = MonitorTab(self.ctx)
        self.assertNotIn("Inspection", tab.monitor_info_label.text())  # no model loaded
        with mock.patch.object(type(self.ctx), "model_path", new_callable=mock.PropertyMock,
                               return_value=Path("weights/standard_marks_v8.pt")):
            tab._refresh_monitor_info()
            self.assertIn("AI Detection", tab.monitor_info_label.text())
            self.settings.set_judge_mode("required")
            self.settings.set_required_marks(["e_mark"])
            tab._show_judge_mode()
            self.assertIn("Mark Inspection", tab.monitor_info_label.text())
            self.assertIn("badge_mark.svg", tab.monitor_info_label.text())
        tab.deleteLater()


class Hold(unittest.TestCase):
    """MarkHold: a mark OK in the last hold_s stays OK; NG only after."""

    def rows(self, **ok):
        return [{"class_name": n, "conf": 0.9 if v else None, "min_conf": 0.4, "ok": v} for n, v in ok.items()]

    def test_dropout_shorter_than_hold_stays_ok(self):
        from app.judgement import MarkHold, held_missing, held_state
        h = MarkHold()
        self.assertEqual(held_state(h.update(self.rows(e_mark=True, tis_mark=True), True, 0.0, 1.0)), "GREEN")
        held = h.update(self.rows(e_mark=True, tis_mark=False), True, 0.5, 1.0)
        self.assertEqual((held_state(held), held[1].get("held")), ("GREEN", True))
        self.assertEqual(held[1]["conf"], 0.9)  # the last good row is shown
        held = h.update(self.rows(e_mark=True, tis_mark=False), True, 1.2, 1.0)  # not OK for > 1 s
        self.assertEqual((held_state(held), held_missing(held)), ("RED", ["tis_mark"]))
        held = h.update(self.rows(e_mark=True, tis_mark=True), True, 1.3, 1.0)
        self.assertEqual(held_state(held), "GREEN")

    def test_arrival_grace_then_ng(self):
        from app.judgement import MarkHold, held_state
        h = MarkHold()
        self.assertEqual(held_state(h.update(self.rows(e_mark=True, tis_mark=False), True, 10.0, 1.0)), "YELLOW")
        self.assertEqual(held_state(h.update(self.rows(e_mark=True, tis_mark=False), True, 10.6, 1.0)), "YELLOW")
        self.assertEqual(held_state(h.update(self.rows(e_mark=True, tis_mark=False), True, 11.1, 1.0)), "RED")

    def test_new_part_does_not_inherit(self):
        from app.judgement import MarkHold, held_state
        h = MarkHold()
        h.update(self.rows(e_mark=True, tis_mark=True), True, 0.0, 1.0)
        none = self.rows(e_mark=None, tis_mark=None)
        self.assertEqual(held_state(h.update(none, False, 0.4, 1.0)), "GREEN")  # part lost briefly: still held
        self.assertEqual(held_state(h.update(none, False, 1.5, 1.0)), "YELLOW")  # gone: start over
        held = h.update(self.rows(e_mark=True, tis_mark=False), True, 1.6, 1.0)  # next part, TIS missing
        self.assertNotIn(True, [r.get("held") for r in held])
        h.update(self.rows(e_mark=True, tis_mark=False), True, 2.2, 1.0)  # frames keep coming
        self.assertEqual(held_state(h.update(self.rows(e_mark=True, tis_mark=False), True, 2.7, 1.0)), "RED")

    def test_reset_on_trigger_and_hold_off(self):
        from app.judgement import MarkHold, held_state
        h = MarkHold()
        h.update(self.rows(e_mark=True, tis_mark=True), True, 0.0, 1.0)
        h.reset(0.2)  # a trigger: this part is judged from scratch
        self.assertEqual(held_state(h.update(self.rows(e_mark=True, tis_mark=False), True, 0.3, 1.0)), "YELLOW")
        rows = self.rows(e_mark=True, tis_mark=False)
        self.assertIs(MarkHold().update(rows, True, 0.0, 0.0), rows)  # hold 0: per frame

    def test_short_name_read_is_held(self):
        from app.judgement import MarkHold, held_short_name
        h = MarkHold()
        good = [{"class_name": "short_name", "conf": 0.9, "min_conf": 0.4, "ok": True, "read": "T1",
                 "expected": "T1", "ocr_state": "ok"}]
        bad = [dict(good[0], ok=False, read="TA", ocr_state="ng")]
        h.update(good, True, 0.0, 1.0)
        self.assertEqual(held_short_name(h.update(bad, True, 0.5, 1.0))["state"], "ok")
        h.update(bad, True, 1.0, 1.0)
        self.assertEqual(held_short_name(h.update(bad, True, 1.6, 1.0))["state"], "ng")


class MarkHoldMonitor(TabsTest):
    def test_table_and_verdict_ride_out_a_dropout(self):
        self.ctx.settings.set(mark_hold_ms=1000, state_hold_ms=0)
        tab = MonitorTab(self.ctx)
        image = QImage(200, 100, QImage.Format_RGB888)
        image.fill(QColor("#202020"))
        self.ctx.filters.selected_classes = {"dot", "e_mark", "tis_mark"}
        self.settings.set_judge_mode("required")
        self.settings.set_required_marks(["e_mark", "tis_mark"])
        tab._reset_judgement()
        clock = [100.0]
        with mock.patch.object(monitor_mod.time, "monotonic", side_effect=lambda: clock[0]):
            tab.on_frame(image, [det("e_mark"), det("tis_mark")], [])
            self.assertEqual(tab._latch.state, "GREEN")
            clock[0] = 100.5
            tab.on_frame(image, [det("e_mark")], [])  # TIS lost for half a second
            self.assertEqual(tab._latch.state, "GREEN")
            self.assertEqual(tab.missing_label.text(), "")
            self.assertEqual(tab.mark_table.item(1, 3).text(), "OK")
            clock[0] = 101.0
            tab.on_frame(image, [det("e_mark")], [])
            clock[0] = 101.6
            tab.on_frame(image, [det("e_mark")], [])  # gone for more than a second
            self.assertEqual(tab._latch.state, "RED")
            self.assertEqual(tab.missing_label.text(), "")  # the per-class list was dropped; verdict still flips
            self.assertEqual(tab.mark_table.item(1, 3).text(), "NG")
        tab.deleteLater()


class MonitorMissing(TabsTest):
    def test_missing_marks_still_ng_without_a_label(self):
        """The Monitor no longer lists missing classes as text (removed per request),
        but the Required Marks table and verdict still reflect them."""
        tab = MonitorTab(self.ctx)
        image = QImage(200, 100, QImage.Format_RGB888)
        image.fill(QColor("#202020"))
        self.ctx.filters.selected_classes = {"dot", "e_mark", "tis_mark"}
        self.settings.set_judge_mode("required")
        self.settings.set_required_marks(["e_mark", "tis_mark"])
        tab._reset_judgement()
        tab.on_frame(image, [det("e_mark")], [])
        self.assertEqual(tab._latch.state, "RED")
        self.assertEqual(tab.missing_label.text(), "")
        self.assertEqual([d["class_name"] for d in self.ctx.last_detections], ["e_mark"])
        tab._reset_judgement()
        tab.on_frame(image, [det("e_mark"), det("tis_mark")], [])
        self.assertEqual(tab._latch.state, "GREEN")
        self.assertEqual(tab.missing_label.text(), "")
        tab.deleteLater()


if __name__ == "__main__":
    unittest.main()
