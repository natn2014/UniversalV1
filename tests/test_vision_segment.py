"""Part Check (AI seg) tool: side + item count judging and the failure cases,
with a fake segmentation predictor (no model or GPU needed)."""

import os
import unittest
from unittest import mock

import numpy as np

from app.vision import create
from app.vision.base import Tool
from app.vision.segment import SegmentTool, inside, poly_centroid
from app.vision.total import total_state

FRAME = np.zeros((400, 600, 3), np.uint8)
GLASS = np.array([[50, 350], [550, 350], [400, 50]], np.float32)  # triangle part


def square(cx, cy, r=10):
    return np.array([[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]], np.float32)


SPONGES_ON_GLASS = [square(110, 330), square(500, 330), square(400, 90)]


class FakePredictor:
    def __init__(self, detections):
        self.detections = detections
        self.calls = []

    def __call__(self, image, conf):
        self.calls.append((image.shape, conf))
        return self.detections


def tool_with(detections, **kw) -> SegmentTool:
    kw.setdefault("both_sides", False)  # one image judged alone; BothSides tests the sequence
    tool = create("segment", **kw)
    tool.predictor = FakePredictor(detections)
    return tool


def back(n=3, conf=0.9, side_conf=0.95):
    return [("glass_back", side_conf, GLASS)] + [("sponge", conf, p) for p in SPONGES_ON_GLASS[:n]]


class Geometry(unittest.TestCase):
    def test_centroid_and_inside(self):
        cx, cy = poly_centroid(square(100, 200))
        self.assertAlmostEqual(cx, 100, places=3)
        self.assertAlmostEqual(cy, 200, places=3)
        self.assertTrue(inside(GLASS, (300, 300), 0))
        self.assertFalse(inside(GLASS, (20, 20), 0))
        self.assertTrue(inside(GLASS, (300, 355), 10))  # just below the edge, within margin


class Judging(unittest.TestCase):
    def test_back_with_three_sponges_is_ok(self):
        res = tool_with(back(3)).run(FRAME)
        self.assertTrue(res.ok)
        self.assertEqual(res.value, 3)
        self.assertEqual(res.text, "BACK 3/3")
        self.assertEqual(res.extra["side"], "back")

    def test_missing_sponge_is_ng(self):
        for n in (0, 1, 2):
            res = tool_with(back(n)).run(FRAME)
            self.assertFalse(res.ok, n)
            self.assertEqual(res.value, n)
            self.assertEqual(res.extra["reason"], "item count")

    def test_front_when_back_expected_is_ng(self):
        res = tool_with([("glass_front", 0.9, GLASS)]).run(FRAME)
        self.assertFalse(res.ok)
        self.assertEqual(res.extra["reason"], "wrong side")
        self.assertIn("FRONT", res.text)

    def test_front_expected_ignores_count(self):
        res = tool_with([("glass_front", 0.9, GLASS)], expected_side="front").run(FRAME)
        self.assertTrue(res.ok)
        self.assertEqual(res.text, "FRONT")

    def test_any_side(self):
        self.assertTrue(tool_with([("glass_front", 0.9, GLASS)], expected_side="any").run(FRAME).ok)
        self.assertTrue(tool_with(back(3), expected_side="any").run(FRAME).ok)
        self.assertFalse(tool_with(back(2), expected_side="any").run(FRAME).ok)

    def test_sponge_off_the_glass_is_not_counted(self):
        dets = back(2) + [("sponge", 0.9, square(30, 30))]  # in the parts bin
        res = tool_with(dets).run(FRAME)
        self.assertEqual(res.value, 2)
        self.assertEqual(res.extra["outside"], 1)
        self.assertFalse(res.ok)

    def test_unsure_sponge_is_not_counted(self):
        dets = back(2) + [("sponge", 0.2, SPONGES_ON_GLASS[2])]
        self.assertEqual(tool_with(dets).run(FRAME).value, 2)

    def test_best_glass_decides_the_side(self):
        dets = [("glass_front", 0.6, GLASS), ("glass_back", 0.9, GLASS)] + back(3)[1:]
        res = tool_with(dets).run(FRAME)
        self.assertEqual(res.extra["side"], "back")
        self.assertTrue(res.ok)

    def test_count_range_from_low_high(self):
        self.assertTrue(tool_with(back(2), low=2, high=2).run(FRAME).ok)
        self.assertEqual(tool_with(back(2), low=2, high=2).run(FRAME).text, "BACK 2/2")

    def test_overlay_has_glass_and_items(self):
        res = tool_with(back(3)).run(FRAME)
        kinds = [o["type"] for o in res.overlay]
        self.assertEqual(kinds.count("poly"), 4)
        self.assertEqual(kinds.count("circle"), 3)
        fills = [o.get("fill") for o in res.overlay if o["type"] == "poly"]
        self.assertEqual(fills, ["green", "blue", "blue", "blue"])  # glass green, sponges blue



class EmptySeats(unittest.TestCase):
    """clip_empty: a clip seat seen without its sponge."""

    def test_empty_seat_is_drawn_red_and_not_counted(self):
        dets = back(2) + [("clip_empty", 0.8, SPONGES_ON_GLASS[2])]
        res = tool_with(dets).run(FRAME)
        self.assertEqual(res.value, 2)
        self.assertFalse(res.ok)
        self.assertEqual(res.extra["empty_seats"], 1)
        red = [o for o in res.overlay if o["type"] == "poly" and not o.get("fill")]
        self.assertEqual(len(red), 1)
        self.assertFalse(red[0]["ok"])

    def test_surer_empty_seat_beats_a_false_sponge(self):
        # The old failure: an empty seat also seen as a weak sponge (0.45).
        dets = back(2) + [("sponge", 0.45, SPONGES_ON_GLASS[2]), ("clip_empty", 0.7, SPONGES_ON_GLASS[2])]
        res = tool_with(dets).run(FRAME)
        self.assertEqual(res.value, 2)
        self.assertEqual(res.extra["empty_seats"], 1)

    def test_surer_sponge_beats_an_empty_seat(self):
        dets = back(3) + [("clip_empty", 0.5, SPONGES_ON_GLASS[2])]
        res = tool_with(dets).run(FRAME)
        self.assertTrue(res.ok)
        self.assertEqual(res.value, 3)
        self.assertEqual(res.extra["empty_seats"], 0)

    def test_empty_seat_off_the_glass_is_ignored(self):
        res = tool_with(back(3) + [("clip_empty", 0.9, square(30, 30))]).run(FRAME)
        self.assertTrue(res.ok)
        self.assertEqual(res.extra["empty_seats"], 0)

    def test_switched_off(self):
        dets = back(3) + [("clip_empty", 0.9, SPONGES_ON_GLASS[2])]
        res = tool_with(dets, empty_class="").run(FRAME)
        self.assertEqual(res.value, 3)
        self.assertEqual(res.extra["empty_seats"], 0)

FRONT = [("glass_front", 0.9, GLASS)]


class BothSides(unittest.TestCase):
    """Default rule: one glass is OK after its front and its back (3 sponges)."""

    def setUp(self):
        self.tool = create("segment")
        self.fake = FakePredictor([])
        self.tool.predictor = self.fake
        self.clock = [100.0]
        patcher = mock.patch("app.vision.segment.time.monotonic", lambda: self.clock[0])
        patcher.start()
        self.addCleanup(patcher.stop)

    def show(self, dets, dt=0.2):
        self.clock[0] += dt
        self.fake.detections = dets
        return self.tool.run(FRAME)

    def test_on_by_default(self):
        self.assertTrue(create("segment").both_sides)

    def test_back_then_front_is_ok(self):
        r = self.show(back(3))
        self.assertFalse(r.ok)
        self.assertTrue(r.extra["waiting"])
        self.assertIn("turn over: FRONT", r.text)
        self.assertEqual(total_state([r], None), "YELLOW")  # STANDBY, not NG
        r = self.show(FRONT)
        self.assertTrue(r.ok)
        self.assertEqual(r.text, "FRONT ✓ BACK ✓")
        self.assertEqual(total_state([r], None), "GREEN")

    def test_front_then_back_is_ok(self):
        self.assertIn("turn over: BACK", self.show(FRONT).text)
        self.assertTrue(self.show(back(3)).ok)

    def test_missing_sponge_is_ng_at_once(self):
        self.show(FRONT)
        r = self.show(back(2))
        self.assertFalse(r.ok)
        self.assertFalse(r.extra["waiting"])
        self.assertEqual(total_state([r], None), "RED")
        self.assertFalse(self.show(FRONT).ok)  # the back must be shown again, fixed

    def test_only_one_side_never_ok(self):
        for _ in range(5):
            self.assertFalse(self.show(back(3)).ok)

    def test_next_part_starts_fresh_after_ok(self):
        self.show(back(3)); self.assertTrue(self.show(FRONT).ok)
        self.show([])  # the glass is taken away
        self.assertFalse(self.show(FRONT).ok)

    def test_half_checked_part_forgotten_after_reset_time(self):
        self.show(back(3))
        self.show([], dt=1.0)
        self.assertTrue(self.show(FRONT).ok)  # short gap (turning over): still the same part
        self.tool.reset_sides()
        self.show(back(3))
        self.show([], dt=5.0)  # gone longer than reset_s
        self.assertFalse(self.show([], dt=0.1).ok)
        self.assertFalse(self.show(FRONT).ok)


class BackFirst(unittest.TestCase):
    """side_order back_first (vacuum-hold line): sponges first, then the front."""

    def setUp(self):
        BothSides.setUp(self)
        self.tool.side_order = "back_first"

    show = BothSides.show

    def test_front_first_waits_and_is_not_remembered(self):
        r = self.show(FRONT)
        self.assertFalse(r.ok)
        self.assertTrue(r.extra["waiting"])
        self.assertFalse(r.extra["back_done"])
        self.assertEqual(r.extra["checklist"]["next"], "BACK")
        self.assertIsNone(r.extra["checklist"]["front"])
        self.assertEqual(total_state([r], None), "YELLOW")
        r = self.show(back(3))  # the earlier front doesn't count: still turn over
        self.assertTrue(r.extra["waiting"])
        self.assertTrue(r.extra["back_done"])
        self.assertTrue(self.show(FRONT).ok)

    def test_back_ng_at_once(self):
        r = self.show(back(2))
        self.assertFalse(r.ok)
        self.assertFalse(r.extra["waiting"])
        self.assertFalse(r.extra["back_done"])
        self.assertEqual(total_state([r], None), "RED")

    def test_default_order_is_any(self):
        self.assertEqual(create("segment").side_order, "any")
        self.assertEqual(create("segment").to_dict()["side_order"], "any")


class Failures(unittest.TestCase):
    def test_no_part(self):
        res = tool_with([("sponge", 0.9, SPONGES_ON_GLASS[0])]).run(FRAME)
        self.assertFalse(res.ok)
        self.assertEqual(res.text, "no part")
        self.assertTrue(res.extra["absent"])  # empty table: STANDBY, not NG
        from app.vision.total import total_state
        self.assertEqual(total_state([res], None), "YELLOW")

    def test_no_model_chosen(self):
        res = create("segment").run(FRAME)
        self.assertFalse(res.ok)
        self.assertIn("segmentation model", res.text)

    def test_model_missing(self):
        res = create("segment", model="nowhere/best.pt").run(FRAME)
        self.assertFalse(res.ok)
        self.assertIn("not found", res.text)


class Saving(unittest.TestCase):
    def test_round_trip(self):
        tool = create("segment", name="Sponge", model="weights/d92_quarter_glass_seg.pt",
                      expected_side="front", conf=0.6)
        again = Tool.from_dict(tool.to_dict())
        self.assertIsInstance(again, SegmentTool)
        self.assertEqual((again.model, again.expected_side, again.conf),
                         ("weights/d92_quarter_glass_seg.pt", "front", 0.6))
        self.assertEqual((again.low, again.high), (3.0, 3.0))
        self.assertTrue(SegmentTool.SLOW)


class EngineImgsz(unittest.TestCase):
    """A TensorRT .engine (built on the Jetson) has no checkpoint: its
    image size comes from the JSON header Ultralytics writes before it."""

    def test_reads_header(self):
        import json
        import tempfile
        from app.vision.segment import _engine_imgsz
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.engine")
            meta = json.dumps({"imgsz": [1600, 1600], "task": "segment"}).encode()
            with open(path, "wb") as f:
                f.write(len(meta).to_bytes(4, "little") + meta + b"\x00engine-bytes")
            self.assertEqual(_engine_imgsz(path), 1600)
            with open(path, "wb") as f:
                f.write(b"\xff\xff\xff\x7fjunk")
            self.assertIsNone(_engine_imgsz(path))
            self.assertIsNone(_engine_imgsz(os.path.join(d, "missing.engine")))

    def test_engine_is_loaded_with_the_task_from_its_header(self):
        """Ultralytics would guess "detect" from the file name, also for seg."""
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from app import optional_deps
        from app.vision import segment
        for task in ("segment", "detect"):
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "m.engine"
                meta = json.dumps({"imgsz": [1280, 1280], "task": task}).encode()
                path.write_bytes(len(meta).to_bytes(4, "little") + meta + b"engine-bytes")
                fake = mock.Mock(return_value=SimpleNamespace(task=task, overrides={}, ckpt=None))
                with mock.patch.object(optional_deps, "YOLO", fake):
                    segment.clear_models()
                    segment.get_predictor(path)
                    segment.clear_models()
                self.assertEqual(fake.call_args.kwargs, {"task": task})


class BoxModel(unittest.TestCase):
    """A detection model (no masks): each box becomes a 4-corner outline,
    and the tool judges it like a seg model's."""

    def _model(self, rows, masks=None):
        import torch
        from types import SimpleNamespace
        t = torch.tensor(rows, dtype=torch.float32)  # x1 y1 x2 y2 conf cls
        boxes = type("B", (), {"xyxy": t[:, :4], "conf": t[:, 4], "cls": t[:, 5], "__len__": lambda self: len(t)})()
        result = SimpleNamespace(boxes=boxes, masks=masks, names={0: "glass_front", 1: "glass_back", 2: "sponge"})
        return SimpleNamespace(predict=lambda image, **kw: [result])

    def test_boxes_as_outlines(self):
        from app.vision.segment import YoloSegPredictor
        model = self._model([[100, 100, 900, 700, 0.9, 1], [200, 200, 240, 240, 0.8, 2],
                             [500, 300, 540, 340, 0.7, 2], [700, 500, 740, 540, 0.6, 2]])
        dets = YoloSegPredictor(model)(np.zeros((800, 1000, 3), np.uint8), 0.25)
        self.assertEqual([d[0] for d in dets], ["glass_back", "sponge", "sponge", "sponge"])
        self.assertEqual(dets[0][2].tolist(), [[100, 100], [900, 100], [900, 700], [100, 700]])
        tool = create("segment", expected_side="back", both_sides=False, low=3, high=3)
        tool.predictor = YoloSegPredictor(model)
        res = tool.run(np.zeros((800, 1000, 3), np.uint8))
        self.assertTrue(res.ok)
        self.assertEqual(int(res.value), 3)

if __name__ == "__main__":
    unittest.main()
