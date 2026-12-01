"""Vacuum hold cycle (D92 line): grab a glass that arrives, release a good
back to be turned over, grab the front, release on OK; an NG stays held until
a face scan, and a released glass is never grabbed again."""

import unittest

from app.vacuum import HOLD, IDLE, LOCKED, RELEASED, VacuumCycle


class Cycle(unittest.TestCase):
    def setUp(self):
        self.v = VacuumCycle(grab_s=0.5, rearm_s=1.0, lost_s=2.0)
        self.t = 0.0

    def see(self, side, dt=0.1, times=1):
        for _ in range(times):
            self.t += dt
            self.v.frame(side is not None, side, self.t)
        return self.v.on

    def grab(self, side):
        self.see(side, times=7)
        self.assertEqual(self.v.state, HOLD)

    def test_grabs_only_after_glass_is_steady(self):
        self.assertFalse(self.see("back", times=4))  # 0.3 s after the first sighting
        self.assertTrue(self.see("back", times=3))

    def test_a_blip_does_not_grab(self):
        self.see("back", times=3)
        self.see(None)
        self.assertFalse(self.see("back", times=3))

    def test_good_part(self):
        self.grab("back")
        self.v.judged("YELLOW", back_done=True)  # good back: turn over
        self.assertEqual(self.v.state, RELEASED)
        self.assertFalse(self.see("back", times=10))  # still the back: no re-grab
        self.grab("front")
        self.v.judged("GREEN", back_done=True)
        self.assertFalse(self.v.on)
        self.assertFalse(self.see("front", times=20))  # the same glass stays free
        self.see(None, times=12)  # gone > 1 s
        self.assertEqual(self.v.state, IDLE)
        self.grab("back")  # the next glass

    def test_ng_locks_until_face(self):
        self.grab("back")
        self.v.judged("RED")
        self.assertEqual(self.v.state, LOCKED)
        self.v.judged("GREEN")  # nothing but a face releases it
        self.see(None, times=30)
        self.assertTrue(self.v.on)
        self.v.face_reset()
        self.assertFalse(self.v.on)
        self.assertEqual(self.v.state, RELEASED)

    def test_standby_without_back_done_keeps_holding(self):
        self.grab("back")
        self.v.judged("YELLOW", back_done=False)
        self.assertTrue(self.v.on)

    def test_judged_ignored_unless_held(self):
        self.v.judged("RED")
        self.assertEqual(self.v.state, IDLE)

    def test_glass_gone_after_release_rearms(self):
        self.grab("back")
        self.v.judged("YELLOW", back_done=True)
        self.see(None, times=12)
        self.assertEqual(self.v.state, IDLE)

    def test_false_sighting_is_let_go(self):
        self.grab("back")
        self.see(None, times=15)  # nothing for 1.5 s: still held
        self.assertTrue(self.v.on)
        self.see(None, times=6)  # 2.1 s: it was never there
        self.assertFalse(self.v.on)
        self.assertEqual(self.v.state, IDLE)

    def test_locked_glass_is_never_let_go(self):
        self.grab("back")
        self.v.judged("RED")
        self.see(None, times=100)
        self.assertTrue(self.v.on)

    def test_stop_releases(self):
        self.grab("back")
        self.v.judged("RED")
        self.v.stop()
        self.assertFalse(self.v.on)
        self.assertEqual(self.v.state, IDLE)


if __name__ == "__main__":
    unittest.main()
