"""Vacuum hold for one station: when to grab and release the part (no Qt).

The D92 line holds each glass on its table with a vacuum solenoid (a relay DO
with the "vacuum" role) while it is inspected:

1. A glass appears (the Part Check sees it for GRAB_S) -> vacuum ON.
2. Trigger -> the back is judged. Good back -> release, so it can be turned
   over. NG -> stays held (LOCKED) until an allowed face scan.
3. The front shows -> vacuum ON again; trigger -> OK -> release.

A held glass that is not seen for LOST_S (a false sighting, or it was taken
off) is let go; an NG glass (LOCKED) is never let go without a face.
After a release the same glass is not grabbed again: the vacuum waits for a
new glass (no glass for REARM_S), or, after a good back, for the front side.
Times are passed in, so the cycle is testable without a clock.
"""

from typing import Optional

GRAB_S = 0.5  # glass seen this long before the vacuum grabs it
REARM_S = 1.0  # no glass this long = the next glass is a new one
LOST_S = 2.0  # HOLD with no glass this long = it was never there (a false sighting): let go

IDLE, HOLD, LOCKED, RELEASED = "idle", "hold", "locked", "released"


class VacuumCycle:
    def __init__(self, grab_s: float = GRAB_S, rearm_s: float = REARM_S, lost_s: float = LOST_S) -> None:
        self.grab_s, self.rearm_s, self.lost_s = grab_s, rearm_s, lost_s
        self.reset()

    def reset(self) -> None:
        self.state = IDLE
        self._want_side: Optional[str] = None  # RELEASED: grab again when this side shows
        self._seen_since: Optional[float] = None  # glass present (the wanted side) since
        self._gone_since: Optional[float] = None  # no glass since

    @property
    def on(self) -> bool:
        return self.state in (HOLD, LOCKED)

    def frame(self, present: bool, side: Optional[str], now: float) -> bool:
        """One judged frame: is a glass in view, and which side ("back" /
        "front" / None). Returns `on`."""
        if present:
            self._gone_since = None
        elif self._gone_since is None:
            self._gone_since = now
        if self.state == HOLD and self._gone_since is not None and now - self._gone_since >= self.lost_s:
            self.state, self._want_side, self._seen_since = IDLE, None, None
            return self.on
        if self.state == RELEASED:
            gone_long = self._gone_since is not None and now - self._gone_since >= self.rearm_s
            if gone_long:
                self.state, self._want_side = IDLE, None  # the glass left: the next one is new
            elif present and self._want_side is not None and side == self._want_side:
                self._grab_when_steady(now)
                return self.on
            else:
                self._seen_since = None
                return self.on
        if self.state == IDLE:
            if present:
                self._grab_when_steady(now)
            else:
                self._seen_since = None
        return self.on

    def _grab_when_steady(self, now: float) -> None:
        if self._seen_since is None:
            self._seen_since = now
        if now - self._seen_since >= self.grab_s:
            self.state, self._want_side, self._seen_since = HOLD, None, None

    def judged(self, state: Optional[str], back_done: bool = False) -> None:
        """The held result of a trigger: RED locks the glass; GREEN releases
        it for good; STANDBY after a good back releases it to be turned over."""
        if self.state != HOLD:
            return
        if state == "RED":
            self.state = LOCKED
        elif state == "GREEN":
            self._release(None)
        elif back_done:
            self._release("front")

    def face_reset(self) -> None:
        """An allowed face (or Confirm NG) cleared the NG: let the glass go."""
        if self.state == LOCKED:
            self._release(None)

    def _release(self, want_side: Optional[str]) -> None:
        self.state, self._want_side, self._seen_since = RELEASED, want_side, None

    def stop(self) -> None:
        """Inspection stopped / job changed: vacuum off, start over."""
        self.reset()
