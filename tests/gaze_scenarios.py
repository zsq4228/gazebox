"""Simulated holds: where the eyes are, and when the key goes down and comes up.

The timings are the ones the selection rules were designed against: a 30 fps
camera whose frames show the eyes about 60 ms late, with 40 px of noise on
every frame. The eyes rest on `start`, jump to `target`, and in some scenarios
move on to `after` before the key comes up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gazebox.filters import OneEuroFilter

KEY_DOWN = 1.0
FPS = 30.0
LATENCY_S = 0.06
NOISE_PX = 40.0


@dataclass(frozen=True)
class Scenario:
    name: str
    land_dt: float  # the eyes reach the target this long after key-down (negative: before it)
    hold: float
    leave_before: float | None = None  # the eyes leave the target this long before release

    @property
    def release(self) -> float:
        return KEY_DOWN + self.hold

    def eyes(self, t: float, start, target, after):
        if self.leave_before is not None and t >= self.release - self.leave_before:
            return after
        return target if t >= KEY_DOWN + self.land_dt else start

    def samples(self, rng, start, target, after, noise=NOISE_PX, tail=0.12, latency=LATENCY_S):
        """Raw (t, x, y) camera samples from before the press until a little after release.

        A frame stamped t shows the eyes at t - latency. The frames that arrive
        after release are there to check that nothing reads them.
        """
        out = []
        t = float(rng.uniform(0, 1 / FPS))
        while t <= self.release + tail:
            x, y = np.asarray(self.eyes(t - latency, start, target, after), dtype=float) + rng.normal(0, noise, 2)
            out.append((t, float(x), float(y)))
            t += 1 / FPS
        return out


GLANCE_AND_GRAB = Scenario("eyes land 50 ms before key-down, 250 ms hold", -0.05, 0.25)
KEY_FIRST = Scenario("key first, eyes land 100 ms later", 0.10, 0.45)
LOOK_THEN_RELEASE = Scenario("hold, look, release 350 ms after landing", 0.50, 0.85)
LEAVE_150 = Scenario("eyes leave 150 ms before release", -1.0, 0.80, leave_before=0.15)
LEAVE_300 = Scenario("eyes leave 300 ms before release", -1.0, 0.80, leave_before=0.30)

SCENARIOS = [GLANCE_AND_GRAB, KEY_FIRST, LOOK_THEN_RELEASE, LEAVE_150, LEAVE_300]

# Not one of the five above: the same early press, let go 200 ms after the eyes land.
QUICK_KEY_FIRST = Scenario("key first, eyes land 100 ms later, 300 ms hold", 0.10, 0.30)

STEP_S = 1 / 60  # the app's loop


def hold_with_live_box(live, scenario, samples, min_hold=0.18, phase=0.0, delay=0.0):
    """Run one hold through a LiveBox the way the app's loop does.

    A frame reaches the loop `delay` seconds after its timestamp: the time the
    face tracker takes with it. A box in "drag" mode is fed the One Euro output,
    as in the app. Returns every box painted as (time, centre), and the centre
    captured on release.
    """
    live.press(KEY_DOWN)
    smooth = OneEuroFilter() if live.sticky.follow == "drag" else None
    smoothed = None
    waiting, raw, painted = list(samples), [], []
    now = phase
    while True:
        while waiting and waiting[0][0] + delay <= now:
            t, x, y = waiting.pop(0)
            raw.append((t, x, y))
            if smooth is not None:
                sx, sy = smooth(t, (x, y))
                smoothed = (float(sx), float(sy))
        if now >= scenario.release:
            return painted, live.release(scenario.release, raw)
        if now >= KEY_DOWN + min_hold:
            centre = live.frame(now, raw, smoothed)
            if centre is not None:
                painted.append((now, centre))
        now += STEP_S


def moves_under_a_still_gaze(live, rng, noise, seconds=4.0, at=(700.0, 400.0)):
    """Hold the key for `seconds` with the eyes resting on one point.

    Returns how many times the box moved after it had appeared.
    """
    live.press(KEY_DOWN)
    raw, last, moves = [], None, 0
    frame_t = KEY_DOWN - 0.5 + float(rng.uniform(0, 1 / FPS))
    now = KEY_DOWN + 0.18
    while now < KEY_DOWN + seconds:
        while frame_t <= now:
            raw.append((frame_t, at[0] + float(rng.normal(0, noise)), at[1] + float(rng.normal(0, noise))))
            frame_t += 1 / FPS
        centre = live.frame(now, raw[-40:])
        if centre is not None:
            moves += last is not None and centre != last
            last = centre
        now += STEP_S
    return moves
