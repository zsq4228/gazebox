"""Smoothing for a jittery gaze signal."""

from __future__ import annotations

import math
from collections import deque

import numpy as np


class OneEuroFilter:
    """One Euro filter (Casiez, Roussel & Vogel, CHI 2012).

    Smooths hard while the gaze rests and lets fast moves (saccades) through with
    little lag. Values are in pixels and seconds.
    """

    def __init__(self, min_cutoff: float = 0.4, beta: float = 0.002, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._t: float | None = None
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t: float, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self._t is None:
            self._t, self._x, self._dx = t, x.copy(), np.zeros_like(x)
            return x.copy()
        dt = t - self._t
        if dt <= 0:
            return self._x.copy()
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self._dx))
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        self._t = t
        return self._x.copy()


FOLLOW_MODES = ("steady", "drag")
# How many (t, centre) entries the box remembers: a few seconds of frames.
TRACK_LEN = 256


class StickyBox:
    """A box centre that stays put while the gaze moves around inside a dead zone.

    A box that tracks every tiny eye movement pulls the eyes after it, and the
    eyes pull it further. With a dead zone the box stays still while you look
    around inside it.

    `follow` says what happens once the gaze is outside the dead zone:

      "steady"  the centre jumps to the gaze, so the box re-centres on what is
                being looked at
      "drag"    the box is pulled along by its edge and trails the gaze by the
                dead zone

    Updates that carry a time are remembered, so `at(t)` can say where the box
    was a moment ago.
    """

    def __init__(self, dead_zone: float, follow: str = "steady"):
        if follow not in FOLLOW_MODES:
            raise ValueError(f"box_follow must be one of {', '.join(FOLLOW_MODES)}; got {follow!r}")
        self.dead_zone = dead_zone
        self.follow = follow
        self.center: np.ndarray | None = None
        self.track: deque[tuple[float, np.ndarray]] = deque(maxlen=TRACK_LEN)

    def reset(self) -> None:
        self.center = None
        self.track.clear()

    def update(self, p, t: float | None = None) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.center is None:
            self.center = p.copy()
        else:
            d = p - self.center
            dist = float(np.linalg.norm(d))
            if dist > self.dead_zone:
                if self.follow == "drag":
                    self.center = self.center + d * (1 - self.dead_zone / dist)
                else:
                    self.center = p.copy()
        if t is not None:
            self.track.append((t, self.center.copy()))
        return self.center.copy()

    def at(self, t: float) -> np.ndarray | None:
        """Where the centre was at time `t`, or None if the box did not exist yet."""
        for when, center in reversed(self.track):
            if when <= t:
                return center.copy()
        return None
