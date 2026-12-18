"""Smoothing for a jittery gaze signal."""

from __future__ import annotations

import math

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


class StickyBox:
    """A box centre that ignores gaze inside a dead zone and is dragged by its edge.

    A box that tracks every tiny eye movement pulls the eyes after it, and the
    eyes pull it further. With a dead zone the box stays still while you look
    around inside it.
    """

    def __init__(self, dead_zone: float):
        self.dead_zone = dead_zone
        self.center: np.ndarray | None = None

    def reset(self) -> None:
        self.center = None

    def update(self, p) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.center is None:
            self.center = p.copy()
            return self.center.copy()
        d = p - self.center
        dist = float(np.linalg.norm(d))
        if dist > self.dead_zone:
            self.center = self.center + d * (1 - self.dead_zone / dist)
        return self.center.copy()
