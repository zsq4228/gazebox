"""Notice when the user no longer sits the way they sat during calibration.

The gaze model was fitted with the head in one place. It corrects only about a
quarter of a head movement, so after a change of posture every prediction is
off by about the same distance and selections miss without any sign of it. The
monitor here watches the four head features and says when they have settled
somewhere else. It is pure: timestamps and feature values in, a flag out.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from gazebox.model import HEAD_SCALE

# The head features over this long are reduced to their median, which takes
# out the frame noise and a quick look to the side.
WINDOW_S = 2.0
# The median has to stay away for this long before the user counts as moved,
# and back for as long before they count as returned.
PERSIST_S = 3.0
# Frames further apart than this are not one stretch of sitting still: the
# face was out of view in between, and what came before says nothing about now.
GAP_S = 1.0
MIN_FRAMES = 5
# How much each head feature (face_x, face_y, yaw, pitch) counts in the
# distance. In simulation a turn of the head moves the gaze estimate about
# twice as far as a sideways shift of the same size in head-scale units, and a
# shift up or down about half as far, so with these weights one unit of
# distance costs about the same accuracy in every direction (the error is then
# roughly 1.4 times what it was). Provisional, like the threshold, until
# traces from a real camera exist.
WEIGHTS = np.array([1.0, 0.5, 2.0, 2.0])
# A head that moved between the dots during calibration is still within what
# the calibration covers when it is this many of those spreads away.
SPREAD_FLOOR = 3.0


def head_shift(head, reference, spread=None) -> float:
    """How far `head` is from `reference`, in units of the model's head scale.

    Both are the four head features. One unit is a change of HEAD_SCALE in
    face_x, weighted per feature by WEIGHTS. Where the head moved more than
    that between the calibration dots (`spread`, their standard deviation),
    one unit is SPREAD_FLOOR of those spreads instead, so that a user who was
    not still during calibration is not told they have moved when they are
    only doing the same again.
    """
    unit = HEAD_SCALE / WEIGHTS
    if spread is not None:
        unit = np.maximum(unit, SPREAD_FLOOR * np.asarray(spread, dtype=float))
    return float(np.linalg.norm((np.asarray(head, dtype=float) - np.asarray(reference, dtype=float)) / unit))


class PostureMonitor:
    """Says whether the user has moved away from the reference posture.

    `moved` turns true once the running median of the head features has been
    more than `threshold` away from the reference for PERSIST_S, and false
    again once it has been back within it for as long. A threshold of 0 or
    less switches the monitor off.
    """

    def __init__(
        self,
        reference,
        spread=None,
        threshold: float = 1.0,
        window: float = WINDOW_S,
        persist: float = PERSIST_S,
    ):
        self.reference = np.asarray(reference, dtype=float)
        self.spread = None if spread is None else np.asarray(spread, dtype=float)
        self.threshold = threshold
        self.window = window
        self.persist = persist
        self.moved = False
        self.shift = 0.0  # the latest distance from the reference, for traces and debugging
        self._frames: deque[tuple[float, np.ndarray]] = deque()
        self._changing_since: float | None = None

    def feed(self, t: float, head) -> None:
        """Take the head features of one camera frame stamped `t`."""
        if self.threshold <= 0:
            return
        if self._frames and t - self._frames[-1][0] > GAP_S:
            self._frames.clear()
            self._changing_since = None
        self._frames.append((t, np.asarray(head, dtype=float)))
        while t - self._frames[0][0] > self.window:
            self._frames.popleft()
        if len(self._frames) < MIN_FRAMES:
            return
        self.shift = head_shift(self.current(), self.reference, self.spread)
        if (self.shift > self.threshold) == self.moved:
            self._changing_since = None
        elif self._changing_since is None:
            self._changing_since = t
        elif t - self._changing_since >= self.persist:
            self.moved = not self.moved
            self._changing_since = None

    def current(self) -> np.ndarray | None:
        """The median head features over the window, or None before any frame."""
        if not self._frames:
            return None
        return np.median(np.array([head for _, head in self._frames]), axis=0)

    def rebase(self, reference=None) -> None:
        """Make `reference` (or where the head is now) the posture to compare with.

        Called after a successful re-centre: the predictions have just been
        lined up for this posture, so it is the one that counts from here on.
        The spread measured during calibration belongs to the old reference
        and is kept, as it says how still this user sits.
        """
        if reference is None:
            reference = self.current()
        if reference is not None:
            self.reference = np.asarray(reference, dtype=float)
        self.moved = False
        self.shift = 0.0
        self._changing_since = None
