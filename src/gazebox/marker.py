"""The marker left on a selection for an agent that watches the screen.

Two things about it are worked out here, away from Qt and the screen: how
large it has to be drawn to survive a screen video being scaled down, and
whether what it frames is still there.
"""

from __future__ import annotations

import math

import numpy as np

# The frame's line and the tag's text on a screen up to SHORT_SIDE px high, in
# logical px and points. They are the smallest at which a marker drawn by
# another program has been seen to be read by Skydive (a 6 pt line with a
# 20 pt label was; a 14 pt label was not). A larger screen is scaled down
# further before a model sees it, so there both grow with the screen and the
# line stays 0.5% of its short side.
STROKE_PX = 6.0
TAG_PT = 20.0
SHORT_SIDE = 1200.0
# The frame's corners are rounded with this many times the line's width.
CORNER = 10.0 / 6.0


def unit(screen_w: float, screen_h: float, scale: float = 1.0) -> float:
    """How many times its base size the marker is drawn on this screen, with the user's `scale` on top."""
    return max(1.0, min(screen_w, screen_h) / SHORT_SIDE) * scale


def stroke_px(screen_w: float, screen_h: float, scale: float = 1.0) -> float:
    """The width of the frame's coloured line, in logical px."""
    return STROKE_PX * unit(screen_w, screen_h, scale)


def tag_pt(screen_w: float, screen_h: float, scale: float = 1.0) -> float:
    """The point size of the tag's text."""
    return TAG_PT * unit(screen_w, screen_h, scale)


def reach_px(screen_w: float, screen_h: float, scale: float = 1.0) -> int:
    """How far the frame is painted to either side of its rectangle, in whole px.

    The white line under the coloured one is twice as wide, so it reaches a
    whole line's width inwards and outwards.
    """
    return math.ceil(stroke_px(screen_w, screen_h, scale))


def inset_px(screen_w: float, screen_h: float, scale: float = 1.0) -> int:
    """How far inside the frame's rectangle nothing of the marker is painted, corners included.

    The line reaches furthest inwards where the corners are rounded: 1.2
    line widths, for corners rounded by CORNER. One px more covers its soft edge.
    """
    stroke = stroke_px(screen_w, screen_h, scale)
    return math.ceil(stroke * (CORNER - (CORNER - 1.0) / math.sqrt(2.0))) + 1


# ---- is what the marker frames still there? ---------------------------------------
#
# A marker stays where it was put. After a scroll or a page change it frames
# something else, and an agent that is told "click this" would click that. So
# the app looks at the screen inside the frame from time to time, and
# ContentWatch says when what was there has been replaced.

# A look at the screen is averaged down to cells of about this many logical px
# before it is compared. Lines of text are still told apart at this size, and
# no more of the screen is kept than a thumbnail.
CELL_PX = 4.0
MIN_CELLS = 8
MAX_CELLS = 160
# A cell has changed when one of its colour channels has moved by more than
# this (of 255). The light tint a button takes under the pointer stays below it.
LEVELS = 30
# What was framed has been replaced when at least this share of all cells
# changed (less is a detail: a caret, a typed word, a tooltip) ...
MIN_SHARE = 0.06
# ... and the cells that changed are at least this share of everything there
# is to see: of them and of the cells that show something and stayed as they
# were. A highlighted row or button in a frame full of text is a small part
# of that; a page of text scrolled by a line is most of it, although most of
# the frame is background before and after.
REPLACED_SHARE = 0.45
# Two pictures that show the same thing in another light are this much alike
# (1 is the same pattern exactly; a page of text against the same page
# scrolled by a line or more is 0.5 at most). A control that changes colour
# under the pointer, a window that goes dim: every cell has changed, and
# nothing was replaced.
ALIKE = 0.9
# A picture whose cells are all within about this of one colour shows nothing.
PLAIN_LEVELS = 3.0
# The new picture has stayed put while no more than this share of the cells
# is more than STILL_LEVELS away from where it was when the picture was first
# seen. A caret may blink; a video, a spinner the size of the frame or a
# slow fade may not. Two grabs of a screen that has not changed are the same
# to the last level, so the figure can be this low.
STILL_LEVELS = 4
STILL_SHARE = 0.02
# How long the new picture has to stay put before the marker goes: a scroll or
# a page that is still loading passes through pictures that do not last.
SETTLE_S = 0.6
# No marker goes sooner than this after it went up, whatever the screen does.
MIN_AGE_S = 1.5
# Times that are apart by exactly one of the two figures above, give or take
# the rounding of a sum of floats, count as that far apart.
ROUNDING_S = 1e-6


def thumbnail(rgb: np.ndarray, width: float, height: float) -> np.ndarray:
    """A grab of an area `width` x `height` logical px, averaged down to cells of about CELL_PX.

    The size of the result depends on the area and not on how many pixels the
    grab has to the point, so two grabs of one area can always be compared.
    """
    import cv2

    rows, cols = rgb.shape[:2]
    across = min(cols, int(np.clip(round(width / CELL_PX), MIN_CELLS, MAX_CELLS)))
    down = min(rows, int(np.clip(round(height / CELL_PX), MIN_CELLS, MAX_CELLS)))
    if across < 1 or down < 1:
        raise ValueError("there is nothing in the grab to look at")
    return cv2.resize(rgb, (across, down), interpolation=cv2.INTER_AREA)


def _cells(picture) -> np.ndarray:
    return np.atleast_3d(np.asarray(picture)).astype(np.int16)


def _changed(a: np.ndarray, b: np.ndarray, levels: int) -> np.ndarray:
    return np.abs(a - b).max(axis=2) > levels


def _shows_something(cells: np.ndarray) -> np.ndarray:
    """The cells that are not plain background: they differ from the colour most of the picture has."""
    background = np.median(cells.reshape(-1, cells.shape[2]), axis=0)
    return np.abs(cells - background).max(axis=2) > LEVELS


def alike(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two pictures show the same pattern, whatever tint or brightness each has.

    It is the correlation of the two, each colour channel taken about its
    own mean. Two pictures that both show nothing are alike; one that shows
    nothing and one that shows something are not.
    """
    a = a.reshape(-1, a.shape[2]).astype(np.float64)
    b = b.reshape(-1, b.shape[2]).astype(np.float64)
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    spread_a, spread_b = float(np.sqrt((a * a).mean())), float(np.sqrt((b * b).mean()))
    if spread_a < PLAIN_LEVELS or spread_b < PLAIN_LEVELS:
        return spread_a < PLAIN_LEVELS and spread_b < PLAIN_LEVELS
    return float((a * b).mean()) / (spread_a * spread_b) >= ALIKE


def replaced(before, now) -> bool:
    """Whether `now` shows something else than `before`: not a detail changed, and not the same in another light."""
    before, now = _cells(before), _cells(now)
    changed = _changed(before, now, LEVELS)
    count = int(changed.sum())
    if count < MIN_SHARE * changed.size:
        return False
    stayed = int(((_shows_something(before) | _shows_something(now)) & ~changed).sum())
    return count >= REPLACED_SHARE * (count + stayed) and not alike(before, now)


def same(a, b) -> bool:
    """Whether two looks show the same picture, to within a detail: this is what "it has stayed put" means."""
    a, b = _cells(a), _cells(b)
    return float(_changed(a, b, STILL_LEVELS).mean()) <= STILL_SHARE


class ContentWatch:
    """Says when what a marker frames has been replaced.

    It is pure: small pictures of the inside of the frame go in with the
    time each was taken (`thumbnail` makes them), and `feed` answers whether
    the marker should go. The first picture is what the marker was put on.
    The marker goes when a later one shows something else (`replaced`) and
    that has then stayed put for SETTLE_S, as after a scroll, a page change
    or a dialog that closed. Content that keeps moving never stays put, so
    a video or a spinner does not clear the marker, and neither does
    something that came and went again, such as a menu. Nothing clears it
    in the first MIN_AGE_S.
    """

    def __init__(self, t0: float):
        self.t0 = t0  # when the marker went up
        self.reference: np.ndarray | None = None  # what it was put on
        self._new: np.ndarray | None = None  # the picture that took its place, as first seen
        self._since = 0.0  # when that was

    @property
    def unsettled(self) -> bool:
        """Something else is in the frame, and it is not yet known whether it stays: worth looking again soon."""
        return self._new is not None

    def feed(self, t: float, picture) -> bool:
        """Take a look at the inside of the frame, made at time `t`. True when the marker should be cleared."""
        picture = np.asarray(picture)
        if self.reference is None or picture.shape != self.reference.shape:
            self.reference, self._new = picture, None
            return False
        if not replaced(self.reference, picture):
            self._new = None  # as it was, or as good as: nothing to wait for
            return False
        if self._new is None or not same(self._new, picture):
            self._new, self._since = picture, t  # a new picture: see whether it stays
            return False
        return t - self._since >= SETTLE_S - ROUNDING_S and t - self.t0 >= MIN_AGE_S - ROUNDING_S
