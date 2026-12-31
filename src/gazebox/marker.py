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
#
# Replaced means that another pattern is there, and neither of two things
# that leave the user's target where it was:
#   - The same pattern in other colours. A row that is selected, a button
#     under the pointer, a control whose window is no longer the key window
#     (accent colour and white writing become grey and dark writing), a
#     window that dims: every pixel may change, light may turn dark, and the
#     letters and edges are where they were.
#   - A change to a small part of what there is to see: a caret, a typed
#     word, a tooltip, a banner over one end of the frame.
# Other text on the same lines is another pattern, although its lines are
# where the old ones were and most of the frame is background before and
# after. That is the common case: a terminal scrolls by whole lines, and so
# does a page under a mouse wheel.

# A look at the screen is averaged down to cells of about this many logical
# px. Letters of the usual sizes are still told apart at 2 (they are not at
# 4: one line of text is then much like the next), and what is kept of the
# screen is a picture of the inside of the frame at half its size at most.
CELL_PX = 2.0
MIN_CELLS = 8
MAX_CELLS = 640
# The two looks are compared in windows of this many cells a side, one around
# every cell: about the height of a line of text, so that a window holds a
# letter or two and their background, which is two colours and seldom more.
WINDOW = 5
# A window shows something when the brightness of its cells is spread by at
# least SHOWS_LEVELS (the standard deviation, of 255), and nothing when by
# less than PLAIN_LEVELS. Text of any colour a person can read is far above
# the first. Between the two is too faint to be judged either way: the grid
# lines of a table, the edge between two greys.
SHOWS_LEVELS = 10.0
PLAIN_LEVELS = 4.0
# Two windows that both show something show the same pattern when their
# brightness is correlated this strongly, one way or the other: 1 or -1 is
# the same pattern exactly, light on dark or dark on light. The same text in
# other colours is at 0.99 and above; other text in the same place is spread
# from 0 to 1 with a median near 0.5.
ALIKE = 0.85
# What was framed has been replaced when the windows that show something
# else are more than a detail and a good part of what there is to see.
#
# More than a detail: at least MIN_SHARE of the frame's windows, and at least
# DETAIL_CELLS of them or half the frame. A few words typed into an empty
# box are under the first. A caret is under the second: it counts as the 40
# to 65 windows around it whatever the size of the frame, which is a tenth
# and more of a narrow text field.
MIN_SHARE = 0.04
DETAIL_CELLS = 80
# A good part: at least this share of the windows that show anything in
# either look. Something that covers a quarter of the frame is less. Text
# that scrolls in a box is 0.65 and more, and not 1, since some windows on
# the new letters match the old ones by chance. A frame on one row of a list
# is 0.45 and more when the next row moves into it: its icon and its date
# are where the last row's were.
REPLACED_SHARE = 0.4
# A cell has moved when one of its colour channels differs by more than
# STILL_LEVELS (of 255), and the new picture has stayed put while no more
# than STILL_SHARE of the cells have moved from where they were when it was
# first seen. A caret may blink; a video, a spinner the size of the frame or
# a slow fade may not. Two grabs of a screen that has not changed are the
# same to the last level, so the figures can be this low.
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


def _brightness(picture) -> np.ndarray:
    """How bright each cell of a picture is, whatever its colour: the pattern two looks are compared by."""
    import cv2

    cells = np.asarray(picture)
    if cells.ndim == 3 and cells.shape[2] == 3 and cells.dtype == np.uint8:
        cells = cv2.cvtColor(cells, cv2.COLOR_RGB2GRAY)
    elif cells.ndim == 3:
        cells = cells.mean(axis=2)
    return cells.astype(np.float32)


def compare(before, now) -> tuple[int, int, int]:
    """How much of `now` shows something else than `before`, counted in windows.

    Returns (windows that show something else, windows that show anything in
    either picture, windows in all). There is a window around every cell.
    One shows something else when something is there in one picture and
    nothing in the other, or when both show something and it is not the same
    pattern in other colours.
    """
    import cv2

    a, b = _brightness(before), _brightness(now)

    def mean(cells: np.ndarray) -> np.ndarray:
        return cv2.blur(cells, (WINDOW, WINDOW), borderType=cv2.BORDER_REPLICATE)

    mean_a, mean_b = mean(a), mean(b)
    spread_a = mean(a * a) - mean_a * mean_a  # the variance in each window, give or take the rounding
    spread_b = mean(b * b) - mean_b * mean_b
    together = mean(a * b) - mean_a * mean_b
    shows = (spread_a >= SHOWS_LEVELS**2) | (spread_b >= SHOWS_LEVELS**2)
    one_is_plain = (spread_a < PLAIN_LEVELS**2) | (spread_b < PLAIN_LEVELS**2)
    # The correlation is below ALIKE, either way round: written in squares, which need no root and no sign.
    other_pattern = together * together < ALIKE**2 * spread_a * spread_b
    return int((shows & (one_is_plain | other_pattern)).sum()), int(shows.sum()), int(shows.size)


def replaced(before, now) -> bool:
    """Whether `now` shows something else than `before`: not a detail changed, and not the same in other colours."""
    other, anything, windows = compare(before, now)
    more_than_a_detail = max(MIN_SHARE * windows, min(DETAIL_CELLS, windows / 2))
    return other >= more_than_a_detail and other >= REPLACED_SHARE * anything


def same(a, b) -> bool:
    """Whether two looks show the same picture, to within a detail: this is what "it has stayed put" means."""
    import cv2

    a, b = (np.atleast_3d(np.asarray(picture, dtype=np.uint8)) for picture in (a, b))
    moved = cv2.absdiff(a, b).reshape(*a.shape[:2], -1).max(axis=2) > STILL_LEVELS
    return float(moved.mean()) <= STILL_SHARE


class ContentWatch:
    """Says when what a marker frames has been replaced.

    It is pure: small pictures of the inside of the frame go in with the
    time each was taken (`thumbnail` makes them), and `feed` answers whether
    the marker should go. `reference` is what was in the frame when the
    selection was made, cut from the selection's own screenshot. Without it
    (a marker that no screenshot goes with) the first picture fed is taken
    for that. The marker goes when a later picture shows something else
    (`replaced`) and that has then stayed put for SETTLE_S, as after a
    scroll, a page change or a dialog that closed. Content that keeps moving
    never stays put, so a video or a spinner does not clear the marker, and
    neither does something that came and went again, such as a menu. Nothing
    clears it in the first MIN_AGE_S.
    """

    def __init__(self, t0: float, reference=None):
        self.t0 = t0  # when the marker went up
        self.reference: np.ndarray | None = None if reference is None else np.asarray(reference)  # what it was put on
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
            # Nothing to compare this look with, or nothing of its size (the screen has changed its
            # resolution): from here on it is what the marker frames.
            self.reference, self._new = picture, None
            return False
        if not replaced(self.reference, picture):
            self._new = None  # as it was, or as good as: nothing to wait for
            return False
        if self._new is None or not same(self._new, picture):
            self._new, self._since = picture, t  # a new picture: see whether it stays
            return False
        return t - self._since >= SETTLE_S - ROUNDING_S and t - self.t0 >= MIN_AGE_S - ROUNDING_S
