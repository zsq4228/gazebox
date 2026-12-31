"""Geometry for the selection box, and storage for finished selections."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from gazebox import config
from gazebox.filters import StickyBox

KEEP_SELECTIONS = 50
# A median over fewer samples than this is too easily one stray frame.
MIN_SETTLE_SAMPLES = 3
# What to read when the window holds too few samples: the last few frames, from
# no earlier than about two frames (at 30 fps) before the window may start.
FALLBACK_SAMPLES = 4
FALLBACK_REACH_S = 0.06
# However jittery the gaze, the dead zone stays inside the box: a gaze that has
# settled in the outer tenth of the box, or outside it, always moves the box.
DEAD_ZONE_MAX_RATIO = 0.4


@dataclass(frozen=True)
class Rect:
    """Axis-aligned rectangle in logical screen pixels."""

    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2

    def as_list(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]


def settle_point(
    history: Iterable[tuple[float, float, float]],
    release_t: float,
    window: float,
    skip: float,
    not_before: float | None = None,
    fallback: bool = True,
) -> tuple[float, float] | None:
    """Median gaze over [release - skip - window, release - skip].

    `history` is (t, x, y) in time order. `not_before` keeps the window inside
    the hold: it never starts earlier, however short the hold was, so a quick
    look-press-release cannot return where the eyes were before the key went
    down.

    With too few samples in the window (a short hold, a blink, a dropped frame)
    the last few samples up to `release_t` are used instead. With `not_before`
    set these start at most two camera frames before it, and when there are
    none the answer is None: gaze from before the press is never used. With
    `fallback` off, too few samples in the window means None straight away.
    """
    history = list(history)
    lo, hi = release_t - skip - window, release_t - skip
    floor = float("-inf")
    if not_before is not None:
        lo = max(lo, not_before)
        floor = not_before - FALLBACK_REACH_S
    pts = [(x, y) for t, x, y in history if lo <= t <= hi]
    if len(pts) < MIN_SETTLE_SAMPLES:
        if not fallback:
            return None
        pts = [(x, y) for t, x, y in history if floor <= t <= release_t][-FALLBACK_SAMPLES:]
    if not pts:
        return None
    if len(pts) % 2 == 0:
        # NumPy averages the two middle values of an even count. When the samples
        # are split between two fixations that average is a place the user never
        # looked at, so leave out the oldest sample and let the newer side win.
        pts = pts[1:]
    mx, my = np.median(np.array(pts), axis=0)
    return float(mx), float(my)


class LiveBox:
    """Where the box sits during one hold of the key, and what a release captures.

    It is pure: times and gaze samples in, centres out. `follow` picks one of
    two ways for the box to move.

    "steady": the box sits on the median of the last moments of unfiltered
    gaze. It stays put while that median moves about inside the dead zone and
    jumps to it when it leaves. A release captures the box that was on screen,
    so the user gets the box they saw.

    "drag": the box is pulled along by its edge behind the filtered gaze. It
    moves at once and trails by the dead zone, so it is still on its way while
    the eyes are landing, and it follows them away when they leave before the
    key is up. Capturing that box would miss the target in both cases. A
    release captures the median gaze inside the hold instead, and the box only
    shows roughly where that is.
    """

    def __init__(self, dead_zone: float, window: float, skip: float, lead: float, follow: str = "steady"):
        self.sticky = StickyBox(dead_zone, follow)
        self.window = window
        self.skip = skip
        self.lead = lead
        self.press_t = 0.0

    def press(self, press_t: float) -> None:
        """Start a new hold. Gaze from before `press_t + lead` is never read."""
        self.press_t = press_t
        self.sticky.reset()

    def frame(
        self,
        now: float,
        raw: Iterable[tuple[float, float, float]],
        smoothed: tuple[float, float] | None = None,
    ) -> tuple[float, float] | None:
        """The centre of the box to paint at `now`, or None while there is no estimate yet.

        `raw` is the unfiltered (t, x, y) history. A "steady" box sits on its
        windowed median, which already smooths; filtering first would only add
        lag. The box does not appear before a few frames from inside the hold
        have arrived: a first guess from the frames around the key press is
        often where the eyes were on their way from, and a release shortly
        after would capture that guess. Once a full window has gone by, or a
        box is up, whatever frames there are will do (a slow camera, a blink).

        A "drag" box follows `smoothed`, the filtered latest sample.
        """
        if self.sticky.follow == "drag":
            estimate = smoothed
        else:
            not_before = self.press_t + self.lead
            sparse_ok = self.sticky.center is not None or now > not_before + self.window
            estimate = settle_point(raw, now, self.window, 0.0, not_before=not_before, fallback=sparse_ok)
        if estimate is not None:
            self.sticky.update(estimate, now)
        if self.sticky.center is None:
            return None
        return float(self.sticky.center[0]), float(self.sticky.center[1])

    def release(self, t: float, raw: Iterable[tuple[float, float, float]]) -> tuple[float, float] | None:
        """The centre to capture when the key comes up at `t`, or None with no gaze from inside the hold.

        For a "steady" box that is the box that was on screen `skip` seconds
        earlier, because the eyes often leave just as the key comes up. A box
        that had been up for less than that is taken as it stands: nobody has
        reacted to it yet. If no box was painted at all, it is the median gaze
        inside the hold.

        For a "drag" box it is always the median gaze inside the hold.
        """
        inside_the_hold = self.press_t + self.lead
        if self.sticky.follow == "drag":
            return settle_point(raw, t, self.window, self.skip, not_before=inside_the_hold)
        centre = self.sticky.at(t - self.skip)
        if centre is None:
            centre = self.sticky.center
        if centre is None:
            return settle_point(raw, t, self.window, self.skip, not_before=inside_the_hold)
        return float(centre[0]), float(centre[1])


def dead_zone_px(box: int, ratio: float, jitter_px: float | None = None, jitter_scale: float = 2.0) -> float:
    """How far the settled gaze may sit from the centre of a steady box before the box jumps to it.

    It is `ratio` of the box side, and wider when the gaze signal is jittery.
    `jitter_px` is what calibration measured: the median distance of single
    frames from their median while the eyes rest on a dot. The median over a
    third of a second of such frames still wanders, and a box whose dead zone is
    smaller than about `jitter_scale` = 2 times the jitter hops about under a
    still gaze (in simulation: once every two seconds with a quarter-side dead
    zone when the jitter is a fifth of the side, and hardly ever with this
    one). The dead zone never grows past DEAD_ZONE_MAX_RATIO of the side, or
    the box would stay where it is while the eyes settle at its edge.
    """
    zone = box * ratio
    if not jitter_px or jitter_scale <= 0:
        return zone
    return max(zone, min(jitter_scale * jitter_px, box * DEAD_ZONE_MAX_RATIO))


def box_size(error_px: float | None, scale: float, lo: int, hi: int, default: int) -> int:
    """Side length of the box: big enough to contain the expected gaze error."""
    if not error_px:
        return default
    return int(np.clip(2 * scale * error_px, lo, hi))


def box_around(center: tuple[float, float], size: int, screen_w: int, screen_h: int) -> Rect:
    """A size x size box centred on `center`, shifted to stay fully on screen."""
    w = min(size, screen_w)
    h = min(size, screen_h)
    x = int(round(center[0] - w / 2))
    y = int(round(center[1] - h / 2))
    x = max(0, min(x, screen_w - w))
    y = max(0, min(y, screen_h - h))
    return Rect(x, y, w, h)


def save_selection(png: bytes, meta: dict) -> dict:
    """Write the image and its metadata, point latest.json at it, prune old ones."""
    folder = config.selections_dir()
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    sel_id = now.strftime("%Y%m%d-%H%M%S-%f")
    image_path = folder / f"{sel_id}.png"
    image_path.write_bytes(png)
    record = {
        "id": sel_id,
        "created_at": now.isoformat(),
        "image": str(image_path),
        **meta,
    }
    (folder / f"{sel_id}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
    make_latest(record)
    _prune(folder)
    return record


def make_latest(record: dict) -> None:
    """Point latest.json at a selection that is already saved."""
    latest = config.latest_path()
    latest.parent.mkdir(parents=True, exist_ok=True)
    tmp = latest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    tmp.replace(latest)


def _prune(folder: Path) -> None:
    records = sorted(folder.glob("*.json"))
    for old in records[:-KEEP_SELECTIONS]:
        old.unlink(missing_ok=True)
        old.with_suffix(".png").unlink(missing_ok=True)


def latest_selection() -> dict | None:
    path = config.latest_path()
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    if not Path(record.get("image", "")).exists():
        return None
    return record
