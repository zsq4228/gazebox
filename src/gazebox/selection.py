"""Geometry for the selection box, and storage for finished selections."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Iterable

import numpy as np

from gazebox import config, marker
from gazebox.context_image import drop_unused_context_images
from gazebox.filters import StickyBox
from gazebox.store import latest_selection  # noqa: F401  (reading lives in store.py; the name stays importable here)

KEEP_SELECTIONS = 50
# The crop of the control a selection was narrowed to, beside the selection's own image.
ELEMENT_SUFFIX = ".element.png"
# The marker around a control is at least this many times as large, on each
# side, as its line reaches into it, so that the frame of a small control (a
# checkbox, an icon) still has an inside.
MARKER_MIN_REACHES = 4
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

    def press(self, press_t: float, dead_zone: float | None = None) -> None:
        """Start a new hold. Gaze from before `press_t + lead` is never read.

        `dead_zone` replaces the dead zone from this hold on. The app passes
        it because the box is not the same size on every hold.
        """
        self.press_t = press_t
        if dead_zone is not None:
            self.sticky.dead_zone = dead_zone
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

    `box` is the side of the box, the shorter one when they differ: the dead
    zone is a circle and has to fit inside. It is `ratio` of that side, and
    wider when the gaze signal is jittery.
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


def box_dims(
    rms_x: float, rms_y: float, coverage: float, lo: int, hi_w: int, hi_h: int
) -> tuple[int, int]:
    """Width and height of a box that contains the point being looked at `coverage` of the time.

    `rms_x` and `rms_y` are the gaze error on each axis. With a Gaussian error
    the point is inside the box when it is inside on both axes, so each axis
    gets the share sqrt(coverage), and the half-side is the normal quantile
    for that share times the RMS: 2.24 x RMS for 95%. Vertical error is
    usually the larger, so the box is usually taller than wide.

    Each side is kept between `lo` and its cap (`hi_w`, `hi_h`). A capped box
    covers less than was asked for; `expected_coverage` says how much.
    """
    if not 0.0 < coverage < 1.0:
        raise ValueError(f"box_coverage must be between 0 and 1, not {coverage!r}")
    z = NormalDist().inv_cdf((1.0 + math.sqrt(coverage)) / 2.0)
    w = min(max(round(2 * z * rms_x), lo), hi_w)
    h = min(max(round(2 * z * rms_y), lo), hi_h)
    return int(w), int(h)


def expected_coverage(w: float, h: float, rms_x: float, rms_y: float) -> float:
    """How often a `w` x `h` box centred on the gaze estimate contains the point being looked at."""
    across = math.erf(w / 2 / (rms_x * math.sqrt(2)))
    down = math.erf(h / 2 / (rms_y * math.sqrt(2)))
    return across * down


def widen(size: tuple[int, int], factor: float, hi_w: int, hi_h: int) -> tuple[int, int]:
    """`size` scaled up by `factor`, each side no larger than its cap (or than it already was)."""
    w, h = size
    return max(w, min(round(w * factor), hi_w)), max(h, min(round(h * factor), hi_h))


def box_around(center: tuple[float, float], size: tuple[int, int], screen_w: int, screen_h: int) -> Rect:
    """A box of `size` (width, height) centred on `center`, shifted to stay fully on screen."""
    w = min(size[0], screen_w)
    h = min(size[1], screen_h)
    x = int(round(center[0] - w / 2))
    y = int(round(center[1] - h / 2))
    x = max(0, min(x, screen_w - w))
    y = max(0, min(y, screen_h - h))
    return Rect(x, y, w, h)


def element_rect(frame, screen_w: int, screen_h: int) -> Rect | None:
    """A control's frame as whole pixels on the screen, or None when it has none there.

    `frame` is [x, y, w, h] in screen points as the accessibility lookup
    reports it, fractions included. It is rounded outwards, so that nothing
    of the control is cut off, and clipped to the screen.
    """
    try:
        x, y, w, h = (float(v) for v in frame)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    x0, y0 = max(0, math.floor(x)), max(0, math.floor(y))
    x1, y1 = min(int(screen_w), math.ceil(x + w)), min(int(screen_h), math.ceil(y + h))
    if x1 <= x0 or y1 <= y0:
        return None
    return Rect(x0, y0, x1 - x0, y1 - y0)


def marker_rect(rect: Rect, screen_w: int, screen_h: int, scale: float = 1.0) -> Rect:
    """Where the marker's frame goes for a control at `rect`: just outside it, never too small to see, on the screen.

    It stands as far outside the control as its line reaches inwards, so
    that the line does not cover the control's own edge. How far that is
    follows from the screen and from `scale`, the user's marker_scale.
    """
    reach = marker.reach_px(screen_w, screen_h, scale)
    w = max(rect.w + 2 * reach, MARKER_MIN_REACHES * reach)
    h = max(rect.h + 2 * reach, MARKER_MIN_REACHES * reach)
    return box_around(rect.center, (w, h), screen_w, screen_h)


def marker_inside(frame: Rect, screen_w: int, screen_h: int, scale: float = 1.0) -> Rect | None:
    """The part of a marker's `frame` on which nothing of the marker is painted, or None when its line leaves none.

    It is where the app looks to see whether what the marker frames is still there.
    """
    inset = marker.inset_px(screen_w, screen_h, scale)
    inside = Rect(frame.x + inset, frame.y + inset, frame.w - 2 * inset, frame.h - 2 * inset)
    return inside if inside.w >= 1 and inside.h >= 1 else None


class HoldEstimator:
    """Which rectangle a hold of the key shows and which one a release captures.

    Everything that decides it is here: how large the box is for this
    calibration, how wide its dead zone is, how the box moves while the key is
    down, and what a release takes. It is pure. The settings, the error the
    calibration measured and the screen size go in once; after that, times and
    gaze samples go in and centres and rectangles come out.

    The app drives one of these from its loop, and `trace.replay` drives one
    from a recorded hold, so a replay shows what this very code captures.
    """

    def __init__(
        self,
        settings: config.Settings,
        screen: tuple[int, int],
        rms: tuple[float, float] | None,
        jitter_px: float | None = None,
    ):
        """`rms` is the calibration's error on each axis (GazeModel.axis_rms), `jitter_px` its frame-to-frame jitter."""
        self.settings = settings
        self.screen = (int(screen[0]), int(screen[1]))
        self.rms = rms
        self.jitter_px = jitter_px
        # The box (width, height) for this calibration: sized per axis from the
        # error it measured, each side at most box_cap.
        self.box_cap = max(1, round(settings.box_max_frac * self.screen[1]))
        if rms is None:
            side = min(settings.box_default, self.box_cap)
            self.box_wh = (side, side)
        else:
            self.box_wh = box_dims(*rms, settings.box_coverage, settings.box_min, self.box_cap, self.box_cap)
        self.coverage = self.coverage_of(self.box_wh)
        # The box of the current (or latest) hold. It is settled when the hold
        # starts and is wider than box_wh while the user sits somewhere else.
        self.hold_wh = self.box_wh
        self.hold_coverage = self.coverage
        self.live = LiveBox(
            self.dead_zone(self.box_wh),
            settings.settle_window_s,
            settings.settle_skip_s,
            settings.settle_lead_s,
            settings.box_follow,
        )

    def dead_zone(self, size: tuple[int, int]) -> float:
        """The dead zone for a box of `size`.

        A steady box gets a wider one when the calibration found the gaze
        jittery, so that it does not hop about under a still gaze. A dragged
        box trails the gaze by its dead zone, so that one stays as it is.
        """
        steady = self.settings.box_follow == "steady"
        return dead_zone_px(
            min(size), self.settings.sticky_ratio, self.jitter_px if steady else None, self.settings.sticky_jitter
        )

    def coverage_of(self, size: tuple[int, int], grown: float = 1.0) -> float | None:
        """How often a box of `size` contains what is looked at, when the error is `grown` times the calibrated one."""
        if self.rms is None:
            return None
        return expected_coverage(size[0], size[1], self.rms[0] * grown, self.rms[1] * grown)

    def press(self, press_t: float, moved: bool = False) -> None:
        """Start the hold whose key went down at `press_t`, and settle its box.

        `moved` says that the user no longer sits the way they sat during
        calibration. The error is then larger than the calibration measured,
        so the box is widened to keep containing the target. The coverage
        that is reported assumes the error grew as much as the box was meant
        to: it stays what it was unless the cap kept the box smaller.
        """
        if moved:
            grown = max(1.0, self.settings.posture_widen)
            self.hold_wh = widen(self.box_wh, grown, self.box_cap, self.box_cap)
            self.hold_coverage = self.coverage_of(self.hold_wh, grown)
        else:
            self.hold_wh, self.hold_coverage = self.box_wh, self.coverage
        self.live.press(press_t, self.dead_zone(self.hold_wh))

    def frame(
        self,
        now: float,
        raw: Iterable[tuple[float, float, float]],
        smoothed: tuple[float, float] | None = None,
    ) -> tuple[float, float] | None:
        """The centre of the box to paint at `now`, or None while there is no estimate (see LiveBox.frame)."""
        return self.live.frame(now, raw, smoothed)

    def release(self, t: float, raw: Iterable[tuple[float, float, float]]) -> tuple[float, float] | None:
        """The centre to capture when the key comes up at `t`, or None with no gaze from inside the hold."""
        return self.live.release(t, raw)

    def rect(self, centre: tuple[float, float]) -> Rect:
        """This hold's box around `centre`, kept on the screen."""
        return box_around(centre, self.hold_wh, *self.screen)


def _write_json(path: Path, record: dict) -> None:
    """Put `record` at `path` in one step: the MCP server, another process, may be reading the file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    tmp.replace(path)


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
    _write_json(folder / f"{sel_id}.json", record)
    make_latest(record)
    _prune(folder)
    return record


def make_latest(record: dict) -> None:
    """Point latest.json at a selection that is already saved."""
    latest = config.latest_path()
    latest.parent.mkdir(parents=True, exist_ok=True)
    _write_json(latest, record)


def rewrite_selection(record: dict, latest: bool = True) -> None:
    """Write a saved selection again, after its record gained or changed fields.

    The selection keeps its id and its place among the saved ones, and
    nothing is pruned, so a context image written a moment ago for this
    record is safe. `latest` says whether latest.json points at this
    selection and has to follow.
    """
    _write_json(config.selections_dir() / f"{record['id']}.json", record)
    if latest:
        make_latest(record)


def save_element_crop(record: dict, png: bytes) -> str:
    """Write the crop of the control a saved selection was narrowed to. Returns its path.

    It gets a file of its own. The selection's first image, the whole box,
    stays as it is: a reader that still holds the record from before may be
    about to open it.
    """
    path = config.selections_dir() / f"{record['id']}{ELEMENT_SUFFIX}"
    path.write_bytes(png)
    return str(path)


def _prune(folder: Path) -> None:
    records = sorted(folder.glob("*.json"))
    for old in records[:-KEEP_SELECTIONS]:
        old.unlink(missing_ok=True)
        for suffix in (".png", ELEMENT_SUFFIX):
            old.with_name(old.stem + suffix).unlink(missing_ok=True)
    drop_unused_context_images(folder)
