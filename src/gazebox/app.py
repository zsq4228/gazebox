"""The running app: gaze -> box -> capture -> clipboard + saved selection, then what the selection is.

A release saves the crop, copies it and marks it at once. A moment later the
screen around it is kept and what is under the gaze is read in words
(context.py). When that names one control clearly, the selection becomes the
control; otherwise, with --snap, Claude is asked to pick a target in the box.
"""

from __future__ import annotations

import queue
import signal
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from gazebox import config, context, context_image, trace
from gazebox.calibration import RecenterSession, recenter_look
from gazebox.capture import crop, encode_png, grab_primary
from gazebox.features import FEATURE_NAMES, HEAD_FEATURES
from gazebox.filters import OneEuroFilter
from gazebox.hotkey import Action, HoldTapMachine, HotkeyListener
from gazebox.model import GazeModel
from gazebox.pointer import warp_cursor
from gazebox.posture import PostureMonitor
from gazebox.selection import (
    KEEP_SELECTIONS,
    HoldEstimator,
    Rect,
    element_rect,
    make_latest,
    marker_rect,
    rewrite_selection,
    save_element_crop,
    save_selection,
)

FLASH_S = 0.9
# A message that asks the user to do something stays up long enough to be read.
NOTICE_S = 3.0
CAPTURE_DELAY_MS = 120  # let the overlay disappear before the screenshot
# A hold that still has no gaze estimate after this long gets a hint on screen.
# Sooner, and the hint would blink at the start of every hold.
NO_GAZE_HINT_S = 0.5
REVIEW_TEXT = "tap = next · Esc = whole region"
# How long after a capture the screen around it is written to disk and read.
# The crop is saved and the marker is up by then (the overlay paints on the
# next turn of the event loop), and writing that picture keeps the Qt thread
# for about 60 ms, which nobody should see as a marker that comes late.
AFTER_MARKER_S = 0.05
READING_TEXT = "Reading the screen…"
LOOKING_TEXT = "Claude is looking…"
# What `context.collect` found that goes into a selection's record.
CONTEXT_FIELDS = (
    "app", "window_title", "url", "document", "element", "element_path", "candidates", "text_lines"
)  # fmt: skip
# The part of it that is as true of a target picked inside the box as of the box.
SHARED_FIELDS = ("app", "window_title", "url", "document")
# Why a selection's record has none of those fields.
CONTEXT_OFF = "Context is off (--no-context, or context = false in the config file)."
NOT_MACOS = "gazebox reads the app, the control and the text on macOS only."
SUPERSEDED = "Another selection, or a cancel, came before gazebox had read this one."
TARGET_FIRST = "The target was picked before gazebox had read the screen."
QUIT = "gazebox quit before it had read this one."
RECENTER_MODES = config.RECENTER_MODES
# A dot that waits for a tap goes away by itself after this long, so that it
# is never left sitting on the user's work.
RECENTER_INVITE_S = 20.0
RECENTER_INVITE = "Look at the dot and tap the key · Esc skips"
RECENTER_PROMPT = "Look at the dot"
RECENTER_UNSURE = "{px:.0f} px off? Look at the dot and tap the key again · Esc skips"
RECENTER_SKIPPED_TEXT = "Re-centre skipped."
RECENTERED_TEXT = "Re-centred"
RECENTER_FAILED_TEXT = "Could not re-centre. Look at the dot, or run gazebox calibrate"
RECENTER_NO_FACE_TEXT = "No face in view, so no re-centre."
RECENTER_RETRY = " Double-tap to try again."
MOVED_TEXT = "You have moved since calibrating."
MOVED_REMEDY = " Double-tap to re-centre."
NO_GAZE_HOLD = "No gaze yet: is your face in view?"
NO_GAZE_RELEASE = "No gaze data: check camera and lighting"
PAUSED_TEXT = "Paused: choose Resume tracking in the gazebox menu"
CALIBRATING_TEXT = "Calibration is running: gazebox carries on when its window closes"
# A problem with the camera or the key stays on the overlay this long: it has
# to be noticed by someone who is not looking for it.
PROBLEM_S = 8.0


def can_enrich() -> bool:
    """Whether `context.collect` has anything to ask here: it reads the screen through macOS."""
    return sys.platform == "darwin"


def pending() -> dict:
    """The `enrichment` of a record that is not final: fields, or a finer target, may still follow."""
    return {"status": "pending"}


def skipped(reason: str) -> dict:
    """The `enrichment` of a record that will get no fields, and why."""
    return {"status": "skipped", "reason": reason}


def is_pending(record: dict | None) -> bool:
    status = (record or {}).get("enrichment")
    return isinstance(status, dict) and status.get("status") == "pending"


def stored_notice(settings: config.Settings, reads: bool, blocked: str = "") -> str:
    """Lines for start-up about what is kept with each selection, and how to keep less.

    `reads` says whether selections are also described in words here, and
    `blocked` holds the lines about what of that cannot be read on this Mac.
    """
    where = config.selections_dir()
    if not settings.context:
        return f"Only the crop of each selection is kept, in {where} (context is off).\n"
    kept = "the crop, a picture of the whole screen at that moment"
    if reads:
        kept += (
            ", and what gazebox reads at the spot (app, window title, page or file, the control, the text in the box)"
        )
    text = (
        f"Each selection is kept in {where}, the last {KEEP_SELECTIONS}: {kept}. "
        "--no-context keeps the crop alone.\n"
    )
    if reads and settings.snap_elements:
        text += (
            "When it is clear which control you looked at, the selection becomes that control "
            "(--no-snap-elements keeps the box).\n"
        )
    return text + blocked


def controls_blocked() -> str:
    """A line for start-up when Accessibility is off, which leaves controls unnamed; empty when it is on."""
    try:
        from gazebox import permissions

        if permissions.accessibility() != permissions.DENIED:
            return ""
        return (
            f"Accessibility is off for {permissions.host_name()}, so gazebox cannot name the control you look at. "
            f"To get that, turn it on in {permissions.settings_path('accessibility')} and start gazebox again.\n"
        )
    except Exception:
        return ""


def text_blocked() -> str:
    """A line for start-up when the text in a selection cannot be read, for want of the Vision framework."""
    try:
        if context.ocr_available():
            return ""
    except Exception:
        return ""
    return (
        "Text recognition is not installed, so the text in a selection is not read. "
        "To get it: pip install 'gazebox[ocr]'\n"
    )


@dataclass
class Capture:
    """What the latest release captured, kept until its record is final.

    The record is final once the screen around the selection has been written
    and read, and Claude has answered when it was asked.
    """

    frame: np.ndarray | None  # the whole screenshot; dropped once nothing more is cut from it
    scale: float  # its pixels per logical pixel
    rect: Rect
    centre: tuple[float, float]
    png: bytes  # the crop of `rect`
    record: dict
    due: float  # when the follow-up may run
    # What the record's `enrichment` becomes when it is final; None while the reading is still to come.
    outcome: dict | None = None
    followed_up: bool = False
    # Claude is asked only when the reading names no control, so it waits for the reading.
    claude_waits: bool = False
    unwritten: bool = False  # the record has changed since it was last written to disk


def headline(text: str) -> str:
    """The first line of a message, which says what is wrong; the lines after it say what to do."""
    return text.split("\n", 1)[0]


def cap_notice(cap: int, coverage: float | None, wanted: float) -> str:
    """A line for start-up when the box had to stop at its cap; empty when it did not.

    Only the cap makes a box cover less than was asked for, so falling short
    is the sign that it bit. It may have bitten on one side only, so the line
    names the limit and not the box.
    """
    if coverage is None or coverage >= wanted - 0.005:
        return ""
    return (
        f"This calibration is coarse, so the box stops at its limit of {cap} px a side and will contain what "
        f"you look at about {coverage:.0%} of the time; run `gazebox calibrate` again in better light for a "
        "closer fit.\n"
    )


def recentered_text(moved_px: float) -> str:
    """What a successful re-centre says: how far it moved the estimate, so that a wrong one shows."""
    if moved_px < 0.5:
        return f"{RECENTERED_TEXT}: already lined up"
    return f"{RECENTERED_TEXT}: moved {moved_px:.0f} px"


class GazeboxApp:
    def __init__(self, settings: config.Settings, model: GazeModel, qt_app):
        from PySide6.QtCore import QTimer

        from gazebox.overlay import Overlay, OverlayState
        from gazebox.tracker import GazeTracker

        if settings.recenter not in RECENTER_MODES:
            raise ValueError(f"recenter must be one of {', '.join(RECENTER_MODES)}; got {settings.recenter!r}")
        self._State = OverlayState
        self.settings = settings
        self.model = model
        self.qt_app = qt_app
        self.clock = time.monotonic  # the tests put their own clock here
        geo = qt_app.primaryScreen().geometry()
        self.screen_w, self.screen_h = geo.width(), geo.height()

        self.overlay = Overlay(qt_app.primaryScreen())
        self.tracker = GazeTracker(settings.camera_index)
        self.keys: "queue.SimpleQueue[tuple[str, float]]" = queue.SimpleQueue()
        self.listener = HotkeyListener(settings.hotkey, self.keys, settings.hotkey_backend)
        self.machine = HoldTapMachine(
            settings.min_hold_s, settings.review_timeout_s, settings.max_hold_s, settings.double_tap_s
        )
        # Gaze as the model predicts it, unfiltered: the box and the capture take
        # a median over these. The One Euro output is only worked out for the
        # --show-gaze dot and for a box that follows in "drag" mode.
        self.raw_history: deque[tuple[float, float, float]] = deque(maxlen=600)
        self.filter = OneEuroFilter()
        self.smoothed: tuple[float, float] | None = None
        self.moved_hint = ""
        self._trace_failed = False
        self._use_model(model)
        self.recentering: RecenterSession | None = None
        # The dot is up and waits for a tap until this time (0: it is not
        # waiting). Nothing is measured before the tap: it is the only sign
        # that the user is looking at the dot and not at something else.
        self.invite_until = 0.0
        # What the look before measured, while the dot asks for another one
        # because that was too large a change to take from a single look.
        self.unconfirmed: tuple[float, float] | None = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        # Reading what is under a selection (context.collect) has a worker of its own: it waits for
        # macOS, and must hold up neither the Qt thread nor Claude's answer.
        self.reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gazebox-context")
        self.capture: Capture | None = None  # the latest capture, while its record is not final
        self.reading: Future | None = None  # context.collect at work on that capture
        self.latest_id: str | None = None  # the selection latest.json points at
        self.warming = None  # the thread loading the text recognition model, from start()
        self._reading_failed = False
        # Paused from the menu: the tracker is stopped, so the camera is off.
        self.paused = False
        # `gazebox calibrate` running as a child process, started from the menu.
        self.calibrating: subprocess.Popen | None = None
        self.menu = None  # the menu bar item, once start() has made one
        # Why the hold key is not heard, as last reported; None while it is.
        self._hotkey_problem: str | None = None
        # The marker time was not set by the user, so it goes with Skydive mode
        # when that is switched in the menu.
        self._pin_follows_mode = settings.pin_s == config.default_pin_s(settings.skydive)

        self.generation = 0  # bumps on every new selection or cancel; stale work is dropped
        self.pending: Future | None = None
        self.pending_gen = -1
        self.region: Rect | None = None
        self.region_rgb: np.ndarray | None = None
        self.region_scale = 1.0
        self.region_record: dict | None = None
        self.candidates: list = []
        self.active = 0
        self.committed: dict[int, dict] = {}  # candidate index -> its saved record
        self.flash_until = 0.0
        self.pin_until = 0.0
        self.state = OverlayState()
        self._dirty = True
        self._reported_error = False

        self.timer = QTimer()
        self.timer.timeout.connect(self.step)

    def _use_model(self, model: GazeModel) -> None:
        """Work from this calibration: its box, its posture reference, no offset, and no gaze from before."""
        self.model = model
        if tuple(model.screen) != (self.screen_w, self.screen_h):
            print(
                f"warning: calibrated on a {model.screen[0]}x{model.screen[1]} screen, "
                f"now {self.screen_w}x{self.screen_h}. Run `gazebox calibrate` again."
            )
        settings, screen = self.settings, (self.screen_w, self.screen_h)
        # Which box a hold shows and what a release captures. The box for this
        # calibration, its cap and how often it contains what is looked at are
        # fixed from here on, so they are kept at hand.
        self.estimator = HoldEstimator(settings, screen, model.axis_rms(), model.jitter_px)
        self.box_wh, self.box_cap, self.coverage = (
            self.estimator.box_wh,
            self.estimator.box_cap,
            self.estimator.coverage,
        )
        self.live = self.estimator.live
        # With --trace, what every selection needs to be run again later (see trace.py).
        self.tracer = trace.Recorder(settings, screen, model.error_figures()) if settings.trace else None
        # What the last re-centre measured. It is added to every prediction and
        # lasts until gazebox quits: tomorrow the user sits differently again.
        self.offset = (0.0, 0.0)
        self.posture = PostureMonitor(model.head_reference(), model.head_std, settings.posture_threshold)
        self._forget_gaze()

    def _forget_gaze(self) -> None:
        """Drop the gaze collected so far: what comes next must not be mixed with it."""
        self.raw_history.clear()
        if self.tracer is not None:
            self.tracer.clear()
        self.filter.reset()
        self.smoothed = None

    # ---- lifecycle -------------------------------------------------------

    def start(self) -> None:
        self.tracker.start()
        self.listener.start()
        self.overlay.show()
        self.timer.start(16)
        signal.signal(signal.SIGINT, lambda *_: self.qt_app.quit())
        menu_line = self._make_menu() if self.settings.menu_bar else ""
        reads = self._reads_screen()
        if reads:
            # The first text recognition in a process takes over a second, so it is done now.
            try:
                self.warming = context.warm_up()
            except Exception:
                self.warming = None
        err = f"{self.model.error_px:.0f} px" if self.model.error_px else "unknown"
        key = self.settings.hotkey
        print(
            f"gazebox running. Calibration error {err}, box {self.box_wh[0]} x {self.box_wh[1]} px.\n"
            + cap_notice(self.box_cap, self.coverage, self.settings.box_coverage)
            + (
                f"Look at the dot in the middle of the screen and tap [{key}]: gazebox lines itself up "
                "with how you are sitting today. Esc skips it.\n"
                if self.settings.recenter == "start"
                else ""
            )
            + f"Hold [{key}] while looking at something, release to select.\n"
            + (
                f"Double-tap [{key}] to re-centre when the box sits off what you look at.\n"
                if self.settings.double_tap_s > 0
                else ""
            )
            + (
                f"AI snap is on ({self.settings.model}): the best match is copied at once. "
                "Tap the key for the next one, Esc for the whole region.\n"
                if self.settings.snap
                else "AI snap is off (use --snap to turn it on).\n"
            )
            + ("The pointer moves to each selection (--warp).\n" if self.settings.warp else "")
            + (
                f"Tracing is on: every selection writes a small file to {config.traces_dir()} "
                "(gaze points and key timing, no pixels).\n"
                if self.settings.trace
                else ""
            )
            + (
                f"Each selection stays marked for {self.settings.pin_s:.0f} s "
                f'({config.MARKER_COLOR_NAME} box tagged "{config.MARKER_TAG}"). '
                "Tap the key or press Esc to clear it.\n"
                if self.settings.pin_s > 0
                else ""
            )
            + (
                "Skydive: select first, then tell Skydive what to do with it. "
                "Run `gazebox skydive` once for the custom instructions to paste into Skydive.\n"
                if self.settings.skydive
                else ""
            )
            + stored_notice(self.settings, reads, controls_blocked() + text_blocked() if reads else "")
            + menu_line
            + "Ctrl+C to quit."
        )
        self._check_listener()
        if self.listener.warning and not self._hotkey_problem:
            print(self.listener.warning)
        # The dot waits for a tap of the key, so it is no use while the key is not heard.
        if self.settings.recenter == "start" and not self._hotkey_problem:
            self._invite_recenter(self.clock(), RECENTER_INVITE)

    def shutdown(self) -> None:
        self.timer.stop()
        self.listener.stop()
        self.tracker.stop()
        self._abandon_capture(QUIT)  # no record is left saying that more is on its way
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.reader.shutdown(wait=False, cancel_futures=True)
        if self.menu is not None:
            self.menu.close()
        if self.calibrating is not None and self.calibrating.poll() is None:
            self.calibrating.terminate()

    def _make_menu(self) -> str:
        """Put the item in the menu bar. Returns the line start-up prints about it.

        The item is a convenience: when it cannot be made, gazebox says so
        here, once, and runs without it.
        """
        from gazebox.menubar import MenuBar

        self.menu = MenuBar(self)
        if self.menu.error:
            return self.menu.error + "\n"
        return "The gazebox item in the menu bar pauses, re-centres, recalibrates and quits (--no-menu: no item).\n"

    def _refresh_menu(self) -> None:
        if self.menu is not None:
            self.menu.refresh()

    # ---- what the menu bar item shows and does (menubar.Controller) -------

    @property
    def skydive(self) -> bool:
        return self.settings.skydive

    @property
    def status_text(self) -> str:
        """One short line for the top of the menu: what gazebox is doing, or what is in its way."""
        if self.calibrating is not None:
            return "Calibrating"
        if self.paused:
            return "Paused"
        for problem in (self.tracker.error, self._hotkey_problem):
            if problem:
                return headline(problem)
        error = f"{self.model.error_px:.0f} px" if self.model.error_px else "unknown"
        return f"Ready, calibration error {error}"

    def toggle_pause(self) -> None:
        """Pause: stop the tracker, so that the camera and its light go off. Resume: start it again."""
        if self.calibrating is not None:
            print(CALIBRATING_TEXT + ".")
        elif self.paused:
            self._resume()
            print("Tracking again.")
        else:
            self._pause()
            print("Paused: the camera is off. Resume tracking in the gazebox menu switches it back on.")

    def _pause(self) -> None:
        self.paused = True
        self._clear_screen()
        self.tracker.stop()
        self._forget_gaze()
        self._refresh_menu()

    def _resume(self) -> None:
        self.paused = False
        self._reported_error = False  # the camera is opened afresh, and may fail afresh
        self._forget_gaze()
        self.tracker.start()
        self._refresh_menu()

    def recentre(self) -> None:
        """Put the re-centre dot up. It waits for a tap of the key, which says that the eyes are on it."""
        key = self.settings.hotkey
        if self.paused or self.calibrating is not None:
            print("Re-centre needs the camera: resume tracking first.")
        elif self._hotkey_problem:
            # The tap the dot would wait for cannot come.
            print(self._hotkey_problem)
            self._flash(None, headline(self._hotkey_problem), seconds=PROBLEM_S, say=False)
        elif self.recentering is None and not self.invite_until:
            self._clear_screen()
            print(f"Re-centre: look at the dot in the middle of the screen and tap [{key}]. Esc skips it.")
            self._invite_recenter(self.clock(), RECENTER_INVITE)

    def recalibrate(self) -> None:
        """Run `gazebox calibrate` in a process of its own, with tracking paused, and take up its result.

        A child process, because the calibration window needs the keyboard and
        the front of the screen, which this process gave up to be a menu bar
        app. step() notices when it ends.
        """
        if self.calibrating is not None:
            print(CALIBRATING_TEXT + ".")
            return
        self._pause()  # the calibration needs the camera
        cmd = [sys.executable, "-m", "gazebox", "calibrate", "--camera", str(self.settings.camera_index)]
        try:
            self.calibrating = subprocess.Popen(cmd)
        except OSError as e:
            print(f"The calibration could not be started ({e}).")
            self._resume()
            return
        print("Recalibrating: tracking is paused until the calibration window closes.")
        self._refresh_menu()

    def _poll_calibration(self) -> None:
        child = self.calibrating
        if child is None or child.poll() is None:
            return
        self.calibrating = None
        from gazebox.setup import load_calibration

        model, problem = load_calibration() if child.returncode == 0 else (None, None)
        if model is not None:
            self._use_model(model)
            err = f"{model.error_px:.0f} px" if model.error_px else "unknown"
            print(
                f"Using the new calibration: error {err}, box {self.box_wh[0]} x {self.box_wh[1]} px.\n"
                + cap_notice(self.box_cap, self.coverage, self.settings.box_coverage)
                + "Tracking again."
            )
        elif problem:
            print(f"The new calibration in {problem}, so the one from before stays in use. Tracking again.")
        else:
            print("No new calibration was saved, so the one from before stays in use. Tracking again.")
        self._resume()

    def set_skydive(self, on: bool) -> None:
        """Switch Skydive mode for the rest of this run: the marker on each selection, and the hints."""
        self.settings.skydive = bool(on)
        if self._pin_follows_mode:
            self.settings.pin_s = config.default_pin_s(self.settings.skydive)
        pin = self.settings.pin_s
        if pin <= 0:
            self._unpin()
        marked = f"each selection stays marked for {pin:.0f} s" if pin > 0 else "selections are not marked"
        if self.settings.skydive:
            print(
                f"Skydive mode on: {marked}. Select first, then tell Skydive what to do with it. "
                "Run `gazebox skydive` once for the custom instructions to paste into Skydive.\n"
                'It stays on until gazebox quits. To start in it every time, set mode = "skydive" in the config file.'
            )
        else:
            print(f"Skydive mode off: {marked}. It stays off until gazebox quits.")
        self._refresh_menu()

    def open_config(self) -> None:
        from gazebox.cli import edit_config

        edit_config(config.config_path())

    def quit(self) -> None:
        print("Quitting gazebox.")
        self.qt_app.quit()

    # ---- problems with the key ---------------------------------------------

    def _check_listener(self) -> None:
        """Report a change in whether the hold key is heard: in the terminal, on the overlay and in the menu.

        It covers a listener that could not start, one that has ended since,
        and Input Monitoring being off. A problem is said once, until it changes.
        """
        problem = self.listener.problem
        if problem == self._hotkey_problem:
            return
        self._hotkey_problem = problem
        if problem:
            print(problem)
            if self.machine.holding:
                # The key-up that would end this hold cannot arrive. Left alone,
                # its box would go on following the eyes, in place of the message.
                self._clear_screen()
            self._stop_recenter()  # the dot waits for a tap that cannot come
            self._flash(None, headline(problem), seconds=PROBLEM_S, say=False)
        self._refresh_menu()

    def _no_gaze_text(self, held: bool) -> str:
        """What a hold says when there is no gaze to go by: the reason, when gazebox knows it."""
        if self.calibrating is not None:
            return CALIBRATING_TEXT
        if self.paused:
            return PAUSED_TEXT
        if self.tracker.error:
            return headline(self.tracker.error)
        return NO_GAZE_HOLD if held else NO_GAZE_RELEASE

    def _clear_screen(self) -> None:
        """Drop whatever is going on: a hold, candidates on screen, Claude's answer on its way, the dot, a marker."""
        self._next_generation()
        self.candidates = []
        self.machine.reset()
        self.recentering, self.invite_until, self.unconfirmed = None, 0.0, None
        self.flash_until = self.pin_until = 0.0
        if self.tracer is not None:
            self.tracer.cancel()
        self.state = self._State()
        self._dirty = True

    # ---- main loop ------------------------------------------------------

    def step(self) -> None:
        now = self.clock()
        self._poll_calibration()
        samples = self.tracker.drain()
        if self.paused:
            samples = []  # frames that were on their way when the tracker was stopped
        for t, f in samples:
            self.posture.feed(t, f[HEAD_FEATURES])
            if self.recentering is not None:
                self.recentering.feed(t, f)
            x, y = self.model.predict_point(f, self.offset)
            self.raw_history.append((t, float(x), float(y)))
            if self.tracer is not None:
                self.tracer.sample(now, t, x, y, f[HEAD_FEATURES])
            if self.settings.show_gaze or self.settings.box_follow == "drag":
                sx, sy = self.filter(t, (x, y))
                self.smoothed = (float(sx), float(sy))

        if self.tracker.error and not self._reported_error:
            print(f"error: {self.tracker.error}")
            self._reported_error = True
            self._stop_recenter()  # no camera, so nothing to wait for
            self._refresh_menu()
        self._check_listener()

        while True:
            try:
                kind, t = self.keys.get_nowait()
            except queue.Empty:
                break
            if kind == "down":
                if self._hotkey_problem:
                    # The key is heard after all, so the notice is taken back.
                    self.listener.heard()
                    self._check_listener()
                actions = self.machine.key_down(t)
            elif kind == "up":
                actions = self.machine.key_up(t)
            elif kind == "other":
                actions = self.machine.other_key(t) if self.settings.chord_cancel else []
            else:
                self._stop_recenter()  # Esc skips the dot
                actions = self.machine.escape(t)
                # Esc also cancels while Claude is still looking, and clears a pinned
                # marker (the key machine is idle in both cases).
                if not actions and (
                    self.pending is not None or self.state.region is not None or self.state.pin is not None
                ):
                    actions = [Action.CANCEL]
            for a in actions:
                self.handle(a, t)
        for a in self.machine.tick(now):
            self.handle(a, now)

        self._poll_recenter(now)

        if self.machine.selecting:
            centre = self.estimator.frame(now, self.raw_history, self.smoothed)
            if self.tracer is not None:
                self.tracer.frame(now, centre)
            if centre is not None:
                self.state.box = self.estimator.rect(centre)
                self.state.status = self.moved_hint
            elif now - self.machine.press_t >= NO_GAZE_HINT_S:
                self.state.status = self._no_gaze_text(held=True)
            self._dirty = True

        if self.settings.show_gaze and self.smoothed is not None:
            self.state.gaze = self.smoothed
            self._dirty = True

        self._poll_capture(now)
        self._poll_snap(now)

        if self.flash_until and now >= self.flash_until:
            # The status text goes; a pinned marker stays until its own deadline.
            self.flash_until = 0.0
            self.state = self._State(pin=self.state.pin, pin_label=self.state.pin_label)
            self._dirty = True

        if self.pin_until and now >= self.pin_until:
            self._unpin()

        if self._dirty:
            self.overlay.set_state(self.state)
            self._dirty = False

    def handle(self, action: Action, t: float) -> None:
        if action is Action.SELECT_START:
            self._next_generation()
            self.candidates = []
            self.flash_until = 0.0
            self.pin_until = 0.0
            # A selection comes first: the dot goes, and the offset stays as it was.
            self.recentering, self.invite_until, self.unconfirmed = None, 0.0, None
            # Once the user has moved, the hold gets a wider box (see
            # HoldEstimator.press) and says what to do about it.
            moved = self.posture.moved
            self.estimator.press(self.machine.press_t, moved)
            remedy = MOVED_REMEDY if self.settings.double_tap_s > 0 else ""
            self.moved_hint = (MOVED_TEXT + remedy) if moved else ""
            if self.tracer is not None:
                self.tracer.press(self.machine.press_t, moved, self.posture.shift, self.offset)
            self.state = self._State()
            self._dirty = True
        elif action is Action.SELECT_END:
            centre = self.estimator.release(t, self.raw_history)
            if centre is None:
                self._write_trace(t, None, None)
                self._flash(None, self._no_gaze_text(held=False))
                return
            rect = self.estimator.rect(centre)
            self.overlay.clear_now()
            self.state = self._State()
            gen = self.generation
            from PySide6.QtCore import QTimer

            QTimer.singleShot(CAPTURE_DELAY_MS, lambda: self._capture(rect, centre, gen))
            # After the screenshot is on its way, so that writing a file cannot hold it up.
            self._write_trace(t, centre, rect)
        elif action is Action.NEXT:
            if self.candidates:
                self._commit((self.active + 1) % len(self.candidates))
        elif action is Action.REVIEW_END:
            # The other candidates leave the screen. The one taken last is already
            # the selection, so there is nothing left to do or to announce.
            self.candidates = []
            self.state = self._State(pin=self.state.pin, pin_label=self.state.pin_label)
            self._dirty = True
        elif action is Action.CANCEL:
            if self.candidates and self.region is not None:
                self._back_to_region()  # Esc while the candidates are on screen
                return
            self._next_generation()
            self.candidates = []
            self.pin_until = 0.0
            if self.tracer is not None:
                self.tracer.cancel()  # a hold that was dropped is not a selection
            self.state = self._State()
            self._dirty = True
        elif action is Action.DISMISS:
            if self.invite_until:
                # The tap the dot was waiting for. Should a second one follow,
                # it finds the dot collecting and changes nothing.
                self._start_recenter(t)
                return
            if self.state.pin is not None:
                # This tap had a marker to clear, so it is not half of a double tap.
                self.machine.forget_tap()
            self._unpin()
        elif action is Action.RECENTER:
            # Only with nothing on screen: no marker, no candidates, no region
            # that Claude is looking at, and no dot that is up already.
            if self.recentering is None and self.state.pin is None and self.state.region is None:
                self._start_recenter(t)

    # ---- box size, posture, re-centre ------------------------------------

    def _box_meta(self) -> dict:
        """What is saved with a selection about the box it was made with."""
        coverage = self.estimator.hold_coverage
        return {
            "box_wh": list(self.estimator.hold_wh),
            "expected_coverage": None if coverage is None else round(coverage, 3),
        }

    def _dot_target(self) -> tuple[float, float]:
        return (self.screen_w / 2, self.screen_h / 2)

    def _invite_recenter(self, now: float, text: str) -> None:
        """Put the dot up in the middle of the screen and wait for a tap. Nothing is measured yet.

        At start-up the user is still reading what the terminal printed when
        the dot appears. Frames collected then would be of eyes resting
        somewhere else, and those cannot be told from a change of posture. So
        the dot waits for the user to say, with a tap, that they are on it.
        """
        self.invite_until = now + RECENTER_INVITE_S
        self.state = self._State(dot=self._dot_target(), dot_text=text)
        self._dirty = True

    def _start_recenter(self, now: float) -> None:
        """Put the dot up in the middle of the screen (or keep it up) and start collecting."""
        self.recentering = RecenterSession(self._dot_target(), now)
        self.invite_until = 0.0
        self.flash_until = 0.0
        self.state = self._State(dot=self._dot_target(), dot_text=RECENTER_PROMPT)
        self._dirty = True

    def _stop_recenter(self) -> None:
        """Take the dot down without changing anything, whether it was collecting or waiting."""
        if self.recentering is None and not self.invite_until:
            return
        self.recentering, self.invite_until, self.unconfirmed = None, 0.0, None
        self.state = self._State()
        self._dirty = True

    def _poll_recenter(self, now: float) -> None:
        if self.invite_until and now >= self.invite_until:
            self._stop_recenter()  # nobody tapped: out of the way, and nothing on screen about it
            later = f" Double-tap [{self.settings.hotkey}] to do it later." if self.settings.double_tap_s > 0 else ""
            print(RECENTER_SKIPPED_TEXT + later)
            return
        session = self.recentering
        if session is None:
            return
        if not session.done(now):
            self.state.dot_progress = session.progress(now)
            self._dirty = True
            return
        self.recentering = None
        earlier, self.unconfirmed = self.unconfirmed, None
        if session.start_t is None:  # the camera never showed a face
            retry = RECENTER_RETRY if self.settings.double_tap_s > 0 else ""
            self._flash(None, RECENTER_NO_FACE_TEXT + retry, seconds=NOTICE_S)
            return
        frames = np.asarray(session.samples, dtype=float).reshape(-1, len(FEATURE_NAMES))
        head = np.median(frames[:, HEAD_FEATURES], axis=0) if len(frames) else None
        look = recenter_look(
            frames,
            session.target,
            self.model,
            current=self.offset,
            head_moved=head is not None and self.posture.has_shifted(head),
            earlier=earlier,
        )
        if look.unsure:
            # A steady look, but too large a change to take from one look with
            # the head where it was. The dot stays up and asks for another;
            # the offset stays as it was unless that one says the same.
            self.unconfirmed = look.measured
            change = np.hypot(look.measured[0] - self.offset[0], look.measured[1] - self.offset[1])
            text = RECENTER_UNSURE.format(px=change)
            print(text)
            self._invite_recenter(now, text)
            return
        if look.offset is None:
            self._flash(None, RECENTER_FAILED_TEXT, seconds=NOTICE_S)
            return
        moved_px = float(np.hypot(look.offset[0] - self.offset[0], look.offset[1] - self.offset[1]))
        self.offset = look.offset
        # The predictions are now lined up for this posture, so this is the
        # posture to compare with from here on.
        self.posture.rebase(head)
        # The gaze recorded so far carries the offset from before. A hold that
        # starts now must not take its median over both.
        self._forget_gaze()
        self._flash(None, recentered_text(moved_px))

    # ---- capture / snap ---------------------------------------------------

    def _reads_screen(self) -> bool:
        """Whether a selection is also described in words: context is on, and this is a Mac."""
        return self.settings.context and can_enrich()

    def _capture(self, rect: Rect, centre: tuple[float, float], gen: int) -> None:
        """Take the screenshot and make the box the selection: saved, copied, marked.

        Everything slower (the picture of the whole screen, reading what is
        under the gaze) is left to `_follow_up`, a moment later.
        """
        if gen != self.generation:
            return
        try:
            frame = grab_primary()
        except Exception as e:
            self._flash(rect, f"Screen capture failed: {e}")
            return
        scale = frame.shape[1] / self.screen_w
        rgb = crop(frame, rect, scale)
        png = encode_png(rgb)
        if self._reads_screen():
            outcome = None
        else:
            outcome = skipped(NOT_MACOS if self.settings.context else CONTEXT_OFF)
        # With something still to come (the reading, Claude's target) the record says so, and a reader can wait.
        more_to_come = outcome is None or self.settings.snap
        record = self._save(
            png,
            {
                "kind": "region",
                "rect": rect.as_list(),
                "gaze": [round(centre[0]), round(centre[1])],
                "calibration_error_px": self.model.error_px,
                **self._box_meta(),
                "label": None,
                "enrichment": pending() if more_to_come else outcome,
            },
        )
        self._to_clipboard(rgb)
        self.capture = Capture(frame, scale, rect, centre, png, record, self.clock() + AFTER_MARKER_S, outcome)
        if not self.settings.snap:
            self._point_at(rect)
            self._flash(rect, self._done_text("Region copied"), pin=True)
            return
        self.region, self.region_rgb, self.region_scale, self.region_record = rect, rgb, scale, record
        if outcome is None and self.settings.snap_elements:
            # A control that is clear from the reading needs no call to Claude, so Claude waits for it.
            self.capture.claude_waits = True
            self.state = self._State(region=rect, status=READING_TEXT)
            self._dirty = True
        else:
            self._ask_claude()

    def _ask_claude(self) -> None:
        """Hand the region to Claude, on the worker thread, to pick the likely targets in it."""
        from gazebox.snap import find_candidates

        self.state = self._State(region=self.region, status=LOOKING_TEXT)
        self._dirty = True
        self.pending = self.executor.submit(
            find_candidates, self.region_rgb, self.settings.model, self.settings.effort
        )
        self.pending_gen = self.generation

    # ---- after the capture: the screen around it, and what it shows in words ----
    #
    # Nothing below may raise into the Qt loop or cost a selection: the crop is
    # saved and copied before any of it runs.

    def _save(self, png: bytes, meta: dict) -> dict:
        record = save_selection(png, meta)
        self.latest_id = record["id"]
        return record

    def _make_latest(self, record: dict) -> None:
        make_latest(record)
        self.latest_id = record["id"]

    def _write(self, capture: Capture) -> None:
        """Write the capture's record again if it has changed, and latest.json when that points at it."""
        if not capture.unwritten:
            return
        capture.unwritten = False
        try:
            rewrite_selection(capture.record, latest=capture.record.get("id") == self.latest_id)
        except Exception as e:
            self._say_reading_failed(e)

    def _next_generation(self) -> None:
        """A new selection or a cancel: whatever is still on its way for the selection before is stale."""
        self.generation += 1
        self._abandon_capture(SUPERSEDED)

    def _abandon_capture(self, reason: str) -> None:
        """Stop waiting for the latest capture's reading. A result that arrives after this is never looked at.

        Its record must not go on saying that more is on its way, so it gets
        the outcome it had reached, or `reason` for having none.
        """
        capture, self.capture = self.capture, None
        reading, self.reading = self.reading, None
        if reading is not None:
            reading.cancel()  # one that has not started never will
        if capture is None:
            return
        if is_pending(capture.record):
            capture.record["enrichment"] = capture.outcome or skipped(reason)
            capture.unwritten = True
        self._write(capture)

    def _poll_capture(self, now: float) -> None:
        """Carry the latest capture on: its follow-up when that is due, then what the reading found."""
        capture = self.capture
        if capture is None:
            return
        if not capture.followed_up and now >= capture.due:
            self._follow_up()
        reading = self.reading
        if reading is None or not reading.done():
            return
        if self.machine.holding:
            # The key is down. If this turns into a new selection the reading
            # is stale; if it is a tap on the marker, the marker goes first.
            return
        self.reading = None
        took = None
        try:
            took = self._describe(capture, reading.result())
        except Exception as e:  # collect does not raise, but nothing from a worker may reach the Qt loop
            capture.outcome = skipped(f"Reading the screen failed ({e}).")
            self._say_reading_failed(e)
        self._reading_over(capture, took)

    def _follow_up(self) -> None:
        """Once the marker is up: keep the screen around the selection, and start reading what is under the gaze.

        The picture and the record that points at it are written in one go on
        the Qt thread, with no other selection saved in between: saving one
        prunes every context image that no record points at.
        """
        capture = self.capture
        if capture is None or capture.followed_up:
            return
        capture.followed_up = True
        if self.settings.context and capture.frame is not None:
            fields = context_image.save_context_image(capture.frame, capture.rect, capture.scale)
            capture.record.update(fields)
            capture.unwritten = capture.unwritten or bool(fields)
        if capture.outcome is None:
            try:
                self.reading = self.reader.submit(
                    context.collect, capture.centre, capture.rect, capture.png, error_px=self.model.error_px
                )
            except Exception as e:
                capture.outcome = skipped(f"Reading the screen failed ({e}).")
                self._say_reading_failed(e)
        if self.reading is not None:
            self._write(capture)
        else:
            self._reading_over(capture, None)

    def _reading_over(self, capture: Capture, took: tuple[Rect, np.ndarray, dict] | None) -> None:
        """The reading has ended, or there was none: show what it changed, and give Claude its turn if it waited."""
        capture.frame = None  # nothing more is cut from the screenshot
        waited, capture.claude_waits = capture.claude_waits, False
        try:
            if took is not None:
                self._show_element(*took, fresh=waited)
            elif waited:
                self._ask_claude()
        except Exception as e:
            self._say_reading_failed(e)
        self._settle()
        self._write(capture)  # not final yet: what was read is there for a reader while Claude looks

    def _settle(self) -> None:
        """Make the latest capture's record final, once nothing more is on its way for it."""
        capture = self.capture
        if capture is None or capture.outcome is None or capture.claude_waits or self.pending is not None:
            return
        self.capture = None
        if capture.record.get("enrichment") != capture.outcome:
            capture.record["enrichment"] = capture.outcome
            capture.unwritten = True
        self._write(capture)

    def _finish_region(self) -> None:
        """Claude has answered: bring the region's record up to date before anything else is saved.

        An answer can beat the follow-up. The picture of the screen has to be
        written, and the region's record pointing at it, before a target is
        saved: saving prunes pictures that no record points at.
        """
        self._follow_up()
        self._settle()

    def _describe(self, capture: Capture, found: dict) -> tuple[Rect, np.ndarray, dict] | None:
        """Put what `context.collect` found into the capture's record (in memory; `_write` saves it).

        When it names a control and the selection may become one, the record
        becomes that control: its frame, its label, a crop of it. The box
        stays in the record as the wider region. Returns (frame, crop,
        element) then, and None when the selection stays the box.
        """
        record = capture.record
        new = {**record, **{key: found.get(key) for key in CONTEXT_FIELDS}}
        if found.get("timing_ms"):
            new["enrichment_ms"] = found["timing_ms"]
        left_out = found.get("skipped")
        outcome = {"status": "done", **({"left_out": dict(left_out)} if left_out else {})}
        took = None
        element = found.get("element")
        target = self._control_frame(capture, element) if self.settings.snap_elements else None
        if target is not None:
            rgb = crop(capture.frame, target, capture.scale)
            if rgb.size:
                new.update(
                    kind="element",
                    rect=target.as_list(),
                    label=element.get("label"),
                    image=save_element_crop(record, encode_png(rgb)),
                    region_rect=capture.rect.as_list(),
                    region_image=record["image"],
                )
                if isinstance(new.get("context_scale"), (int, float)):
                    # The picture of the screen frames the selection, which is the control now.
                    new["context_rect"] = context_image.box_in_image(target, new["context_scale"])
                took = (target, rgb, element)
        record.update(new)
        capture.outcome, capture.unwritten = outcome, True
        return took

    def _control_frame(self, capture: Capture, element) -> Rect | None:
        """The frame the selection takes when it becomes `element`, or None when it stays the box.

        `collect` names an element only when one is well ahead of the rest.
        Even then the box stays when the control is larger than the box (an
        editor pane says less about where the user looked than the box does)
        or lies wholly outside the box the user saw.
        """
        if not isinstance(element, dict) or capture.frame is None:
            return None
        target = element_rect(element.get("frame"), self.screen_w, self.screen_h)
        box = capture.rect
        if target is None or target.w * target.h > box.w * box.h:
            return None
        apart = (
            target.x >= box.x + box.w
            or box.x >= target.x + target.w
            or target.y >= box.y + box.h
            or box.y >= target.y + target.h
        )
        return None if apart else target

    def _show_element(self, target: Rect, rgb: np.ndarray, element: dict, fresh: bool) -> None:
        """The selection has become a control: copy its crop, and move the marker (or the flash) onto it.

        `fresh` says that nothing was marked yet, because the region was
        still waiting for this. Otherwise the marker moves only when it is
        still up: one the user has tapped away stays away.
        """
        self._to_clipboard(rgb)
        self._point_at(target)
        if fresh:  # the region and its "reading" text make way
            self.candidates = []
            self.state = self._State()
            self._dirty = True
        if self.recentering is not None or self.invite_until:
            return  # the re-centre dot has the screen
        pinned = self.settings.pin_s > 0
        if pinned and not fresh and self.state.pin is None:
            return
        now = self.clock()
        frame = marker_rect(target, self.screen_w, self.screen_h)
        text = self._done_text(f"{element.get('label') or 'Control'} copied")
        if pinned:
            self.state = self._State(pin=frame, pin_label=context.element_name(element), status=text)
            if fresh or not self.pin_until:
                self.pin_until = now + self.settings.pin_s
        else:
            self.state = self._State(flash=frame, status=text)
        self.flash_until = now + FLASH_S
        self._dirty = True

    def _say_reading_failed(self, error: Exception) -> None:
        if not self._reading_failed:  # once is enough; the selections go on
            print(f"Could not read or save what is around a selection ({error}). The selection itself was saved.")
            self._reading_failed = True

    def _poll_snap(self, now: float) -> None:
        if self.pending is None or not self.pending.done():
            return
        if self.machine.holding:
            # The key is down. If this turns into a new selection the answer is
            # stale; if it was a tap, it was not aimed at candidates the user had
            # not seen yet. Either way, wait for the key to come up.
            return
        fut, self.pending = self.pending, None
        if self.pending_gen != self.generation:
            return
        try:
            cands = fut.result()
        except Exception as e:
            self._finish_region()
            self._point_at(self.region)
            self._flash(self.region, self._done_text(f"AI failed ({e}); region kept"), pin=True)
            return
        if not cands:
            self._finish_region()
            self._point_at(self.region)
            self._flash(self.region, self._done_text("No clear target; region kept"), pin=True)
            return
        self.candidates = cands
        self.committed = {}
        self._commit(0)
        self.machine.enter_review(now)

    def _commit(self, index: int) -> None:
        """Make candidate `index` the selection, now: latest.json, clipboard, pointer, marker.

        The other candidates stay on screen and a tap takes the next one, so
        there is no wait before an agent that asks for the selection gets the
        target.
        """
        if self.region is None or self.region_rgb is None:
            return
        c = self.candidates[index]
        s = self.region_scale
        self.active = index
        sub = np.ascontiguousarray(self.region_rgb[c.y : c.y + c.h, c.x : c.x + c.w])
        target = Rect(
            self.region.x + round(c.x / s), self.region.y + round(c.y / s), round(c.w / s), round(c.h / s)
        )
        record = self.committed.get(index)
        if record is None:
            # The region's record first: the target shares its picture of the screen.
            self._finish_region()
            region = self.region_record or {}
            shared = {key: region[key] for key in SHARED_FIELDS if region.get(key) is not None}
            status = region.get("enrichment")
            read = isinstance(status, dict) and not is_pending(region)
            record = self.committed[index] = self._save(
                encode_png(sub),
                {
                    "kind": "target",
                    "rect": target.as_list(),
                    "label": c.label,
                    "region_rect": self.region.as_list(),
                    "region_image": region.get("image"),
                    "other_candidates": [x.label for x in self.candidates if x is not c],
                    "calibration_error_px": self.model.error_px,
                    **self._box_meta(),
                    **context_image.reuse_context(self.region_record, target),
                    **shared,
                    # A target is final when it is saved: a reading of the region that
                    # has not ended by now is not waited for.
                    "enrichment": dict(status) if read else skipped(TARGET_FIRST),
                },
            )
        else:
            # Tapping round to a candidate again: it is saved already.
            self._make_latest(record)
        self._to_clipboard(sub)
        self._point_at(target)
        pinned = self.settings.pin_s > 0
        self.state = self._State(
            region=self.region,
            candidates=[
                (Rect(round(x.x / s), round(x.y / s), round(x.w / s), round(x.h / s)), x.label)
                for x in self.candidates
            ],
            active=index,
            status=REVIEW_TEXT,
            pin=target if pinned else None,
            flash=None if pinned else target,
        )
        self.pin_until = self.clock() + self.settings.pin_s if pinned else 0.0
        self.flash_until = 0.0  # the green box stays for as long as the candidates do
        self._dirty = True

    def _back_to_region(self) -> None:
        """The whole region is the selection again (Esc while candidates are on screen)."""
        self.candidates = []
        if self.region_record is not None:
            self._make_latest(self.region_record)
        if self.region_rgb is not None:
            self._to_clipboard(self.region_rgb)
        self._point_at(self.region)
        self._flash(self.region, self._done_text("Region copied"), pin=True)

    # ---- helpers ---------------------------------------------------------

    def _write_trace(self, key_up: float, centre: tuple[float, float] | None, rect: Rect | None) -> None:
        """With --trace, write the trace of the hold that just ended. A trace must never cost a selection."""
        if self.tracer is None:
            return
        try:
            trace.save(self.tracer.release(key_up, centre, rect, self.estimator.hold_wh))
        except Exception as e:
            if not self._trace_failed:  # once is enough; the selections go on
                print(f"Could not write a trace to {config.traces_dir()}: {e}")
                self._trace_failed = True

    def _point_at(self, rect: Rect | None) -> None:
        """Move the system pointer to the selection (--warp)."""
        if rect is None or not self.settings.warp:
            return
        try:
            warp_cursor(*rect.center)
        except Exception as e:  # e.g. missing Accessibility permission
            print(f"could not move the pointer: {e}")

    def _done_text(self, text: str) -> str:
        if self.settings.warp:
            text += " · pointer moved"
        if self.settings.pin_s > 0:
            text += " · marked"
        return text

    def _flash(
        self, rect: Rect | None, text: str, pin: bool = False, seconds: float = FLASH_S, say: bool = True
    ) -> None:
        """Show the outcome for `seconds`. With `pin`, leave the marker on `rect` afterwards.

        Text with no box to go with it is printed as well, unless `say` is
        off because the caller has printed the longer version.
        """
        now = self.clock()
        if pin and rect is not None and self.settings.pin_s > 0:
            self.state = self._State(pin=rect, status=text)
            self.pin_until = now + self.settings.pin_s
        else:
            self.state = self._State(flash=rect, status=text)
            self.pin_until = 0.0
        if rect is None and say:
            print(text)
        self.flash_until = now + seconds
        self._dirty = True

    def _unpin(self) -> None:
        self.pin_until = 0.0
        if self.state.pin is None:
            return
        if self.candidates:  # the candidates are still on screen: only the marker goes
            self.state.pin, self.state.pin_label = None, ""
        else:
            self.state = self._State()
            self.flash_until = 0.0
        self._dirty = True

    def _to_clipboard(self, rgb: np.ndarray) -> None:
        from PySide6.QtGui import QGuiApplication, QImage

        h, w = rgb.shape[:2]
        img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        QGuiApplication.clipboard().setImage(img)


def run_app(settings: config.Settings) -> int:
    from gazebox import macos, setup

    other = setup.other_instance()
    if other is not None:
        print(setup.already_running_text(other))
        return 1
    path = config.calibration_path()
    if not path.exists():
        print("No calibration yet. Run `gazebox calibrate` first.")
        return 1
    model, problem = setup.load_calibration(path)
    if model is None:
        print(f"The calibration in {problem}. Run `gazebox calibrate`.")
        return 1
    from PySide6.QtWidgets import QApplication

    # The application object may be there already, when a calibration window
    # has run in this process before.
    qt_app = QApplication.instance() or QApplication([])
    qt_app.setQuitOnLastWindowClosed(False)
    if settings.menu_bar:
        # A menu bar app has no Dock icon. This has to come after the
        # application object, which is what puts the icon there.
        macos.hide_dock_icon()
    app = GazeboxApp(settings, model, qt_app)
    setup.write_pid()
    try:
        app.start()
        return qt_app.exec()
    finally:
        app.shutdown()
        setup.clear_pid()
