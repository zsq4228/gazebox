"""The running app: gaze -> box -> capture -> clipboard + saved selection, then what the selection is.

A release saves the crop, copies it and marks it at once. A moment later the
screen around it is kept and what is under the gaze is read in words
(context.py). When that names one control clearly, the selection becomes the
control; otherwise, with --snap, Claude is asked to pick a target in the box.
The control is taken as soon as it is known, a few hundredths of a second on,
and the text in the box is added when it has been read.

While selections are marked for Skydive, or with --pin, a marker stays on the
selection for an agent that watches the screen. It goes with the next
selection, a tap of the key, when its time is up, or when what it frames is
no longer what the selection's screenshot showed there (marker.py).
"""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from gazebox import config, context, context_image, macos, marker, store, trace
from gazebox.calibration import RecenterSession, recenter_look
from gazebox.capture import crop, encode_png, grab_part, grab_primary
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
    marker_inside,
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
# The same, when the target was not copied because the clipboard holds something the user has copied since.
REVIEW_KEPT_TEXT = "your clipboard was left alone · " + REVIEW_TEXT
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
# The part of it that the lookup finds, which is in long before the text is.
LOOKUP_FIELDS = tuple(key for key in CONTEXT_FIELDS if key != "text_lines")
# The part of it that is as true of a target picked inside the box as of the box.
SHARED_FIELDS = ("app", "window_title", "url", "document")
# Why a selection's record has none of those fields.
CONTEXT_OFF = "Context is off (--no-context, or context = false in the config file)."
NOT_MACOS = "gazebox reads the app, the control and the text on macOS only."
SUPERSEDED = "Another selection, or a cancel, came before gazebox had read this one."
TARGET_FIRST = "The target was picked before gazebox had read the screen."
QUIT = "gazebox quit before it had read this one."
# A record that could not be written is tried again this often, this many times. Until one goes through,
# the file still says what it said before, which may be that more is coming.
WRITE_AGAIN_S = 1.0
WRITE_TRIES = 5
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
# What the overlay says when gazebox gave up a hold that had its box up, and the user did not.
DROPPED_FOR_KEY = "Another key was pressed, so nothing was selected"
DROPPED_FOR_LENGTH = "Held for over {s:.0f} s, so nothing was selected. Let go and hold again."
# A problem with the camera or the key stays on the overlay this long: it has
# to be noticed by someone who is not looking for it.
PROBLEM_S = 8.0
# In auto mode, how often gazebox looks whether the Skydive app is running.
SKYDIVE_CHECK_S = 3.0
SKYDIVE_HINT = (
    "Select first, then tell Skydive what to do with it. "
    "Run `gazebox skydive` once for the custom instructions to paste into Skydive."
)
NO_WARP_WHY = "Skydive takes a moving pointer for you taking over"
# Why nothing is marked although selections would be marked for Skydive.
NO_MARKER_WHY = "the marker time is set to 0 (--pin, or pin_seconds in the config file)"
# What is inside a marker's frame is looked at this often (marker.ContentWatch),
# and this often while something else is there and it is not yet known
# whether it stays.
LOOK_S = 0.5
LOOK_AGAIN_S = 0.2
# The first look waits this long after the marker went up. By then the overlay
# has painted it where it now is. Sooner, the look could still show what
# gazebox itself had on screen a moment before: the marker where it was before
# it moved onto a control.
FIRST_LOOK_S = 0.25
# The dot of --show-gaze is 5 px in radius. Nearer than this to the part of
# the screen that is looked at, it is in the picture or in the windows the
# picture is compared in (marker.WINDOW cells of marker.CELL_PX).
GAZE_DOT_REACH = 12
CONTENT_GONE_TEXT = (
    "The marker went because what it framed had changed. "
    "--no-marker-follows-content keeps a marker until its time is up."
)
# For this long after it has started gazebox looks whether Qt has brought it
# to the front, and gives the front back (GazeboxApp._poll_front). While it is
# still in front after asking, it asks again this often.
FRONT_WATCH_S = 5.0
FRONT_ASK_S = 0.25
# How often gazebox looks whether the calibration file has been replaced. Its
# own messages tell the user to run `gazebox calibrate`, and the terminal
# gazebox runs in is taken, so that is done in another one.
CALIBRATION_LOOK_S = 1.0


def calibration_stamp() -> tuple[int, int, int] | None:
    """What tells one saved calibration file from the next: when it was written, its size, and which file it is.

    None when there is no file. A calibration is saved to a new file that
    takes the old one's place, so every save gives another answer.
    """
    try:
        found = os.stat(config.calibration_path())
    except OSError:
        return None
    return (found.st_mtime_ns, found.st_size, found.st_ino)


def can_enrich() -> bool:
    """Whether `context.collect` has anything to ask here: it reads the screen through macOS."""
    return sys.platform == "darwin"


def pending() -> dict:
    """The `enrichment` of a record that is not final: fields, or a finer target, may still follow."""
    return {"status": "pending"}


def skipped(reason: str) -> dict:
    """The `enrichment` of a record that will get no fields, and why."""
    return {"status": "skipped", "reason": reason}


def storable(*values) -> None:
    """Raise if something a reading returned cannot be written into a record.

    Such a value would make every write of the record fail, and the file
    would go on saying that more is coming. Refused here, the reading counts
    as one that failed, and the record says so.
    """
    json.dumps(values)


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
        text = f"Only the crop of each selection is kept, in {where} (context is off).\n"
        # That is true of what is selected from now on. What earlier runs kept is still there, and
        # an agent that asks for an earlier selection still gets it.
        earlier = holding_more_than_the_crop()
        if earlier:
            they = "1 earlier selection there still has" if earlier == 1 else f"{earlier} earlier selections there still have"
            text += (
                f"{they} a picture of the whole screen or what was read at the spot with them. They go as new "
                f"selections take their place (the last {KEEP_SELECTIONS} are kept). To be rid of them now, delete "
                f"{where} and {config.latest_path()}.\n"
            )
        return text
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


def holding_more_than_the_crop() -> int:
    """How many of the saved selections have a picture of the whole screen, or words read off it, with them."""
    try:
        records = store.recent_selections(KEEP_SELECTIONS)
    except Exception:
        return 0
    return sum(
        1 for record in records if record.get("context_image") or any(record.get(key) for key in CONTEXT_FIELDS)
    )


def controls_blocked() -> str:
    """A line for start-up when controls will go unnamed, and what to do about it; empty when they can be named.

    That is with Accessibility off, and with the framework a lookup asks
    through missing. A selection's record says which of the two it was and
    no more: the record goes to agents, and this line to the user.
    """
    try:
        from gazebox import permissions

        status = permissions.accessibility()
        if status == permissions.DENIED:
            return (
                f"Accessibility is off for {permissions.host_name()}, so gazebox cannot name the control you look "
                f"at. To get that, turn it on in {permissions.settings_path('accessibility')} and start gazebox "
                "again.\n"
            )
        if status == permissions.UNKNOWN and not context.lookup_available():
            return (
                "The macOS accessibility framework could not be loaded, so gazebox cannot name the control you "
                "look at. Reinstall gazebox to get it back.\n"
            )
        return ""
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
        f"To get it: {context.ocr_install_command()}\n"
    )


def capture_blocked() -> str | None:
    """What to say when Screen Recording is off; None when it is on, cannot be read, or this is not macOS.

    macOS then hands over a picture all the same, of the desktop picture
    with no window on it, so nothing fails and only the user can be told.
    The first line says what is wrong and the rest what to do.

    macOS fixes its answer when a process starts. A gazebox that was
    running while the permission was switched on still reads it as off, and
    the remedy is the same for it: the switch is on, and has yet to take effect.
    """
    try:
        from gazebox import permissions

        if permissions.screen_recording() != permissions.DENIED:
            return None
        host = permissions.host_name()
        return (
            f"Screen Recording is off for {host}, so a capture shows only the desktop picture.\n"
            f"Turn it on in {permissions.settings_path('screen_recording')}. Then, or if it is on there already, "
            f"quit {host}, open it again and start gazebox."
        )
    except Exception:
        return None


def snap_blocked() -> str:
    """A line for start-up when --snap cannot work for want of the anthropic package; empty when it is there."""
    try:
        import importlib.util

        if importlib.util.find_spec("anthropic") is not None:
            return ""
    except Exception:
        return ""
    return (
        "AI snap needs the anthropic package, which is not installed here. "
        f"To get it: {config.install_command('anthropic')}\n"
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
    # Claude is asked only when the lookup names no control, so it waits for the lookup.
    claude_waits: bool = False
    unwritten: bool = False  # the record has changed since it was last written to disk
    write_retries: int = 0  # how often the loop has tried again to write it
    # Where the reading's thread puts what the lookup found, ahead of the text (context.collect's `early`).
    early: "queue.SimpleQueue[dict]" = field(default_factory=queue.SimpleQueue)
    # What `enrichment` says once the lookup is in the record, apart from the text; None until it is.
    lookup: dict | None = None


class OwnThreads:
    """Stands where a thread pool would, and gives every call a daemon thread of its own.

    A request to Claude cannot be stopped once it is out. On a pool of one
    thread, a request that was cancelled would keep the next selection's
    waiting behind it, and Python waits for a pool's threads before it
    exits. A daemon thread holds up neither. The requests end by
    themselves: snap.py gives each a time limit.
    """

    def __init__(self, name: str):
        self.name = name
        self._closed = False

    def submit(self, fn, *args, **kwargs) -> Future:
        if self._closed:
            raise RuntimeError("cannot start a call after shutdown")
        future: Future = Future()

        def run() -> None:
            try:
                future.set_result(fn(*args, **kwargs))
            except BaseException as e:
                future.set_exception(e)

        threading.Thread(target=run, name=self.name, daemon=True).start()
        return future

    def shutdown(self, *args, **kwargs) -> None:
        self._closed = True


def picture_of(frame: np.ndarray, rect: Rect, screen_w: int) -> np.ndarray:
    """A small picture of what `frame`, a grab of the whole screen, shows in `rect`, for marker.ContentWatch."""
    return marker.thumbnail(crop(frame, rect, frame.shape[1] / screen_w), rect.w, rect.h)


def look_inside(watch: marker.ContentWatch, t: float, rect: Rect) -> bool:
    """Look at what is on screen in `rect` now, at time `t`, and ask `watch` whether the marker should go.

    Only `rect` is grabbed. A look is taken twice a second and more for as
    long as a marker is up, and a grab of the whole screen each time would
    cost many times what the part that is compared does.

    It runs on a thread of its own, the comparing included: for a large
    frame that takes as long as a frame of the overlay does.
    """
    return watch.feed(t, marker.thumbnail(grab_part(rect), rect.w, rect.h))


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
        if settings.mode not in config.MODES:
            raise ValueError(f"mode must be one of {', '.join(config.MODES)}; got {settings.mode!r}")
        self._State = OverlayState
        self.settings = settings
        self.model = model
        self.qt_app = qt_app
        self.clock = time.monotonic  # the tests put their own clock here
        geo = qt_app.primaryScreen().geometry()
        self.screen_w, self.screen_h = geo.width(), geo.height()

        self.overlay = Overlay(qt_app.primaryScreen(), settings.marker_scale)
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
        # Claude's answers (snap.find_candidates), each on a thread of its own.
        self.executor = OwnThreads("gazebox-claude")
        # What handled Ctrl+C before start() took it over; None while this app has not taken it.
        self._sigint_before = None
        # Reading what is under a selection (context.collect) has a worker of its own: it waits for
        # macOS, and must hold up neither the Qt thread nor Claude's answer.
        self.reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gazebox-context")
        self.capture: Capture | None = None  # the latest capture, while its record is not final
        self.reading: Future | None = None  # context.collect at work on that capture
        self.latest_id: str | None = None  # the selection latest.json points at
        self.warming = None  # the thread loading the text recognition model, from start()
        self._reading_failed = False
        self._said_dropped: set[str] = set()  # the reasons for dropping a hold that the terminal has had
        self._snap_failure = ""  # why Claude gave no answer, as last printed
        # A capture whose record could not be written, and when to try again.
        self.unsaved: Capture | None = None
        self.unsaved_due = 0.0
        self._copied = None  # the picture gazebox put on the clipboard last
        # Paused from the menu: the tracker is stopped, so the camera is off.
        self.paused = False
        # `gazebox calibrate` running as a child process, started from the menu.
        self.calibrating: subprocess.Popen | None = None
        # The app that was in front before Qt started, for as long as it may
        # have to be given the front back (_poll_front), and what macOS said
        # to the last request for that; None when none was made.
        self.front = None
        self.front_until = 0.0
        self.front_ask_due = 0.0
        self.handed_back: bool | None = None
        # The calibration file as it was when gazebox last took a calibration
        # from it, or found that it could not, and when to look at it next.
        self.calibration_seen = calibration_stamp()
        self.calibration_look_due = 0.0
        self.menu = None  # the menu bar item, once start() has made one
        # Why the hold key is not heard, as last reported; None while it is.
        self._hotkey_problem: str | None = None
        # The dot of start-up was held back because the key was not heard, and is still to come
        # should a tap show that it is heard after all.
        self._dot_owed = False
        # Why a capture does not show what is on the screen (Screen Recording
        # is off), as start() found it; None when it does. macOS fixes its
        # answer when a process starts, so it is asked once.
        self._capture_problem: str | None = None
        # Whether selections are being marked for Skydive now. In auto mode it
        # follows the Skydive app, looked for at start and then every few seconds.
        self.skydive_on = settings.mode == "skydive"
        self.skydive_check_due = 0.0
        # Looking at what a marker frames has a worker of its own: a screen
        # grab must not hold up the Qt thread twice a second.
        self.sampler = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gazebox-marker")
        self.watch: marker.ContentWatch | None = None  # for the marker now on screen
        self.watched: Rect | None = None  # that marker's frame
        # The latest selection's screenshot, for as long as a marker may still
        # be put on that selection: what the marker frames is compared with
        # what this shows there.
        self.shot: np.ndarray | None = None
        self.look_due = 0.0
        self.looking: Future | None = None  # a look on its way
        self.looked_at = 0.0  # when it was asked for
        self._look_failed = False
        self._said_content_gone = False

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

    def start(self, front=None) -> None:
        """Start tracking, listening and drawing, and say in the terminal what gazebox does.

        `front` is the app that was in front before Qt started, as
        macos.frontmost_app() gave it. It gets the front back when Qt takes it.
        """
        self.tracker.start()
        self.listener.start()
        self.overlay.show()
        self.timer.start(16)
        self._sigint_before = signal.signal(signal.SIGINT, lambda *_: self.qt_app.quit())
        if self.settings.mode == "auto":
            self.skydive_on = self._skydive_running()
            self.skydive_check_due = self.clock() + SKYDIVE_CHECK_S
        menu_line = self._make_menu() if self.settings.menu_bar else ""
        reads = self._reads_screen()
        # Asked here, before the warm-up below has a thread: both import the macOS frameworks,
        # and this thread would wait for that one to be done with them.
        blocked = controls_blocked() + text_blocked() if reads else ""
        self._capture_problem = capture_blocked()
        if self._capture_problem:
            self._refresh_menu()  # its first line says what is in the way
        err = f"{self.model.error_px:.0f} px" if self.model.error_px else "unknown"
        key = self.settings.hotkey
        # The dot waits for a tap of the key, so it is no use while the key is not heard, and a
        # line about it is printed only when it is put up.
        dot = self.settings.recenter == "start" and not self.listener.problem
        print(
            f"gazebox running. Calibration error {err}, box {self.box_wh[0]} x {self.box_wh[1]} px.\n"
            + cap_notice(self.box_cap, self.coverage, self.settings.box_coverage)
            + (self._dot_line() + "\n" if dot else "")
            + f"Hold [{key}] while looking at something, release to select. Each selection is copied to the clipboard.\n"
            + (
                f"Double-tap [{key}] to re-centre when the box sits off what you look at.\n"
                if self.settings.double_tap_s > 0
                else ""
            )
            + (
                snap_blocked()
                or f"AI snap is on ({self.settings.model}): the best match is copied at once. "
                "Tap the key for the next one, Esc for the whole region.\n"
                if self.settings.snap
                else "AI snap is off (use --snap to turn it on).\n"
            )
            + self._pointer_notice()
            + (
                f"Tracing is on: every selection writes a small file to {config.traces_dir()} "
                "(gaze points, head position and turn, key timing and the box; no pixels, no key names).\n"
                if self.settings.trace
                else ""
            )
            + self._marker_notice()
            + self._skydive_notice()
            + stored_notice(self.settings, reads, blocked)
            + menu_line
            + "Ctrl+C to quit."
        )
        if reads:
            # The first text recognition in a process takes over a second, so it is done now.
            try:
                self.warming = context.warm_up()
            except Exception:
                self.warming = None
        if self._capture_problem:
            # Below the hints, where it is seen. The overlay says it with each selection (see _outcome).
            print(self._capture_problem)
        self._check_listener()
        if self.listener.warning and not self._hotkey_problem:
            print(self.listener.warning)
        if dot and not self._hotkey_problem:
            self._invite_recenter(self.clock(), RECENTER_INVITE)
        elif self.settings.recenter == "start":
            self._dot_owed = True  # until the key is heard: see handle(), on a tap
        self.front, self.front_until = front, self.clock() + FRONT_WATCH_S

    def _dot_line(self) -> str:
        """What the terminal says when the dot of start-up is put up."""
        key = self.settings.hotkey
        return (
            f"Look at the dot in the middle of the screen and tap [{key}]: gazebox lines itself up "
            "with how you are sitting today. Esc skips it."
        )

    def shutdown(self) -> None:
        self.timer.stop()
        self.listener.stop()
        self.tracker.stop()
        if self._sigint_before is not None:
            # Ctrl+C asked Qt to quit, which from here on would do nothing: whatever is still
            # finishing could not be interrupted at all. It goes back to whoever had it.
            try:
                signal.signal(signal.SIGINT, self._sigint_before)
            except (ValueError, TypeError):
                pass
            self._sigint_before = None
        self._abandon_capture(QUIT)  # no record is left saying that more is on its way
        if self.unsaved is not None:
            self._write(self.unsaved)  # the last chance for one that could not be written before
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.reader.shutdown(wait=False, cancel_futures=True)
        self.sampler.shutdown(wait=False, cancel_futures=True)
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
        """Whether selections are being marked for Skydive now: what the menu's switch shows."""
        return self.skydive_on

    @property
    def status_text(self) -> str:
        """One short line for the top of the menu: what gazebox is doing, or what is in its way."""
        if self.calibrating is not None:
            return "Calibrating"
        if self.paused:
            return "Paused"
        # Without the camera or the key there is no selection at all, so those come first.
        for problem in (self.tracker.error, self._hotkey_problem, self._capture_problem):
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
        elif self.tracker.error:
            # No camera, so no face for the dot to wait for.
            print(self.tracker.error)
            self._flash(None, headline(self.tracker.error), seconds=PROBLEM_S, say=False)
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
            self.calibrating = subprocess.Popen(cmd, cwd=config.child_cwd(), env=config.child_env())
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

        model, problem = None, None
        if child.returncode == 0:
            # Noted before the file is read, so that the look at the file
            # (_poll_calibration_file) does not take the same one up again.
            self.calibration_seen = calibration_stamp()
            model, problem = load_calibration()
        if model is not None:
            self._use_model(model)
            print(self._new_calibration_text() + "Tracking again.")
        elif problem:
            print(f"The new calibration in {problem}, so the one from before stays in use. Tracking again.")
        else:
            print("No new calibration was saved, so the one from before stays in use. Tracking again.")
        self._resume()

    def _new_calibration_text(self, short: bool = False) -> str:
        """What is said of the calibration just taken up. In full, for the terminal: its error, its box, and a
        cap that bites, each on a line. `short`, for the overlay: its error."""
        err = f"{self.model.error_px:.0f} px" if self.model.error_px else "unknown"
        if short:
            return f"Using the new calibration: error {err}"
        return (
            f"Using the new calibration: error {err}, box {self.box_wh[0]} x {self.box_wh[1]} px.\n"
            + cap_notice(self.box_cap, self.coverage, self.settings.box_coverage)
        )

    def _mid_selection(self) -> bool:
        """Whether a selection is being made or worked on: the key is down, its record is not final, or Claude's
        candidates are up."""
        return self.machine.holding or self.capture is not None or self._claude_looking() or bool(self.candidates)

    def _poll_calibration_file(self, now: float) -> None:
        """Take up a calibration that was saved while gazebox runs, by `gazebox calibrate` in another terminal.

        The file is looked at every CALIBRATION_LOOK_S, and read only when
        it is another file than the one last seen. A calibration that loads
        is used from then on, as after the menu's Recalibrate. A file that
        cannot be used is said once, and the calibration in use stays.

        A selection under way is finished first: the box that was up is the
        box that is captured, and its record says what it was made with.
        While gazebox's own calibration window is open nothing is taken up
        either: what that saves is taken up when it closes.
        """
        if now < self.calibration_look_due or self.calibrating is not None or self._mid_selection():
            return
        self.calibration_look_due = now + CALIBRATION_LOOK_S
        stamp = calibration_stamp()
        if stamp == self.calibration_seen:
            return
        self.calibration_seen = stamp
        if stamp is None:
            return  # the file is gone, and the calibration in use is none the worse for it
        from gazebox.setup import load_calibration

        model, problem = load_calibration()
        if model is None:
            print(
                f"The calibration now in {problem}, so the one from before stays in use. "
                "Run `gazebox calibrate` again."
            )
            return
        self._use_model(model)
        print(self._new_calibration_text(), end="")
        self._refresh_menu()
        if self.state.pin is None and self.state.dot is None:
            # Whoever ran the calibration is looking at another terminal, so the screen says it
            # too, unless a marker or the re-centre dot is up: those are not taken down for this.
            self._flash(None, self._new_calibration_text(short=True), seconds=NOTICE_S, say=False)

    def set_skydive(self, on: bool) -> None:
        """Mark selections for Skydive, or stop, for the rest of this run, whether or not Skydive is running.

        It sets what the config file's `mode` sets: "skydive" or "plain".
        """
        self.settings.mode = "skydive" if on else "plain"
        self._mark_for_skydive(bool(on))
        if self.skydive_on:
            if self.pin_s > 0:
                marked = f": {self._marked_text()}. {SKYDIVE_HINT}"
            else:
                marked = f", but {self._not_marked_text()}."
            pointer = " The pointer is not moved while it is on, even with --warp." if self.settings.warp else ""
            print(
                f"Skydive mode on{marked}{pointer}\n"
                'It stays on until gazebox quits. To start in it every time, set mode = "skydive" in the config file.'
            )
        else:
            # Off, this is plain mode, where --warp moves the pointer whatever Skydive does. Start-up
            # may have said that it never moves while Skydive runs, so this says that it now does.
            pointer = (
                " The pointer moves to each selection from now on (--warp), also while Skydive is running."
                if self.settings.warp
                else ""
            )
            print(
                f"Skydive mode off: {self._marked_text()}. "
                f"It stays off until gazebox quits, whether or not Skydive is running.{pointer}"
            )

    def open_config(self) -> None:
        from gazebox.cli import edit_config

        edit_config(config.config_path())

    def quit(self) -> None:
        print("Quitting gazebox.")
        self.qt_app.quit()

    # ---- marking selections for Skydive ---------------------------------------

    @property
    def pin_s(self) -> float:
        """How long a marker stays on a selection as things are now. 0: selections are not marked."""
        return config.pin_seconds(self.settings, self.skydive_on)

    def _warps(self) -> bool:
        """Whether the pointer goes to a selection: with --warp, and never while selections are marked for Skydive."""
        return self.settings.warp and not self.skydive_on

    def _skydive_running(self) -> bool:
        try:
            return bool(macos.skydive_running())
        except Exception:
            return False

    def _mark_for_skydive(self, on: bool) -> None:
        self.skydive_on = on
        if self.pin_s <= 0:
            self._unpin()  # the marker of the last selection goes with the marking
        self._refresh_menu()

    def _poll_mode(self, now: float) -> None:
        """In auto mode: look every few seconds whether Skydive is running, and say so when that has changed."""
        if self.settings.mode != "auto" or now < self.skydive_check_due:
            return
        self.skydive_check_due = now + SKYDIVE_CHECK_S
        running = self._skydive_running()
        if running == self.skydive_on:
            return
        self._mark_for_skydive(running)
        if running:
            pointer = " The pointer is not moved while it runs." if self.settings.warp else ""
            if self.pin_s <= 0:
                print(f"Skydive is running, but {self._not_marked_text()}.{pointer}")
                return
            stop = f" {self._stop_marking_how()}" if self.settings.pin_s is None else ""
            print(f"Skydive is running: {self._marked_text()}.{stop} {SKYDIVE_HINT}{pointer}")
        else:
            pointer = " The pointer moves to each selection again." if self.settings.warp else ""
            print(f"Skydive is no longer running: {self._marked_text()}.{pointer}")

    def _marked_text(self) -> str:
        pin = self.pin_s
        return f"each selection stays marked for up to {pin:.0f} s" if pin > 0 else "selections are not marked"

    def _not_marked_text(self) -> str:
        """What is said where selections would be marked for Skydive and the user's own marker time of 0 forbids it."""
        return f"selections are not marked: {NO_MARKER_WHY}"

    def _stop_marking_how(self) -> str:
        """How to keep gazebox from marking selections whenever Skydive runs, for the lines that say it does.

        Skydive may well be running whenever it is installed, in use or
        not. Someone at work with another agent then gets a marker on every
        selection, and has to be told how to be rid of it.
        """
        if self.menu is not None and not getattr(self.menu, "error", None):
            return "To stop that: untick Skydive mode in the gazebox menu, or start gazebox with --mode plain."
        return "To stop that: start gazebox with --mode plain."

    def _marker_notice(self) -> str:
        """A line for start-up about the marker, when selections are marked as gazebox starts."""
        pin = self.pin_s
        if pin <= 0:
            return ""
        sooner = ", or until what it frames changes" if self.settings.marker_follows_content else ""
        return (
            f"Each selection stays marked for up to {pin:.0f} s{sooner} "
            f'({config.MARKER_COLOR_NAME} frame tagged "{config.MARKER_TAG}"). Tap the key to clear it.\n'
        )

    def _skydive_notice(self) -> str:
        """Lines for start-up about Skydive: what gazebox does for it now, or will once it runs.

        A marker time the user set holds whatever Skydive does, so marking
        is put down to Skydive only when no such figure was given.
        """
        auto = self.settings.mode == "auto"
        if self.skydive_on:
            what = "Skydive is running" if auto else "Skydive mode"
            if self.pin_s <= 0:
                return f"{what}, but {self._not_marked_text()}.\n"
            if auto and self.settings.pin_s is None:
                return f"{what}, so selections are marked for it. {self._stop_marking_how()}\n{SKYDIVE_HINT}\n"
            return f"{what}. {SKYDIVE_HINT}\n"
        if auto and self.settings.pin_s is None:
            return "When Skydive is running, each selection stays marked for it (--mode plain: never).\n"
        return ""

    def _pointer_notice(self) -> str:
        """A line for start-up about --warp, which never moves the pointer while selections are marked for Skydive."""
        if not self.settings.warp:
            return ""
        if self.settings.mode == "plain":
            return "The pointer moves to each selection (--warp).\n"
        if self.settings.mode == "skydive":
            return f"The pointer is not moved in Skydive mode, even with --warp: {NO_WARP_WHY}.\n"
        return f"The pointer moves to each selection (--warp), but never while Skydive is running: {NO_WARP_WHY}.\n"

    # ---- problems with the key ---------------------------------------------

    def _check_listener(self) -> None:
        """Report a change in whether the hold key is heard: in the terminal, on the overlay and in the menu.

        It covers a listener that could not start, one that has ended since,
        and Input Monitoring being off. A problem is said once, until it changes.
        """
        problem = self.listener.problem
        if problem == self._hotkey_problem:
            return
        before, self._hotkey_problem = self._hotkey_problem, problem
        if problem:
            print(problem)
            if self.machine.holding:
                # The key-up that would end this hold cannot arrive. Left alone,
                # its box would go on following the eyes, in place of the message.
                self._clear_screen()
            self._stop_recenter()  # the dot waits for a tap that cannot come
            self._flash(None, headline(problem), seconds=PROBLEM_S, say=False)
        elif before and self.state.status == headline(before):
            # Taken back, so its notice does not sit out its time over a key that works.
            self.flash_until = 0.0
            self.state = self._State(pin=self.state.pin, pin_label=self.state.pin_label)
            self._dirty = True
        self._refresh_menu()

    def _hold_dropped(self, chord: bool) -> None:
        """Say why a hold that had its box up was given up: for another key (`chord`), or for its length.

        The user did neither on purpose, and a box that just goes looks
        like a selection that failed. The overlay says it every time, for
        as long as a notice. The terminal gets the reason behind the rule
        and the setting that changes it, once a run for each of the two.
        """
        key = self.settings.hotkey
        if chord:
            short = DROPPED_FOR_KEY
            more = (
                f"A hold is dropped when another key is pressed during it, so that typing with [{key}] is not "
                "taken for a selection. To keep such a hold: --no-chord-cancel, or chord_cancel = false in the "
                "config file."
            )
        else:
            limit = self.settings.max_hold_s
            short = DROPPED_FOR_LENGTH.format(s=limit)
            more = (
                f"A hold longer than {limit:.0f} s is dropped, in case macOS lost the key coming up. To move the "
                "limit: --max-hold SECONDS, or max_hold_seconds in the config file (0 is no limit)."
            )
        if short not in self._said_dropped:
            self._said_dropped.add(short)
            print(more)
        self._flash(None, short, seconds=NOTICE_S, say=False)

    def _no_camera(self) -> bool:
        """Whether there is no camera to look through: paused, a calibration has it, or it does not work."""
        return self.paused or self.calibrating is not None or bool(self.tracker.error)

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

    # ---- the front ---------------------------------------------------------

    def _poll_front(self, now: float) -> None:
        """Give the front back to the app that had it before Qt started, once Qt has taken it.

        On macOS Qt brings a program that is not an app bundle to the front
        when its event loop starts, so that a window it opens does not end
        up behind the terminal. gazebox has no window to type in: its
        overlay lets every click and key through. In front, it only keeps
        the keyboard from the terminal it was started from, where Ctrl+C
        would then do nothing until the terminal was clicked.

        Qt asks macOS for the front as the loop starts, and macOS gives it
        a moment later. So this looks from the first turn of the loop on,
        and for FRONT_WATCH_S. After that nothing of gazebox's own brings it
        to the front, and the app noted at start may not be the one the
        user is in any more.
        """
        if self.front is None:
            return
        if now >= self.front_until:
            self.front = None
            return
        if now < self.front_ask_due or not macos.is_active():
            return
        self.front_ask_due = now + FRONT_ASK_S
        self.handed_back = macos.activate(self.front)

    # ---- main loop ------------------------------------------------------

    def step(self) -> None:
        now = self.clock()
        self._poll_front(now)
        self._poll_calibration()
        self._poll_calibration_file(now)
        self._poll_mode(now)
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
            chord = False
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
                chord = Action.CANCEL in actions  # the hold had its box up, and this key took it down
            else:
                self._stop_recenter()  # Esc skips the dot
                actions = self.machine.escape(t)
                # Esc also cancels while Claude is still looking (the key machine
                # is idle then). It does not clear a marker: Esc is how Skydive
                # is stopped, and nobody should have to press it for gazebox
                # while Skydive is at work. A tap of the hold key clears one.
                if not actions and (self._claude_looking() or self.state.region is not None):
                    actions = [Action.CANCEL]
            for a in actions:
                self.handle(a, t)
            if chord:
                self._hold_dropped(chord=True)
        for a in self.machine.tick(now):
            self.handle(a, now)
            if a is Action.CANCEL:  # the one cancel the clock gives: the hold has reached its limit
                self._hold_dropped(chord=False)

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
        self._poll_unsaved(now)

        if self.flash_until and now >= self.flash_until:
            # The status text goes; a pinned marker stays until its own deadline.
            self.flash_until = 0.0
            self.state = self._State(pin=self.state.pin, pin_label=self.state.pin_label)
            self._dirty = True

        if self.pin_until and now >= self.pin_until:
            self._unpin()
        self._poll_marker(now)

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
            self._dot_owed = False  # somebody at work is not shown a dot they did not ask for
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
            if self.state.pin is not None:
                # Esc in the moment after the key went down, before a hold has
                # begun (a hold takes the marker down as it starts, and Claude
                # is never looking while one is up). There is nothing to
                # cancel, and Esc does not clear a marker.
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
            if self._dot_owed:
                # The first tap since start-up held the dot back for a key that was not heard.
                # It is heard, so here is the dot, with the line that start-up left out.
                self._dot_owed = False
                if not self._no_camera():
                    print(f"[{self.settings.hotkey}] is heard. {self._dot_line()}")
                    self._invite_recenter(self.clock(), RECENTER_INVITE)
        elif action is Action.RECENTER:
            # Only with nothing on screen: no marker, no candidates, no region
            # that Claude is looking at, and no dot that is up already.
            if self.recentering is None and self.state.pin is None and self.state.region is None:
                if self._no_camera():
                    # The dot would wait its time out and then blame a face that is not in
                    # view, so the reason is said now, as a hold says it.
                    self._flash(None, self._no_gaze_text(held=False), seconds=NOTICE_S)
                else:
                    self._start_recenter(t)

    # ---- a marker goes when what it frames has been replaced ----------------

    def _poll_marker(self, now: float) -> None:
        """Look at what the marker frames from time to time, and take the marker down when that has been replaced.

        Which marker is up is read from what the overlay shows, so every way
        a marker comes and goes is covered: a box, a control, a candidate,
        and a marker that moves from one to the other starts afresh. The
        looks are taken on a worker and compared by marker.ContentWatch with
        what the selection's screenshot shows in the same place. A look that
        fails is said once; the marker then stays until its time is up, as
        with --no-marker-follows-content.
        """
        pin = self.state.pin if self.settings.marker_follows_content else None
        if pin != self.watched:
            # Another marker, or none: a look that is on its way was of the one before.
            self.watched, self.looking = pin, None
            self.watch = marker.ContentWatch(now, self._as_selected(pin)) if pin is not None else None
            self.look_due = now + FIRST_LOOK_S
        if self.state.pin is None and not self.candidates and self.capture is None:
            # No marker is up and none can follow: nothing is on its way for this selection any more
            # (a reading, Claude's answer), and none of Claude's candidates is waiting for a tap.
            self.shot = None
        if self.watch is None:
            return  # no marker, nothing inside this one to look at, or looking failed
        if self.looking is not None:
            if not self.looking.done():
                return
            looking, self.looking = self.looking, None
            try:
                replaced = looking.result()
            except Exception as e:
                self.watch = None
                if not self._look_failed:  # once is enough; the selections go on
                    print(f"Could not look at the screen under the marker ({e}), so the marker stays until its time is up.")
                    self._look_failed = True
                return
            if replaced:
                self._unpin()
                if not self._said_content_gone:
                    print(CONTENT_GONE_TEXT)
                    self._said_content_gone = True
                return
            # Sooner while something else is there and it is not yet known whether it stays.
            self.look_due = self.looked_at + (LOOK_AGAIN_S if self.watch.unsettled else LOOK_S)
        if now < self.look_due or self.machine.holding or self.candidates:
            # With the key down the marker is about to go, to a tap or to a new
            # hold. While Claude's candidates are up their outlines are on the
            # screen, and one of them may lie inside the frame: that is
            # gazebox's own drawing, and gone again when the review ends.
            return
        inside = self._watched_part(pin)
        if inside is None:
            self.watch = None
            return
        if self._gaze_dot_in(inside):
            return  # gazebox's own drawing again: looked at once the dot has left
        try:
            self.looking = self.sampler.submit(look_inside, self.watch, now, inside)
        except Exception:  # the worker is gone: gazebox is quitting
            self.watch = None
            return
        self.looked_at = now

    def _watched_part(self, pin: Rect) -> Rect | None:
        """The part of the screen that is looked at for a marker at `pin`, or None when there is none.

        It is the inside of the frame, where nothing of the marker is
        painted. A frame as tall as the screen has its tag inside it, at
        the top: then it is the inside from below the tag. The tag is in
        every grab of the screen and in no selection's screenshot.
        """
        inside = marker_inside(pin, self.screen_w, self.screen_h, self.settings.marker_scale)
        if inside is None:
            return None
        try:
            tag = self.overlay.tag_rect(pin, self.state.pin_label)
        except Exception:
            return inside
        apart = (
            tag.x >= inside.x + inside.w
            or inside.x >= tag.x + tag.w
            or tag.y >= inside.y + inside.h
            or inside.y >= tag.y + tag.h
        )
        if apart:
            return inside
        top = tag.y + tag.h + 1
        below = Rect(inside.x, top, inside.w, inside.y + inside.h - top)
        return below if below.h >= 1 else None

    def _gaze_dot_in(self, part: Rect) -> bool:
        """Whether the dot of --show-gaze is painted in or right beside `part` of the screen."""
        gaze = self.state.gaze if self.settings.show_gaze else None
        if gaze is None:
            return False
        reach = GAZE_DOT_REACH
        return part.x - reach <= gaze[0] <= part.x + part.w + reach and part.y - reach <= gaze[1] <= part.y + part.h + reach

    def _as_selected(self, pin: Rect) -> np.ndarray | None:
        """What a look inside a marker at `pin` would have shown when the selection was made, or None.

        It is cut from the selection's screenshot, which was taken with
        nothing of gazebox's on the screen. None when there is no screenshot
        (a marker that no selection put up) or no inside to look at; the
        first look at the screen then takes its place.
        """
        inside = self._watched_part(pin)
        if self.shot is None or inside is None:
            return None
        try:
            return picture_of(self.shot, inside, self.screen_w)
        except Exception:
            return None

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
        # What a marker on this selection frames is compared with this (see _poll_marker).
        self.shot = frame if self.settings.marker_follows_content else None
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
            self._flash_outcome(rect, "Region copied")
            return
        self.region, self.region_rgb, self.region_scale, self.region_record = rect, rgb, scale, record
        if outcome is None and self.settings.snap_elements:
            # A control that is clear from the reading needs no call to Claude, so Claude waits for it.
            self.capture.claude_waits = True
            self.state = self._State(region=rect, status=READING_TEXT)
            self._dirty = True
        else:
            self._ask_claude()

    def _claude_looking(self) -> bool:
        """Whether Claude has been asked about the latest selection and has not answered yet.

        A request made for a selection before this one may still be out.
        Its answer is dropped when it comes (`_poll_snap`), so nothing waits
        for it and nothing is cancelled for it.
        """
        return self.pending is not None and self.pending_gen == self.generation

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
        """Write the capture's record again if it has changed, and latest.json when that points at it.

        A write that fails is tried again from the loop (`_poll_unsaved`).
        Until one goes through, the file says what it said before.
        """
        if not capture.unwritten:
            return
        try:
            rewrite_selection(capture.record, latest=capture.record.get("id") == self.latest_id)
        except Exception as e:
            self._say_reading_failed(e)
            if self.unsaved is not capture:
                self.unsaved, self.unsaved_due = capture, self.clock() + WRITE_AGAIN_S
                capture.write_retries = 0
            return
        capture.unwritten = False
        if self.unsaved is capture:
            self.unsaved = None

    def _poll_unsaved(self, now: float) -> None:
        """Try again to write a record that could not be written, a few times and no more."""
        capture = self.unsaved
        if capture is None or now < self.unsaved_due:
            return
        capture.write_retries += 1
        self._write(capture)  # which forgets about it when the write goes through
        if self.unsaved is capture:
            if capture.write_retries >= WRITE_TRIES:
                self.unsaved = None
            else:
                self.unsaved_due = now + WRITE_AGAIN_S

    def _next_generation(self) -> None:
        """A new selection or a cancel: whatever is still on its way for the selection before is stale."""
        self.generation += 1
        self._abandon_capture(SUPERSEDED)

    def _abandon_capture(self, reason: str) -> None:
        """Stop waiting for the latest capture's reading. A result that arrives after this is never looked at.

        Its record must not go on saying that more is on its way. It gets the
        outcome it had reached. With the lookup in and the text not, that is
        "done" with the text left out for `reason`; with nothing in, it is
        skipped for `reason`.
        """
        capture, self.capture = self.capture, None
        reading, self.reading = self.reading, None
        if reading is not None:
            reading.cancel()  # one that has not started never will
        if capture is None:
            return
        if is_pending(capture.record):
            outcome = capture.outcome
            if outcome is None and capture.lookup is not None:
                left_out = dict(capture.lookup.get("left_out", {}))
                left_out.setdefault("ocr", reason)
                outcome = {"status": "done", "left_out": left_out}
            capture.record["enrichment"] = outcome or skipped(reason)
            capture.unwritten = True
        self._write(capture)

    def _poll_capture(self, now: float) -> None:
        """Carry the latest capture on: its follow-up when that is due, then what the reading finds.

        The reading answers twice: with what the lookup found (the window,
        the control) as soon as that is known, and with everything once the
        text has been read too. The first answer is acted on when it comes,
        so the marker and the clipboard move onto a control a moment after
        the release, and not whenever the text happens to be done.
        """
        capture = self.capture
        if capture is None:
            return
        if not capture.followed_up and now >= capture.due:
            self._follow_up()
        reading = self.reading
        if reading is None or self.machine.holding:
            # With the key down: if this turns into a new selection the reading
            # is stale; if it is a tap on the marker, the marker goes first.
            return
        if reading.done():
            self.reading = None
            try:
                found = reading.result()
                self._take_lookup(capture, found)  # unless it was handed over ahead of the text
                self._take_text(capture, found)
            except Exception as e:  # collect does not raise, but nothing from a worker may reach the Qt loop
                self._reading_broke(capture, e)
            self._reading_over(capture)
        elif capture.lookup is None:
            try:
                found = capture.early.get_nowait()
            except queue.Empty:
                return
            try:
                self._take_lookup(capture, found)
            except Exception as e:
                self.reading = None  # the text that follows is not waited for
                self._reading_broke(capture, e)
                self._reading_over(capture)
                return
            self._write(capture)  # what the lookup found is there for a reader while the text is read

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
                    context.collect,
                    capture.centre,
                    capture.rect,
                    capture.png,
                    error_px=self.model.error_px,
                    early=capture.early.put,
                )
            except Exception as e:
                self._reading_broke(capture, e)
        if self.reading is not None:
            self._write(capture)
        else:
            self._reading_over(capture)

    def _reading_broke(self, capture: Capture, error: Exception) -> None:
        capture.outcome = skipped(f"Reading the screen failed ({error}).")
        self._say_reading_failed(error)

    def _reading_over(self, capture: Capture) -> None:
        """The reading has ended, or there was none: Claude gets its turn if it is still waiting, and the record settles."""
        capture.frame = None  # nothing more is cut from the screenshot
        if capture.claude_waits:  # the lookup never had its say
            capture.claude_waits = False
            try:
                self._ask_claude()
            except Exception as e:
                self._say_reading_failed(e)
        self._settle()
        self._write(capture)  # not final yet: what was read is there for a reader while Claude looks

    def _settle(self) -> None:
        """Make the latest capture's record final, once nothing more is on its way for it."""
        capture = self.capture
        if capture is None or capture.outcome is None or capture.claude_waits or self._claude_looking():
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

    def _region_reading(self) -> dict:
        """What a target says of the reading of the region it was picked in. A target is final when it is saved.

        A target carries the app, the window and the page or file, which the
        lookup finds. So once the lookup is in the region's record the
        target has all it will get, whether or not the region's text has been
        read yet. A lookup that has not come back by now is not waited for.
        """
        region = self.region_record or {}
        status = region.get("enrichment")
        if isinstance(status, dict) and not is_pending(region):
            return dict(status)
        capture = self.capture
        if capture is not None and capture.record is self.region_record and capture.lookup is not None:
            return dict(capture.lookup)
        return skipped(TARGET_FIRST)

    def _take_lookup(self, capture: Capture, found: dict) -> None:
        """Put what the lookup found into the capture's record and act on it, once for each capture.

        When it names a control and the selection may become one, the record
        becomes that control: its frame, its label, a crop of it, with the
        box kept as the wider region. The control then takes the box's place
        in front of the user (`_show_element`). When it names none, Claude
        gets its turn if it was waiting for this. The record changes in
        memory only; the caller writes it.
        """
        if capture.lookup is not None:
            return
        record = capture.record
        new = {**record, **{key: found.get(key) for key in LOOKUP_FIELDS}}
        left_out = found.get("skipped")
        lookup = {"status": "done", **({"left_out": dict(left_out)} if left_out else {})}
        storable(new, lookup)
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
        capture.lookup, capture.unwritten = lookup, True
        capture.frame = None  # nothing more is cut from the screenshot
        waited, capture.claude_waits = capture.claude_waits, False
        try:
            if took is not None:
                self._show_element(*took, fresh=waited)
            elif waited:
                self._ask_claude()
        except Exception as e:
            self._say_reading_failed(e)

    def _take_text(self, capture: Capture, found: dict) -> None:
        """The reading is over: add the text it read to the record, and what the whole reading came to."""
        left_out = found.get("skipped")
        outcome = {"status": "done", **({"left_out": dict(left_out)} if left_out else {})}
        storable(outcome, found.get("text_lines"), found.get("timing_ms"))
        capture.record["text_lines"] = found.get("text_lines")
        if found.get("timing_ms"):
            capture.record["enrichment_ms"] = found["timing_ms"]
        capture.outcome, capture.unwritten = outcome, True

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
        """The selection has become a control: the control takes the box's place in front of the user.

        `fresh` says that nothing was marked or pointed at yet, because the
        region was still waiting for this. Otherwise the user has been shown
        the box, has its crop on the clipboard and may have gone on since.
        The control then takes over only what is still there and still
        gazebox's own:

          - Nothing, once the box has left the screen: its marker was tapped
            away or ran out, its flash is over, or a notice or the re-centre
            dot is up. The record alone says that the selection is the
            control.
          - The marker or the flash otherwise.
          - The clipboard as well, while it still holds the crop gazebox put
            there. Someone who has copied something else since is at work
            elsewhere, so their clipboard is left alone, and their pointer
            too.
        """
        if fresh:  # the region and its "reading" text make way
            self.candidates = []
            self.state = self._State()
            self._dirty = True
        if self.recentering is not None or self.invite_until:
            return  # the re-centre dot has the screen
        if not fresh and self.state.pin is None and self.state.flash is None:
            return
        copied = self._still_copied()
        if copied:
            self._to_clipboard(rgb)
        pointed = self._warps() and (copied or fresh)
        if pointed:
            self._point_at(target)
        pinned = self.pin_s > 0
        now = self.clock()
        frame = marker_rect(target, self.screen_w, self.screen_h, self.settings.marker_scale)
        label = str(element.get("label") or "Control")
        done = [f"{label} copied" if copied else label]  # what is shown says what was done, and no more
        if pointed:
            done.append("pointer moved")
        if pinned:
            done.append("marked")
        text, seconds = self._outcome(" · ".join(done))
        if pinned:
            self.state = self._State(pin=frame, pin_label=context.element_name(element), status=text)
            if fresh or not self.pin_until:
                self.pin_until = now + self.pin_s
        else:
            self.state = self._State(flash=frame, status=text)
        self.flash_until = now + seconds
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
            self._snap_failed(e)
            return
        if not cands:
            self._finish_region()
            self._point_at(self.region)
            self._flash_outcome(self.region, "No clear target; region kept")
            return
        self.candidates = cands
        self.committed = {}
        self._commit(0)
        self.machine.enter_review(now)

    def _snap_failed(self, error: Exception) -> None:
        """Claude gave no answer, so the region stays the selection, and the user is told why.

        The overlay has room for what is wrong in a few words, which is
        where an error's text starts, and shows it for as long as a notice.
        The terminal gets the whole text with what to do about it, once for
        as long as the same thing goes wrong.
        """
        why = str(error) or type(error).__name__
        if why != self._snap_failure:
            print(f"AI snap failed: {why}")
            self._snap_failure = why
        short = why.split(". ")[0].split("\n")[0].rstrip(".")
        text, seconds = self._outcome(self._done_text(f"AI failed ({short}); region kept"))
        self._flash(self.region, text, pin=True, seconds=max(seconds, NOTICE_S))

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
                    "enrichment": self._region_reading(),
                },
            )
        else:
            # Tapping round to a candidate again: it is saved already.
            self._make_latest(record)
        # Claude takes seconds to answer. As with a control that is named late (`_show_element`),
        # the clipboard is written only while it still holds what gazebox put there: someone who
        # has copied something else since keeps it. The pointer goes to the target either way:
        # before the first target it has not moved for this selection at all, and after that
        # a tap asks for the next one.
        copied = self._still_copied()
        if copied:
            self._to_clipboard(sub)
        self._point_at(target)
        pinned = self.pin_s > 0
        # As around a control, the marker stands outside the target, so that its line covers nothing of it.
        frame = marker_rect(target, self.screen_w, self.screen_h, self.settings.marker_scale)
        self.state = self._State(
            region=self.region,
            candidates=[
                (Rect(round(x.x / s), round(x.y / s), round(x.w / s), round(x.h / s)), x.label)
                for x in self.candidates
            ],
            active=index,
            status=REVIEW_TEXT if copied else REVIEW_KEPT_TEXT,
            pin=frame if pinned else None,
            flash=None if pinned else target,
        )
        self.pin_until = self.clock() + self.pin_s if pinned else 0.0
        self.flash_until = 0.0  # the green box stays for as long as the candidates do
        self._dirty = True

    def _back_to_region(self) -> None:
        """The whole region is the selection again (Esc while candidates are on screen)."""
        self.candidates = []
        if self.region_record is not None:
            self._make_latest(self.region_record)
        copied = self.region_rgb is not None and self._still_copied()  # as in _commit
        if copied:
            self._to_clipboard(self.region_rgb)
        self._point_at(self.region)
        self._flash_outcome(self.region, "Region copied" if copied else "Whole region; your clipboard was left alone")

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
        """Move the system pointer to the selection (--warp), unless selections are being marked for Skydive."""
        if rect is None or not self._warps():
            return
        try:
            warp_cursor(*rect.center)
        except Exception as e:  # e.g. missing Accessibility permission
            print(f"could not move the pointer: {e}")

    def _done_text(self, text: str) -> str:
        if self._warps():
            text += " · pointer moved"
        if self.pin_s > 0:
            text += " · marked"
        return text

    def _outcome(self, text: str) -> tuple[str, float]:
        """What the overlay says of a selection that was made, and for how long: `text`, as a rule.

        With Screen Recording off the picture that was saved and copied is
        of the desktop picture and not of what the user looked at. Then the
        overlay says that, every time, for as long as a notice takes to read.
        """
        if self._capture_problem:
            return headline(self._capture_problem), NOTICE_S
        return text, FLASH_S

    def _flash(
        self, rect: Rect | None, text: str, pin: bool = False, seconds: float = FLASH_S, say: bool = True
    ) -> None:
        """Show the outcome for `seconds`. With `pin`, leave the marker on `rect` afterwards.

        Text with no box to go with it is printed as well, unless `say` is
        off because the caller has printed the longer version.
        """
        now = self.clock()
        if pin and rect is not None and self.pin_s > 0:
            self.state = self._State(pin=rect, status=text)
            self.pin_until = now + self.pin_s
        else:
            self.state = self._State(flash=rect, status=text)
            self.pin_until = 0.0
        if rect is None and say:
            print(text)
        self.flash_until = now + seconds
        self._dirty = True

    def _flash_outcome(self, rect: Rect | None, text: str) -> None:
        """Show what became of a selection whose region is `rect`, and leave the marker on it."""
        text, seconds = self._outcome(self._done_text(text))
        self._flash(rect, text, pin=True, seconds=seconds)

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
        self._copied = img

    def _still_copied(self) -> bool:
        """Whether the clipboard still holds the picture gazebox put there last.

        The clipboard is read and compared, because Qt does not say when
        another app has taken it: on macOS it only looks when its own app
        comes to the front, which gazebox does not once it has started.
        Reading it does look.
        When that cannot be done the answer is no, and the clipboard is left
        as it is.
        """
        from PySide6.QtGui import QGuiApplication

        mine = self._copied
        if mine is None:
            return False
        try:
            there = QGuiApplication.clipboard().image()
            if there.isNull() or there.size() != mine.size():
                return False
            if there.format() != mine.format():  # the same pixels may come back in the clipboard's own format
                there = there.convertToFormat(mine.format())
            return there == mine
        except Exception:
            return False


def run_app(settings: config.Settings) -> int:
    from gazebox import setup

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
    # Who is in front now, which on macOS is the terminal gazebox was started
    # from. Noted before Qt starts, because Qt brings this process to the
    # front when its event loop starts. The app gives the front back then.
    front = macos.frontmost_app()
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
        app.start(front)
        return qt_app.exec()
    finally:
        app.shutdown()
        setup.clear_pid()
