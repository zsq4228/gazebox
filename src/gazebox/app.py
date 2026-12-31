"""The running app: gaze -> box -> capture -> (optional AI snap) -> clipboard + saved selection."""

from __future__ import annotations

import queue
import signal
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from gazebox import config
from gazebox.calibration import RecenterSession, recenter_look
from gazebox.capture import crop, encode_png, grab_primary
from gazebox.features import FEATURE_NAMES, HEAD_FEATURES
from gazebox.filters import OneEuroFilter
from gazebox.hotkey import Action, HoldTapMachine, KeyListener
from gazebox.model import GazeModel
from gazebox.pointer import warp_cursor
from gazebox.posture import PostureMonitor
from gazebox.selection import (
    LiveBox,
    Rect,
    box_around,
    box_dims,
    dead_zone_px,
    expected_coverage,
    make_latest,
    save_selection,
    widen,
)

FLASH_S = 0.9
# A message that asks the user to do something stays up long enough to be read.
NOTICE_S = 3.0
CAPTURE_DELAY_MS = 120  # let the overlay disappear before the screenshot
# A hold that still has no gaze estimate after this long gets a hint on screen.
# Sooner, and the hint would blink at the start of every hold.
NO_GAZE_HINT_S = 0.5
REVIEW_TEXT = "tap = next · Esc = whole region"
RECENTER_MODES = ("start", "off")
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
        if tuple(model.screen) != (self.screen_w, self.screen_h):
            print(
                f"warning: calibrated on a {model.screen[0]}x{model.screen[1]} screen, "
                f"now {self.screen_w}x{self.screen_h}. Run `gazebox calibrate` again."
            )

        self.overlay = Overlay(qt_app.primaryScreen())
        self.tracker = GazeTracker(settings.camera_index)
        self.keys: "queue.SimpleQueue[tuple[str, float]]" = queue.SimpleQueue()
        self.listener = KeyListener(settings.hotkey, self.keys)
        self.machine = HoldTapMachine(
            settings.min_hold_s, settings.review_timeout_s, settings.max_hold_s, settings.double_tap_s
        )
        # Gaze as the model predicts it, unfiltered: the box and the capture take
        # a median over these. The One Euro output is only worked out for the
        # --show-gaze dot and for a box that follows in "drag" mode.
        self.raw_history: deque[tuple[float, float, float]] = deque(maxlen=600)
        self.filter = OneEuroFilter()
        self.smoothed: tuple[float, float] | None = None
        # The box (width, height) for this calibration: sized per axis from the
        # error it measured, each side at most box_cap.
        self.box_cap = max(1, round(settings.box_max_frac * self.screen_h))
        self.rms = model.axis_rms()
        if self.rms is None:
            side = min(settings.box_default, self.box_cap)
            self.box_wh = (side, side)
        else:
            self.box_wh = box_dims(*self.rms, settings.box_coverage, settings.box_min, self.box_cap, self.box_cap)
        self.coverage = self._coverage(self.box_wh)
        # The box of the current (or latest) hold. It is settled when the hold
        # starts and is wider than box_wh while the user sits somewhere else.
        self.hold_wh = self.box_wh
        self.hold_coverage = self.coverage
        self.moved_hint = ""
        self.live = LiveBox(
            self._dead_zone(self.box_wh),
            settings.settle_window_s,
            settings.settle_skip_s,
            settings.settle_lead_s,
            settings.box_follow,
        )
        # What the last re-centre measured. It is added to every prediction and
        # lasts until gazebox quits: tomorrow the user sits differently again.
        self.offset = (0.0, 0.0)
        self.recentering: RecenterSession | None = None
        # The dot is up and waits for a tap until this time (0: it is not
        # waiting). Nothing is measured before the tap: it is the only sign
        # that the user is looking at the dot and not at something else.
        self.invite_until = 0.0
        # What the look before measured, while the dot asks for another one
        # because that was too large a change to take from a single look.
        self.unconfirmed: tuple[float, float] | None = None
        self.posture = PostureMonitor(model.head_reference(), model.head_std, settings.posture_threshold)
        self.executor = ThreadPoolExecutor(max_workers=1)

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

    # ---- lifecycle -------------------------------------------------------

    def start(self) -> None:
        self.tracker.start()
        self.listener.start()
        self.overlay.show()
        self.timer.start(16)
        signal.signal(signal.SIGINT, lambda *_: self.qt_app.quit())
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
            + "Ctrl+C to quit."
        )
        if self.settings.recenter == "start":
            self._invite_recenter(self.clock(), RECENTER_INVITE)

    def shutdown(self) -> None:
        self.timer.stop()
        self.listener.stop()
        self.tracker.stop()
        self.executor.shutdown(wait=False, cancel_futures=True)

    # ---- main loop ------------------------------------------------------

    def step(self) -> None:
        now = self.clock()
        for t, f in self.tracker.drain():
            self.posture.feed(t, f[HEAD_FEATURES])
            if self.recentering is not None:
                self.recentering.feed(t, f)
            x, y = self.model.predict_point(f, self.offset)
            self.raw_history.append((t, float(x), float(y)))
            if self.settings.show_gaze or self.settings.box_follow == "drag":
                sx, sy = self.filter(t, (x, y))
                self.smoothed = (float(sx), float(sy))

        if self.tracker.error and not self._reported_error:
            print(f"error: {self.tracker.error}")
            self._reported_error = True
            self._stop_recenter()  # no camera, so nothing to wait for

        while True:
            try:
                kind, t = self.keys.get_nowait()
            except queue.Empty:
                break
            if kind == "down":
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
            centre = self.live.frame(now, self.raw_history, self.smoothed)
            if centre is not None:
                self.state.box = box_around(centre, self.hold_wh, self.screen_w, self.screen_h)
                self.state.status = self.moved_hint
            elif now - self.machine.press_t >= NO_GAZE_HINT_S:
                self.state.status = "No gaze yet: is your face in view?"
            self._dirty = True

        if self.settings.show_gaze and self.smoothed is not None:
            self.state.gaze = self.smoothed
            self._dirty = True

        self._poll_snap(now)

        if self.flash_until and now >= self.flash_until:
            # The status text goes; a pinned marker stays until its own deadline.
            self.flash_until = 0.0
            self.state = self._State(pin=self.state.pin)
            self._dirty = True

        if self.pin_until and now >= self.pin_until:
            self._unpin()

        if self._dirty:
            self.overlay.set_state(self.state)
            self._dirty = False

    def handle(self, action: Action, t: float) -> None:
        if action is Action.SELECT_START:
            self.generation += 1
            self.candidates = []
            self.flash_until = 0.0
            self.pin_until = 0.0
            # A selection comes first: the dot goes, and the offset stays as it was.
            self.recentering, self.invite_until, self.unconfirmed = None, 0.0, None
            self._size_box_for_hold()
            self.live.press(self.machine.press_t, self._dead_zone(self.hold_wh))
            self.state = self._State()
            self._dirty = True
        elif action is Action.SELECT_END:
            centre = self.live.release(t, self.raw_history)
            if centre is None:
                self._flash(None, "No gaze data: check camera and lighting")
                return
            rect = box_around(centre, self.hold_wh, self.screen_w, self.screen_h)
            self.overlay.clear_now()
            self.state = self._State()
            gen = self.generation
            from PySide6.QtCore import QTimer

            QTimer.singleShot(CAPTURE_DELAY_MS, lambda: self._capture(rect, centre, gen))
        elif action is Action.NEXT:
            if self.candidates:
                self._commit((self.active + 1) % len(self.candidates))
        elif action is Action.REVIEW_END:
            # The other candidates leave the screen. The one taken last is already
            # the selection, so there is nothing left to do or to announce.
            self.candidates = []
            self.state = self._State(pin=self.state.pin)
            self._dirty = True
        elif action is Action.CANCEL:
            if self.candidates and self.region is not None:
                self._back_to_region()  # Esc while the candidates are on screen
                return
            self.generation += 1
            self.candidates = []
            self.pin_until = 0.0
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

    def _dead_zone(self, size: tuple[int, int]) -> float:
        """The dead zone for a box of `size`.

        A steady box gets a wider one when the calibration found the gaze
        jittery, so that it does not hop about under a still gaze. A dragged
        box trails the gaze by its dead zone, so that one stays as it is.
        """
        steady = self.settings.box_follow == "steady"
        return dead_zone_px(
            min(size),
            self.settings.sticky_ratio,
            self.model.jitter_px if steady else None,
            self.settings.sticky_jitter,
        )

    def _coverage(self, size: tuple[int, int], grown: float = 1.0) -> float | None:
        """How often a box of `size` contains what is looked at, when the error is `grown` times the calibrated one."""
        if self.rms is None:
            return None
        return expected_coverage(size[0], size[1], self.rms[0] * grown, self.rms[1] * grown)

    def _size_box_for_hold(self) -> None:
        """Settle the box for the hold that is starting.

        Once the user has moved, the error is larger than the calibration
        measured, so the box is widened to keep containing the target, and the
        hold says what to do about it. The coverage that is reported assumes
        the error grew as much as the box was meant to: it stays what it was
        unless the cap kept the box smaller.
        """
        if not self.posture.moved:
            self.hold_wh, self.hold_coverage, self.moved_hint = self.box_wh, self.coverage, ""
            return
        grown = max(1.0, self.settings.posture_widen)
        self.hold_wh = widen(self.box_wh, grown, self.box_cap, self.box_cap)
        self.hold_coverage = self._coverage(self.hold_wh, grown)
        self.moved_hint = MOVED_TEXT + (MOVED_REMEDY if self.settings.double_tap_s > 0 else "")

    def _box_meta(self) -> dict:
        """What is saved with a selection about the box it was made with."""
        return {
            "box_wh": list(self.hold_wh),
            "expected_coverage": None if self.hold_coverage is None else round(self.hold_coverage, 3),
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
        self.raw_history.clear()
        self.filter.reset()
        self.smoothed = None
        self._flash(None, recentered_text(moved_px))

    # ---- capture / snap ---------------------------------------------------

    def _capture(self, rect: Rect, centre: tuple[float, float], gen: int) -> None:
        if gen != self.generation:
            return
        try:
            frame = grab_primary()
        except Exception as e:
            self._flash(rect, f"Screen capture failed: {e}")
            return
        scale = frame.shape[1] / self.screen_w
        rgb = crop(frame, rect, scale)
        record = save_selection(
            encode_png(rgb),
            {
                "kind": "region",
                "rect": rect.as_list(),
                "gaze": [round(centre[0]), round(centre[1])],
                "calibration_error_px": self.model.error_px,
                **self._box_meta(),
                "label": None,
            },
        )
        self._to_clipboard(rgb)
        if not self.settings.snap:
            self._point_at(rect)
            self._flash(rect, self._done_text("Region copied"), pin=True)
            return
        from gazebox.snap import find_candidates

        self.region, self.region_rgb, self.region_scale, self.region_record = rect, rgb, scale, record
        self.state = self._State(region=rect, status="Claude is looking…")
        self._dirty = True
        self.pending = self.executor.submit(
            find_candidates, rgb, self.settings.model, self.settings.effort
        )
        self.pending_gen = gen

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
            self._point_at(self.region)
            self._flash(self.region, self._done_text(f"AI failed ({e}); region kept"), pin=True)
            return
        if not cands:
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
            record = self.committed[index] = save_selection(
                encode_png(sub),
                {
                    "kind": "target",
                    "rect": target.as_list(),
                    "label": c.label,
                    "region_rect": self.region.as_list(),
                    "region_image": self.region_record["image"] if self.region_record else None,
                    "other_candidates": [x.label for x in self.candidates if x is not c],
                    "calibration_error_px": self.model.error_px,
                    **self._box_meta(),
                },
            )
        else:
            # Tapping round to a candidate again: it is saved already.
            make_latest(record)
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
            make_latest(self.region_record)
        if self.region_rgb is not None:
            self._to_clipboard(self.region_rgb)
        self._point_at(self.region)
        self._flash(self.region, self._done_text("Region copied"), pin=True)

    # ---- helpers ---------------------------------------------------------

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

    def _flash(self, rect: Rect | None, text: str, pin: bool = False, seconds: float = FLASH_S) -> None:
        """Show the outcome for `seconds`. With `pin`, leave the marker on `rect` afterwards."""
        now = self.clock()
        if pin and rect is not None and self.settings.pin_s > 0:
            self.state = self._State(pin=rect, status=text)
            self.pin_until = now + self.settings.pin_s
        else:
            self.state = self._State(flash=rect, status=text)
            self.pin_until = 0.0
        if rect is None:
            print(text)
        self.flash_until = now + seconds
        self._dirty = True

    def _unpin(self) -> None:
        self.pin_until = 0.0
        if self.state.pin is None:
            return
        if self.candidates:  # the candidates are still on screen: only the marker goes
            self.state.pin = None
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
    from PySide6.QtWidgets import QApplication

    path = config.calibration_path()
    if not path.exists():
        print("No calibration yet. Run `gazebox calibrate` first.")
        return 1
    model = GazeModel.load(path)
    qt_app = QApplication.instance() or QApplication([])
    qt_app.setQuitOnLastWindowClosed(False)
    app = GazeboxApp(settings, model, qt_app)
    app.start()
    try:
        return qt_app.exec()
    finally:
        app.shutdown()
