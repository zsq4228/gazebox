"""The running app: gaze -> box -> capture -> (optional AI snap) -> clipboard + saved selection."""

from __future__ import annotations

import queue
import signal
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from gazebox import config
from gazebox.capture import crop, encode_png, grab_primary
from gazebox.filters import OneEuroFilter, StickyBox
from gazebox.hotkey import Action, HoldTapMachine, KeyListener
from gazebox.model import GazeModel
from gazebox.pointer import warp_cursor
from gazebox.selection import Rect, box_around, box_size, save_selection, settle_point

FLASH_S = 0.9
CAPTURE_DELAY_MS = 120  # let the overlay disappear before the screenshot


class GazeboxApp:
    def __init__(self, settings: config.Settings, model: GazeModel, qt_app):
        from PySide6.QtCore import QTimer

        from gazebox.overlay import Overlay, OverlayState
        from gazebox.tracker import GazeTracker

        self._State = OverlayState
        self.settings = settings
        self.model = model
        self.qt_app = qt_app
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
        self.machine = HoldTapMachine(settings.min_hold_s, settings.review_timeout_s)
        self.filter = OneEuroFilter()
        self.history: deque[tuple[float, float, float]] = deque(maxlen=600)
        self.box_px = box_size(
            model.error_px, settings.box_scale, settings.box_min, settings.box_max, settings.box_default
        )
        self.sticky = StickyBox(self.box_px * settings.sticky_ratio)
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
        print(
            f"gazebox running. Calibration error {err}, box {self.box_px} px.\n"
            f"Hold [{self.settings.hotkey}] while looking at something, release to select.\n"
            + (
                f"AI snap is on ({self.settings.model}): tap the key to cycle candidates, Esc to cancel.\n"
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

    def shutdown(self) -> None:
        self.timer.stop()
        self.listener.stop()
        self.tracker.stop()
        self.executor.shutdown(wait=False, cancel_futures=True)

    # ---- main loop ------------------------------------------------------

    def step(self) -> None:
        now = time.monotonic()
        for t, f in self.tracker.drain():
            x, y = self.model.predict_point(f)
            sx, sy = self.filter(t, (x, y))
            self.history.append((t, float(sx), float(sy)))

        if self.tracker.error and not self._reported_error:
            print(f"error: {self.tracker.error}")
            self._reported_error = True

        while True:
            try:
                kind, t = self.keys.get_nowait()
            except queue.Empty:
                break
            if kind == "down":
                actions = self.machine.key_down(t)
            elif kind == "up":
                actions = self.machine.key_up(t)
            else:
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

        if self.machine.selecting:
            if self.history:
                centre = self.sticky.update(self.history[-1][1:])
                self.state.box = box_around(centre, self.box_px, self.screen_w, self.screen_h)
                self.state.status = ""
            else:
                self.state.status = "No gaze yet: is your face in view?"
            self._dirty = True

        if self.settings.show_gaze and self.history:
            self.state.gaze = self.history[-1][1:]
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
            self.sticky.reset()
            self.state = self._State()
            self._dirty = True
        elif action is Action.SELECT_END:
            centre = settle_point(
                self.history, t, self.settings.settle_window_s, self.settings.settle_skip_s
            )
            if centre is None:
                self._flash(None, "No gaze data: check camera and lighting")
                return
            rect = box_around(centre, self.box_px, self.screen_w, self.screen_h)
            self.overlay.clear_now()
            self.state = self._State()
            gen = self.generation
            from PySide6.QtCore import QTimer

            QTimer.singleShot(CAPTURE_DELAY_MS, lambda: self._capture(rect, centre, gen))
        elif action is Action.NEXT:
            if self.candidates:
                self.active = (self.active + 1) % len(self.candidates)
                self.state.active = self.active
                self._dirty = True
        elif action is Action.CONFIRM:
            self._confirm()
        elif action is Action.CANCEL:
            self.generation += 1
            self.candidates = []
            self.pin_until = 0.0
            self.state = self._State()
            self._dirty = True
        elif action is Action.DISMISS:
            self._unpin()

    # ---- capture / snap / confirm --------------------------------------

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
        s = self.region_scale
        self.candidates = cands
        self.active = 0
        self.state = self._State(
            region=self.region,
            candidates=[
                (Rect(round(c.x / s), round(c.y / s), round(c.w / s), round(c.h / s)), c.label)
                for c in cands
            ],
            active=0,
            status=f"tap {self.settings.hotkey} = next · Esc = cancel · wait = accept",
        )
        self._dirty = True
        self.machine.enter_review(now)

    def _confirm(self) -> None:
        if not self.candidates or self.region is None or self.region_rgb is None:
            return
        c = self.candidates[self.active]
        s = self.region_scale
        sub = np.ascontiguousarray(self.region_rgb[c.y : c.y + c.h, c.x : c.x + c.w])
        target = Rect(
            self.region.x + round(c.x / s), self.region.y + round(c.y / s), round(c.w / s), round(c.h / s)
        )
        save_selection(
            encode_png(sub),
            {
                "kind": "target",
                "rect": target.as_list(),
                "label": c.label,
                "region_rect": self.region.as_list(),
                "region_image": self.region_record["image"] if self.region_record else None,
                "other_candidates": [x.label for x in self.candidates if x is not c],
                "calibration_error_px": self.model.error_px,
            },
        )
        self._to_clipboard(sub)
        self.candidates = []
        self._point_at(target)
        self._flash(target, self._done_text(f"Copied: {c.label}"), pin=True)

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

    def _flash(self, rect: Rect | None, text: str, pin: bool = False) -> None:
        """Show the outcome for a moment. With `pin`, leave the marker on `rect` afterwards."""
        now = time.monotonic()
        if pin and rect is not None and self.settings.pin_s > 0:
            self.state = self._State(pin=rect, status=text)
            self.pin_until = now + self.settings.pin_s
        else:
            self.state = self._State(flash=rect, status=text)
            self.pin_until = 0.0
        if rect is None:
            print(text)
        self.flash_until = now + FLASH_S
        self._dirty = True

    def _unpin(self) -> None:
        self.pin_until = 0.0
        if self.state.pin is not None:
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
