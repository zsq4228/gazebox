"""Hold-to-select, tap-to-cycle key handling.

  hold the key         a box follows your gaze; release to select the region
  tap the key          (while reviewing AI candidates) highlight the next one
                       (otherwise) dismiss the marker left by the last selection
  wait                 (while reviewing) the highlighted candidate is accepted
  Esc                  cancel

The state machine is pure (timestamps in, actions out) so it can be tested
without a keyboard. KeyListener feeds it from pynput.
"""

from __future__ import annotations

import enum
import queue
import time


class Action(enum.Enum):
    SELECT_START = "select_start"
    SELECT_END = "select_end"
    NEXT = "next"
    CONFIRM = "confirm"
    CANCEL = "cancel"
    DISMISS = "dismiss"


class State(enum.Enum):
    IDLE = "idle"
    HOLDING = "holding"
    REVIEW = "review"


class HoldTapMachine:
    def __init__(self, min_hold: float, review_timeout: float):
        self.min_hold = min_hold
        self.review_timeout = review_timeout
        self.reset()

    def reset(self) -> None:
        self.state = State.IDLE
        self._prev = State.IDLE
        self._start = 0.0
        self._started = False
        self._deadline = 0.0

    @property
    def selecting(self) -> bool:
        return self.state is State.HOLDING and self._started

    def key_down(self, t: float) -> list[Action]:
        if self.state is State.HOLDING:  # key auto-repeat
            return []
        self._prev = self.state
        self.state = State.HOLDING
        self._start = t
        self._started = False
        return []

    def key_up(self, t: float) -> list[Action]:
        if self.state is not State.HOLDING:
            return []
        if self._started:
            self.state = State.IDLE
            return [Action.SELECT_END]
        if self._prev is State.REVIEW:
            self.state = State.REVIEW
            self._deadline = t + self.review_timeout
            return [Action.NEXT]
        self.state = State.IDLE
        return [Action.DISMISS]

    def escape(self, t: float) -> list[Action]:
        if self.state is State.IDLE:
            return []
        self.state = State.IDLE
        return [Action.CANCEL]

    def tick(self, t: float) -> list[Action]:
        if self.state is State.HOLDING and not self._started and t - self._start >= self.min_hold:
            self._started = True
            return [Action.SELECT_START]
        if self.state is State.REVIEW and t >= self._deadline:
            self.state = State.IDLE
            return [Action.CONFIRM]
        return []

    def enter_review(self, t: float) -> None:
        """Called by the app once AI candidates are on screen."""
        if self.state is State.IDLE:
            self.state = State.REVIEW
            self._deadline = t + self.review_timeout


def resolve_key(name: str):
    from pynput import keyboard

    if hasattr(keyboard.Key, name):
        return getattr(keyboard.Key, name)
    if len(name) == 1:
        return keyboard.KeyCode.from_char(name)
    raise ValueError(f"unknown key {name!r}; use a pynput Key name like alt_r, f13, or one character")


class KeyListener:
    """Global key listener. Pushes ("down"|"up"|"esc", monotonic time) onto a queue.

    On macOS the terminal running gazebox needs Accessibility and Input
    Monitoring permission, or no events arrive.
    """

    def __init__(self, key_name: str, events: "queue.SimpleQueue[tuple[str, float]]"):
        self._target = resolve_key(key_name)
        self._events = events
        self._listener = None

    def start(self) -> None:
        from pynput import keyboard

        def on_press(key):
            if key == self._target:
                self._events.put(("down", time.monotonic()))
            elif key == keyboard.Key.esc:
                self._events.put(("esc", time.monotonic()))

        def on_release(key):
            if key == self._target:
                self._events.put(("up", time.monotonic()))

        self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
