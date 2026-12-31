"""Hold-to-select, tap-to-cycle key handling.

  hold the key         a box follows your gaze; release to select the region
  tap the key          (while AI candidates are on screen) take the next one
                       (while the re-centre dot waits for it) start the re-centre
                       (otherwise) dismiss the marker left by the last selection
  tap it twice         (with nothing on screen) re-centre: line the gaze estimate
                       up again with one look at a dot
  Esc                  cancel; while candidates are on screen, back to the whole region
  another key during   the hold is dropped: right Option plus a letter is typing,
  a hold               not a selection

The state machine is pure (timestamps in, actions out) so it can be tested
without a keyboard. KeyListener feeds it from pynput.
"""

from __future__ import annotations

import enum
import math
import queue
import time

# Auto-repeat sends the key-downs of a held key closer together than this. A
# key-down after a longer silence is a new press.
REPEAT_GAP_S = 2.0


class Action(enum.Enum):
    SELECT_START = "select_start"
    SELECT_END = "select_end"
    NEXT = "next"
    REVIEW_END = "review_end"
    CANCEL = "cancel"
    DISMISS = "dismiss"
    RECENTER = "recenter"


class State(enum.Enum):
    IDLE = "idle"
    HOLDING = "holding"
    REVIEW = "review"


class HoldTapMachine:
    def __init__(self, min_hold: float, review_timeout: float, max_hold: float = 15.0, double_tap: float = 0.0):
        self.min_hold = min_hold
        self.review_timeout = review_timeout
        # A hold this long is dropped. Key-ups do get lost (pynput reports the
        # release of right Option as a press while left Option is down), and the
        # box must not follow the eyes for ever.
        self.max_hold = max_hold
        # Two taps whose key-downs are no further apart than this are a double
        # tap. 0 means there are no double taps.
        self.double_tap = double_tap
        self.reset()

    def reset(self) -> None:
        self.state = State.IDLE
        self.press_t = 0.0  # when the key went down for the current (or latest) hold
        self._prev = State.IDLE
        self._started = False
        self._deadline = 0.0
        self._dropped = False  # the hold was dropped while the key was still down
        self._last_down = -math.inf
        self._tap_t = -math.inf  # key-down time of a tap that may turn out to be the first of two

    @property
    def holding(self) -> bool:
        """The key is down and the press has not been dropped."""
        return self.state is State.HOLDING

    @property
    def selecting(self) -> bool:
        return self.state is State.HOLDING and self._started

    def key_down(self, t: float) -> list[Action]:
        repeat = t - self._last_down <= REPEAT_GAP_S
        self._last_down = t
        if self.state is State.HOLDING:  # key auto-repeat; press_t stays where it was
            return []
        if self._dropped and repeat:  # still the press that was dropped
            return []
        self._dropped = False
        self._prev = self.state
        self.state = State.HOLDING
        self.press_t = t
        self._started = False
        return []

    def key_up(self, t: float) -> list[Action]:
        self._dropped = False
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
        if self.double_tap > 0 and self.press_t - self._tap_t <= self.double_tap:
            self._tap_t = -math.inf  # a third tap starts counting again
            return [Action.RECENTER]
        # A single tap, as far as anyone can tell yet. It does what a single
        # tap does; if a second one follows, that one asks for the re-centre.
        self._tap_t = self.press_t
        return [Action.DISMISS]

    def forget_tap(self) -> None:
        """The tap just reported did something (it cleared a marker), so it is not the first of a double tap."""
        self._tap_t = -math.inf

    def other_key(self, t: float) -> list[Action]:
        """Another key went down while ours is held: a chord, so not a selection."""
        if self.state is not State.HOLDING:
            return []
        self._tap_t = -math.inf
        return self._drop()

    def escape(self, t: float) -> list[Action]:
        self._tap_t = -math.inf
        if self.state is State.IDLE:
            return []
        if self.state is State.HOLDING:
            self._dropped = True
        self.state = State.IDLE
        return [Action.CANCEL]

    def tick(self, t: float) -> list[Action]:
        if self.state is State.HOLDING:
            if t - self.press_t >= self.max_hold:
                return self._drop()
            if not self._started and t - self.press_t >= self.min_hold:
                self._started = True
                self._tap_t = -math.inf
                return [Action.SELECT_START]
        if self.state is State.REVIEW and t >= self._deadline:
            self.state = State.IDLE
            return [Action.REVIEW_END]
        return []

    def enter_review(self, t: float) -> None:
        """Called by the app once AI candidates are on screen."""
        if self.state is State.IDLE:
            self.state = State.REVIEW
            self._deadline = t + self.review_timeout

    def _drop(self) -> list[Action]:
        """Give up the current hold. The key is still down, so it is ignored until it comes up."""
        self._dropped = True
        if self._started:
            self.state = State.IDLE
            return [Action.CANCEL]
        # Nothing had started yet: carry on as if the key had not been pressed,
        # so the key-up is not taken for a tap.
        self.state = self._prev
        return []


# Names a person would write for the keys on the right of a Mac keyboard, and
# what pynput calls them.
FRIENDLY_KEYS = {
    "right_option": "alt_r",
    "right_alt": "alt_r",
    "right_command": "cmd_r",
    "right_cmd": "cmd_r",
    "right_control": "ctrl_r",
    "right_ctrl": "ctrl_r",
    "right_shift": "shift_r",
}


class UnknownKeyError(ValueError):
    """The hotkey setting names no key."""


def pynput_name(name: str) -> str:
    """The pynput name for a key as a person writes it: "Right-Option" gives alt_r, "F13" gives f13.

    One character is that character's key and is left as it is.
    """
    if len(name) == 1:
        return name
    plain = name.strip().lower().replace("-", "_").replace(" ", "_")
    return FRIENDLY_KEYS.get(plain, plain)


def resolve_key(name: str):
    """The pynput key for `name`.

    `name` is right_option, right_command, right_control or right_shift, a
    pynput Key name (f13 to f19 are free on most keyboards; alt_r is right
    Option), or one character.
    """
    from pynput import keyboard

    if len(name) == 1:
        return keyboard.KeyCode.from_char(name)
    # Only the keys themselves: getattr would also find the methods of the enum.
    key = keyboard.Key.__members__.get(pynput_name(name))
    if key is None:
        raise UnknownKeyError(
            f"unknown key {name!r}. Use right_option, right_command, right_control, right_shift, "
            "f13 to f19, another pynput key name such as alt_r, or one character"
        )
    return key


class KeyListener:
    """Global key listener. Pushes ("down"|"up"|"esc"|"other", monotonic time) onto a queue.

    "other" says that some other key went down while ours was held, once per
    press. Which key it was is compared with ours and with Esc and then
    forgotten: it is never stored, queued or logged.

    On macOS the terminal running gazebox needs Accessibility and Input
    Monitoring permission, or no events arrive.
    """

    def __init__(self, key_name: str, events: "queue.SimpleQueue[tuple[str, float]]"):
        self._target = resolve_key(key_name)
        self._esc = None  # set in start(), where pynput is imported
        self._events = events
        self._listener = None
        self._held = False  # our key is down and no other key has been reported for this press

    def _on_press(self, key) -> None:
        now = time.monotonic()
        if key == self._target:
            self._held = True
            self._events.put(("down", now))
        elif self._esc is not None and key == self._esc:
            self._events.put(("esc", now))
        elif self._held:
            self._held = False
            self._events.put(("other", now))

    def _on_release(self, key) -> None:
        if key == self._target:
            self._held = False
            self._events.put(("up", time.monotonic()))

    def start(self) -> None:
        from pynput import keyboard

        self._esc = keyboard.Key.esc
        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
