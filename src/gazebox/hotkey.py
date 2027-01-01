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
without a keyboard. HotkeyListener feeds it, from pynput (KeyListener) or from
gazebox's own event tap (hotkey_quartz), as the hotkey_backend setting says.
"""

from __future__ import annotations

import enum
import logging
import math
import queue
import sys
import threading
import time

from gazebox import config

# Auto-repeat sends the key-downs of a held key closer together than this. A
# key-down after a longer silence is a new press.
REPEAT_GAP_S = 2.0
# How long start() gives pynput to say that it is ready, and then how long it
# gives the listener thread to end, which is all pynput does when macOS
# refuses the event tap.
START_WAIT_S = 1.0
SETTLE_S = 0.1
BACKENDS = config.HOTKEY_BACKENDS
# How to choose another listener, for messages about one that does not work.
BACKEND_SETTING = '--hotkey-backend, or hotkey_backend in the config file'
LISTENER_ENDED = (
    "gazebox no longer hears the hold key: its key listener has stopped.\n"
    "Quit gazebox and start it again."
)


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
        # box must not follow the eyes for ever. 0 means no limit.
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
            if self.max_hold > 0 and t - self.press_t >= self.max_hold:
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


# What is printed on those keys, for telling a person which one to press.
KEY_LABELS = {"alt_r": "right Option", "cmd_r": "right Command", "ctrl_r": "right Control", "shift_r": "right Shift"}


def key_label(name: str) -> str:
    """The key as a person knows it: "right Option" for alt_r or right_option, "F13" for f13, else the name as given."""
    plain = pynput_name(name)
    if plain in KEY_LABELS:
        return KEY_LABELS[plain]
    if len(plain) > 1 and plain[0] == "f" and plain[1:].isdigit():
        return plain.upper()
    return name


class UnknownKeyError(ValueError):
    """The hotkey setting names no key."""


class NoKeyListenerError(RuntimeError):
    """There is nothing on this machine to listen for a key with."""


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
    try:
        from pynput import keyboard
    except ImportError as e:
        # pynput loads a part of itself for each system, and refuses where it has none that works:
        # anywhere but macOS with no display to connect to, for one.
        raise NoKeyListenerError(f"the hold key cannot be listened for on this machine ({e})") from e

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


def input_monitoring_missing() -> str | None:
    """The message for a missing Input Monitoring permission; None when it is on, unreadable, or this is not macOS.

    The first line says what is wrong and the rest what to do. Reading this
    shows no prompt.
    """
    if sys.platform != "darwin":
        return None
    from gazebox import permissions

    if permissions.input_monitoring() not in (permissions.DENIED, permissions.NOT_ASKED):
        return None
    host = permissions.host_name()
    return (
        f"gazebox cannot see the hold key: Input Monitoring is off for {host}.\n"
        f"Turn it on in {permissions.settings_path('input_monitoring')} (`gazebox doctor --fix` opens the page), "
        f"then quit {host}, open it again and start gazebox."
    )


def secure_input_on() -> str | None:
    """The message for Secure Keyboard Entry being on; None when it is off, unreadable, or this is not macOS."""
    if sys.platform != "darwin":
        return None
    from gazebox import permissions

    if not permissions.secure_input():
        return None
    return (
        "Secure Keyboard Entry is on, and it blocks the hold key.\n"
        "Turn it off: in Terminal it is in the Terminal menu. A password field that has the keyboard "
        "switches it on as well, until you leave the field."
    )


def listening_blocked() -> str | None:
    """What macOS has in the way of hearing the hold key, as a message; None when nothing is."""
    return input_monitoring_missing() or secure_input_on()


def _still_listening(listener) -> bool:
    """Whether a pynput listener that was just started is in fact listening.

    When macOS refuses its event tap, pynput says nothing: the listener
    reports that it is ready and its thread ends. So this waits for "ready"
    (on a thread, since wait() has no time limit of its own), gives the
    listener a moment to end, and looks.
    """
    ready = threading.Thread(target=listener.wait, name="gazebox-key-ready", daemon=True)
    ready.start()
    ready.join(START_WAIT_S)
    deadline = time.monotonic() + SETTLE_S
    while listener.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)
    return bool(listener.is_alive())


class KeyListener:
    """Global key listener on pynput. Pushes ("down"|"up"|"esc"|"other", monotonic time) onto a queue.

    "other" says that some other key went down while ours was held, once per
    press. Which key it was is compared with ours and with Esc and then
    forgotten: it is never stored, queued or logged.

    On macOS the app gazebox is started from needs the Input Monitoring
    permission, or no events arrive.
    """

    def __init__(self, key_name: str, events: "queue.SimpleQueue[tuple[str, float]]"):
        self._target = resolve_key(key_name)
        self._esc = None  # set in start(), where pynput is imported
        self._events = events
        self._listener = None
        self._held = False  # our key is down and no other key has been reported for this press
        self.error: str | None = None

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

    def start(self) -> bool:
        """Start listening. False, with the reason in `.error`, when pynput is not listening afterwards."""
        self.error = None
        try:
            from pynput import keyboard

            # pynput warns that "this process is not trusted" whenever the
            # Accessibility permission is off. Listening needs Input
            # Monitoring and not that one, so the warning would send the
            # user to the wrong setting.
            logging.getLogger("pynput").setLevel(logging.ERROR)
            self._esc = keyboard.Key.esc
            listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
            listener.daemon = True
            listener.start()
        except Exception as e:
            self._listener = None
            self.error = f"The pynput key listener could not start ({e})."
            return False
        self._listener = listener
        if not _still_listening(listener):
            self.error = "The pynput key listener ended as soon as it started: macOS refused to let it listen."
            return False
        return True

    @property
    def alive(self) -> bool:
        """Whether the listener is still listening. A pynput listener that has ended cannot be started again."""
        return self._listener is not None and bool(self._listener.is_alive())

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()


class HotkeyListener:
    """The hold key, heard through the listener that `backend` names.

    "pynput" is KeyListener, "quartz" is hotkey_quartz.QuartzKeyListener, and
    "auto" is pynput with the Quartz listener as the one to fall back on when
    pynput does not start. It has their interface, start() and stop(), and
    adds what the app has to tell the user:

      problem   None, or why the key is not heard: no listener could start,
                the one that did has ended, or Input Monitoring is off. First
                line what, then what to do.
      warning   None, or that Secure Keyboard Entry is on. It stops key
                events from reaching listeners, though a listener cannot
                tell: it runs, and hears nothing.
      heard()   the app calls it when a key event has arrived, which settles
                whatever start() found in the way.

    With Input Monitoring off a listener is started all the same. On some
    systems one gets through on another permission, and refusing to try
    would break what works there; the first key event takes the problem back.

    A key that the chosen listener cannot read is refused here, with
    UnknownKeyError, before anything is started.
    """

    def __init__(self, key_name: str, events: "queue.SimpleQueue[tuple[str, float]]", backend: str = "pynput"):
        if backend not in BACKENDS:
            raise ValueError(f"hotkey backend must be one of {', '.join(BACKENDS)}; got {backend!r}")
        self.backend = backend
        self.active: str | None = None  # the listener in use once start() has succeeded
        self._listener = None
        self._error: str | None = None
        self._doubt: str | None = None
        self.warning: str | None = None
        self._candidates: list[tuple[str, object]] = []
        if backend in ("pynput", "auto"):
            self._candidates.append(("pynput", KeyListener(key_name, events)))
        if backend in ("quartz", "auto"):
            from gazebox import hotkey_quartz

            try:
                # Under the name pynput has for the key, so that both listeners take the same spellings.
                self._candidates.append(("quartz", hotkey_quartz.QuartzKeyListener(pynput_name(key_name), events)))
            except ValueError as e:
                # A key the tap cannot read. With "auto" pynput is then all there is.
                if backend == "quartz":
                    raise UnknownKeyError(str(e).rstrip(".")) from None

    def start(self) -> bool:
        """Start listening, from the main thread. False when no listener could; `problem` says why."""
        self._error = None
        self._listener, self.active = None, None
        # Read before any listener starts: what macOS says about listening
        # at all is the best explanation for one that then does not work.
        self._doubt = input_monitoring_missing()
        self.warning = None if self._doubt else secure_input_on()
        failures = []
        for name, listener in self._candidates:
            if listener.start():
                self._listener, self.active = listener, name
                return True
            failures.append(listener.error or f"the {name} listener did not start")
        self._error = self._doubt or (
            "gazebox cannot see the hold key: " + " ".join(failures) + f"\nTry another listener ({BACKEND_SETTING})."
        )
        return False

    def stop(self) -> None:
        """Stop listening. A listener that was stopped is not one that has ended: `problem` does not report it."""
        listener, self._listener, self.active = self._listener, None, None
        if listener is not None:
            listener.stop()

    def heard(self) -> None:
        """A key event arrived, so whatever start() found is not in the way."""
        self._doubt = self.warning = None

    @property
    def alive(self) -> bool:
        return self._listener is not None and bool(self._listener.alive)

    @property
    def problem(self) -> str | None:
        if self._error:
            return self._error
        if self._listener is not None and not self._listener.alive:
            return self._doubt or LISTENER_ENDED
        return self._doubt
