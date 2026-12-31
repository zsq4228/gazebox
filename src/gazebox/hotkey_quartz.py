"""The hold key, read with gazebox's own listen-only event tap (macOS).

`QuartzKeyListener` has the interface of `gazebox.hotkey.KeyListener` and puts
the same ("down" | "up" | "esc" | "other", time.monotonic()) tuples on the
queue. What it does differently from the pynput listener:

  - The tap is serviced by the main run loop, which Qt already runs, so there
    is no listener thread and no keyboard-layout call made from one.
  - `start()` returns False and sets `.error` when macOS refuses the tap
    (Input Monitoring is off). A refused pynput listener just ends.
  - macOS switches a tap off when the app is slow to answer. This one is
    switched back on, and then checks whether the key came up in the meantime.
  - A right-side modifier is told from the left one on release as well as on
    press, so holding both Option keys does not leave the hold stuck.

Keys it can read: right_option (alt_r), right_command (cmd_r), right_control
(ctrl_r), right_shift (shift_r) and f1 to f20. It does not read letters and
other characters (their key codes depend on the keyboard layout), left-side
modifiers, or media keys; `supports()` tells, and those need the pynput
listener. F1 to F12 only arrive when the keyboard sends them as function keys
and not as brightness or volume keys.

Turning tap events into "down", "up", "esc" and "other" is `decode()`, which
takes plain numbers and so is tested without a Mac. No key code is stored or
logged: "other" says only that some other key went down during the hold.
"""

from __future__ import annotations

import queue
import sys
import time
from dataclasses import dataclass

# CGEventType values (CGEventTypes.h), spelled out so decode() needs no Quartz.
KEY_DOWN = 10
KEY_UP = 11
FLAGS_CHANGED = 12
TAP_DISABLED_BY_TIMEOUT = 0xFFFFFFFE
TAP_DISABLED_BY_USER_INPUT = 0xFFFFFFFF

ESC_KEYCODE = 53

# The setting that selects the pynput listener, for messages that send the user to it.
USE_PYNPUT = '--hotkey-backend pynput, or hotkey_backend = "pynput" in the config file'

# name: (key code, CGEventFlags mask shared by both sides, this key's
# device-side bit, the left key's device-side bit). The side bits are the
# NX_DEVICE...KEYMASK values in IOLLEvent.h.
_MODIFIERS = {
    "alt_r": (61, 0x00080000, 0x40, 0x20),
    "cmd_r": (54, 0x00100000, 0x10, 0x08),
    "ctrl_r": (62, 0x00040000, 0x2000, 0x01),
    "shift_r": (60, 0x00020000, 0x04, 0x02),
}
_ALIASES = {
    "alt_gr": "alt_r",  # the same physical key on a Mac keyboard
    "right_option": "alt_r",
    "right_command": "cmd_r",
    "right_control": "ctrl_r",
    "right_shift": "shift_r",
}
# Virtual key codes; these do not depend on the keyboard layout.
_FUNCTION_KEYS = {
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98,
    "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111, "f13": 105, "f14": 107,
    "f15": 113, "f16": 106, "f17": 64, "f18": 79, "f19": 80, "f20": 90,
}  # fmt: skip


@dataclass(frozen=True)
class KeySpec:
    name: str
    keycode: int
    mask: int = 0  # 0 for a key that is not a modifier
    side_bit: int = 0
    other_side_bit: int = 0


@dataclass
class TapState:
    """What decode() remembers between events: which key to watch and whether it is down."""

    key: KeySpec
    down: bool = False


def resolve_key(name: str) -> KeySpec:
    """The key for a pynput-style or friendly name. ValueError for a key the tap cannot read."""
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    if key in _MODIFIERS:
        return KeySpec(key, *_MODIFIERS[key])
    if key in _FUNCTION_KEYS:
        return KeySpec(key, _FUNCTION_KEYS[key])
    raise ValueError(
        f"{name!r} cannot be the hold key with gazebox's own key listener. "
        "Use right_option, right_command, right_control, right_shift or f1 to f20; "
        f"letters, left-side modifiers and media keys need the pynput listener ({USE_PYNPUT})."
    )


def supports(name: str) -> bool:
    """Whether this listener can watch the named key."""
    try:
        resolve_key(name)
    except ValueError:
        return False
    return True


def _modifier_pressed(key: KeySpec, flags: int, was_down: bool) -> bool:
    """Whether a flags-changed event for the watched modifier is its press."""
    if not flags & key.mask:
        return False  # neither side is down
    if flags & key.side_bit:
        return True
    if flags & key.other_side_bit:
        return False  # the flag is still set only because the left key is held
    # No side bits at all: an event posted by a program, which says nothing more
    # than "this key changed".
    return not was_down


def decode(event_type: int, keycode: int, flags: int, state: TapState) -> list[str]:
    """What one tap event means for the hold key. Updates `state.down`.

    Returns any of "down", "up", "esc" and "other" (another key was pressed
    while the hold key was down), in the order to queue them. A release that
    was never seen comes out as "other" followed by "up": by then nobody knows
    when the key came up, so the hold is called off, not finished.
    """
    if event_type not in (KEY_DOWN, KEY_UP, FLAGS_CHANGED):
        return []
    key = state.key
    own_change = bool(key.mask) and event_type == FLAGS_CHANGED and keycode == key.keycode
    out: list[str] = []

    if key.mask and state.down and not own_change and not flags & key.mask:
        # Some other event shows the modifier's flag gone.
        state.down = False
        out += ["other", "up"]

    if own_change:
        pressed = _modifier_pressed(key, flags, state.down)
        if pressed and state.down:
            out += ["other", "up", "down"]  # pressed again with no release in between
        elif pressed:
            state.down = True
            out.append("down")
        elif state.down:
            state.down = False
            out.append("up")
    elif event_type == KEY_DOWN:
        if not key.mask and keycode == key.keycode:
            if not state.down:  # a held key repeats its key-down
                state.down = True
                out.append("down")
        elif keycode == ESC_KEYCODE:
            out.append("esc")
        elif state.down:
            out.append("other")
    elif event_type == KEY_UP and not key.mask and keycode == key.keycode and state.down:
        state.down = False
        out.append("up")
    return out


def resync(key_is_down: bool, state: TapState) -> list[str]:
    """Catch up after the tap was off for a moment, given whether the key is down now.

    Only a missed release is repaired. A missed press is left alone: the user
    presses again, which costs less than a hold that starts by mistake.
    """
    if state.down and not key_is_down:
        state.down = False
        return ["other", "up"]
    return []


def _refused_message() -> str:
    from gazebox import permissions

    host = permissions.host_name()
    return (
        f"gazebox cannot see the hold key: macOS refused the key listener. Turn on Input Monitoring for {host} "
        f"in {permissions.settings_path('input_monitoring')}, then start gazebox again. "
        f"If the key still does nothing, quit and reopen {host} first."
    )


class QuartzKeyListener:
    """Global key listener on a listen-only event tap. Call start() from the main thread."""

    def __init__(self, key_name: str, events: "queue.SimpleQueue[tuple[str, float]]"):
        self._state = TapState(resolve_key(key_name))
        self._events = events
        self._quartz = None
        self._tap = None
        self._source = None
        # The tap calls this for as long as it exists, so keep the one object.
        self._callback = self._on_event
        self.error: str | None = None
        # How often macOS switched the tap off and it was switched back on. More
        # than a handful means the main thread is being held up for too long.
        self.interruptions = 0

    def start(self) -> bool:
        """Install the tap. False, with the reason in `.error`, when that is not possible."""
        if self._tap is not None:
            return True
        self.error = None
        if sys.platform != "darwin":
            self.error = f"gazebox's own key listener only works on macOS. Use the pynput listener ({USE_PYNPUT})."
            return False
        try:
            import Quartz
        except Exception as e:
            self.error = (
                f"gazebox's own key listener could not load ({e}). Use the pynput listener ({USE_PYNPUT})."
            )
            return False
        self._quartz = Quartz
        try:
            mask = (
                Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged)
                | Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown)
                | Quartz.CGEventMaskBit(Quartz.kCGEventKeyUp)
            )
            tap = Quartz.CGEventTapCreate(
                Quartz.kCGSessionEventTap,
                Quartz.kCGHeadInsertEventTap,
                Quartz.kCGEventTapOptionListenOnly,
                mask,
                self._callback,
                None,
            )
            if tap is None:
                self.error = _refused_message()
                return False
            self._state.down = False
            self._tap = tap
            # On the main run loop, in the common modes, so Qt's event loop
            # services it, also while a menu is open.
            self._source = Quartz.CFMachPortCreateRunLoopSource(None, tap, 0)
            Quartz.CFRunLoopAddSource(Quartz.CFRunLoopGetMain(), self._source, Quartz.kCFRunLoopCommonModes)
            Quartz.CGEventTapEnable(tap, True)
        except Exception as e:
            self.stop()
            self.error = (
                f"gazebox's own key listener could not start ({e}). Use the pynput listener ({USE_PYNPUT})."
            )
            return False
        return True

    @property
    def alive(self) -> bool:
        """Whether the tap is installed."""
        return self._tap is not None

    def stop(self) -> None:
        tap, source, quartz = self._tap, self._source, self._quartz
        self._tap = self._source = None
        self._state.down = False
        if tap is None:
            return
        steps = [lambda: quartz.CGEventTapEnable(tap, False)]
        if source is not None:
            steps.append(
                lambda: quartz.CFRunLoopRemoveSource(quartz.CFRunLoopGetMain(), source, quartz.kCFRunLoopCommonModes)
            )
        steps.append(lambda: quartz.CFMachPortInvalidate(tap))
        for step in steps:
            try:
                step()
            except Exception:
                pass

    def _key_is_down(self) -> bool:
        """Whether the hold key is down right now, asked of the system and not remembered."""
        quartz = self._quartz
        try:
            return bool(
                quartz.CGEventSourceKeyState(quartz.kCGEventSourceStateCombinedSessionState, self._state.key.keycode)
            )
        except Exception:
            return False

    def _on_event(self, proxy, event_type, event, refcon):
        # Runs inside the run loop for every key press on the system: it must
        # be quick, must not raise, and always hands the event back.
        try:
            tap, quartz = self._tap, self._quartz
            if tap is None:
                return event
            now = time.monotonic()
            event_type = int(event_type) & 0xFFFFFFFF
            if event_type in (TAP_DISABLED_BY_TIMEOUT, TAP_DISABLED_BY_USER_INPUT):
                self.interruptions += 1
                quartz.CGEventTapEnable(tap, True)
                kinds = resync(self._key_is_down(), self._state)
            else:
                keycode = int(quartz.CGEventGetIntegerValueField(event, quartz.kCGKeyboardEventKeycode))
                kinds = decode(event_type, keycode, int(quartz.CGEventGetFlags(event)), self._state)
            for kind in kinds:
                self._events.put((kind, now))
        except Exception:
            pass
        return event
