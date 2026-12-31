"""The Quartz key listener: decoding against events recorded on real macOS, and the tap's bookkeeping."""

import importlib.util
import queue
import re
import sys
import types
from pathlib import Path

import pytest

from gazebox import hotkey_quartz as hq
from gazebox.hotkey_quartz import FLAGS_CHANGED, KEY_DOWN, KEY_UP, TapState, decode, resolve_key

# What a listen-only session tap saw on GitHub's macOS 26.7.3 runner while a
# program posted right Option, then left Option, then Esc: (type, key code, flags).
# The macOS 15.8.3 runner recorded the same, plus the key-up of Esc.
RECORDED_MACOS_26 = [
    (12, 61, 0x20080000),
    (12, 61, 0x20000000),
    (12, 58, 0x20080000),
    (12, 58, 0x20000000),
    (10, 53, 0x20000000),
]
RECORDED_MACOS_15 = RECORDED_MACOS_26 + [(11, 53, 0x20000000)]

# A real keyboard also sets a device-side bit per key: 0x40 right Option, 0x20 left.
ALT = 0x00080000
IDLE = 0x100
R_DOWN = (FLAGS_CHANGED, 61, ALT | IDLE | 0x40)
R_UP = (FLAGS_CHANGED, 61, IDLE)
L_DOWN = (FLAGS_CHANGED, 58, ALT | IDLE | 0x20)
L_UP = (FLAGS_CHANGED, 58, IDLE)
BOTH = ALT | IDLE | 0x40 | 0x20
A_KEY = 0


def run(events, key="alt_r"):
    state = TapState(resolve_key(key))
    return [decode(*event, state) for event in events]


@pytest.mark.parametrize("recorded", [RECORDED_MACOS_26, RECORDED_MACOS_15])
def test_recorded_events(recorded):
    assert run(recorded)[:5] == [["down"], ["up"], [], [], ["esc"]]
    assert run(recorded)[5:] in ([], [[]])


def test_right_option_on_a_real_keyboard():
    assert run([R_DOWN, R_UP]) == [["down"], ["up"]]


def test_left_option_is_ignored():
    assert run([L_DOWN, L_UP]) == [[], []]
    # and typing with it held is not "another key during the hold"
    assert run([L_DOWN, (KEY_DOWN, A_KEY, ALT | IDLE | 0x20), (KEY_UP, A_KEY, ALT | IDLE | 0x20), L_UP]) == [[]] * 4


@pytest.mark.parametrize(
    "events, expected",
    [
        (
            [L_DOWN, (FLAGS_CHANGED, 61, BOTH), (FLAGS_CHANGED, 61, ALT | IDLE | 0x20), L_UP],
            [[], ["down"], ["up"], []],
        ),
        (
            [L_DOWN, (FLAGS_CHANGED, 61, BOTH), (FLAGS_CHANGED, 58, ALT | IDLE | 0x40), R_UP],
            [[], ["down"], [], ["up"]],
        ),
        (
            [R_DOWN, (FLAGS_CHANGED, 58, BOTH), (FLAGS_CHANGED, 61, ALT | IDLE | 0x20), L_UP],
            [["down"], [], ["up"], []],
        ),
        (
            [R_DOWN, (FLAGS_CHANGED, 58, BOTH), (FLAGS_CHANGED, 58, ALT | IDLE | 0x40), R_UP],
            [["down"], [], [], ["up"]],
        ),
    ],
)
def test_both_options_held_on_a_real_keyboard(events, expected):
    """Releasing right Option while left is still down leaves the Option flag set; it is still a release."""
    assert run(events) == expected


@pytest.mark.parametrize(
    "keycodes, expected",
    [
        ([58, 61, 61, 58], [[], ["down"], ["up"], []]),
        ([58, 61, 58, 61], [[], ["down"], [], ["up"]]),
        ([61, 58, 61, 58], [["down"], [], ["up"], []]),
        ([61, 58, 58, 61], [["down"], [], [], ["up"]]),
    ],
)
def test_both_options_held_with_posted_events(keycodes, expected):
    """Posted events carry no side bits, as in the recording: the flag stays set until the last key is up."""
    flags = [0x20080000, 0x20080000, 0x20080000, 0x20000000]
    assert run([(FLAGS_CHANGED, code, f) for code, f in zip(keycodes, flags, strict=True)]) == expected


def test_esc_with_and_without_the_hold():
    esc_down, esc_up = (KEY_DOWN, 53, IDLE), (KEY_UP, 53, IDLE)
    assert run([esc_down, esc_up]) == [["esc"], []]
    held = ALT | IDLE | 0x40
    assert run([R_DOWN, (KEY_DOWN, 53, held), (KEY_UP, 53, held), R_UP]) == [["down"], ["esc"], [], ["up"]]


def test_another_key_during_the_hold_is_reported_without_saying_which():
    held = ALT | IDLE | 0x40
    events = [(KEY_DOWN, A_KEY, IDLE), R_DOWN, (KEY_DOWN, A_KEY, held), (KEY_UP, A_KEY, held), R_UP, (KEY_DOWN, 11, IDLE)]
    assert run(events) == [[], ["down"], ["other"], [], ["up"], []]


def test_other_modifiers_during_the_hold_are_not_other_keys():
    shift_and_alt = ALT | 0x20000 | IDLE | 0x40 | 0x02
    assert run([R_DOWN, (FLAGS_CHANGED, 56, shift_and_alt), (FLAGS_CHANGED, 56, ALT | IDLE | 0x40), R_UP]) == [
        ["down"],
        [],
        [],
        ["up"],
    ]


def test_a_missed_release_calls_the_hold_off():
    # The Option flag is gone on a later event, so the key came up unseen.
    assert run([R_DOWN, (KEY_DOWN, A_KEY, IDLE), (KEY_DOWN, A_KEY, IDLE)]) == [["down"], ["other", "up"], []]
    assert run([R_DOWN, (FLAGS_CHANGED, 56, 0x20000 | IDLE | 0x02)]) == [["down"], ["other", "up"]]
    assert run([R_DOWN, (KEY_DOWN, 53, IDLE)]) == [["down"], ["other", "up", "esc"]]


def test_a_second_press_without_a_release_starts_the_hold_again():
    assert run([R_DOWN, R_DOWN, R_UP]) == [["down"], ["other", "up", "down"], ["up"]]


def test_events_that_are_not_keys_mean_nothing():
    mouse_moved, tap_disabled = 5, hq.TAP_DISABLED_BY_TIMEOUT
    assert run([R_DOWN, (mouse_moved, 0, 0), (tap_disabled, 0, 0), R_UP]) == [["down"], [], [], ["up"]]


@pytest.mark.parametrize(
    "name, right, left, mask, side, left_side",
    [
        ("cmd_r", 54, 55, 0x00100000, 0x10, 0x08),
        ("ctrl_r", 62, 59, 0x00040000, 0x2000, 0x01),
        ("shift_r", 60, 56, 0x00020000, 0x04, 0x02),
    ],
)
def test_other_right_side_modifiers(name, right, left, mask, side, left_side):
    events = [
        (FLAGS_CHANGED, left, mask | IDLE | left_side),
        (FLAGS_CHANGED, right, mask | IDLE | left_side | side),
        (FLAGS_CHANGED, right, mask | IDLE | left_side),
        (FLAGS_CHANGED, left, IDLE),
        (FLAGS_CHANGED, right, mask | IDLE | side),
        (FLAGS_CHANGED, right, IDLE),
    ]
    assert run(events, name) == [[], ["down"], ["up"], [], ["down"], ["up"]]
    # the right Option key is a different key
    assert run([R_DOWN, R_UP], name) == [[], []]


def test_function_key():
    f13 = 105
    events = [
        (KEY_DOWN, f13, IDLE),
        (KEY_DOWN, f13, IDLE),  # auto-repeat
        (KEY_DOWN, A_KEY, IDLE),
        (FLAGS_CHANGED, 61, ALT | IDLE | 0x40),
        (KEY_DOWN, 53, IDLE),
        (KEY_UP, f13, IDLE),
        (KEY_UP, f13, IDLE),
        (KEY_DOWN, A_KEY, IDLE),
    ]
    assert run(events, "f13") == [["down"], [], ["other"], [], ["esc"], ["up"], [], []]


def test_names():
    assert resolve_key("alt_r").keycode == 61
    for alias in ("right_option", "alt_gr", "ALT_R", " Right_Option "):
        assert resolve_key(alias) == resolve_key("alt_r")
    assert resolve_key("right_command") == resolve_key("cmd_r")
    assert resolve_key("right_control") == resolve_key("ctrl_r")
    assert resolve_key("right_shift") == resolve_key("shift_r")
    assert [resolve_key(f"f{n}").mask for n in range(1, 21)] == [0] * 20
    assert hq.supports("right_option") and hq.supports("f19")


@pytest.mark.parametrize("name", ["a", "alt", "alt_l", "cmd", "shift", "space", "esc", "f21", "media_play_pause", ""])
def test_unsupported_names_say_what_to_use(name):
    assert not hq.supports(name)
    with pytest.raises(ValueError, match="right_option.*pynput listener"):
        resolve_key(name)
    with pytest.raises(ValueError):
        hq.QuartzKeyListener(name, queue.SimpleQueue())


def test_key_codes_match_pynput():
    """The same names must mean the same keys in both listeners. Read pynput's table as text: it only imports on a Mac."""
    spec = importlib.util.find_spec("pynput")
    if spec is None or not spec.origin:
        pytest.skip("pynput is not installed")
    source = Path(spec.origin).parent / "keyboard" / "_darwin.py"
    table = dict(re.findall(r"^\s+(\w+) = KeyCode\.from_vk\((0x[0-9A-Fa-f]+)", source.read_text(), re.M))
    names = ["alt_r", "alt_gr", "cmd_r", "ctrl_r", "shift_r"] + [f"f{n}" for n in range(1, 21)]
    assert {n: resolve_key(n).keycode for n in names} == {n: int(table[n], 16) for n in names}
    assert int(table["esc"], 16) == hq.ESC_KEYCODE


def test_resync_only_repairs_a_missed_release():
    state = TapState(resolve_key("alt_r"), down=True)
    assert hq.resync(True, state) == [] and state.down
    assert hq.resync(False, state) == ["other", "up"] and not state.down
    assert hq.resync(False, state) == []
    assert hq.resync(True, state) == [] and not state.down


# ---- the listener, against a stand-in for Quartz -------------------------


class FakeQuartz(types.ModuleType):
    kCGSessionEventTap = 1
    kCGHeadInsertEventTap = 0
    kCGEventTapOptionListenOnly = 1
    kCGEventKeyDown = 10
    kCGEventKeyUp = 11
    kCGEventFlagsChanged = 12
    kCGKeyboardEventKeycode = 9
    kCFRunLoopCommonModes = "common-modes"
    kCGEventSourceStateCombinedSessionState = 0

    def __init__(self, refuse=False):
        super().__init__("Quartz")
        self.refuse = refuse
        self.log = []
        self.key_down = False
        self.callback = None

    def CGEventMaskBit(self, event_type):
        return 1 << event_type

    def CGEventTapCreate(self, tap, place, options, mask, callback, refcon):
        self.log.append(("create", tap, place, options, mask))
        self.callback = callback
        return None if self.refuse else "tap"

    def CFMachPortCreateRunLoopSource(self, allocator, port, order):
        return f"source-of-{port}"

    def CFRunLoopGetMain(self):
        return "main-loop"

    def CFRunLoopAddSource(self, loop, source, mode):
        self.log.append(("add", loop, source, mode))

    def CFRunLoopRemoveSource(self, loop, source, mode):
        self.log.append(("remove", loop, source, mode))

    def CGEventTapEnable(self, tap, on):
        self.log.append(("enable", tap, on))

    def CFMachPortInvalidate(self, port):
        self.log.append(("invalidate", port))

    def CGEventGetIntegerValueField(self, event, field):
        assert field == self.kCGKeyboardEventKeycode
        return event["keycode"]

    def CGEventGetFlags(self, event):
        return event["flags"]

    def CGEventSourceKeyState(self, source_state, keycode):
        self.log.append(("key-state", source_state, keycode))
        return self.key_down

    def send(self, event_type, keycode=0, flags=0):
        event = {"keycode": keycode, "flags": flags}
        assert self.callback(None, event_type, event, None) is event


@pytest.fixture
def quartz(monkeypatch):
    fake = FakeQuartz()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "Quartz", fake)
    return fake


def drain(events):
    out = []
    while not events.empty():
        out.append(events.get())
    return out


def test_listener_does_not_start_off_macos(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    listener = hq.QuartzKeyListener("alt_r", queue.SimpleQueue())
    assert listener.start() is False
    assert "macOS" in listener.error
    listener.stop()  # nothing to undo, and no error


def test_listener_without_pyobjc(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "Quartz", None)
    listener = hq.QuartzKeyListener("alt_r", queue.SimpleQueue())
    assert listener.start() is False
    assert "pynput listener" in listener.error


def test_listener_installs_a_listen_only_tap_on_the_main_run_loop(quartz):
    listener = hq.QuartzKeyListener("alt_r", queue.SimpleQueue())
    assert listener.start() is True
    assert listener.error is None
    keys_and_flags = (1 << 10) | (1 << 11) | (1 << 12)
    assert quartz.log == [
        ("create", quartz.kCGSessionEventTap, quartz.kCGHeadInsertEventTap, quartz.kCGEventTapOptionListenOnly, keys_and_flags),
        ("add", "main-loop", "source-of-tap", "common-modes"),
        ("enable", "tap", True),
    ]
    assert listener.start() is True  # already running: no second tap
    assert len(quartz.log) == 3


def test_listener_queues_decoded_events_with_monotonic_times(quartz, monkeypatch):
    clock = iter([10.0, 10.5, 11.0, 11.5, 12.0])
    monkeypatch.setattr(hq, "time", types.SimpleNamespace(monotonic=lambda: next(clock)))
    events = queue.SimpleQueue()
    listener = hq.QuartzKeyListener("right_option", events)
    listener.start()
    for event in RECORDED_MACOS_26:
        quartz.send(*event)
    assert drain(events) == [("down", 10.0), ("up", 10.5), ("esc", 12.0)]


def test_refused_tap_names_the_permission_and_the_app(quartz, monkeypatch):
    from gazebox import permissions

    quartz.refuse = True
    monkeypatch.setattr(permissions, "host_app", lambda: {"name": "iTerm", "bundle_id": None, "pid": 1})
    listener = hq.QuartzKeyListener("alt_r", queue.SimpleQueue())
    assert listener.start() is False
    assert "Input Monitoring for iTerm" in listener.error
    assert "start gazebox again" in listener.error
    monkeypatch.setattr(permissions, "host_app", lambda: {"name": None, "bundle_id": None, "pid": None})
    assert listener.start() is False
    assert "Input Monitoring for your terminal app" in listener.error


@pytest.mark.parametrize("disabled", [hq.TAP_DISABLED_BY_TIMEOUT, hq.TAP_DISABLED_BY_USER_INPUT, -2])
def test_a_disabled_tap_is_switched_back_on(quartz, disabled):
    events = queue.SimpleQueue()
    listener = hq.QuartzKeyListener("alt_r", events)
    listener.start()
    quartz.send(*R_DOWN)
    assert [kind for kind, _ in drain(events)] == ["down"]
    quartz.log.clear()

    quartz.key_down = True  # still held when the tap comes back
    quartz.send(disabled)
    assert quartz.log == [("enable", "tap", True), ("key-state", 0, 61)]
    assert drain(events) == []

    quartz.key_down = False  # released while the tap was off
    quartz.send(disabled)
    assert [kind for kind, _ in drain(events)] == ["other", "up"]
    assert listener.interruptions == 2
    quartz.send(*R_DOWN)
    assert [kind for kind, _ in drain(events)] == ["down"]


def test_a_failing_key_state_query_calls_the_hold_off(quartz):
    events = queue.SimpleQueue()
    listener = hq.QuartzKeyListener("alt_r", events)
    listener.start()
    quartz.send(*R_DOWN)

    def broken(source_state, keycode):
        raise RuntimeError("no such call")

    quartz.CGEventSourceKeyState = broken
    quartz.send(hq.TAP_DISABLED_BY_TIMEOUT)
    assert [kind for kind, _ in drain(events)] == ["down", "other", "up"]


def test_the_callback_never_raises_and_always_returns_the_event(quartz):
    events = queue.SimpleQueue()
    listener = hq.QuartzKeyListener("alt_r", events)
    listener.start()
    broken = object()  # not something the stand-in can read a key code from
    assert quartz.callback(None, KEY_DOWN, broken, None) is broken
    quartz.send(*R_DOWN)
    assert [kind for kind, _ in drain(events)] == ["down"]


def test_stop_removes_the_tap_and_ends_the_events(quartz):
    events = queue.SimpleQueue()
    listener = hq.QuartzKeyListener("alt_r", events)
    listener.start()
    quartz.send(*R_DOWN)
    drain(events)
    quartz.log.clear()
    listener.stop()
    assert quartz.log == [
        ("enable", "tap", False),
        ("remove", "main-loop", "source-of-tap", "common-modes"),
        ("invalidate", "tap"),
    ]
    quartz.send(*R_UP)  # a late callback after stop
    assert drain(events) == []
    listener.stop()
    assert len(quartz.log) == 3

    # A later start begins with the key up, whatever was held at stop.
    assert listener.start() is True
    quartz.send(*R_DOWN)
    assert [kind for kind, _ in drain(events)] == ["down"]


def test_a_failure_while_installing_the_tap_is_reported_not_raised(quartz):
    def explode(loop, source, mode):
        raise RuntimeError("no run loop")

    quartz.CFRunLoopAddSource = explode
    listener = hq.QuartzKeyListener("alt_r", queue.SimpleQueue())
    assert listener.start() is False
    assert "no run loop" in listener.error
    assert ("invalidate", "tap") in quartz.log


def test_every_message_that_points_at_the_pynput_listener_names_the_setting_that_selects_it(quartz, monkeypatch):
    """ "Use the pynput listener" is no help to someone who does not know there is a setting for it."""
    setting = '--hotkey-backend pynput, or hotkey_backend = "pynput" in the config file'
    assert hq.USE_PYNPUT == setting
    with pytest.raises(ValueError) as refused:
        resolve_key("a")
    assert setting in str(refused.value)

    def explode(loop, source, mode):
        raise RuntimeError("no run loop")

    quartz.CFRunLoopAddSource = explode
    listener = hq.QuartzKeyListener("alt_r", queue.SimpleQueue())
    assert listener.start() is False and setting in listener.error
    monkeypatch.setitem(sys.modules, "Quartz", None)
    assert listener.start() is False and setting in listener.error
    monkeypatch.setattr(sys, "platform", "linux")
    assert listener.start() is False and setting in listener.error
    # The flag and the key exist under these names.
    from gazebox import cli, config

    assert "hotkey_backend" in {key.name for key in config.CONFIG_KEYS} and "pynput" in config.HOTKEY_BACKENDS
    assert cli.FLAGS["hotkey_backend"] == "--hotkey-backend"


def test_a_refused_tap_names_the_page_in_system_settings(quartz, monkeypatch):
    from gazebox import permissions

    quartz.refuse = True
    monkeypatch.setattr(permissions, "host_app", lambda: {"name": "iTerm", "bundle_id": None, "pid": 1})
    listener = hq.QuartzKeyListener("alt_r", queue.SimpleQueue())
    assert listener.start() is False
    assert "System Settings > Privacy & Security > Input Monitoring" in listener.error
    assert "quit and reopen iTerm" in listener.error


def test_alive_says_whether_the_tap_is_installed(quartz, monkeypatch):
    from gazebox import permissions

    monkeypatch.setattr(permissions, "host_app", lambda: {"name": "iTerm", "bundle_id": None, "pid": 1})
    listener = hq.QuartzKeyListener("alt_r", queue.SimpleQueue())
    assert listener.alive is False
    listener.start()
    assert listener.alive is True
    listener.stop()
    assert listener.alive is False
    quartz.refuse = True
    listener.start()
    assert listener.alive is False
