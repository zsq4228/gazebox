import queue
import sys
import threading
import time
import types

import pytest

from conftest import pynput_mac_key_names
from gazebox import config, hotkey
from gazebox.hotkey import Action, HoldTapMachine, KeyListener, State


def machine():
    return HoldTapMachine(min_hold=0.2, review_timeout=2.0, max_hold=15.0)


def test_hold_selects():
    m = machine()
    assert m.key_down(0.0) == []
    assert m.tick(0.1) == []
    assert m.tick(0.25) == [Action.SELECT_START]
    assert m.selecting
    assert m.key_down(0.3) == []  # auto-repeat ignored
    assert m.key_up(1.0) == [Action.SELECT_END]
    assert m.state is State.IDLE


def test_press_time_is_the_first_key_down_of_the_hold():
    m = machine()
    m.key_down(5.0)
    m.tick(5.3)
    m.key_down(5.5)  # auto-repeat
    assert m.press_t == 5.0
    m.key_up(6.0)
    assert m.press_t == 5.0  # still there when the release is handled


def test_quick_tap_when_idle_dismisses_the_marker():
    m = machine()
    m.key_down(0.0)
    assert m.key_up(0.1) == [Action.DISMISS]
    assert m.state is State.IDLE


def test_review_tap_takes_the_next_candidate_and_the_review_ends_quietly():
    m = machine()
    m.enter_review(10.0)
    m.key_down(11.0)
    assert m.key_up(11.1) == [Action.NEXT]
    assert m.tick(12.9) == []  # deadline was pushed to 13.1
    assert m.tick(13.2) == [Action.REVIEW_END]  # nothing is confirmed here: it was taken on the tap
    assert m.state is State.IDLE
    assert m.tick(20.0) == []


def test_long_hold_during_review_starts_a_new_selection():
    m = machine()
    m.enter_review(0.0)
    m.key_down(0.5)
    assert m.tick(0.8) == [Action.SELECT_START]
    assert m.key_up(1.5) == [Action.SELECT_END]


def test_escape_cancels():
    m = machine()
    assert m.escape(0.0) == []
    m.enter_review(0.0)
    assert m.escape(0.5) == [Action.CANCEL]
    assert m.state is State.IDLE
    assert m.tick(5.0) == []


# ---- hold-key safety ---------------------------------------------------------


def test_a_key_up_that_never_arrives_does_not_leave_the_box_up_for_ever():
    m = machine()
    m.key_down(0.0)
    assert m.tick(0.25) == [Action.SELECT_START]
    assert m.tick(14.9) == [] and m.selecting
    assert m.tick(15.0) == [Action.CANCEL]
    assert m.state is State.IDLE and not m.selecting
    assert m.tick(16.0) == []

    # The next press, whenever it comes, is a normal hold again.
    m.key_down(40.0)
    assert m.tick(40.3) == [Action.SELECT_START]
    assert m.key_up(41.0) == [Action.SELECT_END]


def test_a_limit_of_zero_is_no_limit():
    m = HoldTapMachine(min_hold=0.2, review_timeout=2.0, max_hold=0.0)
    m.key_down(0.0)
    assert m.tick(0.25) == [Action.SELECT_START]
    assert m.tick(3600.0) == [] and m.selecting
    assert m.key_up(3600.1) == [Action.SELECT_END]


def test_a_key_up_that_arrives_after_the_hold_was_dropped_does_nothing():
    m = machine()
    m.key_down(0.0)
    m.tick(0.25)
    assert m.tick(15.0) == [Action.CANCEL]
    assert m.key_up(17.0) == []  # not a release (no capture) and not a tap (the marker stays)
    assert m.state is State.IDLE


def test_auto_repeat_does_not_keep_a_stuck_hold_alive():
    m = machine()
    m.key_down(0.0)
    m.tick(0.25)
    t = 0.5
    while t < 14.9:  # a key that repeats while it is down
        assert m.key_down(t) == []
        t += 0.1
    assert m.tick(15.0) == [Action.CANCEL]  # counted from the first key-down, not the last
    # The key is still physically down and still repeating: no new hold starts.
    for t in (15.1, 15.2, 16.0, 17.5):
        assert m.key_down(t) == []
        assert m.tick(t + 0.05) == []
    assert m.key_up(18.0) == []
    # After the real release, a new press works.
    m.key_down(18.5)
    assert m.tick(18.8) == [Action.SELECT_START]


def test_a_second_key_down_while_holding_changes_nothing():
    # pynput reports the release of right Option as a press while left Option is
    # down. The machine cannot tell that from auto-repeat, so the hold goes on,
    # bounded by max_hold.
    m = machine()
    m.key_down(0.0)
    assert m.tick(0.25) == [Action.SELECT_START]
    assert m.key_down(0.6) == []
    assert m.selecting and m.press_t == 0.0
    assert m.tick(0.7) == []  # no second SELECT_START
    assert m.key_up(1.0) == [Action.SELECT_END]


def test_another_key_during_a_hold_cancels_it():
    # Right Option held, box on screen, then a letter: the user is typing an
    # accented character after all.
    m = machine()
    m.key_down(0.0)
    assert m.tick(0.25) == [Action.SELECT_START]
    assert m.other_key(0.4) == [Action.CANCEL]
    assert m.state is State.IDLE and not m.selecting
    assert m.tick(0.5) == []
    assert m.key_up(0.6) == []  # the release of a cancelled hold captures nothing


def test_a_quick_chord_is_typing_not_a_tap():
    # Option+E typed fast: the letter arrives before the hold has become a
    # selection. Nothing happened, so there is nothing to cancel, and the
    # release must not count as a tap (which would dismiss the marker).
    m = machine()
    m.key_down(0.0)
    assert m.other_key(0.05) == []
    assert m.tick(0.3) == []  # and it never turns into a selection
    assert m.key_up(0.35) == []
    assert m.state is State.IDLE

    # During a review the same chord must not take the next candidate.
    m.enter_review(10.0)
    m.key_down(10.5)
    assert m.other_key(10.55) == []
    assert m.state is State.REVIEW
    assert m.key_up(10.6) == []
    assert m.tick(12.1) == [Action.REVIEW_END]  # the review's own clock was not touched


def test_another_key_with_our_key_up_is_none_of_our_business():
    m = machine()
    assert m.other_key(1.0) == []
    m.enter_review(2.0)
    assert m.other_key(2.5) == []
    assert m.state is State.REVIEW


def test_after_a_chord_the_next_press_is_a_normal_hold():
    m = machine()
    m.key_down(0.0)
    m.tick(0.25)
    m.other_key(0.4)
    m.key_up(0.6)
    m.key_down(1.0)  # soon after, but the key did come up in between
    assert m.tick(1.25) == [Action.SELECT_START]
    assert m.key_up(2.0) == [Action.SELECT_END]


def test_escape_during_a_hold_cancels_and_the_release_does_nothing():
    m = machine()
    m.key_down(0.0)
    m.tick(0.25)
    assert m.escape(0.5) == [Action.CANCEL]
    assert m.key_down(0.6) == []  # auto-repeat of the key that is still down
    assert m.tick(1.0) == []
    assert m.key_up(1.2) == []


def test_a_lost_release_after_a_dropped_hold_costs_no_press():
    m = machine()
    m.key_down(0.0)
    m.tick(0.25)
    m.other_key(0.4)  # dropped, and then the key-up goes missing
    m.key_down(30.0)  # long after any auto-repeat: a new press
    assert m.tick(30.3) == [Action.SELECT_START]


# ---- the listener -------------------------------------------------------------


def listener(monkeypatch):
    monkeypatch.setattr(hotkey, "resolve_key", lambda name: "OUR-KEY")
    events = queue.SimpleQueue()
    k = KeyListener("alt_r", events)
    k._esc = "ESC"  # start() sets this from pynput, which needs a display
    return k, events


def drain(events):
    out = []
    while not events.empty():
        out.append(events.get())
    return out


def test_listener_reports_another_key_only_while_ours_is_down(monkeypatch):
    k, events = listener(monkeypatch)
    k._on_press("a")  # typing with our key up: not reported at all
    k._on_release("a")
    assert drain(events) == []

    k._on_press("OUR-KEY")
    k._on_press("e")
    k._on_press("x")  # one report per press is enough
    k._on_release("e")
    k._on_release("OUR-KEY")
    k._on_press("b")
    assert [kind for kind, _ in drain(events)] == ["down", "other", "up"]


def test_listener_never_passes_on_which_key_it_was(monkeypatch):
    k, events = listener(monkeypatch)
    k._on_press("OUR-KEY")
    k._on_press("secret-letter")
    k._on_press("ESC")
    k._on_release("OUR-KEY")
    got = drain(events)
    assert [kind for kind, _ in got] == ["down", "other", "esc", "up"]
    assert all(len(e) == 2 and isinstance(e[1], float) for e in got)
    assert "secret-letter" not in repr(got) and "secret-letter" not in repr(vars(k))


def test_listener_reports_escape_whether_or_not_our_key_is_down(monkeypatch):
    k, events = listener(monkeypatch)
    k._on_press("ESC")
    k._on_press("OUR-KEY")
    k._on_press("ESC")
    assert [kind for kind, _ in drain(events)] == ["esc", "down", "esc"]


# ---- double tap ---------------------------------------------------------------


def double_tap_machine():
    return HoldTapMachine(min_hold=0.2, review_timeout=2.0, max_hold=15.0, double_tap=0.45)


def tap_at(m, t, length=0.07):
    assert m.key_down(t) == []
    return m.key_up(t + length)


def test_two_quick_taps_ask_for_a_recenter():
    m = double_tap_machine()
    assert tap_at(m, 10.0) == [Action.DISMISS]  # the first tap does what a single tap does, no more
    assert tap_at(m, 10.3) == [Action.RECENTER]
    assert m.state is State.IDLE and m.tick(11.0) == []


def test_two_taps_further_apart_are_two_taps():
    m = double_tap_machine()
    assert tap_at(m, 10.0) == [Action.DISMISS]
    assert tap_at(m, 10.46) == [Action.DISMISS]
    # Counted from key-down to key-down: a long first tap does not shorten the gap.
    assert tap_at(m, 20.0, length=0.19) == [Action.DISMISS]
    assert tap_at(m, 20.45) == [Action.RECENTER]


def test_a_third_tap_starts_counting_again():
    m = double_tap_machine()
    assert tap_at(m, 10.0) == [Action.DISMISS]
    assert tap_at(m, 10.2) == [Action.RECENTER]
    assert tap_at(m, 10.4) == [Action.DISMISS]
    assert tap_at(m, 10.6) == [Action.RECENTER]


def test_without_a_double_tap_time_every_tap_is_a_single_tap():
    m = machine()  # double_tap defaults to 0
    assert tap_at(m, 10.0) == [Action.DISMISS]
    assert tap_at(m, 10.1) == [Action.DISMISS]


def test_taps_during_a_review_take_candidates_and_never_recenter():
    m = double_tap_machine()
    m.enter_review(10.0)
    assert tap_at(m, 10.5) == [Action.NEXT]
    assert tap_at(m, 10.7) == [Action.NEXT]
    assert tap_at(m, 10.9) == [Action.NEXT]

    # A tap just before the candidates came up is not the first half of a double tap either.
    m = double_tap_machine()
    assert tap_at(m, 20.0) == [Action.DISMISS]
    m.enter_review(20.1)
    assert tap_at(m, 20.2) == [Action.NEXT]
    assert m.tick(22.4) == [Action.REVIEW_END]
    assert tap_at(m, 22.5) == [Action.DISMISS]


def test_a_tap_that_cleared_a_marker_is_not_half_of_a_double_tap():
    m = double_tap_machine()
    assert tap_at(m, 10.0) == [Action.DISMISS]
    m.forget_tap()  # the app says: that one had a marker to dismiss
    assert tap_at(m, 10.2) == [Action.DISMISS]
    assert tap_at(m, 10.4) == [Action.RECENTER]  # these two are a pair of their own


def test_a_tap_and_then_a_hold_is_a_selection():
    m = double_tap_machine()
    assert tap_at(m, 10.0) == [Action.DISMISS]
    m.key_down(10.2)
    assert m.tick(10.41) == [Action.SELECT_START]
    assert m.key_up(11.0) == [Action.SELECT_END]
    assert tap_at(m, 11.1) == [Action.DISMISS]


def test_a_selection_between_two_taps_breaks_the_pair():
    # Tap, the quickest of holds, tap: all within the double-tap time, and
    # still not a double tap.
    m = double_tap_machine()
    assert tap_at(m, 10.0, length=0.03) == [Action.DISMISS]
    m.key_down(10.05)
    assert m.tick(10.26) == [Action.SELECT_START]
    assert m.key_up(10.3) == [Action.SELECT_END]
    assert tap_at(m, 10.4, length=0.03) == [Action.DISMISS]


def test_escape_or_a_chord_between_two_taps_breaks_the_pair():
    m = double_tap_machine()
    assert tap_at(m, 10.0) == [Action.DISMISS]
    m.escape(10.1)
    assert tap_at(m, 10.2) == [Action.DISMISS]

    m = double_tap_machine()
    assert tap_at(m, 20.0) == [Action.DISMISS]
    m.key_down(20.1)
    assert m.other_key(20.13) == []  # Option+E typed quickly: not a tap at all
    assert m.key_up(20.17) == []
    assert tap_at(m, 20.3) == [Action.DISMISS]


# ---- key names --------------------------------------------------------------------


def test_the_keys_on_the_right_of_a_mac_keyboard_go_by_their_plain_names(fake_pynput):
    Key = fake_pynput.Key
    assert hotkey.resolve_key("right_option") is Key.alt_r
    assert hotkey.resolve_key("right_command") is Key.cmd_r
    assert hotkey.resolve_key("right_control") is Key.ctrl_r
    assert hotkey.resolve_key("right_shift") is Key.shift_r
    for n in range(13, 20):
        assert hotkey.resolve_key(f"f{n}") is Key[f"f{n}"]
    # pynput's own names work too, and so does one character.
    assert hotkey.resolve_key("alt_r") is Key.alt_r and hotkey.resolve_key("esc") is Key.esc
    assert hotkey.resolve_key("a") == ("char", "a") and hotkey.resolve_key("-") == ("char", "-")


def test_key_names_are_read_the_way_people_write_them(fake_pynput):
    Key = fake_pynput.Key
    for written in ("Right_Option", "right-option", "right option", " right_option ", "RIGHT_ALT"):
        assert hotkey.resolve_key(written) is Key.alt_r
    assert hotkey.resolve_key("F13") is Key.f13 and hotkey.resolve_key("right_cmd") is Key.cmd_r
    assert hotkey.resolve_key("Right-Ctrl") is Key.ctrl_r
    assert hotkey.pynput_name("Right-Option") == "alt_r" and hotkey.pynput_name("A") == "A"


def test_every_plain_name_stands_for_a_key_pynput_has_on_a_mac():
    names = pynput_mac_key_names()
    assert {"alt_r", "cmd_r", "ctrl_r", "shift_r", "f13", "f19"} <= set(names)
    assert set(hotkey.FRIENDLY_KEYS.values()) <= set(names)


@pytest.mark.parametrize("name", ["right_optoin", "hyper", "", "mro", "name", "__class__"])
def test_an_unknown_key_name_is_refused_with_the_names_that_work(fake_pynput, name):
    with pytest.raises(hotkey.UnknownKeyError) as e:
        hotkey.resolve_key(name)
    assert isinstance(e.value, ValueError)  # which is what a caller of resolve_key catches
    assert repr(name) in str(e.value) and "right_option" in str(e.value) and "f13 to f19" in str(e.value)


def test_the_listener_takes_a_plain_key_name(fake_pynput):
    k = KeyListener("right_option", queue.SimpleQueue())
    assert k._target is fake_pynput.Key.alt_r


# ---- starting the pynput listener ---------------------------------------------------------


class PynputListener:
    """Stands in for pynput.keyboard.Listener, which is a thread.

    `behaviour` is what macOS does with its event tap: "listens", "refused"
    (pynput then reports ready and its thread ends, saying nothing) or
    "never ready".
    """

    behaviour = "listens"
    made = []

    def __init__(self, on_press=None, on_release=None):
        self.on_press, self.on_release = on_press, on_release
        self.daemon = False
        self._alive = False
        self.stopped = False
        PynputListener.made.append(self)

    def start(self):
        if self.behaviour == "cannot start":
            raise RuntimeError("no display")
        self._alive = self.behaviour != "refused"

    def wait(self):
        if self.behaviour == "never ready":
            threading.Event().wait(30)

    def is_alive(self):
        return self._alive

    def stop(self):
        self.stopped = True
        self._alive = False


@pytest.fixture
def pynput_listener(fake_pynput, monkeypatch):
    PynputListener.made = []
    PynputListener.behaviour = "listens"
    fake_pynput.Listener = PynputListener
    monkeypatch.setattr(hotkey, "SETTLE_S", 0.02)
    return PynputListener


def test_the_pynput_listener_starts_and_passes_keys_on(pynput_listener, fake_pynput):
    events = queue.SimpleQueue()
    k = KeyListener("right_option", events)
    assert k.alive is False
    assert k.start() is True and k.error is None and k.alive is True
    [made] = pynput_listener.made
    assert made.daemon is True
    made.on_press(fake_pynput.Key.alt_r)
    made.on_press(fake_pynput.Key.esc)
    made.on_release(fake_pynput.Key.alt_r)
    assert [kind for kind, _ in drain(events)] == ["down", "esc", "up"]
    k.stop()
    assert made.stopped and k.alive is False


def test_a_pynput_listener_that_macos_refuses_is_noticed_at_start(pynput_listener):
    """pynput itself says nothing: it reports ready and its thread ends."""
    pynput_listener.behaviour = "refused"
    k = KeyListener("alt_r", queue.SimpleQueue())
    assert k.start() is False and k.alive is False
    assert k.error == "The pynput key listener ended as soon as it started: macOS refused to let it listen."


def test_a_pynput_listener_that_cannot_be_started_is_reported_not_raised(pynput_listener):
    pynput_listener.behaviour = "cannot start"
    k = KeyListener("alt_r", queue.SimpleQueue())
    assert k.start() is False and k.error == "The pynput key listener could not start (no display)."
    assert k.alive is False
    k.stop()  # nothing to stop


def test_start_does_not_wait_for_ever_for_pynput_to_say_it_is_ready(pynput_listener, monkeypatch):
    pynput_listener.behaviour = "never ready"
    monkeypatch.setattr(hotkey, "START_WAIT_S", 0.05)
    k = KeyListener("alt_r", queue.SimpleQueue())
    began = time.monotonic()
    assert k.start() is True  # the thread is there, which is all that can be known
    assert time.monotonic() - began < 5


def test_pynput_s_warning_about_accessibility_is_not_shown(pynput_listener):
    """It names a permission that listening does not need, so it would send the user to the wrong setting."""
    import logging

    logging.getLogger("pynput").setLevel(logging.NOTSET)
    KeyListener("alt_r", queue.SimpleQueue()).start()
    assert not logging.getLogger("pynput.keyboard.Listener").isEnabledFor(logging.WARNING)
    assert logging.getLogger("pynput.keyboard.Listener").isEnabledFor(logging.ERROR)
    assert "Accessibility" not in KeyListener.__doc__ and "Input Monitoring" in KeyListener.__doc__


# ---- what macOS has in the way of listening -------------------------------------------------


@pytest.fixture
def macos_says(monkeypatch):
    from gazebox import permissions

    state = types.SimpleNamespace(input_monitoring="granted", secure_input=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(permissions, "host_app", lambda: {"name": "iTerm", "bundle_id": None, "pid": 1})
    monkeypatch.setattr(permissions, "input_monitoring", lambda: state.input_monitoring)
    monkeypatch.setattr(permissions, "secure_input", lambda: state.secure_input)
    return state


def test_nothing_is_in_the_way_when_input_monitoring_is_on_and_secure_input_is_off(macos_says, monkeypatch):
    assert hotkey.listening_blocked() is None
    macos_says.input_monitoring = "unknown"  # cannot be read: not held against the user
    assert hotkey.listening_blocked() is None
    monkeypatch.setattr(sys, "platform", "linux")
    macos_says.input_monitoring, macos_says.secure_input = "denied", True
    assert hotkey.listening_blocked() is None  # no such things off macOS
    assert hotkey.input_monitoring_missing() is None and hotkey.secure_input_on() is None


@pytest.mark.parametrize("status", ["denied", "not_asked"])
def test_missing_input_monitoring_is_one_clear_message_with_the_app_and_the_page(macos_says, status):
    macos_says.input_monitoring = status
    macos_says.secure_input = True  # the permission is the first thing to put right
    first, rest = hotkey.listening_blocked().split("\n")
    assert first == "gazebox cannot see the hold key: Input Monitoring is off for iTerm."
    assert rest == (
        "Turn it on in System Settings > Privacy & Security > Input Monitoring (`gazebox doctor --fix` opens the "
        "page), then quit iTerm, open it again and start gazebox."
    )
    assert "Accessibility" not in first + rest


def test_secure_keyboard_entry_is_said_to_block_the_key(macos_says):
    macos_says.secure_input = True
    first, rest = hotkey.listening_blocked().split("\n")
    assert first == "Secure Keyboard Entry is on, and it blocks the hold key."
    assert rest.startswith("Turn it off: in Terminal it is in the Terminal menu.") and "password field" in rest
    assert hotkey.secure_input_on() == hotkey.listening_blocked() and hotkey.input_monitoring_missing() is None
    macos_says.secure_input = None  # cannot be read
    assert hotkey.secure_input_on() is None


# ---- the listener the settings name -------------------------------------------------------------


class Backend:
    """Stands in for a key listener: starts or not, as the test says, and can be made to end."""

    starts = True
    refuses_keys = ()

    def __init__(self, key_name, events):
        if key_name in self.refuses_keys:
            raise ValueError(f"{key_name!r} cannot be the hold key with gazebox's own key listener.")
        self.key_name, self.events = key_name, events
        self.alive = False
        self.error = None
        self.calls = []

    def start(self):
        self.calls.append("start")
        self.alive = self.starts
        self.error = None if self.starts else f"{type(self).__name__} did not start."
        return self.starts

    def stop(self):
        self.calls.append("stop")
        self.alive = False


@pytest.fixture
def backends(monkeypatch):
    from gazebox import hotkey_quartz

    class Pynput(Backend):
        pass

    class Quartz(Backend):
        refuses_keys = ("a",)

    monkeypatch.setattr(hotkey, "KeyListener", Pynput)
    monkeypatch.setattr(hotkey_quartz, "QuartzKeyListener", Quartz)
    state = types.SimpleNamespace(pynput=Pynput, quartz=Quartz, blocked=None, secure_input=None)
    monkeypatch.setattr(hotkey, "input_monitoring_missing", lambda: state.blocked)
    monkeypatch.setattr(hotkey, "secure_input_on", lambda: state.secure_input)
    return state


def candidates(listener):
    return [(name, type(made).__name__) for name, made in listener._candidates]


def test_the_default_listener_is_pynput(backends):
    events = queue.SimpleQueue()
    listener = hotkey.HotkeyListener("right_option", events)
    assert listener.backend == "pynput" and candidates(listener) == [("pynput", "Pynput")]
    assert listener.alive is False and listener.problem is None and listener.active is None
    assert listener.start() is True
    assert listener.active == "pynput" and listener.alive and listener.problem is None
    assert listener._candidates[0][1].events is events
    listener.stop()
    assert listener._candidates[0][1].calls == ["start", "stop"] and not listener.alive
    assert listener.problem is None and listener.active is None  # stopped on purpose is not "has ended"
    assert config.Settings().hotkey_backend == "pynput" and hotkey.BACKENDS == ("pynput", "quartz", "auto")


def test_quartz_selects_gazebox_s_own_listener_under_the_same_key_names(backends):
    listener = hotkey.HotkeyListener("Right-Option", queue.SimpleQueue(), "quartz")
    assert candidates(listener) == [("quartz", "Quartz")]
    assert listener._candidates[0][1].key_name == "alt_r"  # spelled as pynput spells it
    assert listener.start() and listener.active == "quartz"


def test_a_key_gazebox_s_own_listener_cannot_read_is_refused_before_anything_starts(backends):
    with pytest.raises(hotkey.UnknownKeyError, match="'a' cannot be the hold key with gazebox's own key listener"):
        hotkey.HotkeyListener("a", queue.SimpleQueue(), "quartz")
    # With "auto" pynput reads it, and is then all there is.
    listener = hotkey.HotkeyListener("a", queue.SimpleQueue(), "auto")
    assert candidates(listener) == [("pynput", "Pynput")]


def test_auto_is_pynput_and_falls_back_to_gazebox_s_own_listener_when_pynput_does_not_start(backends):
    listener = hotkey.HotkeyListener("alt_r", queue.SimpleQueue(), "auto")
    assert candidates(listener) == [("pynput", "Pynput"), ("quartz", "Quartz")]
    assert listener.start() and listener.active == "pynput"
    assert listener._candidates[1][1].calls == []  # the other one is not touched while pynput works

    backends.pynput.starts = False
    listener = hotkey.HotkeyListener("alt_r", queue.SimpleQueue(), "auto")
    assert listener.start() is True and listener.active == "quartz" and listener.problem is None
    listener.stop()
    assert listener._candidates[1][1].calls == ["start", "stop"]


def test_an_unknown_backend_is_refused(backends):
    with pytest.raises(ValueError, match="hotkey backend must be one of pynput, quartz, auto; got 'carbon'"):
        hotkey.HotkeyListener("alt_r", queue.SimpleQueue(), "carbon")


def test_a_listener_that_cannot_start_says_why_and_names_the_setting_to_change(backends):
    backends.pynput.starts = backends.quartz.starts = False
    listener = hotkey.HotkeyListener("alt_r", queue.SimpleQueue(), "auto")
    assert listener.start() is False and listener.alive is False and listener.active is None
    first, rest = listener.problem.split("\n")
    assert first == "gazebox cannot see the hold key: Pynput did not start. Quartz did not start."
    assert rest == "Try another listener (--hotkey-backend, or hotkey_backend in the config file)."
    listener.stop()  # nothing started, nothing to stop


def test_what_macos_has_in_the_way_is_the_explanation_when_there_is_one(backends):
    backends.blocked = "gazebox cannot see the hold key: Input Monitoring is off for iTerm.\nTurn it on."
    backends.pynput.starts = False
    listener = hotkey.HotkeyListener("alt_r", queue.SimpleQueue())
    assert listener.start() is False and listener.problem == backends.blocked


def test_with_input_monitoring_off_a_listener_is_started_all_the_same_and_the_doubt_ends_with_the_first_key(backends):
    """Some systems let a listener through on another permission. Refusing to start would break what works there."""
    backends.blocked = "gazebox cannot see the hold key: Input Monitoring is off for iTerm.\nTurn it on."
    listener = hotkey.HotkeyListener("alt_r", queue.SimpleQueue())
    assert listener.start() is True and listener.alive
    assert listener.problem == backends.blocked  # said, because most likely the key is dead
    listener.heard()
    assert listener.problem is None


def test_a_listener_that_ends_later_is_a_problem_too(backends):
    listener = hotkey.HotkeyListener("alt_r", queue.SimpleQueue())
    assert listener.start() and listener.problem is None
    listener._candidates[0][1].alive = False
    assert listener.alive is False
    assert listener.problem == hotkey.LISTENER_ENDED
    assert listener.problem.startswith("gazebox no longer hears the hold key: its key listener has stopped.\n")
    assert "start it again" in listener.problem


def test_starting_again_forgets_the_last_failure(backends):
    backends.pynput.starts = False
    listener = hotkey.HotkeyListener("alt_r", queue.SimpleQueue())
    assert listener.start() is False and listener.problem
    backends.pynput.starts = True
    assert listener.start() is True and listener.problem is None


@pytest.mark.parametrize(
    "name, label",
    [
        ("alt_r", "right Option"), ("right_option", "right Option"), ("Right-Option", "right Option"),
        ("right_command", "right Command"), ("ctrl_r", "right Control"), ("right_shift", "right Shift"),
        ("f13", "F13"), ("F19", "F19"), ("a", "a"), ("f", "f"), ("space", "space"), ("fn", "fn"),
    ],
)  # fmt: skip
def test_a_key_is_called_what_is_printed_on_it(name, label):
    assert hotkey.key_label(name) == label


def test_secure_keyboard_entry_is_a_warning_beside_a_listener_that_runs(backends):
    """A listener cannot tell that it is on: it starts, runs and hears nothing. So it is said, and nothing is refused."""
    backends.secure_input = "Secure Keyboard Entry is on, and it blocks the hold key.\nTurn it off."
    listener = hotkey.HotkeyListener("alt_r", queue.SimpleQueue())
    assert listener.warning is None  # nothing is read before start()
    assert listener.start() is True and listener.alive
    assert listener.warning == backends.secure_input and listener.problem is None
    listener.heard()  # a key came through after all
    assert listener.warning is None

    # With Input Monitoring off as well, that is the thing to put right first, and the one thing said.
    backends.blocked = "gazebox cannot see the hold key: Input Monitoring is off for iTerm.\nTurn it on."
    listener = hotkey.HotkeyListener("alt_r", queue.SimpleQueue())
    listener.start()
    assert listener.problem == backends.blocked and listener.warning is None
