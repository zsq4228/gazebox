import queue

import pytest

from conftest import pynput_mac_key_names
from gazebox import hotkey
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
