from gazebox.hotkey import Action, HoldTapMachine, State


def machine():
    return HoldTapMachine(min_hold=0.2, review_timeout=2.0)


def test_hold_selects():
    m = machine()
    assert m.key_down(0.0) == []
    assert m.tick(0.1) == []
    assert m.tick(0.25) == [Action.SELECT_START]
    assert m.selecting
    assert m.key_down(0.3) == []  # auto-repeat ignored
    assert m.key_up(1.0) == [Action.SELECT_END]
    assert m.state is State.IDLE


def test_quick_tap_when_idle_dismisses_the_marker():
    m = machine()
    m.key_down(0.0)
    assert m.key_up(0.1) == [Action.DISMISS]
    assert m.state is State.IDLE


def test_review_tap_cycles_and_timeout_confirms():
    m = machine()
    m.enter_review(10.0)
    m.key_down(11.0)
    assert m.key_up(11.1) == [Action.NEXT]
    assert m.tick(12.9) == []  # deadline was pushed to 13.1
    assert m.tick(13.2) == [Action.CONFIRM]
    assert m.state is State.IDLE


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
