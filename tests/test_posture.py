import numpy as np
import pytest

import gaze_sim
from gazebox.features import HEAD_FEATURES
from gazebox.model import HEAD_SCALE
from gazebox.posture import PERSIST_S, RETURN_S, WINDOW_S, PostureMonitor, head_shift

REFERENCE = np.array([0.5, 0.45, 0.0, 0.6])  # face_x, face_y, yaw, pitch at calibration
FPS = 30
# About 3 cm to the side and a turn of 3 degrees: sat down differently.
SHIFTED = REFERENCE + np.array([0.04, 0.0, 0.025, 0.0])
# Looking at a second screen: a big turn of the head.
TURNED_AWAY = REFERENCE + np.array([0.02, 0.0, 0.25, 0.0])


def monitor(**kw) -> PostureMonitor:
    return PostureMonitor(REFERENCE, threshold=1.0, **kw)


def sit(m, rng, start, seconds, head, noise=0.004, on_frame=None):
    """Feed `seconds` of frames with the head at `head`, plus frame noise. Returns the end time."""
    for i in range(int(round(seconds * FPS))):
        t = start + i / FPS
        m.feed(t, np.asarray(head) + rng.normal(0, noise, 4))
        if on_frame:
            on_frame(t)
    return start + seconds


def test_head_shift_is_in_units_of_the_head_scale():
    assert head_shift(REFERENCE, REFERENCE) == 0.0
    assert head_shift(REFERENCE + [HEAD_SCALE, 0, 0, 0], REFERENCE) == pytest.approx(1.0)
    # A turn of the head costs about twice the accuracy of a sideways shift of
    # the same size, and a shift up or down about half.
    assert head_shift(REFERENCE + [0, 0, HEAD_SCALE, 0], REFERENCE) == pytest.approx(2.0)
    assert head_shift(REFERENCE + [0, 0, 0, -HEAD_SCALE], REFERENCE) == pytest.approx(2.0)
    assert head_shift(REFERENCE + [0, HEAD_SCALE, 0, 0], REFERENCE) == pytest.approx(0.5)
    assert head_shift(REFERENCE + [0.03, 0, 0.02, 0], REFERENCE) == pytest.approx(1.0)  # 0.6 and 0.8


def test_a_steady_user_never_triggers_it():
    rng = np.random.default_rng(0)
    m = monitor()
    worst = 0.0
    for i in range(120 * FPS):  # two minutes
        t = i / FPS
        # Nobody sits like a statue: the head drifts about a centimetre and a
        # degree, slowly, and the landmarks jitter on every frame.
        sway = np.array([0.012 * np.sin(t / 7), 0.010 * np.sin(t / 11 + 1), 0.008 * np.sin(t / 5 + 2), 0.006 * np.sin(t / 9)])
        m.feed(t, REFERENCE + sway + rng.normal(0, 0.006, 4))
        assert not m.moved
        worst = max(worst, m.shift)
    assert 0.3 < worst < 0.8  # it does see the sway, and it stays under the threshold


def test_a_sustained_shift_triggers_it_after_about_three_seconds():
    rng = np.random.default_rng(1)
    m = monitor()
    t = sit(m, rng, 0.0, 10.0, REFERENCE)
    assert not m.moved
    seen = []
    sit(m, rng, t, 8.0, SHIFTED, on_frame=lambda now: seen.append(now) if m.moved else None)
    assert m.moved and m.shift == pytest.approx(head_shift(SHIFTED, REFERENCE), abs=0.15)
    # The median crosses over about a second after the move, and the shift
    # then has to last PERSIST_S.
    assert t + PERSIST_S + 0.5 < seen[0] < t + PERSIST_S + WINDOW_S


def test_a_brief_look_away_does_not():
    rng = np.random.default_rng(2)
    m = monitor()
    t = sit(m, rng, 0.0, 5.0, REFERENCE)
    for _ in range(5):  # again and again, two seconds each time
        t = sit(m, rng, t, 2.0, TURNED_AWAY)
        assert not m.moved
        t = sit(m, rng, t, 6.0, REFERENCE)
        assert not m.moved


def test_a_look_away_with_the_face_out_of_view_does_not_either():
    rng = np.random.default_rng(3)
    m = monitor()
    t = sit(m, rng, 0.0, 5.0, REFERENCE)
    # The head turns, and the camera loses the face for a while before the
    # head is back: the turn was seen for under two seconds in all.
    t = sit(m, rng, t, 1.2, TURNED_AWAY)
    t = sit(m, rng, t + 20.0, 0.4, TURNED_AWAY)
    assert not m.moved
    sit(m, rng, t, 5.0, REFERENCE)
    assert not m.moved


def test_coming_back_is_noticed_within_half_a_second():
    rng = np.random.default_rng(4)
    m = monitor()
    t = sit(m, rng, 0.0, 3.0, REFERENCE)
    t = sit(m, rng, t, 8.0, SHIFTED)
    assert m.moved
    t = sit(m, rng, t, 0.15, REFERENCE)
    assert m.moved  # a few frames: the head may only be passing
    sit(m, rng, t, RETURN_S - 0.15, REFERENCE)
    # The median over two seconds is still where the head was, but the head is plainly back.
    assert not m.moved and m.shift > 1.0


@pytest.mark.parametrize("away_s", [4.5, 5.0, 8.0])
def test_a_long_look_away_is_over_as_soon_as_the_head_is_back(away_s):
    # A few seconds on a phone or a second screen, the face still in view. The
    # user counts as moved while that lasts, and not when they are back and
    # hold the key half a second later.
    rng = np.random.default_rng(8)
    m = monitor()
    t = sit(m, rng, 0.0, 3.0, REFERENCE)
    t = sit(m, rng, t, away_s, TURNED_AWAY)
    assert m.moved
    t = sit(m, rng, t, 0.5, REFERENCE)
    assert not m.moved
    # Nor does it come back while the two-second median catches up.
    flags = []
    sit(m, rng, t, 8.0, REFERENCE, on_frame=lambda now: flags.append(m.moved))
    assert not any(flags)


def test_a_user_who_has_settled_somewhere_else_stays_moved():
    rng = np.random.default_rng(9)
    m = monitor()
    t = sit(m, rng, 0.0, 3.0, REFERENCE)
    t = sit(m, rng, t, 6.0, SHIFTED)
    assert m.moved
    flags, nearest = [], np.inf
    for _ in range(10):
        # A minute of sitting there, swaying as people do: for a moment at a
        # time the head is a little inside the threshold again, and now and
        # then it passes through where it used to be on its way somewhere.
        for i in range(6 * FPS):
            now = t + i / FPS
            sway = np.array([0.014 * np.sin(2.1 * now), 0.005 * np.sin(now / 5 + 1), 0.007 * np.sin(3.3 * now), 0.0])
            m.feed(now, SHIFTED + sway + rng.normal(0, 0.006, 4))
            flags.append(m.moved)
            nearest = min(nearest, head_shift(SHIFTED + sway, REFERENCE))
        t = sit(m, rng, t + 6.0, 0.1, REFERENCE, on_frame=lambda now: flags.append(m.moved))
    assert 0.8 < nearest < 0.95
    assert all(flags)


def test_with_a_slow_camera_two_frames_are_not_a_return():
    rng = np.random.default_rng(11)
    m = monitor()
    slow = 0.25  # four frames a second
    t = 0.0
    for _ in range(60):
        m.feed(t, SHIFTED + rng.normal(0, 0.004, 4))
        t += slow
    assert m.moved
    for _ in range(2):  # half a second by the clock, and only two frames to go by
        m.feed(t, REFERENCE + rng.normal(0, 0.004, 4))
        t += slow
    assert m.moved
    m.feed(t, REFERENCE + rng.normal(0, 0.004, 4))  # most of the last five
    assert not m.moved


def test_coming_most_of_the_way_back_clears_it_after_a_few_seconds():
    # Not where the head was, but within the threshold of it: no quick verdict
    # either way, so this takes as long as leaving did.
    nearly = REFERENCE + np.array([0.03, 0.0, 0.015, 0.0])
    assert 0.7 < head_shift(nearly, REFERENCE) < 1.0
    rng = np.random.default_rng(10)
    m = monitor()
    t = sit(m, rng, 0.0, 3.0, REFERENCE)
    t = sit(m, rng, t, 8.0, SHIFTED)
    t = sit(m, rng, t, 2.5, nearly)
    assert m.moved
    sit(m, rng, t, 2.5, nearly)
    assert not m.moved


def test_a_recenter_makes_the_new_posture_the_reference():
    rng = np.random.default_rng(5)
    m = monitor()
    t = sit(m, rng, 0.0, 3.0, REFERENCE)
    t = sit(m, rng, t, 8.0, SHIFTED)
    assert m.moved

    m.rebase()  # the app does this after a successful re-centre
    assert not m.moved and m.shift == 0.0
    np.testing.assert_allclose(m.reference, SHIFTED, atol=0.003)
    t = sit(m, rng, t, 30.0, SHIFTED)
    assert not m.moved and m.shift < 0.3  # sitting here is now sitting still

    t = sit(m, rng, t, 8.0, REFERENCE)  # and going back to the old posture is a move
    assert m.moved

    m.rebase(REFERENCE)  # the app passes the head position measured during the re-centre
    np.testing.assert_allclose(m.reference, REFERENCE)
    assert not m.moved


def test_rebase_before_any_frame_keeps_the_reference():
    m = monitor()
    assert m.current() is None
    m.rebase()
    np.testing.assert_allclose(m.reference, REFERENCE)


def test_a_threshold_of_zero_switches_it_off():
    rng = np.random.default_rng(6)
    m = PostureMonitor(REFERENCE, threshold=0.0)
    sit(m, rng, 0.0, 20.0, TURNED_AWAY)
    assert not m.moved and m.shift == 0.0


def test_has_shifted_says_whether_a_head_position_could_explain_a_change_in_the_estimate():
    m = monitor()
    assert not m.has_shifted(REFERENCE)
    assert not m.has_shifted(REFERENCE + [0.02, 0, 0, 0])  # 0.4 units: within ordinary sway
    assert m.has_shifted(REFERENCE + [0.03, 0, 0, 0])  # 0.6 units: half the threshold is passed
    assert m.has_shifted(SHIFTED)
    # It follows the threshold the user set,
    assert not PostureMonitor(REFERENCE, threshold=2.0).has_shifted(REFERENCE + [0.03, 0, 0, 0])
    # the room a lively calibration gets,
    assert not PostureMonitor(REFERENCE, spread=np.array([0.03, 0.01, 0.012, 0.01])).has_shifted(REFERENCE + [0.03, 0, 0, 0])
    # and the reference in use.
    m.rebase(SHIFTED)
    assert not m.has_shifted(SHIFTED) and m.has_shifted(REFERENCE)
    # Switched off, the monitor cannot rule a move out.
    assert PostureMonitor(REFERENCE, threshold=0.0).has_shifted(REFERENCE)


def test_a_head_that_moved_during_calibration_gets_that_much_room():
    rng = np.random.default_rng(7)
    still = PostureMonitor(REFERENCE, spread=np.array([0.002, 0.002, 0.003, 0.003]), threshold=1.0)
    lively = PostureMonitor(REFERENCE, spread=np.array([0.02, 0.01, 0.012, 0.01]), threshold=1.0)
    for m in (still, lively):
        sit(m, rng, 0.0, 10.0, SHIFTED)
    assert still.moved  # a spread smaller than the head scale changes nothing
    assert not lively.moved  # this user was all over the place while calibrating, and is no further off now
    assert head_shift(SHIFTED, REFERENCE, lively.spread) == pytest.approx(np.hypot(0.04 / 0.06, 0.025 / 0.036))


# ---- the simulated head -----------------------------------------------------------


@pytest.fixture(scope="module")
def sim_model():
    return gaze_sim.calibrate(np.random.default_rng(0)).finish()[0]


def watch(model, pose, seconds=12, seed=1):
    """Look around the screen for `seconds` in `pose`. Returns the monitor and the largest shift it saw."""
    rng = np.random.default_rng(seed)
    m = PostureMonitor(model.head_reference(), model.head_std, threshold=1.0)
    t, worst = 0.0, 0.0
    for _ in range(seconds):
        target = (rng.uniform(100, 1340), rng.uniform(80, 820))
        for f in gaze_sim.fixation(target, pose, rng, FPS):
            m.feed(t, f[HEAD_FEATURES])
            t += 1 / FPS
            worst = max(worst, m.shift) if t > WINDOW_S else worst
    return m, worst


@pytest.mark.parametrize(
    "pose",
    [gaze_sim.COMBINED, gaze_sim.YAW_6DEG, gaze_sim.PITCH_5DEG, gaze_sim.HEAD_RIGHT_30MM],
    ids=["sat down differently", "head turned 6 degrees", "head tilted 5 degrees", "3 cm to the right"],
)
def test_the_posture_changes_that_cost_accuracy_are_noticed(sim_model, pose):
    m, _ = watch(sim_model, pose)
    assert m.moved
    # They are the ones that matter: each takes the error up by half or more.
    same = gaze_sim.grid_error(sim_model, gaze_sim.SAME, np.random.default_rng(2))
    assert gaze_sim.grid_error(sim_model, pose, np.random.default_rng(2)) > 1.4 * same


@pytest.mark.parametrize(
    "pose",
    [gaze_sim.SAME, gaze_sim.HEAD_RIGHT_10MM, gaze_sim.LEAN_IN_30MM],
    ids=["same posture", "1 cm to the right", "leaning in 3 cm"],
)
def test_ordinary_shifting_about_is_not(sim_model, pose):
    m, worst = watch(sim_model, pose, seconds=30)
    assert not m.moved and worst < 0.7
