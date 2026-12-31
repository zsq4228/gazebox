"""Traces: what one is made of, that it survives the disk, and that a replay is the app's own estimate."""

import json
import math

import numpy as np
import pytest

from gaze_scenarios import (
    GLANCE_AND_GRAB,
    KEY_DOWN,
    KEY_FIRST,
    LEAVE_150,
    LOOK_THEN_RELEASE,
    STEP_S,
    hold_with_live_box,
)
from gazebox import __version__, config, trace
from gazebox.selection import HoldEstimator, Rect, box_around

SCREEN = (1440, 900)
START, TARGET, AFTER = (200.0, 220.0), (900.0, 500.0), (300.0, 700.0)
HEAD = (0.5, 0.45, 0.0, 0.6)
FIGURES = {"error_px": 100.9, "rms_x_px": 80.5, "rms_y_px": 80.5, "jitter_px": None}  # a 360 px box
MIN_HOLD = 0.18
DELAY = 0.03  # the face tracker takes this long with a frame


def settings(**changes):
    return config.Settings(min_hold_s=MIN_HOLD, **changes)


def synthetic_trace(scenario, rng, phase=0.004, moved=False) -> trace.Trace:
    """A trace written by hand, with no estimator involved: a 30 fps camera and a loop that turns at 60 Hz.

    A frame reaches the loop on its first turn at least DELAY after it was
    taken. The box is live from MIN_HOLD after the key went down until the
    turn that finds the key up, and whatever the loop received by then is in
    the trace.
    """
    turns, now = [], phase
    while now < 3.0:
        turns.append(now)
        now += STEP_S
    end = next(now for now in turns if now >= scenario.release)
    samples = []
    for t, x, y in scenario.samples(rng, START, TARGET, AFTER):
        seen = next(now for now in turns if now >= t + DELAY)
        if seen <= end:
            samples.append([t, x, y, seen, *HEAD])
    recorded = settings()
    return trace.Trace(
        screen=SCREEN,
        key_down=KEY_DOWN,
        key_up=scenario.release,
        samples=samples,
        frames=[[now, None, None] for now in turns if KEY_DOWN + MIN_HOLD <= now < end],
        box_wh=(360, 360),
        centre=None,
        rect=None,
        settings={name: getattr(recorded, name) for name in trace.ESTIMATOR_SETTINGS},
        model=dict(FIGURES),
        moved=moved,
    )


@pytest.mark.parametrize("scenario", [GLANCE_AND_GRAB, KEY_FIRST, LOOK_THEN_RELEASE, LEAVE_150], ids=lambda s: s.name)
def test_a_synthetic_trace_is_saved_loaded_and_replayed(scenario):
    rng = np.random.default_rng(3)
    made = synthetic_trace(scenario, rng)
    path = trace.save(made)
    assert path.parent == config.traces_dir() and path.suffix == ".json"

    loaded = trace.load(path)
    assert loaded.to_dict() == made.to_dict()  # nothing is lost or rounded on the way through the file
    assert loaded.gazebox == __version__ and loaded.screen == SCREEN

    rect = trace.replay(loaded, settings())
    assert isinstance(rect, Rect) and (rect.w, rect.h) == (360, 360)
    assert rect.x <= TARGET[0] <= rect.x + rect.w and rect.y <= TARGET[1] <= rect.y + rect.h
    assert trace.replay(loaded) == rect  # the settings in the trace are the ones just used

    # The same hold through the loop the selection tests use, which knows nothing of traces.
    rng = np.random.default_rng(3)
    estimator = HoldEstimator(settings(), SCREEN, (80.5, 80.5))
    painted, centre = hold_with_live_box(
        estimator.live, scenario, scenario.samples(rng, START, TARGET, AFTER), MIN_HOLD, phase=0.004, delay=DELAY
    )
    assert rect == box_around(centre, (360, 360), *SCREEN)
    again = trace.replay_hold(loaded)
    assert [(t, c) for t, c in again.painted if c is not None] == painted and again.centre == centre


def test_a_replay_with_other_settings_says_what_those_would_have_captured():
    made = synthetic_trace(LOOK_THEN_RELEASE, np.random.default_rng(4))
    as_recorded = trace.replay(made)
    tighter = trace.replay(made, settings(box_coverage=0.5))
    assert tighter.w < as_recorded.w and tighter.h < as_recorded.h
    assert np.hypot(*np.subtract(tighter.center, as_recorded.center)) < 2

    # A dragged box captures the median gaze inside the hold, whatever was painted.
    dragged = trace.replay_hold(made, settings(box_follow="drag"))
    assert np.hypot(*np.subtract(dragged.centre, TARGET)) < 60
    assert any(c is not None for _, c in dragged.painted)

    # A trace made after the user had moved gets the wider box, and without widening the ordinary one.
    moved = synthetic_trace(LOOK_THEN_RELEASE, np.random.default_rng(4), moved=True)
    assert (trace.replay(moved).w, trace.replay(moved).h) == (540, 540)
    assert trace.replay(moved, settings(posture_widen=1.0)).w == 360


def test_a_hold_with_no_gaze_replays_to_nothing():
    made = synthetic_trace(KEY_FIRST, np.random.default_rng(5))
    made.samples = [row for row in made.samples if row[0] < KEY_DOWN - 0.5]  # the face left before the press
    assert trace.replay(trace.load(trace.save(made))) is None


def test_a_setting_that_no_longer_exists_does_not_stop_an_old_trace_from_replaying():
    made = synthetic_trace(KEY_FIRST, np.random.default_rng(6))
    expected = trace.replay(made)
    made.settings["a_setting_from_the_past"] = 7
    assert trace.replay(trace.load(trace.save(made))) == expected
    assert made.recorded_settings().min_hold_s == MIN_HOLD


def test_the_file_has_one_row_to_a_line_and_nothing_but_what_is_documented():
    made = synthetic_trace(KEY_FIRST, np.random.default_rng(7))
    text = trace.save(made).read_text()
    d = json.loads(text)
    documented = {
        "trace_version", "gazebox", "created_at", "screen", "settings", "model", "offset", "moved",
        "posture_shift", "key_down", "key_up", "box_wh", "centre", "rect",
        "sample_columns", "samples", "frame_columns", "frames",
    }  # fmt: skip
    assert set(d) == documented and d["trace_version"] == 1
    assert d["sample_columns"] == ["t", "x", "y", "seen", "face_x", "face_y", "yaw", "pitch"]
    assert d["frame_columns"] == ["t", "x", "y"]
    assert set(d["settings"]) == set(trace.ESTIMATOR_SETTINGS)
    assert "hotkey" not in text and "alt_r" not in text  # nothing about which key it was
    assert len(text.splitlines()) > len(made.samples) + len(made.frames)
    assert len(text) < 40_000  # small


def test_only_the_newest_traces_are_kept(monkeypatch):
    monkeypatch.setattr(trace, "KEEP_TRACES", 3)
    made = synthetic_trace(GLANCE_AND_GRAB, np.random.default_rng(8))
    paths = [trace.save(made) for _ in range(5)]
    assert sorted(config.traces_dir().iterdir()) == paths[-3:]
    assert trace.load(paths[-1]).key_up == made.key_up


def test_two_hundred_traces_are_kept():
    assert trace.KEEP_TRACES == 200


def test_a_file_that_is_not_a_trace_is_refused_with_its_name(tmp_path):
    made = synthetic_trace(GLANCE_AND_GRAB, np.random.default_rng(9))
    newer = tmp_path / "newer.json"
    newer.write_text(json.dumps({**made.to_dict(), "trace_version": 2}))
    with pytest.raises(ValueError, match="newer.json.*trace_version is 2"):
        trace.load(newer)

    cut = tmp_path / "cut.json"
    cut.write_text(trace.save(made).read_text()[:200])
    with pytest.raises(ValueError, match="cut.json is not a trace"):
        trace.load(cut)

    half = made.to_dict()
    del half["key_up"]
    partial = tmp_path / "partial.json"
    partial.write_text(json.dumps(half))
    with pytest.raises(ValueError, match="partial.json is not a whole trace: 'key_up' is missing"):
        trace.load(partial)


# ---- the recorder ---------------------------------------------------------------


def recorder():
    return trace.Recorder(settings(), SCREEN, FIGURES)


def feed(r, start, end, fps=30, lag=0.02):
    t = start
    while t < end - 1e-9:
        r.sample(t + lag, t, 700.0, 400.0, HEAD)
        t += 1 / fps


def test_between_holds_the_recorder_keeps_the_last_three_seconds():
    r = recorder()
    feed(r, 0.0, 20.0)
    assert 19.99 - r.samples[0][0] <= trace.KEEP_S < 19.99 - r.samples[0][0] + 2 / 30
    assert r.frames == []
    r.frame(20.0, (1.0, 2.0))  # no hold, so nothing to record
    assert r.frames == []


def test_a_short_hold_is_traced_with_three_seconds_of_gaze():
    r = recorder()
    feed(r, 0.0, 10.0)
    r.press(10.0, False, 0.2, (12.0, -3.0))
    feed(r, 10.0, 11.0)
    r.frame(10.5, None)
    r.frame(10.6, (700.0, 400.0))
    made = r.release(11.0, (700.0, 400.0), Rect(520, 220, 360, 360), (360, 360))

    assert made.key_down == 10.0 and made.key_up == 11.0 and made.offset == (12.0, -3.0)
    assert not made.moved and made.posture_shift == 0.2
    assert made.frames == [[10.5, None, None], [10.6, 700.0, 400.0]]
    assert made.samples[0][0] == pytest.approx(8.0, abs=1 / 30) and made.samples[-1][0] < 11.0
    assert made.samples[0][3] == pytest.approx(made.samples[0][0] + 0.02)  # when the loop got the frame
    assert made.samples[0][4:] == list(HEAD)
    assert made.rect == Rect(520, 220, 360, 360) and made.model == FIGURES
    assert math.isclose(made.settings["settle_window_s"], 0.35)
    assert r.frames == [] and r.press_t is None  # ready for the next hold


def test_a_long_hold_is_traced_whole_with_a_moment_before_it():
    r = recorder()
    feed(r, 0.0, 10.0)
    r.press(10.0, True, 1.4, (0.0, 0.0))
    feed(r, 10.0, 19.0)
    made = r.release(19.0, None, None, (540, 540))
    assert made.samples[0][0] == pytest.approx(10.0 - trace.LEAD_IN_S, abs=1 / 30)
    assert made.moved and made.centre is None and made.rect is None
    feed(r, 19.0, 30.0)
    assert 30.0 - r.samples[0][0] < trace.KEEP_S + 2 / 30  # and back to three seconds afterwards


def test_a_dropped_hold_leaves_nothing_behind():
    r = recorder()
    feed(r, 0.0, 5.0)
    r.press(5.0, False, 0.0, (0.0, 0.0))
    r.frame(5.3, (1.0, 1.0))
    r.cancel()
    assert r.frames == [] and r.press_t is None
    with pytest.raises(ValueError):
        r.release(6.0, None, None, (360, 360))
    r.clear()
    assert len(r.samples) == 0
