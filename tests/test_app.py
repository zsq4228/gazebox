"""Drive the whole app loop headlessly: fake camera features, fake keys, fake screenshot."""

import dataclasses
import queue
import re

import numpy as np
import pytest

from conftest import SCREEN, synthetic_features
from gaze_scenarios import KEY_DOWN, KEY_FIRST, LEAVE_300, SCENARIOS, STEP_S
from gazebox import app as app_mod
from gazebox import config, trace
from gazebox.model import GazeModel
from gazebox.selection import Rect, latest_selection
from gazebox.snap import Candidate

QtWidgets = pytest.importorskip("PySide6.QtWidgets")


class FakeTracker:
    def __init__(self, *a, **k):
        self.q = queue.SimpleQueue()
        self.error = None

    def start(self):
        pass

    def stop(self):
        pass

    def drain(self):
        out = []
        while not self.q.empty():
            out.append(self.q.get())
        return out


class Clock:
    """Stands in for time.monotonic, so a test decides what time it is."""

    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeKeys:
    def __init__(self, key_name, events):
        self.events = events

    def start(self):
        pass

    def stop(self):
        pass


@pytest.fixture
def qt_app():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return app


@pytest.fixture
def model():
    rng = np.random.default_rng(0)
    feats, targets = [], []
    for fy in np.linspace(0.05, 0.95, 5):
        for fx in np.linspace(0.05, 0.95, 5):
            for _ in range(20):
                x, y = fx * SCREEN[0], fy * SCREEN[1]
                feats.append(synthetic_features(x, y, rng, 0.002))
                targets.append((x, y))
    m = GazeModel.fit(np.array(feats), np.array(targets), SCREEN)
    m.error_px = 80.0
    return m


class OtherScreen:
    """Stands in for the Qt application when a test needs a screen of a size Qt does not offer here."""

    def __init__(self, width, height):
        from PySide6.QtCore import QRect

        self._geometry = QRect(0, 0, width, height)

    def primaryScreen(self):
        return self

    def geometry(self):
        return self._geometry


def make_app(monkeypatch, qt_app, model, snap=False, candidates=None, warp=False, pin_s=0.0, screen=None, **settings):
    monkeypatch.setattr(app_mod, "KeyListener", FakeKeys)
    moved = []
    monkeypatch.setattr(app_mod, "warp_cursor", lambda x, y: moved.append((x, y)))
    import gazebox.tracker

    monkeypatch.setattr(gazebox.tracker, "GazeTracker", FakeTracker)
    if screen is not None:
        qt_app = OtherScreen(*screen)
    screen_w = qt_app.primaryScreen().geometry().width()
    screen_h = qt_app.primaryScreen().geometry().height()
    frame = np.zeros((screen_h * 2, screen_w * 2, 3), dtype=np.uint8)
    frame[:, :, 1] = 120
    monkeypatch.setattr(app_mod, "grab_primary", lambda: frame)
    if candidates is not None:
        import gazebox.snap

        monkeypatch.setattr(gazebox.snap, "find_candidates", lambda rgb, model, effort: candidates)
    a = app_mod.GazeboxApp(
        config.Settings(snap=snap, min_hold_s=0.1, warp=warp, pin_s=pin_s, **settings), model, qt_app
    )
    a.clock = Clock()
    a.moved = moved
    return a


def look_and_hold(a, x, y, **features):
    """Press the key and look at (x, y) for one second. The key is still down afterwards."""
    t0 = a.clock.t
    a.keys.put(("down", t0))
    for i in range(31):
        a.tracker.q.put((t0 + i / 30, synthetic_features(x, y, **features)))
    a.clock.t = t0 + 1.0
    a.step()


def release(a, monkeypatch, t=None):
    """Let the key go (now, or at `t`) and run the delayed screenshot straight away."""
    shot = {}
    monkeypatch.setattr("PySide6.QtCore.QTimer.singleShot", lambda ms, fn: shot.setdefault("fn", fn))
    a.keys.put(("up", a.clock.t if t is None else t))
    a.step()
    shot["fn"]()


def tap(a):
    a.keys.put(("down", a.clock.t))
    a.keys.put(("up", a.clock.t + 0.05))
    a.clock.t += 0.06
    a.step()


def select_region(a, monkeypatch, fx=0.4, fy=0.5):
    """Hold, look and release once; returns the selected rect as a list."""
    look_and_hold(a, a.screen_w * fx, a.screen_h * fy)
    release(a, monkeypatch)
    return latest_selection()["rect"]


def select_and_snap(a, monkeypatch, fx=0.5, fy=0.5):
    """Select a region and let the AI answer arrive; returns the region rect as a list."""
    region = select_region(a, monkeypatch, fx, fy)
    a.pending.result(timeout=5)
    a.clock.t += 0.3
    a.step()
    return region


def clipboard_size():
    image = QtWidgets.QApplication.clipboard().image()
    return image.width(), image.height()


def test_hold_release_captures_region(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    sx, sy = a.screen_w * 0.4, a.screen_h * 0.5
    look_and_hold(a, sx, sy)
    assert a.machine.selecting and a.state.box is not None
    cx, cy = a.state.box.center
    assert abs(cx - sx) < 60 and abs(cy - sy) < 60
    shown = a.state.box

    release(a, monkeypatch)
    rec = latest_selection()
    assert rec["kind"] == "region"
    assert rec["rect"] == shown.as_list()  # exactly the box that was on screen
    x, y, w, h = rec["rect"]
    assert (w, h) == a.box_wh and abs(x + w / 2 - sx) < 60
    assert clipboard_size()[0] == 2 * w  # Retina-style 2x frame
    assert a.moved == []  # pointer untouched without --warp


def test_gaze_history_is_unfiltered(monkeypatch, qt_app, model):
    points = [(100.0, 100.0), (700.0, 600.0), (120.0, 90.0)]
    for show_gaze in (False, True):
        a = make_app(monkeypatch, qt_app, model, show_gaze=show_gaze)
        for i, (x, y) in enumerate(points):
            a.tracker.q.put((a.clock.t + i / 30, synthetic_features(x, y)))
        a.step()
        assert [(round(x), round(y)) for _, x, y in a.raw_history] == [
            tuple(round(v) for v in model.predict_point(synthetic_features(x, y))) for x, y in points
        ]
    # The smoothed point is only for the --show-gaze dot. It lags behind a jump;
    # the history does not.
    assert a.state.gaze == a.smoothed and abs(a.smoothed[0] - a.raw_history[-1][1]) > 20


def test_quick_look_press_release_captures_where_you_looked_not_where_you_looked_before(
    monkeypatch, qt_app, model
):
    a = make_app(monkeypatch, qt_app, model)
    a.machine.min_hold = 0.18
    before, target = (160.0, 200.0), (600.0, 420.0)
    t0 = a.clock.t
    # The eyes rest on `before`, reach `target` just as the key goes down, and the
    # key comes up a quarter of a second later.
    t = t0
    while t <= t0 + 1.25:
        x, y = target if t >= t0 + 1.0 else before
        a.tracker.q.put((t, synthetic_features(x, y)))
        t += 1 / 30
    a.keys.put(("down", t0 + 1.0))
    a.clock.t = t0 + 1.2
    a.step()
    a.clock.t = t0 + 1.26
    release(a, monkeypatch, t=t0 + 1.25)
    x, y, w, h = latest_selection()["rect"]
    assert abs(x + w / 2 - target[0]) < 40 and abs(y + h / 2 - target[1]) < 40


# ---- what you saw is what you get -----------------------------------------------

START, TARGET, AFTER = (200.0, 220.0), (600.0, 420.0), (240.0, 600.0)


def run_hold(a, monkeypatch, frames, down, up, now):
    """Step the app at 60 Hz, starting at `now`, through one hold of the key.

    `frames` are (time, features) for the camera. Returns the boxes painted
    while the key was down, as (time, Rect), and the Rect that was saved.
    """
    frames = list(frames)
    keys = [("down", down), ("up", up)]
    shot = {}
    monkeypatch.setattr("PySide6.QtCore.QTimer.singleShot", lambda ms, fn: shot.setdefault("fn", fn))
    painted = []
    while "fn" not in shot:
        assert now < up + 0.1, "the release was never handled"
        while frames and frames[0][0] <= now:
            a.tracker.q.put(frames.pop(0))
        while keys and keys[0][1] <= now:
            a.keys.put(keys.pop(0))
        a.clock.t = now
        a.step()
        if a.state.box is not None:
            painted.append((now, a.state.box))
        now += STEP_S
    shot["fn"]()
    return painted, Rect(*latest_selection()["rect"])


def run_scenario(a, monkeypatch, scenario, rng, base):
    """One simulated hold that starts at `base`; see run_hold for what comes back."""
    frames = [(base + t, synthetic_features(x, y)) for t, x, y in scenario.samples(rng, START, TARGET, AFTER)]
    now = base + float(rng.uniform(0, STEP_S))
    return run_hold(a, monkeypatch, frames, base + KEY_DOWN, base + scenario.release, now)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_the_saved_selection_is_the_box_that_was_painted(monkeypatch, qt_app, model, scenario):
    model.rms_x_px = model.rms_y_px = 80.5  # a 360 px box, the size the scenarios were simulated with
    a = make_app(monkeypatch, qt_app, model)
    a.machine.min_hold = 0.18
    rng = np.random.default_rng(5)
    seen_a_box = 0
    for trial in range(8):
        base = 100.0 * (trial + 1)
        painted, saved = run_scenario(a, monkeypatch, scenario, rng, base)
        if painted:
            seen_a_box += 1
            # The box on screen 80 ms before release; one that had only just
            # appeared is taken as it stood at release.
            cut = base + scenario.release - a.settings.settle_skip_s
            earlier = [box for t, box in painted if t <= cut]
            assert saved == (earlier[-1] if earlier else painted[-1][1])
        if scenario is not LEAVE_300:  # that one is on the edge; see test_selection.py
            cx, cy = saved.center
            assert a.box_wh == (360, 360) and np.hypot(cx - TARGET[0], cy - TARGET[1]) < 180
    assert seen_a_box >= 6


def test_a_quick_second_hold_somewhere_else_shows_and_captures_the_new_place(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    a.machine.min_hold = 0.18
    first_place, second_place = (150.0, 150.0), (650.0, 450.0)
    select_region(a, monkeypatch, first_place[0] / a.screen_w, first_place[1] / a.screen_h)
    assert np.hypot(*np.subtract(Rect(*latest_selection()["rect"]).center, first_place)) < 60

    # Two seconds later the eyes have been on the second place for half a second
    # when the key goes down, and it comes up a quarter of a second after that:
    # the box has only just appeared, and 80 ms before the release there was
    # none. Nothing of the first hold may be shown or captured in its place.
    down = a.clock.t + 2.0
    frames = [(down - 0.5 + i / 30, synthetic_features(*second_place)) for i in range(25)]
    painted, saved = run_hold(a, monkeypatch, frames, down, down + 0.25, now=down - 0.5)
    assert painted and painted[0][0] > down + 0.25 - a.settings.settle_skip_s
    for _, box in painted:
        assert np.hypot(*np.subtract(box.center, second_place)) < 60
    assert np.hypot(*np.subtract(saved.center, second_place)) < 60


def test_a_jittery_calibration_widens_the_dead_zone_of_a_steady_box_only(monkeypatch, qt_app, model):
    model.rms_x_px = model.rms_y_px = 53.66  # a 240 px box; a quarter of its side is 60 px
    model.jitter_px = 47.0
    assert make_app(monkeypatch, qt_app, model).box_wh == (240, 240)
    assert make_app(monkeypatch, qt_app, model).live.sticky.dead_zone == 94
    assert make_app(monkeypatch, qt_app, model, sticky_jitter=0.0).live.sticky.dead_zone == 60
    # A dragged box trails the gaze by its dead zone, so there it stays a quarter of the side.
    assert make_app(monkeypatch, qt_app, model, box_follow="drag").live.sticky.dead_zone == 60
    model.jitter_px = None  # a calibration that did not record it
    assert make_app(monkeypatch, qt_app, model).live.sticky.dead_zone == 60


def test_a_dragged_box_follows_at_once_and_the_capture_is_where_the_gaze_settled(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, box_follow="drag")
    t0 = a.clock.t
    a.keys.put(("down", t0))
    a.tracker.q.put((t0 + 0.09, synthetic_features(300.0, 400.0)))
    a.clock.t = t0 + 0.1
    a.step()
    assert a.state.box is not None  # on the first frame, as before: no waiting for a settled gaze
    first = a.state.box
    assert abs(first.center[0] - 300) < 20

    # The eyes move on to (500, 400) and rest there until the key comes up.
    for i in range(4, 31):
        a.tracker.q.put((t0 + i / 30, synthetic_features(500.0, 400.0)))
    a.clock.t = t0 + 1.0
    a.step()
    dragged = a.state.box
    assert first.center[0] < dragged.center[0] < 500 - min(a.box_wh) * a.settings.sticky_ratio / 2  # trailing

    release(a, monkeypatch)
    # The capture is the gaze as it settled inside the hold. The box on screen
    # trails behind it.
    saved = Rect(*latest_selection()["rect"])
    assert abs(saved.center[0] - 500) < 15 and abs(saved.center[1] - 400) < 15
    assert saved.center[0] - dragged.center[0] > 30


def test_a_dragged_box_drawn_from_gaze_before_the_hold_is_not_captured(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, box_follow="drag")
    t0 = a.clock.t
    a.tracker.q.put((t0 - 3.0, synthetic_features(400.0, 400.0)))  # the face was in view a while ago
    a.keys.put(("down", t0))
    a.clock.t = t0 + 0.5
    a.step()
    assert a.state.box is not None  # a dragged box sits on the last gaze there was, however old

    shots = []
    monkeypatch.setattr("PySide6.QtCore.QTimer.singleShot", lambda ms, fn: shots.append(fn))
    a.keys.put(("up", a.clock.t))
    a.step()
    assert shots == [] and latest_selection() is None
    assert a.state.status == "No gaze data: check camera and lighting"
    assert "No gaze data" in capsys.readouterr().out


# ---- hold-key safety --------------------------------------------------------------


def test_typing_a_chord_during_a_hold_drops_it_without_a_screenshot(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    look_and_hold(a, 400.0, 400.0)
    assert a.state.box is not None
    shots = []
    monkeypatch.setattr("PySide6.QtCore.QTimer.singleShot", lambda ms, fn: shots.append(fn))
    a.keys.put(("other", a.clock.t))
    a.step()
    assert a.state.box is None and not a.machine.selecting
    a.clock.t += 0.2
    a.keys.put(("up", a.clock.t))
    a.step()
    assert shots == [] and latest_selection() is None


def test_chord_cancel_can_be_turned_off(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, chord_cancel=False)
    look_and_hold(a, 400.0, 400.0)
    a.keys.put(("other", a.clock.t))
    a.step()
    assert a.state.box is not None and a.machine.selecting
    release(a, monkeypatch)
    assert latest_selection()["kind"] == "region"


def test_a_quick_chord_leaves_the_marker_alone(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, pin_s=20.0)
    rect = select_region(a, monkeypatch)
    a.machine.min_hold = 0.18
    a.clock.t += 1.0
    a.keys.put(("down", a.clock.t))  # right Option...
    a.keys.put(("other", a.clock.t + 0.04))  # ...plus a letter...
    a.keys.put(("up", a.clock.t + 0.09))  # ...and off again, quicker than a hold
    a.clock.t += 0.1
    a.step()
    assert a.state.pin is not None and a.state.pin.as_list() == rect


def test_a_lost_key_up_does_not_leave_the_box_following_the_eyes(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    look_and_hold(a, 400.0, 400.0)
    assert a.state.box is not None
    shots = []
    monkeypatch.setattr("PySide6.QtCore.QTimer.singleShot", lambda ms, fn: shots.append(fn))
    a.clock.t += a.settings.max_hold_s
    a.step()
    assert a.state.box is None and not a.machine.selecting
    assert shots == [] and latest_selection() is None


def test_no_gaze_gets_a_hint_after_a_moment_and_no_capture(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model)
    t0 = a.clock.t
    a.tracker.q.put((t0 - 3.0, synthetic_features(400.0, 400.0)))  # the face was in view a while ago
    a.keys.put(("down", t0))
    a.clock.t = t0 + 0.2
    a.step()
    assert a.machine.selecting and a.state.box is None and a.state.status == ""
    a.clock.t = t0 + 0.6
    a.step()
    assert a.state.box is None and a.state.status == "No gaze yet: is your face in view?"

    shots = []
    monkeypatch.setattr("PySide6.QtCore.QTimer.singleShot", lambda ms, fn: shots.append(fn))
    a.clock.t = t0 + 1.0
    a.keys.put(("up", a.clock.t))
    a.step()
    assert shots == [] and latest_selection() is None  # stale gaze is not captured
    assert a.state.status == "No gaze data: check camera and lighting"
    assert "No gaze data" in capsys.readouterr().out


# ---- AI snap: the first candidate is taken at once -----------------------------


def test_warp_moves_pointer_to_region_and_to_each_candidate_taken(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, warp=True)
    x, y, w, h = select_region(a, monkeypatch, 0.3, 0.6)
    assert a.moved == [(x + w / 2, y + h / 2)]
    assert "pointer moved" in a.state.status

    cands = [Candidate("OK button", 20, 40, 60, 20), Candidate("Cancel button", 120, 40, 60, 20)]
    b = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands, warp=True)
    select_region(b, monkeypatch, 0.5, 0.5)
    assert b.moved == []  # nothing moves while Claude is looking
    b.pending.result(timeout=5)
    b.step()
    tx, ty, tw, th = latest_selection()["rect"]
    assert (tw, th) == (30, 10)  # 60x20 physical px at 2x
    assert b.moved == [(tx + tw / 2, ty + th / 2)]  # straight to the first candidate
    tap(b)
    nx, ny, nw, nh = latest_selection()["rect"]
    assert b.moved[-1] == (nx + nw / 2, ny + nh / 2) and len(b.moved) == 2


def test_snap_takes_the_first_candidate_at_once_and_a_tap_takes_the_next(monkeypatch, qt_app, model):
    cands = [Candidate("Run button", 10, 10, 80, 40), Candidate("Stop button", 100, 10, 60, 30)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands)
    region = select_region(a, monkeypatch, 0.6, 0.3)
    assert latest_selection()["kind"] == "region"  # while Claude is looking
    assert clipboard_size() == (2 * a.box_wh[0], 2 * a.box_wh[1])

    a.pending.result(timeout=5)
    a.step()
    rec = latest_selection()
    assert rec["kind"] == "target" and rec["label"] == "Run button"  # no waiting, no confirming
    assert rec["other_candidates"] == ["Stop button"]
    assert rec["rect"][2] == 40  # 80 physical px at 2x
    assert rec["region_rect"] == region and rec["region_image"]
    assert clipboard_size() == (80, 40)
    assert [label for _, label in a.state.candidates] == ["Run button", "Stop button"]
    assert a.state.active == 0 and a.state.status == "tap = next · Esc = whole region"
    assert a.state.flash.as_list() == rec["rect"]  # the green box is on what was taken

    tap(a)
    rec = latest_selection()
    assert a.active == 1 and a.state.active == 1
    assert rec["kind"] == "target" and rec["label"] == "Stop button"
    assert rec["other_candidates"] == ["Run button"]
    assert clipboard_size() == (60, 30)
    assert a.state.flash.as_list() == rec["rect"]
    assert len(a.candidates) == 2  # still there for another tap


def test_a_second_snap_selection_takes_its_own_first_candidate(monkeypatch, qt_app, model):
    cands = [Candidate("Run button", 10, 10, 80, 40), Candidate("Stop button", 100, 10, 60, 30)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands)
    first_region = select_and_snap(a, monkeypatch, 0.3, 0.3)
    first = latest_selection()
    tap(a)
    a.clock.t += 5.0
    a.step()  # that review is over

    second_region = select_and_snap(a, monkeypatch, 0.7, 0.7)
    second = latest_selection()
    assert second_region != first_region
    assert second["kind"] == "target" and second["label"] == "Run button"
    assert second["id"] != first["id"] and second["image"] != first["image"]
    assert second["region_rect"] == second_region
    assert second["rect"][:2] == [second_region[0] + 5, second_region[1] + 5]  # 10 physical px at 2x
    tap(a)
    assert latest_selection()["label"] == "Stop button"
    assert latest_selection()["region_rect"] == second_region


def test_tapping_round_to_a_candidate_again_writes_no_new_files(monkeypatch, qt_app, model):
    cands = [Candidate("Run button", 10, 10, 80, 40), Candidate("Stop button", 100, 10, 60, 30)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands)
    select_and_snap(a, monkeypatch)
    first = latest_selection()
    tap(a)
    files = sorted(config.selections_dir().iterdir())
    assert len(files) == 6  # the region and two candidates, an image and a record each
    tap(a)
    assert latest_selection() == first and clipboard_size() == (80, 40)
    tap(a)
    assert latest_selection()["label"] == "Stop button"
    assert sorted(config.selections_dir().iterdir()) == files


def test_the_review_ends_quietly_and_changes_nothing(monkeypatch, qt_app, model):
    cands = [Candidate("Run button", 10, 10, 80, 40), Candidate("Stop button", 100, 10, 60, 30)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands)
    select_and_snap(a, monkeypatch)
    taken = latest_selection()
    files = sorted(config.selections_dir().iterdir())

    a.clock.t += a.settings.review_timeout_s - 0.1
    a.step()
    assert a.state.candidates  # still on screen: the green box does not time out before they do
    assert a.state.flash is not None

    a.clock.t += 0.2
    a.step()
    assert a.state.candidates == [] and a.state.region is None and a.state.flash is None
    assert a.state.status == ""  # nothing is announced
    assert latest_selection() == taken and clipboard_size() == (80, 40)
    assert sorted(config.selections_dir().iterdir()) == files

    tap(a)  # after the review a tap is a plain tap again
    assert latest_selection() == taken


def test_escape_during_review_goes_back_to_the_whole_region(monkeypatch, qt_app, model):
    cands = [Candidate("Run button", 10, 10, 80, 40), Candidate("Stop button", 100, 10, 60, 30)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands, warp=True)
    region = select_and_snap(a, monkeypatch)
    tap(a)
    assert latest_selection()["label"] == "Stop button"

    a.keys.put(("esc", a.clock.t))
    a.step()
    rec = latest_selection()
    assert rec["kind"] == "region" and rec["rect"] == region
    assert clipboard_size() == (2 * a.box_wh[0], 2 * a.box_wh[1])
    assert a.moved[-1] == (region[0] + region[2] / 2, region[1] + region[3] / 2)
    assert a.state.candidates == [] and a.state.flash.as_list() == region
    assert a.state.status == "Region copied · pointer moved"

    tap(a)  # the review is over: this does not bring a candidate back
    assert latest_selection()["kind"] == "region"


def test_candidates_that_arrive_while_the_key_is_down_wait_for_it(monkeypatch, qt_app, model):
    cands = [Candidate("Run button", 10, 10, 80, 40), Candidate("Stop button", 100, 10, 60, 30)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands)
    a.machine.min_hold = 0.18
    select_region(a, monkeypatch)
    a.pending.result(timeout=5)
    a.keys.put(("down", a.clock.t))  # a tap that began before the answer came
    a.step()
    assert a.state.candidates == [] and latest_selection()["kind"] == "region"

    a.clock.t += 0.05
    a.keys.put(("up", a.clock.t))
    a.step()
    # That tap was not aimed at candidates nobody had seen: the first one is taken.
    assert latest_selection()["label"] == "Run button" and a.state.active == 0
    tap(a)
    assert latest_selection()["label"] == "Stop button"
    a.clock.t += a.settings.review_timeout_s + 0.1
    a.step()
    assert a.state.candidates == []  # and the review still ends


def test_pin_keeps_a_marker_after_the_status_text_goes(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, pin_s=20.0)
    rect = select_region(a, monkeypatch)
    assert a.state.pin is not None and a.state.pin.as_list() == rect
    assert a.state.flash is None and a.state.status == "Region copied · marked"
    assert a.moved == []  # the pointer stays put: Skydive reads pointer movement as a takeover

    a.clock.t += app_mod.FLASH_S + 0.01  # the status text has had its moment
    a.step()
    assert a.state.status == "" and a.state.pin.as_list() == rect

    a.clock.t += 20.0  # and now the marker's time is up
    a.step()
    assert a.state.pin is None


def test_no_marker_without_pin(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    select_region(a, monkeypatch)
    assert a.state.pin is None and a.state.flash is not None and a.state.status == "Region copied"


def test_tap_escape_and_a_new_selection_all_clear_the_marker(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, pin_s=20.0)
    select_region(a, monkeypatch)
    a.clock.t += 1.0
    tap(a)
    assert a.state.pin is None and a.pin_until == 0.0

    select_region(a, monkeypatch)
    assert a.state.pin is not None
    a.keys.put(("esc", a.clock.t))
    a.step()
    assert a.state.pin is None

    select_region(a, monkeypatch)
    assert a.state.pin is not None
    a.keys.put(("down", a.clock.t))
    a.clock.t += 0.2
    a.step()  # a new hold starts: the old marker must not end up in the next screenshot
    assert a.state.pin is None and a.machine.selecting


def test_the_marker_follows_each_candidate_taken(monkeypatch, qt_app, model):
    cands = [Candidate("OK button", 20, 40, 60, 20), Candidate("Cancel button", 120, 40, 60, 20)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands, pin_s=20.0)
    region = select_region(a, monkeypatch, 0.5, 0.5)
    assert a.state.pin is None  # Claude is still looking: nothing to mark yet
    a.pending.result(timeout=5)
    a.step()
    first = latest_selection()["rect"]
    assert a.state.pin.as_list() == first and first != region  # the target, not the whole region
    assert a.state.flash is None and a.state.status == "tap = next · Esc = whole region"

    tap(a)
    second = latest_selection()["rect"]
    assert second != first and a.state.pin.as_list() == second

    a.clock.t += a.settings.review_timeout_s + 0.1
    a.step()  # the other candidates go, the marker stays where it is
    assert a.state.candidates == [] and a.state.status == ""
    assert a.state.pin.as_list() == second

    a.clock.t += 20.0
    a.step()
    assert a.state.pin is None


def test_a_marker_that_runs_out_during_review_leaves_the_candidates_up(monkeypatch, qt_app, model):
    cands = [Candidate("OK button", 20, 40, 60, 20), Candidate("Cancel button", 120, 40, 60, 20)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands, pin_s=1.0, review_timeout_s=5.0)
    select_and_snap(a, monkeypatch)
    a.clock.t += 1.1
    a.step()
    assert a.state.pin is None and len(a.state.candidates) == 2
    assert latest_selection()["label"] == "OK button"
    tap(a)
    assert latest_selection()["label"] == "Cancel button"
    assert a.state.pin.as_list() == latest_selection()["rect"]


def test_escape_during_review_moves_the_marker_back_to_the_region(monkeypatch, qt_app, model):
    cands = [Candidate("OK button", 20, 40, 60, 20)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands, pin_s=20.0)
    region = select_and_snap(a, monkeypatch)
    assert a.state.pin.as_list() == latest_selection()["rect"] != region
    a.keys.put(("esc", a.clock.t))
    a.step()
    assert latest_selection()["kind"] == "region"
    assert a.state.pin.as_list() == region and a.state.status == "Region copied · marked"
    a.keys.put(("esc", a.clock.t))  # a second Esc clears the marker, as it always did
    a.step()
    assert a.state.pin is None and latest_selection()["kind"] == "region"


def test_escape_cancels_while_claude_is_looking(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=[])
    look_and_hold(a, a.screen_w * 0.5, a.screen_h * 0.5)
    release(a, monkeypatch)
    assert a.state.region is not None and "looking" in a.state.status
    a.clock.t += 0.5
    a.keys.put(("esc", a.clock.t))
    a.step()
    assert a.state.region is None and a.state.status == ""


def test_overlay_paints_offscreen(qt_app):
    from gazebox.overlay import Overlay, OverlayState
    from gazebox.selection import Rect

    o = Overlay(qt_app.primaryScreen())
    o.set_state(
        OverlayState(
            region=Rect(100, 100, 300, 200),
            candidates=[(Rect(10, 10, 50, 30), "a label"), (Rect(80, 40, 60, 30), "b")],
            active=0,
            status="tap = next",
        )
    )
    img = o.grab().toImage()
    assert not img.isNull()


def test_marker_is_an_unfilled_frame_with_a_tag(qt_app):
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QColor, QImage, QRegion

    from gazebox.overlay import Overlay, OverlayState
    from gazebox.selection import Rect

    o = Overlay(qt_app.primaryScreen())
    o.resize(800, 600)
    o.state = OverlayState(pin=Rect(200, 200, 300, 200))
    img = QImage(o.size(), QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(QColor(0, 0, 0, 0))
    o.render(img, QPoint(), QRegion(), QtWidgets.QWidget.RenderFlag.DrawChildren)

    edge = img.pixelColor(350, 200)  # on the top edge of the frame
    assert (edge.red(), edge.green(), edge.blue()) == config.MARKER_RGB and edge.alpha() == 255
    assert img.pixelColor(350, 300).alpha() == 0  # the inside is left clear
    tag_rows = [y for y in range(160, 196) if img.pixelColor(215, y).alpha() == 255]
    assert tag_rows, "expected the tag above the top-left corner"

    # A frame that touches the top of the screen gets its tag underneath, so the
    # tag never sits on the thing that was selected.
    o.state = OverlayState(pin=Rect(300, 0, 200, 120))
    img.fill(QColor(0, 0, 0, 0))
    o.render(img, QPoint(), QRegion(), QtWidgets.QWidget.RenderFlag.DrawChildren)
    assert all(img.pixelColor(x, y).alpha() == 0 for x in range(310, 490, 6) for y in range(10, 110, 6))
    assert any(img.pixelColor(315, y).alpha() == 255 for y in range(126, 160))


def render(o):
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QColor, QImage, QRegion

    img = QImage(o.size(), QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(QColor(0, 0, 0, 0))
    o.render(img, QPoint(), QRegion(), QtWidgets.QWidget.RenderFlag.DrawChildren)
    return img


def test_a_candidate_label_never_covers_the_marker_tag(qt_app):
    from gazebox.overlay import Overlay, OverlayState

    o = Overlay(qt_app.primaryScreen())
    o.resize(800, 600)
    region = Rect(200, 150, 400, 300)
    candidates = [(Rect(40, 60, 120, 50), "Run button"), (Rect(220, 60, 120, 50), "Stop button")]
    for active, long_label in ((0, False), (1, False), (1, True)):
        if long_label:
            candidates[1] = (candidates[1][0], "a very long label " * 8)
        rect = candidates[active][0]
        marked = Rect(region.x + rect.x, region.y + rect.y, rect.w, rect.h)

        o.state = OverlayState(pin=marked)
        alone = render(o)
        o.state = OverlayState(
            region=region, candidates=candidates, active=active, pin=marked, status="tap = next · Esc = whole region"
        )
        review = render(o)

        tag = o._tag_rect(o._q(marked)).toAlignedRect()
        same = all(
            alone.pixel(x, y) == review.pixel(x, y)
            for x in range(tag.left() - 1, tag.right() + 2)
            for y in range(tag.top() - 1, tag.bottom() + 2)
        )
        assert same, "the tag a screen agent looks for was painted over"
        # The label is there, on the tag's line and beside it.
        y = tag.center().y()
        beside = [x for x in range(o.width()) if not tag.left() - 2 <= x <= tag.right() + 2]
        assert any(review.pixelColor(x, y).alpha() > 150 and alone.pixelColor(x, y).alpha() == 0 for x in beside)


def test_status_text_shows_even_when_there_is_no_box_to_hang_it_on(qt_app):
    from gazebox.overlay import Overlay, OverlayState

    o = Overlay(qt_app.primaryScreen())
    o.resize(800, 600)
    o.state = OverlayState(status="No gaze yet: is your face in view?")
    img = render(o)
    assert any(img.pixelColor(x, 300).alpha() > 150 for x in range(250, 550))
    o.state = OverlayState()
    assert all(render(o).pixelColor(x, 300).alpha() == 0 for x in range(0, 800, 4))


# ---- a box sized to contain the target ------------------------------------------


def test_the_box_is_sized_per_axis_and_the_selection_says_how_well_it_covers(monkeypatch, qt_app, model):
    model.rms_x_px, model.rms_y_px = 50.0, 80.0  # more error up and down than across, as usual
    a = make_app(monkeypatch, qt_app, model)
    assert a.box_wh == (224, 358)  # 2.24 x the RMS either side, on each axis
    assert a.live.sticky.dead_zone == 56  # a quarter of the shorter side

    look_and_hold(a, 400.0, 400.0)
    assert (a.state.box.w, a.state.box.h) == (224, 358)
    release(a, monkeypatch)
    rec = latest_selection()
    assert rec["rect"][2:] == [224, 358] and rec["box_wh"] == [224, 358]
    assert rec["expected_coverage"] == pytest.approx(0.95, abs=0.002)
    assert clipboard_size() == (448, 716)


def test_an_old_calibration_gets_a_square_box_from_its_mean_error(monkeypatch, qt_app, model):
    assert model.rms_x_px is None and model.error_px == 80.0  # what a 0.3 calibration file holds
    a = make_app(monkeypatch, qt_app, model)
    assert a.box_wh == (286, 286)  # 3.57 x the mean error, the same 95% rule
    select_region(a, monkeypatch)
    rec = latest_selection()
    assert rec["box_wh"] == [286, 286] and rec["expected_coverage"] == pytest.approx(0.95, abs=0.002)


def test_a_calibration_with_no_error_figure_gets_the_default_box(monkeypatch, qt_app, model):
    model.error_px = None
    a = make_app(monkeypatch, qt_app, model)
    assert a.box_wh == (360, 360) and a.coverage is None
    assert make_app(monkeypatch, qt_app, model, box_max_frac=0.4).box_wh == (320, 320)  # the cap holds for it too
    select_region(a, monkeypatch)
    rec = latest_selection()
    assert rec["box_wh"] == [360, 360] and rec["expected_coverage"] is None


def test_the_cap_is_a_share_of_the_screen_height_on_both_sides(monkeypatch, qt_app, model):
    model.rms_x_px, model.rms_y_px = 150.0, 190.0  # about 5 degrees: the box wants to be 671 x 850
    a = make_app(monkeypatch, qt_app, model, screen=SCREEN)
    assert (a.screen_w, a.screen_h) == (1440, 900)
    assert a.box_wh == (540, 540)  # 0.6 of the height, across as well
    assert make_app(monkeypatch, qt_app, model, screen=SCREEN, box_max_frac=0.5).box_wh == (450, 450)
    assert make_app(monkeypatch, qt_app, model, screen=(1728, 1117)).box_wh == (670, 670)  # a 16-inch screen
    assert 0.75 < a.coverage < 0.80  # the cap costs coverage, and the selection says so
    select_region(a, monkeypatch)
    rec = latest_selection()
    assert rec["rect"][2:] == [540, 540] and rec["expected_coverage"] == round(a.coverage, 3)


def start_app(a, monkeypatch):
    """What run_app does first: print the hints and, unless switched off, put the re-centre dot up."""
    monkeypatch.setattr(app_mod.signal, "signal", lambda *args: None)
    a.start()
    a.timer.stop()  # the tests step the app themselves


def test_start_up_says_so_when_the_box_is_capped(monkeypatch, qt_app, model, capsys):
    model.rms_x_px, model.rms_y_px = 150.0, 190.0
    a = make_app(monkeypatch, qt_app, model)
    start_app(a, monkeypatch)
    out = capsys.readouterr().out
    assert "box 480 x 480 px" in out
    assert "the box stops at its limit of 480 px a side" in out
    assert f"will contain what you look at about {a.coverage:.0%} of the time" in out
    assert "run `gazebox calibrate` again in better light" in out

    model.rms_x_px, model.rms_y_px = 50.0, 80.0
    start_app(make_app(monkeypatch, qt_app, model), monkeypatch)
    out = capsys.readouterr().out
    assert "box 224 x 358 px" in out and "of the time" not in out and "better light" not in out


def test_start_up_says_it_in_one_sentence_that_is_true_when_only_one_side_is_capped(monkeypatch, qt_app, model, capsys):
    model.rms_x_px, model.rms_y_px = 60.0, 130.0  # the box wants to be 268 x 582, and 540 is as tall as it gets
    a = make_app(monkeypatch, qt_app, model, screen=SCREEN)
    start_app(a, monkeypatch)
    lines = capsys.readouterr().out.splitlines()
    assert a.box_wh == (268, 540) and lines[0].endswith("box 268 x 540 px.")
    notice = lines[1]
    assert notice == (
        "This calibration is coarse, so the box stops at its limit of 540 px a side and will contain what you look "
        f"at about {a.coverage:.0%} of the time; run `gazebox calibrate` again in better light for a closer fit."
    )
    assert "largest" not in notice and "268" not in notice  # the box is not at its largest: only its height is
    assert notice.count(". ") == 0 and notice.endswith(".")  # one sentence


def test_cap_notice_only_speaks_when_the_box_covers_less_than_asked():
    assert app_mod.cap_notice(540, 0.76, 0.95).startswith("This calibration is coarse, so the box stops at its limit of 540 px a side")
    assert "about 76% of the time" in app_mod.cap_notice(540, 0.76, 0.95)
    assert app_mod.cap_notice(540, 0.9502, 0.95) == ""
    assert app_mod.cap_notice(540, 0.948, 0.95) == ""  # rounding, not the cap
    assert app_mod.cap_notice(540, 0.999, 0.95) == ""  # the minimum covers more
    assert app_mod.cap_notice(540, None, 0.95) == ""  # no error figure, nothing to promise


def test_box_coverage_and_box_min_reach_the_box(monkeypatch, qt_app, model, capsys):
    model.rms_x_px, model.rms_y_px = 50.0, 80.0
    assert make_app(monkeypatch, qt_app, model).box_wh == (224, 358)
    # 88% is what three times the mean error used to give: 1.87 x the RMS either side.
    tighter = make_app(monkeypatch, qt_app, model, box_coverage=0.88)
    assert tighter.box_wh == (187, 299) and tighter.coverage == pytest.approx(0.88, abs=0.003)
    select_region(tighter, monkeypatch)
    assert latest_selection()["box_wh"] == [187, 299]
    assert latest_selection()["expected_coverage"] == pytest.approx(0.88, abs=0.003)
    assert make_app(monkeypatch, qt_app, model, box_min=260).box_wh == (260, 358)
    assert make_app(monkeypatch, qt_app, model, box_min=100, box_coverage=0.5).box_wh == (105, 168)


def test_a_box_that_covers_what_was_asked_for_gets_no_notice_whatever_was_asked(monkeypatch, qt_app, model, capsys):
    model.rms_x_px, model.rms_y_px = 150.0, 190.0
    # Asked for 50%, the box is 316 x 400, under the cap of 480, and covers 50%.
    a = make_app(monkeypatch, qt_app, model, box_coverage=0.5)
    start_app(a, monkeypatch)
    out = capsys.readouterr().out
    assert a.box_wh == (316, 400) and "box 316 x 400 px" in out
    assert "coarse" not in out and "of the time" not in out
    # Asked for 80%, the cap bites and it covers less than that: the notice is about the 80% it was asked for.
    b = make_app(monkeypatch, qt_app, model, box_coverage=0.8)
    start_app(b, monkeypatch)
    assert b.box_wh == (480, 480) and b.coverage < 0.75
    assert f"about {b.coverage:.0%} of the time" in capsys.readouterr().out


def test_a_snapped_target_also_says_what_box_it_came_from(monkeypatch, qt_app, model):
    model.rms_x_px, model.rms_y_px = 50.0, 80.0
    cands = [Candidate("Run button", 10, 10, 80, 40)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands)
    select_and_snap(a, monkeypatch)
    rec = latest_selection()
    assert rec["kind"] == "target" and rec["box_wh"] == [224, 358]
    assert rec["expected_coverage"] == pytest.approx(0.95, abs=0.002)


# ---- re-centre from one dot ---------------------------------------------------------

# Today the user sits differently, and the model puts the gaze this far from
# where they really look.
OFF = (150.0, -100.0)
# What a re-centre keeps of the 180 px it measures (see recenter_look): the
# part put down to the model's own error at one dot, 0.5 x 80 px, is taken off.
KEEP = 1 - (40 / np.hypot(*OFF)) ** 2
CALIBRATION_HEAD = (0.5, 0.45, 0.0, 0.6)  # where synthetic_features puts the head unless told otherwise
MOVED_HEAD = (0.54, 0.45, 0.025, 0.6)  # about 3 cm to the side and a turn of 3 degrees
INVITE = "Look at the dot and tap the key · Esc skips"


def seen(x, y, head=MOVED_HEAD):
    """Camera features while the user looks at (x, y) on a day when they sit differently and the model is OFF."""
    return synthetic_features(x + OFF[0], y + OFF[1], head=head)


def asked_again(a):
    """How many px off the waiting dot says the last look was; None when it is not asking for another look."""
    said = re.fullmatch(r"(\d+) px off\? Look at the dot and tap the key again · Esc skips", a.state.dot_text)
    return int(said.group(1)) if said else None


def watch(a, features, seconds, fps=30):
    """`seconds` of camera frames, all showing `features`; the app steps along with the camera."""
    t0 = a.clock.t
    for i in range(1, int(round(seconds * fps)) + 1):
        a.clock.t = t0 + i / fps
        a.tracker.q.put((a.clock.t, features))
        a.step()


def wait(a, seconds):
    """Time goes by with no camera frames."""
    for _ in range(int(round(seconds * 30))):
        a.clock.t += 1 / 30
        a.step()


def double_tap(a):
    tap(a)
    a.clock.t += 0.1
    tap(a)


def dot_of(a):
    return (a.screen_w / 2, a.screen_h / 2)


def test_start_shows_a_dot_that_waits_for_a_tap_and_one_look_lines_the_predictions_up(
    monkeypatch, qt_app, model, capsys
):
    a = make_app(monkeypatch, qt_app, model)
    start_app(a, monkeypatch)
    out = capsys.readouterr().out
    assert "Look at the dot in the middle of the screen and tap [alt_r]" in out and "Esc skips it" in out
    assert a.state.dot == dot_of(a) and a.state.dot_text == INVITE
    assert a.offset == (0.0, 0.0)

    # The user is still reading what the terminal printed, some way below the
    # dot. However long that takes, nothing is measured: the dot waits.
    watch(a, seen(dot_of(a)[0] - 100, dot_of(a)[1] + 180), 6.0)
    assert a.state.dot == dot_of(a) and a.state.dot_text == INVITE and a.state.dot_progress == 0.0
    assert a.recentering is None and a.offset == (0.0, 0.0)

    # Now they look at it and tap the key.
    watch(a, seen(*dot_of(a)), 0.4)
    tap(a)
    assert a.recentering is not None and a.state.dot == dot_of(a) and a.state.dot_text == "Look at the dot"
    watch(a, seen(*dot_of(a)), 1.0)
    assert a.state.dot is not None and 0.5 < a.state.dot_progress < 0.6  # still collecting
    watch(a, seen(*dot_of(a)), 1.0)
    assert a.state.dot is None and a.recentering is None
    assert a.offset == pytest.approx((-OFF[0] * KEEP, -OFF[1] * KEEP), abs=6)
    # It says how far it moved things, so that a wrong re-centre shows.
    assert a.state.status == f"Re-centred: moved {np.hypot(*a.offset):.0f} px"
    assert 165 < np.hypot(*a.offset) < 177 and a.state.status in capsys.readouterr().out
    # Gaze recorded with the old offset, 180 px from the dot, is not kept for the next hold.
    assert 0 < len(a.raw_history) < 10
    assert all(np.hypot(x - dot_of(a)[0], y - dot_of(a)[1]) < 30 for _, x, y in a.raw_history)

    a.clock.t += app_mod.FLASH_S + 0.01
    a.step()
    assert a.state.status == ""  # said briefly, then gone

    # From here on a selection lands where the user looks, not 180 px from it.
    target = (300.0, 520.0)
    t0 = a.clock.t
    a.keys.put(("down", t0))
    for i in range(31):
        a.tracker.q.put((t0 + i / 30, seen(*target)))
    a.clock.t = t0 + 1.0
    a.step()
    release(a, monkeypatch)
    cx, cy = Rect(*latest_selection()["rect"]).center
    assert np.hypot(cx - target[0], cy - target[1]) < 30


@pytest.mark.parametrize("away", [(0, 200), (150, 150), (-250, 0), (0, 260)])
def test_eyes_resting_somewhere_else_while_the_start_up_dot_is_up_change_nothing(monkeypatch, qt_app, model, away):
    # Nothing is wrong with the calibration and the user sits as they did. The
    # dot comes up while they are busy with something `away` from it.
    a = make_app(monkeypatch, qt_app, model)
    start_app(a, monkeypatch)
    c = dot_of(a)
    watch(a, synthetic_features(c[0] + away[0], c[1] + away[1]), 3.0)
    assert a.offset == (0.0, 0.0) and a.state.status == "" and a.state.dot_text == INVITE

    target = (300.0, 420.0)
    look_and_hold(a, *target)
    release(a, monkeypatch)
    cx, cy = Rect(*latest_selection()["rect"]).center
    assert np.hypot(cx - target[0], cy - target[1]) < 10  # where the user looked, as before


def test_a_tap_with_the_eyes_somewhere_else_is_not_taken_for_an_offset(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model)
    start_app(a, monkeypatch)
    c = dot_of(a)
    capsys.readouterr()
    tap(a)  # to see what it does, or hoping the dot goes away
    watch(a, synthetic_features(c[0], c[1] + 200), 2.0)  # and back to what they were reading
    # 200 px is what a change of posture does, and the head is where it was at
    # calibration. One look is not enough for that: the dot stays and asks.
    assert a.offset == (0.0, 0.0) and a.recentering is None
    assert a.state.dot == c and asked_again(a) == pytest.approx(200, abs=2)
    assert a.state.dot_progress == 0.0 and a.state.status == ""
    assert a.state.dot_text in capsys.readouterr().out

    watch(a, synthetic_features(c[0], c[1] + 200), 5.0)  # it waits, as it did at the start
    assert a.state.dot == c and a.recentering is None and a.offset == (0.0, 0.0)

    tap(a)
    watch(a, synthetic_features(*c), 2.0)  # this time they do look at it
    assert a.state.dot is None and a.offset == (0.0, 0.0)
    assert a.state.status == "Re-centred: already lined up"


def test_the_question_counts_from_where_the_estimate_is_now(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    c = dot_of(a)
    double_tap(a)
    watch(a, seen(*c), 1.9)  # sat down differently, and re-centred for it
    assert a.state.status.startswith("Re-centred: moved 17")
    a.clock.t += 2.0
    a.step()
    double_tap(a)  # by accident, with the eyes on something 200 px below the dot
    watch(a, seen(c[0], c[1] + 200), 1.9)
    # The head is where it was at the re-centre, so this is not taken. Counted
    # from the calibration it would be 180 px; the user sees it 200 px off.
    assert a.state.dot == c and asked_again(a) == pytest.approx(197, abs=4)
    assert np.hypot(*a.offset) == pytest.approx(171, abs=4)


def test_recentered_text_says_how_far_things_moved():
    assert app_mod.recentered_text(171.4) == "Re-centred: moved 171 px"
    assert app_mod.recentered_text(0.6) == "Re-centred: moved 1 px"
    assert app_mod.recentered_text(0.4) == app_mod.recentered_text(0.0) == "Re-centred: already lined up"


def test_a_second_look_that_says_the_same_is_believed(monkeypatch, qt_app, model, capsys):
    # The estimate is 180 px off today and the head features are where they
    # were: other glasses, say, or the lamp on the other side.
    a = make_app(monkeypatch, qt_app, model)
    c = dot_of(a)
    on_the_dot = seen(*c, head=CALIBRATION_HEAD)
    double_tap(a)
    watch(a, on_the_dot, 1.9)
    assert a.offset == (0.0, 0.0) and a.state.dot == c and asked_again(a) == pytest.approx(180, abs=2)
    tap(a)
    assert a.state.dot_text == "Look at the dot" and a.recentering is not None
    watch(a, on_the_dot, 2.0)
    assert a.state.dot is None
    assert a.offset == pytest.approx((-OFF[0] * KEEP, -OFF[1] * KEEP), abs=6)
    assert a.state.status == f"Re-centred: moved {np.hypot(*a.offset):.0f} px"

    # With that offset in use, the same look again is no change, and is taken at once.
    a.clock.t += 2.0
    a.step()
    double_tap(a)
    watch(a, on_the_dot, 1.9)
    assert a.state.dot is None and a.state.status == "Re-centred: already lined up"


def test_a_second_look_somewhere_else_is_asked_about_again(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    c = dot_of(a)
    double_tap(a)
    watch(a, synthetic_features(c[0], c[1] + 200), 1.9)
    assert asked_again(a) == pytest.approx(200, abs=2)
    tap(a)
    watch(a, synthetic_features(c[0] - 180, c[1]), 2.0)  # reading on, somewhere else by now
    assert a.offset == (0.0, 0.0) and a.state.dot == c and asked_again(a) == pytest.approx(180, abs=2)
    tap(a)
    watch(a, synthetic_features(c[0] - 180, c[1]), 2.0)  # twice the same: that one is believed
    assert a.state.dot is None and a.offset[0] == pytest.approx(180 * (1 - (40 / 180) ** 2), abs=6)


def test_escape_or_a_hold_takes_the_question_away_and_the_first_look_with_it(monkeypatch, qt_app, model):
    for leave in ("esc", "hold"):
        a = make_app(monkeypatch, qt_app, model)
        c = dot_of(a)
        on_the_dot = seen(*c, head=CALIBRATION_HEAD)
        double_tap(a)
        watch(a, on_the_dot, 1.9)
        assert asked_again(a) == pytest.approx(180, abs=2)
        if leave == "esc":
            a.keys.put(("esc", a.clock.t))
            a.step()
            assert a.state == a._State()
        else:
            look_and_hold(a, 300.0, 300.0)
            assert a.state.dot is None and a.state.box is not None
            release(a, monkeypatch)
            a.clock.t += 2.0
            a.step()
        assert a.offset == (0.0, 0.0)
        # Asked for afresh, the same look is a first look again.
        double_tap(a)
        watch(a, on_the_dot, 1.9)
        assert a.offset == (0.0, 0.0) and asked_again(a) == pytest.approx(180, abs=2)


def test_a_waiting_dot_goes_away_by_itself(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model)
    start_app(a, monkeypatch)
    capsys.readouterr()
    watch(a, seen(300.0, 300.0), 19.8)  # at work on something else
    assert a.state.dot is not None
    watch(a, seen(300.0, 300.0), 0.4)
    assert a.state == a._State() and a.recentering is None and a.offset == (0.0, 0.0)  # and says nothing on screen
    assert "Re-centre skipped. Double-tap [alt_r] to do it later." in capsys.readouterr().out
    tap(a)  # a tap is an ordinary tap again
    watch(a, seen(*dot_of(a)), 2.0)
    assert a.state.dot is None and a.offset == (0.0, 0.0)

    # The same for the dot that asks for a second look.
    b = make_app(monkeypatch, qt_app, model)
    double_tap(b)
    watch(b, seen(*dot_of(b), head=CALIBRATION_HEAD), 1.9)
    assert asked_again(b) == pytest.approx(180, abs=2)
    watch(b, seen(300.0, 300.0), 20.2)
    assert b.state == b._State() and b.offset == (0.0, 0.0) and b.unconfirmed is None

    # With the double tap switched off there is no later to point to.
    c = make_app(monkeypatch, qt_app, model, double_tap_s=0.0)
    start_app(c, monkeypatch)
    capsys.readouterr()
    wait(c, 20.2)
    assert c.state.dot is None and capsys.readouterr().out == "Re-centre skipped.\n"


def test_without_the_recenter_the_same_selection_is_off_by_the_whole_shift(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    target = (300.0, 520.0)
    t0 = a.clock.t
    a.keys.put(("down", t0))
    for i in range(31):
        a.tracker.q.put((t0 + i / 30, seen(*target)))
    a.clock.t = t0 + 1.0
    a.step()
    release(a, monkeypatch)
    cx, cy = Rect(*latest_selection()["rect"]).center
    assert np.hypot(cx - target[0], cy - target[1]) > 150


def test_the_offset_is_added_to_every_prediction_and_the_result_stays_on_screen(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    a.offset = (-120.0, 80.0)
    points = [(500.0, 300.0), (60.0, 850.0)]
    for i, (x, y) in enumerate(points):
        a.tracker.q.put((a.clock.t + i / 30, synthetic_features(x, y)))
    a.step()
    (_, x0, y0), (_, x1, y1) = a.raw_history
    px, py = model.predict_point(synthetic_features(*points[0]))
    assert (x0, y0) == pytest.approx((px - 120, py + 80))
    assert x1 == 0.0 and y1 == model.screen[1] - 1  # pushed off the screen by the offset, and held at its edge


def test_the_dot_waits_for_the_camera(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    start_app(a, monkeypatch)
    tap(a)  # at once, before the camera has shown anything
    wait(a, 3.0)  # the camera is still starting up
    assert a.state.dot is not None and a.state.dot_progress == 0.0
    watch(a, seen(*dot_of(a)), 1.7)
    assert a.state.dot is not None  # the clock started with the first frame
    watch(a, seen(*dot_of(a)), 0.2)
    assert a.state.dot is None and a.state.status.startswith("Re-centred: moved")


def test_no_face_after_the_tap_takes_the_dot_down_and_says_what_to_do(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model)
    start_app(a, monkeypatch)
    tap(a)
    wait(a, 7.9)
    assert a.state.dot is not None
    wait(a, 0.2)
    assert a.state.dot is None and a.recentering is None and a.offset == (0.0, 0.0)
    assert a.state.status == "No face in view, so no re-centre. Double-tap to try again."
    assert "No face in view" in capsys.readouterr().out
    wait(a, 2.5)
    assert a.state.status != ""  # long enough to read
    wait(a, 0.6)
    assert a.state.status == ""


@pytest.mark.parametrize("tapped", [False, True], ids=["waiting", "collecting"])
def test_a_camera_that_cannot_open_takes_the_dot_down_at_once(monkeypatch, qt_app, model, capsys, tapped):
    a = make_app(monkeypatch, qt_app, model)
    start_app(a, monkeypatch)
    if tapped:
        tap(a)
    a.tracker.error = "cannot open camera 0"
    a.step()
    assert a.state.dot is None and a.recentering is None
    assert "error: cannot open camera 0" in capsys.readouterr().out
    wait(a, 25.0)
    assert "Re-centre skipped" not in capsys.readouterr().out  # the dot was gone already


@pytest.mark.parametrize("tapped", [False, True], ids=["waiting", "collecting"])
def test_escape_skips_the_dot(monkeypatch, qt_app, model, capsys, tapped):
    a = make_app(monkeypatch, qt_app, model)
    start_app(a, monkeypatch)
    if tapped:
        tap(a)
    watch(a, seen(*dot_of(a)), 1.2)
    a.keys.put(("esc", a.clock.t))
    a.step()
    assert a.state.dot is None and a.recentering is None
    watch(a, seen(*dot_of(a)), 2.0)
    assert a.offset == (0.0, 0.0) and a.state.status == ""  # nothing was applied, nothing is said
    tap(a)  # and a tap no longer starts anything
    watch(a, seen(*dot_of(a)), 25.0)
    assert a.offset == (0.0, 0.0) and a.state.dot is None
    assert "Re-centre" not in capsys.readouterr().out.split("Ctrl+C to quit.")[1]


@pytest.mark.parametrize("tapped", [False, True], ids=["waiting", "collecting"])
def test_a_hold_during_the_dot_takes_over(monkeypatch, qt_app, model, capsys, tapped):
    a = make_app(monkeypatch, qt_app, model)
    start_app(a, monkeypatch)
    if tapped:
        tap(a)
        a.clock.t += 0.6  # not a second tap
    watch(a, seen(*dot_of(a)), 0.5)
    look_and_hold(a, 300.0, 300.0)  # the user got straight to work
    assert a.state.dot is None and a.recentering is None and a.state.box is not None
    release(a, monkeypatch)
    assert latest_selection()["kind"] == "region" and a.offset == (0.0, 0.0)
    watch(a, seen(*dot_of(a)), 2.0)
    assert a.offset == (0.0, 0.0) and a.state.dot is None
    tap(a)  # the dot is not waiting any more, so a tap is an ordinary tap
    watch(a, seen(*dot_of(a)), 25.0)
    assert a.offset == (0.0, 0.0) and a.state.dot is None
    assert "Re-centre" not in capsys.readouterr().out.split("Ctrl+C to quit.")[1]


def test_no_dot_at_start_when_recenter_is_off(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    out = capsys.readouterr().out
    assert a.state.dot is None and a.recentering is None
    assert "Look at the dot" not in out
    assert "Double-tap [alt_r] to re-centre" in out  # that still works
    watch(a, seen(*dot_of(a)), 2.5)
    assert a.offset == (0.0, 0.0)
    double_tap(a)
    assert a.state.dot == dot_of(a)


def test_an_unknown_recenter_setting_is_refused(monkeypatch, qt_app, model):
    with pytest.raises(ValueError, match="recenter must be one of start, off"):
        make_app(monkeypatch, qt_app, model, recenter="always")


def test_a_double_tap_recenters_on_demand(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    watch(a, seen(500.0, 500.0), 1.0)  # at work, looking somewhere
    tap(a)
    assert a.state.dot is None  # one tap is one tap
    a.clock.t += 0.1
    tap(a)
    assert a.state.dot == dot_of(a) and a.state.dot_text == "Look at the dot"
    watch(a, seen(*dot_of(a)), 1.9)
    assert a.state.dot is None and a.state.status.startswith("Re-centred: moved 17")
    assert a.offset == pytest.approx((-OFF[0] * KEEP, -OFF[1] * KEEP), abs=6)


def test_a_double_tap_while_the_dot_is_up_does_not_start_it_over(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    double_tap(a)
    watch(a, seen(*dot_of(a)), 1.2)
    double_tap(a)  # impatient
    assert a.state.dot is not None
    watch(a, seen(*dot_of(a)), 0.5)
    # 1.8 s after the first frame, not later
    assert a.state.dot is None and a.state.status.startswith("Re-centred: moved")


def test_a_double_tap_on_the_waiting_dot_starts_it_once(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    start_app(a, monkeypatch)
    watch(a, seen(*dot_of(a)), 0.5)
    tap(a)
    first = a.recentering
    assert first is not None
    a.clock.t += 0.1
    tap(a)  # the habit from re-centring later on
    assert a.recentering is first and a.state.dot_text == "Look at the dot"
    watch(a, seen(*dot_of(a)), 1.9)
    assert a.state.dot is None and a.state.status.startswith("Re-centred: moved")
    tap(a)  # later on a tap is an ordinary tap again
    assert a.state.dot is None and a.recentering is None


def test_the_start_up_dot_needs_no_double_tap(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, double_tap_s=0.0)
    start_app(a, monkeypatch)
    assert "Double-tap" not in capsys.readouterr().out
    assert a.state.dot_text == INVITE
    tap(a)
    watch(a, seen(*dot_of(a)), 2.0)
    assert a.state.status.startswith("Re-centred: moved")


def test_a_recenter_request_is_ignored_while_something_is_on_screen(monkeypatch, qt_app, model):
    from gazebox.hotkey import Action

    a = make_app(monkeypatch, qt_app, model, pin_s=20.0)
    select_region(a, monkeypatch)
    assert a.state.pin is not None
    a.handle(Action.RECENTER, a.clock.t)  # however it got here, a marker is up
    assert a.state.dot is None and a.recentering is None and a.state.pin is not None

    cands = [Candidate("Run button", 10, 10, 80, 40), Candidate("Stop button", 100, 10, 60, 30)]
    b = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands)
    select_and_snap(b, monkeypatch)
    b.handle(Action.RECENTER, b.clock.t)
    assert b.state.dot is None and b.recentering is None and len(b.state.candidates) == 2


def test_after_escape_from_a_slow_answer_a_double_tap_recenters(monkeypatch, qt_app, model):
    import threading

    import gazebox.snap

    answer = threading.Event()
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=[])
    monkeypatch.setattr(gazebox.snap, "find_candidates", lambda rgb, model, effort: answer.wait(5) and [])
    select_region(a, monkeypatch)
    try:
        a.keys.put(("esc", a.clock.t))
        a.step()
        assert a.state.region is None and a.pending is not None  # cancelled; the request is still out
        a.clock.t += 0.5
        double_tap(a)
        assert a.state.dot == dot_of(a)  # nothing is on screen, so nothing stands in the way
    finally:
        answer.set()


def test_two_slow_taps_do_not_recenter(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    tap(a)
    a.clock.t += 0.5
    tap(a)
    assert a.state.dot is None and a.recentering is None


def test_a_double_tap_on_a_marker_only_clears_the_marker(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, pin_s=20.0)
    select_region(a, monkeypatch)
    a.clock.t += 1.0
    assert a.state.pin is not None
    double_tap(a)
    assert a.state.pin is None and a.state.dot is None and a.recentering is None
    a.clock.t += 1.0
    double_tap(a)  # with nothing on screen it is a request
    assert a.state.dot == dot_of(a)


def test_taps_on_candidates_take_the_next_one_and_never_recenter(monkeypatch, qt_app, model):
    cands = [Candidate("Run button", 10, 10, 80, 40), Candidate("Stop button", 100, 10, 60, 30)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands)
    select_and_snap(a, monkeypatch)
    double_tap(a)
    assert a.state.dot is None and a.recentering is None
    assert latest_selection()["label"] == "Run button" and len(a.state.candidates) == 2  # round once


def test_a_double_tap_while_claude_is_looking_does_nothing(monkeypatch, qt_app, model):
    import threading

    answer = threading.Event()
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=[])
    import gazebox.snap

    monkeypatch.setattr(gazebox.snap, "find_candidates", lambda rgb, model, effort: answer.wait(5) and [])
    select_region(a, monkeypatch)
    try:
        assert a.pending is not None and "looking" in a.state.status
        double_tap(a)
        assert a.state.dot is None and a.recentering is None
        assert a.state.region is not None and "looking" in a.state.status
    finally:
        answer.set()


def test_a_failed_recenter_says_so_and_keeps_the_previous_offset(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model)
    double_tap(a)
    watch(a, seen(*dot_of(a)), 1.9)
    good = a.offset
    assert a.state.status.startswith("Re-centred: moved") and np.hypot(*good) > 100
    a.clock.t += 2.0
    a.step()

    # The dot comes up again, and the user goes on reading in the bottom left corner.
    double_tap(a)
    watch(a, seen(40.0, 760.0), 1.9)
    failed = "Could not re-centre. Look at the dot, or run gazebox calibrate"
    assert a.state.dot is None and a.state.status == failed
    assert failed in capsys.readouterr().out
    assert a.offset == good
    wait(a, 2.5)
    assert a.state.status == failed  # it asks for something, so it stays long enough to read
    wait(a, 0.6)
    assert a.state.status == ""

    # Eyes wandering about instead of resting on the dot.
    double_tap(a)
    for i in range(57):
        x = dot_of(a)[0] + (150 if i % 12 < 6 else -150)
        watch(a, seen(x, dot_of(a)[1]), 1 / 30)
    assert a.state.status == failed and a.offset == good


def test_a_double_tap_while_a_notice_is_up_keeps_the_dot_until_the_recenter_ends(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    double_tap(a)
    watch(a, seen(40.0, 760.0), 1.9)  # not looking at the dot
    assert a.state.status.startswith("Could not re-centre")
    wait(a, 2.0)  # the notice has a second left
    double_tap(a)
    assert a.state.dot == dot_of(a) and a.state.status == ""
    watch(a, seen(*dot_of(a)), 1.5)  # the time the notice would have run out comes and goes
    assert a.state.dot == dot_of(a) and a.recentering is not None and a.state.dot_progress > 0.7
    watch(a, seen(*dot_of(a)), 0.4)
    assert a.state.dot is None and a.state.status.startswith("Re-centred: moved")


def test_a_dot_that_asks_again_is_not_taken_down_by_a_notice_running_out(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    double_tap(a)
    watch(a, seen(40.0, 760.0), 1.9)
    assert a.state.status.startswith("Could not re-centre")
    wait(a, 0.9)
    double_tap(a)
    watch(a, seen(*dot_of(a), head=CALIBRATION_HEAD), 1.9)  # the notice would have run for a moment longer
    assert asked_again(a) == pytest.approx(180, abs=2)
    wait(a, 3.0)
    assert a.state.dot == dot_of(a) and asked_again(a) == pytest.approx(180, abs=2)


def test_the_filtered_gaze_starts_afresh_after_a_recenter(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, show_gaze=True)
    double_tap(a)
    while a.recentering is not None:
        watch(a, seen(*dot_of(a)), 1 / 30)
    assert a.state.status.startswith("Re-centred: moved")
    # What the filter had was 170 px from here. Carried on from, it would
    # drag the debug dot (and a dragged box) across the screen for a moment.
    assert a.smoothed is None
    watch(a, seen(*dot_of(a)), 1 / 30)
    assert a.smoothed == pytest.approx(a.raw_history[-1][1:], abs=0.01)
    assert np.hypot(a.smoothed[0] - dot_of(a)[0], a.smoothed[1] - dot_of(a)[1]) < 15


def test_a_face_that_was_seen_and_then_lost_gets_the_failure_text_not_the_no_face_text(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    double_tap(a)
    watch(a, seen(*dot_of(a)), 0.5)  # the camera sees the face while the eyes are on their way
    wait(a, 1.5)  # and then loses it: a hand, or a turn of the head
    assert a.state.dot is None and a.offset == (0.0, 0.0)
    assert a.state.status == "Could not re-centre. Look at the dot, or run gazebox calibrate"


# ---- noticing that the user has moved ---------------------------------------------


def test_sitting_differently_widens_the_box_and_the_next_hold_says_so(monkeypatch, qt_app, model):
    model.rms_x_px, model.rms_y_px = 50.0, 80.0
    a = make_app(monkeypatch, qt_app, model)
    assert a.box_wh == (224, 358)
    watch(a, synthetic_features(400.0, 400.0), 2.0)
    assert not a.posture.moved

    watch(a, synthetic_features(400.0, 400.0, head=MOVED_HEAD), 6.0)
    assert a.posture.moved
    # Nothing happens by itself: no dot, no message, nothing on screen.
    assert a.state == a._State() and a.recentering is None

    t0 = a.clock.t
    a.keys.put(("down", t0))
    for i in range(31):
        a.tracker.q.put((t0 + i / 30, synthetic_features(400.0, 400.0, head=MOVED_HEAD)))
    a.clock.t = t0 + 1.0
    a.step()
    # Half as wide again, and no taller than the cap (0.6 of the 800 px screen).
    assert (a.state.box.w, a.state.box.h) == (336, 480)
    assert a.state.status == "You have moved since calibrating. Double-tap to re-centre."
    assert a.live.sticky.dead_zone == 84  # a quarter of the shorter side, as before
    release(a, monkeypatch)
    rec = latest_selection()
    assert rec["rect"][2:] == [336, 480] and rec["box_wh"] == [336, 480]  # the wider box is the one captured
    # The box grew to keep up with an error half as large again. Across it
    # did; the cap kept it shorter than that, so it covers a little less.
    assert 0.90 < rec["expected_coverage"] < 0.945


@pytest.mark.parametrize("away_s", [4.5, 8.0])
@pytest.mark.parametrize("back_s", [0.5, 2.0])
def test_a_hold_right_after_a_long_look_away_gets_the_ordinary_box(monkeypatch, qt_app, model, away_s, back_s):
    a = make_app(monkeypatch, qt_app, model)
    turned = (0.52, 0.45, 0.25, 0.6)  # towards a phone or a second screen, the face still in view
    watch(a, synthetic_features(400.0, 400.0), 3.0)
    watch(a, synthetic_features(400.0, 400.0, head=turned), away_s)
    assert a.posture.moved  # for as long as that lasts
    watch(a, synthetic_features(400.0, 400.0), back_s)
    look_and_hold(a, 400.0, 400.0)
    assert (a.state.box.w, a.state.box.h) == a.box_wh == (286, 286) and a.state.status == ""
    release(a, monkeypatch)
    assert latest_selection()["box_wh"] == [286, 286]


def test_a_head_that_moved_about_during_calibration_is_not_told_it_has_moved(monkeypatch, qt_app, model):
    moved = synthetic_features(400.0, 400.0, head=MOVED_HEAD)
    model.head_mean = np.array(CALIBRATION_HEAD)
    model.head_std = np.array([0.002, 0.002, 0.003, 0.003])  # sat still for the dots
    still = make_app(monkeypatch, qt_app, model)
    watch(still, moved, 8.0)
    assert still.posture.moved
    model.head_std = np.array([0.02, 0.01, 0.012, 0.01])  # was all over the place, and is no further off now
    lively = make_app(monkeypatch, qt_app, model)
    watch(lively, moved, 8.0)
    assert not lively.posture.moved
    look_and_hold(lively, 400.0, 400.0)
    assert (lively.state.box.w, lively.state.box.h) == lively.box_wh and lively.state.status == ""


def test_a_recenter_makes_this_posture_the_reference_and_takes_the_widening_off(monkeypatch, qt_app, model):
    model.rms_x_px, model.rms_y_px = 50.0, 80.0
    a = make_app(monkeypatch, qt_app, model)
    here = synthetic_features(*dot_of(a), head=MOVED_HEAD)
    watch(a, here, 6.0)
    assert a.posture.moved

    double_tap(a)
    watch(a, here, 1.9)
    assert a.state.status == "Re-centred: already lined up"
    assert not a.posture.moved
    np.testing.assert_allclose(a.posture.reference, MOVED_HEAD)

    watch(a, here, 6.0)  # still sitting like this: that is no longer news
    assert not a.posture.moved
    look_and_hold(a, 400.0, 400.0)
    assert (a.state.box.w, a.state.box.h) == (224, 358) and a.state.status == ""
    release(a, monkeypatch)
    assert latest_selection()["box_wh"] == [224, 358]


def test_the_reference_is_where_the_head_was_while_the_dot_was_being_looked_at(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    # The head is still coming round when the eyes are on the dot already. It
    # comes to rest a third of a second into the frames the offset is measured on.
    turning = (0.52, 0.45, 0.012, 0.6)
    watch(a, synthetic_features(*dot_of(a), head=turning), 1.0)
    double_tap(a)
    watch(a, synthetic_features(*dot_of(a), head=turning), 1.1)
    watch(a, synthetic_features(*dot_of(a), head=MOVED_HEAD), 0.8)
    assert a.state.status == "Re-centred: already lined up"
    # Most of those frames, though not most of the last two seconds.
    np.testing.assert_allclose(a.posture.reference, MOVED_HEAD)


def test_a_failed_recenter_leaves_the_widening_in_place(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    watch(a, synthetic_features(400.0, 400.0, head=MOVED_HEAD), 6.0)
    double_tap(a)
    watch(a, synthetic_features(20.0, 780.0, head=MOVED_HEAD), 1.9)  # not looking at the dot
    assert a.state.status.startswith("Could not re-centre")
    assert a.posture.moved
    np.testing.assert_allclose(a.posture.reference, model.head_reference())


def test_a_steady_user_gets_the_calibrated_box_and_no_hint(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    rng = np.random.default_rng(0)
    for _ in range(300):  # ten seconds of ordinary sitting
        head = np.array([0.5, 0.45, 0.0, 0.6]) + rng.normal(0, 0.004, 4)
        watch(a, synthetic_features(400.0, 400.0, head=tuple(head)), 1 / 30)
    assert not a.posture.moved
    look_and_hold(a, 400.0, 400.0)
    assert (a.state.box.w, a.state.box.h) == a.box_wh and a.state.status == ""


def test_the_box_keeps_its_size_for_the_whole_hold(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    moved = synthetic_features(400.0, 400.0, head=MOVED_HEAD)
    watch(a, synthetic_features(400.0, 400.0), 1.0)
    a.keys.put(("down", a.clock.t))
    watch(a, moved, 7.0)  # the user shifts in the chair with the key down
    assert a.posture.moved and a.machine.selecting
    assert (a.state.box.w, a.state.box.h) == a.box_wh and a.state.status == ""
    release(a, monkeypatch)
    assert latest_selection()["box_wh"] == list(a.box_wh)

    a.clock.t += 0.5
    a.keys.put(("down", a.clock.t))
    watch(a, moved, 1.0)
    assert a.state.box.w > a.box_wh[0] and a.state.status.startswith("You have moved")


def test_the_posture_check_can_be_switched_off_or_left_without_widening(monkeypatch, qt_app, model):
    moved = synthetic_features(400.0, 400.0, head=MOVED_HEAD)
    off = make_app(monkeypatch, qt_app, model, posture_threshold=0.0)
    watch(off, moved, 8.0)
    assert not off.posture.moved
    look_and_hold(off, 400.0, 400.0)
    assert (off.state.box.w, off.state.box.h) == off.box_wh and off.state.status == ""

    hint_only = make_app(monkeypatch, qt_app, model, posture_widen=1.0)
    watch(hint_only, moved, 8.0)
    look_and_hold(hint_only, 400.0, 400.0, head=MOVED_HEAD)
    assert (hint_only.state.box.w, hint_only.state.box.h) == hint_only.box_wh
    assert hint_only.state.status.startswith("You have moved")

    no_double_tap = make_app(monkeypatch, qt_app, model, double_tap_s=0.0)
    watch(no_double_tap, moved, 8.0)
    look_and_hold(no_double_tap, 400.0, 400.0, head=MOVED_HEAD)
    assert no_double_tap.state.status == "You have moved since calibrating."  # no promise it cannot keep
    release(no_double_tap, monkeypatch)
    double_tap(no_double_tap)
    assert no_double_tap.state.dot is None


def test_what_the_dot_says_fits_under_it(qt_app):
    from gazebox.overlay import Overlay

    o = Overlay(qt_app.primaryScreen())
    for text in (
        app_mod.RECENTER_INVITE,
        app_mod.RECENTER_PROMPT,
        app_mod.RECENTER_UNSURE.format(px=1234.0),
        app_mod.recentered_text(1234.0),
    ):
        assert o._pill_size(text)[0] == text  # not cut short


def test_overlay_draws_the_recenter_dot_and_its_text(qt_app):
    from gazebox.overlay import Overlay, OverlayState

    o = Overlay(qt_app.primaryScreen())
    o.resize(800, 600)
    o.state = OverlayState(dot=(400.0, 300.0), dot_text="Look at the dot")
    img = render(o)
    centre = img.pixelColor(400, 300)
    assert (centre.red(), centre.green(), centre.blue(), centre.alpha()) == (255, 255, 255, 255)
    assert img.pixelColor(400 + 30, 300).alpha() > 200  # the ring, wide open at the start
    assert img.pixelColor(400 + 18, 300).alpha() == 0  # and clear between ring and dot
    text_rows = [y for y in range(335, 380) if img.pixelColor(400, y).alpha() > 150]
    assert text_rows, "expected the text under the dot"
    assert all(img.pixelColor(x, 300).alpha() == 0 for x in range(0, 360, 5))  # nothing else on screen

    o.state = OverlayState(dot=(400.0, 300.0), dot_text="Look at the dot", dot_progress=1.0)
    closed = render(o)
    assert closed.pixelColor(400 + 30, 300).alpha() == 0 and closed.pixelColor(400 + 11, 300).alpha() > 200

    o.state = OverlayState(dot=(790.0, 590.0), dot_text="Look at the dot")  # in a corner: the text stays on screen
    assert any(render(o).pixelColor(x, 585).alpha() > 150 for x in range(600, 760, 4))


# ---- the whole chain, with a head that really moves --------------------------------


def selections_that_contain_their_target(monkeypatch, qt_app, pose, seed, **settings):
    """Calibrate with the simulated head, then sit in `pose`, start the app and select twelve things.

    Returns how many of the saved boxes contain what was being looked at.
    """
    import gaze_sim

    rng = np.random.default_rng(seed)
    sim_model, _ = gaze_sim.calibrate(rng).finish()
    path = config.calibration_path()
    sim_model.save(path)
    a = make_app(monkeypatch, qt_app, GazeModel.load(path), screen=gaze_sim.SCREEN, **settings)
    a.machine.min_hold = 0.18
    start_app(a, monkeypatch)

    def look(target, seconds):
        for f in gaze_sim.fixation(target, pose, rng, int(round(seconds * 30))):
            a.clock.t += 1 / 30
            a.tracker.q.put((a.clock.t - 0.03, f))  # the tracker takes a moment with each frame
            a.step()

    look(gaze_sim.CENTRE, 0.5)  # at the dot, if there is one
    tap(a)  # which starts the re-centre when the dot is waiting, and is only a tap when it is not
    look(gaze_sim.CENTRE, 2.2)
    hits = 0
    for _ in range(12):
        target = (rng.uniform(150, 1290), rng.uniform(120, 780))
        look(target, 0.4)
        a.keys.put(("down", a.clock.t))
        look(target, 0.6)
        release(a, monkeypatch)
        x, y, w, h = latest_selection()["rect"]
        hits += x <= target[0] <= x + w and y <= target[1] <= y + h
    return hits


def test_after_sitting_down_differently_selections_still_contain_the_target(monkeypatch, qt_app):
    import gaze_sim

    def hits(**settings):
        return sum(
            selections_that_contain_their_target(monkeypatch, qt_app, gaze_sim.COMBINED, seed, **settings)
            for seed in range(3)
        )

    # Thirty-six selections after sitting down differently. With neither the
    # dot nor the posture check, a good third of them miss what was looked at.
    neither = hits(recenter="off", posture_threshold=0.0)
    as_shipped = hits()
    assert neither <= 27
    assert as_shipped >= 30 and as_shipped >= neither + 6


# ---- traces ----------------------------------------------------------------------


def traces():
    """Every trace on disk, oldest first, read back from its file."""
    return [trace.load(path) for path in sorted(config.traces_dir().glob("*.json"))]


def test_no_trace_is_written_unless_asked_for(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model)
    start_app(a, monkeypatch)
    assert "Tracing" not in capsys.readouterr().out
    select_region(a, monkeypatch)
    assert a.tracer is None and not config.traces_dir().exists()


def test_start_up_says_where_the_traces_go(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, trace=True)
    start_app(a, monkeypatch)
    out = capsys.readouterr().out
    assert f"Tracing is on: every selection writes a small file to {config.traces_dir()}" in out
    assert "no pixels" in out


@pytest.mark.parametrize("follow", ["steady", "drag"])
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_every_selection_leaves_a_trace_that_replays_to_what_was_captured(monkeypatch, qt_app, model, scenario, follow):
    model.rms_x_px = model.rms_y_px = 80.5
    model.jitter_px = 30.0
    a = make_app(monkeypatch, qt_app, model, trace=True, box_follow=follow)
    a.machine.min_hold = 0.18
    rng = np.random.default_rng(11)
    for trial in range(4):
        base = 100.0 * (trial + 1)
        painted, saved = run_scenario(a, monkeypatch, scenario, rng, base)
        assert len(traces()) == trial + 1
        made = traces()[-1]
        assert made.rect == saved and saved == Rect(*latest_selection()["rect"])
        assert made.key_down == base + KEY_DOWN and made.key_up == base + scenario.release
        assert made.screen == (a.screen_w, a.screen_h) and made.box_wh == a.box_wh
        assert made.model == model.error_figures() and made.settings["box_follow"] == follow
        # Every box the user saw is in it ...
        assert [(t, a.estimator.rect((x, y))) for t, x, y in made.frames if x is not None] == painted
        # ... and the gaze the loop had by the release, stamped with when it got there.
        assert [tuple(row[:3]) for row in made.samples] == [s for s in a.raw_history if s[0] >= made.samples[0][0]]
        assert made.samples[0][0] >= made.key_up - trace.KEEP_S and made.samples[0][0] < made.key_down
        assert all(row[3] >= row[0] for row in made.samples)

        # Run through the estimator again, the hold gives the rect that was captured ...
        assert trace.replay(made) == saved
        again = trace.replay_hold(made)
        assert again.centre == made.centre
        if follow == "steady":  # ... and every box on the way to it
            assert again.painted == [(t, None if x is None else (x, y)) for t, x, y in made.frames]
        # The app ran with the built-in settings, so those give the same again.
        assert trace.replay(made, config.Settings(box_follow=follow)) == saved


def test_a_trace_knows_which_gaze_the_loop_had_on_each_frame_when_the_camera_runs_behind(monkeypatch, qt_app, model):
    """The face tracker takes a while with every frame, so the loop gets a frame some time after it was taken.

    Where the box sits on a frame depends on the gaze that had arrived by
    then, so the trace has to say when each sample arrived, and the replay has
    to go by it.
    """
    model.rms_x_px = model.rms_y_px = 80.5
    a = make_app(monkeypatch, qt_app, model, trace=True)
    a.machine.min_hold = 0.18
    rng, base, behind = np.random.default_rng(12), 100.0, 0.045
    camera = [(base + t, synthetic_features(x, y)) for t, x, y in KEY_FIRST.samples(rng, START, TARGET, AFTER)]
    keys = [("down", base + KEY_DOWN), ("up", base + KEY_FIRST.release)]
    shot = {}
    monkeypatch.setattr("PySide6.QtCore.QTimer.singleShot", lambda ms, fn: shot.setdefault("fn", fn))
    now, painted = base, []
    while "fn" not in shot:
        while camera and camera[0][0] + behind <= now:
            a.tracker.q.put(camera.pop(0))
        while keys and keys[0][1] <= now:
            a.keys.put(keys.pop(0))
        a.clock.t = now
        a.step()
        if a.state.box is not None:
            painted.append((now, a.state.box))
        now += STEP_S
    shot["fn"]()

    [made] = traces()
    assert all(behind <= row[3] - row[0] < behind + STEP_S for row in made.samples)
    assert trace.replay(made) == Rect(*latest_selection()["rect"])
    recorded = [(t, None if x is None else (x, y)) for t, x, y in made.frames]
    assert trace.replay_hold(made).painted == recorded
    assert [(t, a.estimator.rect(c)) for t, c in recorded if c is not None] == painted and len(painted) > 5
    # A replay that took every frame to have arrived the moment it was taken
    # would put the first boxes somewhere else.
    on_time = dataclasses.replace(made, samples=[[t, x, y, t, *head] for t, x, y, _, *head in made.samples])
    assert trace.replay_hold(on_time).painted != recorded


def test_a_trace_says_that_the_user_had_moved_and_replays_to_the_wider_box(monkeypatch, qt_app, model):
    model.rms_x_px, model.rms_y_px = 50.0, 80.0
    a = make_app(monkeypatch, qt_app, model, trace=True)
    watch(a, synthetic_features(400.0, 400.0, head=MOVED_HEAD), 8.0)
    assert a.posture.moved
    t0 = a.clock.t
    a.keys.put(("down", t0))
    for i in range(31):
        a.tracker.q.put((t0 + i / 30, synthetic_features(400.0, 400.0, head=MOVED_HEAD)))
    a.clock.t = t0 + 1.0
    a.step()
    release(a, monkeypatch)

    [made] = traces()
    assert made.moved and made.posture_shift > 1.0 and made.box_wh == (336, 480)
    assert made.samples[-1][4:] == pytest.approx(MOVED_HEAD)  # the head features of every frame are in it
    assert trace.replay(made) == Rect(*latest_selection()["rect"]) and trace.replay(made).w == 336
    assert trace.replay(made, config.Settings(posture_widen=1.0)).w == 224


def test_a_hold_with_no_gaze_is_traced_too(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, trace=True)
    t0 = a.clock.t
    a.keys.put(("down", t0))
    for now in (t0 + 0.2, t0 + 0.6):
        a.clock.t = now
        a.step()
    a.clock.t = t0 + 1.0
    a.keys.put(("up", a.clock.t))
    a.step()
    assert a.state.status == "No gaze data: check camera and lighting"
    [made] = traces()
    assert made.rect is None and made.centre is None and made.samples == []
    assert made.frames == [[t0 + 0.2, None, None], [t0 + 0.6, None, None]]
    assert trace.replay(made) is None


@pytest.mark.parametrize("how", ["other", "esc", "held too long"])
def test_a_dropped_hold_writes_no_trace_and_leaves_nothing_in_the_next_one(monkeypatch, qt_app, model, how):
    a = make_app(monkeypatch, qt_app, model, trace=True)
    look_and_hold(a, 400.0, 400.0)
    if how == "held too long":
        a.clock.t += a.settings.max_hold_s
    else:
        a.keys.put((how, a.clock.t))
    a.step()
    assert not a.machine.selecting and a.tracer.press_t is None and a.tracer.frames == []
    a.keys.put(("up", a.clock.t + 0.1))
    a.clock.t += 0.2
    a.step()
    assert traces() == []

    a.clock.t += 3.0
    down = a.clock.t
    select_region(a, monkeypatch, 0.6, 0.6)
    [made] = traces()
    assert made.key_down == down and all(t >= down for t, _, _ in made.frames)
    assert trace.replay(made) == Rect(*latest_selection()["rect"])


def test_a_trace_that_cannot_be_written_costs_no_selection_and_is_reported_once(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, trace=True)

    def full(made, folder=None):
        raise OSError("No space left on device")

    monkeypatch.setattr(trace, "save", full)
    first = select_region(a, monkeypatch, 0.3, 0.3)
    a.clock.t += 2.0
    second = select_region(a, monkeypatch, 0.7, 0.6)
    assert first != second and latest_selection()["rect"] == second
    out = capsys.readouterr().out
    assert out.count("Could not write a trace") == 1 and "No space left on device" in out
    assert str(config.traces_dir()) in out


def test_a_trace_after_a_recenter_holds_only_gaze_estimated_with_the_new_offset(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, trace=True)
    watch(a, seen(500.0, 500.0), 1.0)
    double_tap(a)
    while a.recentering is not None:
        watch(a, seen(*dot_of(a)), 1 / 30)
    assert a.state.status.startswith("Re-centred: moved") and a.offset != (0.0, 0.0)
    lined_up = a.clock.t

    t0 = a.clock.t
    a.keys.put(("down", t0))
    for i in range(1, 31):
        a.tracker.q.put((t0 + i / 30, seen(600.0, 400.0)))
    a.clock.t = t0 + 1.0
    a.step()
    release(a, monkeypatch)
    [made] = traces()
    assert made.offset == a.offset and all(row[0] > lined_up for row in made.samples)
    assert trace.replay(made) == Rect(*latest_selection()["rect"])
    assert np.hypot(*np.subtract(made.rect.center, (600.0, 400.0))) < 60
