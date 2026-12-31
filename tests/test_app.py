"""Drive the whole app loop headlessly: fake camera features, fake keys, fake screenshot."""

import queue

import numpy as np
import pytest

from conftest import SCREEN, synthetic_features
from gaze_scenarios import KEY_DOWN, LEAVE_300, SCENARIOS, STEP_S
from gazebox import app as app_mod
from gazebox import config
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


def make_app(monkeypatch, qt_app, model, snap=False, candidates=None, warp=False, pin_s=0.0, **settings):
    monkeypatch.setattr(app_mod, "KeyListener", FakeKeys)
    moved = []
    monkeypatch.setattr(app_mod, "warp_cursor", lambda x, y: moved.append((x, y)))
    import gazebox.tracker

    monkeypatch.setattr(gazebox.tracker, "GazeTracker", FakeTracker)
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


def look_and_hold(a, x, y):
    """Press the key and look at (x, y) for one second. The key is still down afterwards."""
    t0 = a.clock.t
    a.keys.put(("down", t0))
    for i in range(31):
        a.tracker.q.put((t0 + i / 30, synthetic_features(x, y)))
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
    assert w == a.box_px and abs(x + w / 2 - sx) < 60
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
    model.error_px = 120.0  # a 360 px box, the size the scenarios were simulated with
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
            assert np.hypot(cx - TARGET[0], cy - TARGET[1]) < a.box_px / 2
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
    model.jitter_px = 47.0  # the 80 px error makes a 240 px box; a quarter of its side is 60 px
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
    assert first.center[0] < dragged.center[0] < 500 - a.box_px * a.settings.sticky_ratio / 2  # trailing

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
    assert clipboard_size() == (2 * a.box_px, 2 * a.box_px)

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
    assert clipboard_size() == (2 * a.box_px, 2 * a.box_px)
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
