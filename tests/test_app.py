"""Drive the whole app loop headlessly: fake camera features, fake keys, fake screenshot."""

import dataclasses
import os
import queue
import re
import signal
import sys
import time
import types
from concurrent.futures import Future

import numpy as np
import pytest

from conftest import SCREEN, synthetic_features
from gaze_scenarios import KEY_DOWN, KEY_FIRST, LEAVE_300, SCENARIOS, STEP_S
from gazebox import app as app_mod
from gazebox import capture, config, trace
from gazebox.model import GazeModel
from gazebox.selection import Rect, latest_selection
from gazebox.snap import Candidate

QtWidgets = pytest.importorskip("PySide6.QtWidgets")


class FakeTracker:
    def __init__(self, *a, **k):
        self.q = queue.SimpleQueue()
        self.error = None
        self.calls = []  # "start" and "stop", as they came

    def start(self):
        self.calls.append("start")

    def stop(self):
        self.calls.append("stop")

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


class Inline:
    """Stands in for the worker that looks at the screen under a marker: each look is done at once, in the test's thread."""

    def submit(self, fn, *args, **kwargs):
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as e:
            future.set_exception(e)
        return future

    def shutdown(self, *args, **kwargs):
        pass


class FakeKeys:
    """Stands in for hotkey.HotkeyListener: the tests put the key events on the queue themselves."""

    def __init__(self, key_name, events, backend="pynput"):
        self.events = events
        self.key_name, self.backend = key_name, backend
        self.problem = None  # a test sets these to what the real listener would report
        self.warning = None
        self.alive = True
        self.started = self.stopped = False

    def start(self):
        self.started = True
        return True

    def stop(self):
        self.stopped = True

    def heard(self):
        self.problem = self.warning = None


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


def make_app(
    monkeypatch, qt_app, model, snap=False, candidates=None, warp=False, pin_s=None, screen=None, collect=None, **settings
):
    """The app with stand-ins for the camera, the keys, the screenshot and Claude.

    `collect` stands in for context.collect, and with it the app believes it
    is on a Mac where the screen can be read. Without it there is nothing to
    read, as on any machine that is not a Mac.

    Skydive is not running until a test sets `a.mac.skydive_running`, and the
    screen shows `a.shown.frame`, which a test may replace.
    """
    monkeypatch.setattr(app_mod, "HotkeyListener", FakeKeys)
    settings.setdefault("menu_bar", False)  # the tests of the menu ask for it

    def never(*args, **kwargs):
        raise AssertionError("the screen was read where there is nothing to read it with")

    monkeypatch.setattr(app_mod, "can_enrich", lambda: collect is not None)
    monkeypatch.setattr(app_mod.context, "collect", collect or never)
    monkeypatch.setattr(app_mod.context, "warm_up", lambda: None)
    monkeypatch.setattr(app_mod, "controls_blocked", lambda: "")
    monkeypatch.setattr(app_mod, "text_blocked", lambda: "")
    monkeypatch.setattr(app_mod, "capture_blocked", lambda: None)  # Screen Recording is on unless a test says not
    moved = []
    monkeypatch.setattr(app_mod, "warp_cursor", lambda x, y: moved.append((x, y)))
    mac = types.SimpleNamespace(skydive_running=False)
    monkeypatch.setattr(app_mod.macos, "skydive_running", lambda: mac.skydive_running)
    import gazebox.tracker

    monkeypatch.setattr(gazebox.tracker, "GazeTracker", FakeTracker)
    if screen is not None:
        qt_app = OtherScreen(*screen)
    screen_w = qt_app.primaryScreen().geometry().width()
    screen_h = qt_app.primaryScreen().geometry().height()
    frame = np.zeros((screen_h * 2, screen_w * 2, 3), dtype=np.uint8)
    frame[:, :, 1] = 120
    shown = types.SimpleNamespace(frame=frame)
    monkeypatch.setattr(app_mod, "grab_primary", lambda: shown.frame)

    def grab_part(rect):
        """The same screen as a grab of all of it shows, whatever stands in for that grab when the look is taken."""
        whole = app_mod.grab_primary()
        return capture.crop(whole, rect, whole.shape[1] / screen_w)

    monkeypatch.setattr(app_mod, "grab_part", grab_part)
    if candidates is not None:
        import gazebox.snap

        monkeypatch.setattr(gazebox.snap, "find_candidates", lambda rgb, model, effort: candidates)
    a = app_mod.GazeboxApp(
        config.Settings(snap=snap, min_hold_s=0.1, warp=warp, pin_s=pin_s, **settings), model, qt_app
    )
    a.clock = Clock()
    a.sampler = Inline()
    a.moved, a.mac, a.shown = moved, mac, shown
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


def test_nothing_gazebox_draws_is_on_the_screen_when_the_screenshot_is_taken(monkeypatch, qt_app, model):
    """The box is up until the key comes up, and the screenshot follows a moment later. What the overlay
    shows at that moment is in the crop, on the clipboard and in what a marker is compared with."""
    from gazebox.overlay import OverlayState

    a = make_app(monkeypatch, qt_app, model, pin_s=20.0)
    frame, shown = a.shown.frame, []

    def grab():
        shown.append(dataclasses.replace(a.overlay.state))
        return frame

    monkeypatch.setattr(app_mod, "grab_primary", grab)
    look_and_hold(a, 400, 400)
    assert a.overlay.state.box is not None  # the box is painted while the key is down
    release(a, monkeypatch)
    assert shown[0] == OverlayState()
    # The second selection starts with the first one's marker up. That is gone by then as well.
    a.step()
    assert a.overlay.state.pin is not None
    a.clock.t += 2.0
    del shown[:]
    look_and_hold(a, 600, 500)
    release(a, monkeypatch)
    assert shown[0] == OverlayState()


def test_the_screenshot_is_of_the_primary_display_as_rgb(monkeypatch):
    """mss lists all displays side by side first, and then each display. The calibration, the box and the
    crop are all in the coordinates of the primary one."""
    from gazebox import capture

    def display(blue):
        shot = np.zeros((4, 6, 4), dtype=np.uint8)
        shot[...] = (blue, 20, 30, 255)  # mss hands over BGRA
        return shot

    displays = {"all": display(1), "primary": display(10), "second": display(99)}

    class Grabber:
        monitors = ["all", "primary", "second"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def grab(self, monitor):
            return displays[monitor]

    monkeypatch.setitem(sys.modules, "mss", types.SimpleNamespace(MSS=Grabber))
    frame = capture.grab_primary()
    assert frame.shape == (4, 6, 3) and frame.flags["C_CONTIGUOUS"]
    assert tuple(frame[0, 0]) == (30, 20, 10)  # red, green, blue of the primary display


def test_a_part_of_the_primary_display_is_grabbed_by_itself_as_rgb(monkeypatch):
    """A look under a marker needs what the marker frames and no more. Asking mss for that part alone spares
    the copy and the reordering of every other pixel on the screen, twice a second and more."""
    asked = []

    class Grabber:
        # All displays side by side, then the primary one, which here does not start at the origin.
        monitors = [{}, {"left": 100, "top": 50, "width": 1440, "height": 900}]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def grab(self, area):
            asked.append(dict(area))
            shot = np.zeros((area["height"], area["width"], 4), dtype=np.uint8)
            shot[...] = (10, 20, 30, 255)  # mss hands over BGRA
            return shot

    monkeypatch.setitem(sys.modules, "mss", types.SimpleNamespace(MSS=Grabber))
    part = capture.grab_part(Rect(300, 200, 330, 120))
    assert asked == [{"left": 400, "top": 250, "width": 330, "height": 120}]
    assert part.shape == (120, 330, 3) and part.flags["C_CONTIGUOUS"] and tuple(part[0, 0]) == (30, 20, 10)
    # What hangs over the edge of the display is left out, as it is when a part is cut from a grab of it all.
    del asked[:]
    assert capture.grab_part(Rect(1400, 880, 100, 100)).shape == (20, 40, 3)
    assert asked == [{"left": 1500, "top": 930, "width": 40, "height": 20}]
    with pytest.raises(ValueError):
        capture.grab_part(Rect(1440, 0, 50, 50))  # nothing of it is on the display
    assert len(asked) == 1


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


def test_a_hold_that_another_key_dropped_says_so_where_the_box_was(monkeypatch, qt_app, model, capsys):
    """The box is up, a letter is typed, and the box is gone. Without a word nobody can tell that from a
    selection that failed."""
    a = make_app(monkeypatch, qt_app, model, hotkey="right_option")
    look_and_hold(a, 400.0, 400.0)
    capsys.readouterr()
    a.keys.put(("other", a.clock.t))
    a.step()
    assert a.state.box is None and a.state.status == "Another key was pressed, so nothing was selected"
    out = capsys.readouterr().out
    # The terminal has the reason and the switch, on the command line and in the config file.
    assert "typing with [right_option] is not taken for a selection" in out
    assert "--no-chord-cancel" in out and "chord_cancel = false" in out
    assert "chord_cancel" in {key.name for key in config.CONFIG_KEYS}
    # It stays as long as a notice, and the key coming up changes nothing.
    a.keys.put(("up", a.clock.t + 0.2))
    a.clock.t += app_mod.NOTICE_S - 0.1
    a.step()
    assert a.state.status == "Another key was pressed, so nothing was selected" and latest_selection() is None
    a.clock.t += 0.2
    a.step()
    assert a.state.status == ""

    # The next time the overlay says it again; the terminal has said it.
    a.clock.t += 3.0
    look_and_hold(a, 400.0, 400.0)
    a.keys.put(("other", a.clock.t))
    a.step()
    assert a.state.status == "Another key was pressed, so nothing was selected"
    assert capsys.readouterr().out == ""


def test_a_chord_before_the_box_is_up_is_typing_and_gets_no_notice(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model)
    a.machine.min_hold = 0.18
    capsys.readouterr()
    a.keys.put(("down", a.clock.t))
    a.keys.put(("other", a.clock.t + 0.04))
    a.keys.put(("up", a.clock.t + 0.09))
    a.clock.t += 0.1
    a.step()
    assert a.state.status == "" and capsys.readouterr().out == ""


def test_a_hold_that_went_on_too_long_says_so_and_names_the_limit(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model)
    look_and_hold(a, 400.0, 400.0)
    capsys.readouterr()
    a.clock.t += a.settings.max_hold_s
    a.step()
    assert a.state.box is None
    assert a.state.status == "Held for over 15 s, so nothing was selected. Let go and hold again."
    out = capsys.readouterr().out
    assert "A hold longer than 15 s is dropped" in out and "--max-hold" in out and "max_hold_seconds" in out
    assert "max_hold_seconds" in {key.name for key in config.CONFIG_KEYS}


def test_with_no_limit_a_long_hold_is_a_selection_like_any_other(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, max_hold_s=0.0)
    look_and_hold(a, 400.0, 400.0)
    a.clock.t += 60.0
    for i in range(31):  # the eyes are still there a minute on
        a.tracker.q.put((a.clock.t - 1.0 + i / 30, synthetic_features(400.0, 400.0)))
    a.step()
    assert a.state.box is not None and a.machine.selecting
    release(a, monkeypatch)
    assert latest_selection()["kind"] == "region"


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
    # The region and two candidates, an image and a record each, and the one picture of the screen they share.
    assert len(files) == 7 and [f.name.endswith(".context.jpg") for f in files].count(True) == 1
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


def test_a_tap_and_a_new_selection_clear_the_marker(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, pin_s=20.0)
    select_region(a, monkeypatch)
    a.clock.t += 1.0
    tap(a)
    assert a.state.pin is None and a.pin_until == 0.0

    select_region(a, monkeypatch)
    assert a.state.pin is not None
    a.keys.put(("down", a.clock.t))
    a.clock.t += 0.2
    a.step()  # a new hold starts: the old marker must not end up in the next screenshot
    assert a.state.pin is None and a.machine.selecting


@pytest.mark.parametrize("mode", ["plain", "skydive"])
def test_escape_does_not_clear_a_marker(monkeypatch, qt_app, model, mode):
    """Two Esc presses stop Skydive, and gazebox sees every Esc the user gives it. A marker goes to a tap."""
    a = make_app(monkeypatch, qt_app, model, pin_s=20.0, mode=mode)
    rect = select_region(a, monkeypatch)
    for _ in range(2):  # as someone stopping Skydive presses it
        a.clock.t += 0.3
        a.keys.put(("esc", a.clock.t))
        a.step()
        assert a.state.pin.as_list() == rect and a.pin_until > a.clock.t

    # Not in the moment after the key has gone down either, before that has become a hold.
    a.keys.put(("down", a.clock.t))
    a.clock.t += 0.05
    a.step()
    a.keys.put(("esc", a.clock.t))
    a.step()
    assert a.state.pin.as_list() == rect and not a.machine.holding
    a.keys.put(("up", a.clock.t + 0.02))  # the rest of that press is nothing: no tap, no selection
    a.clock.t += 0.5
    a.step()
    assert a.state.pin.as_list() == rect and latest_selection()["rect"] == rect

    tap(a)
    assert a.state.pin is None


def test_escape_still_cancels_a_hold(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, pin_s=20.0)
    first = select_region(a, monkeypatch)
    look_and_hold(a, a.screen_w * 0.7, a.screen_h * 0.3)
    assert a.state.box is not None and a.state.pin is None  # the hold took the marker down as it began
    a.keys.put(("esc", a.clock.t))
    a.step()
    assert a.state.box is None and not a.machine.holding
    a.keys.put(("up", a.clock.t + 0.1))
    a.clock.t += 0.2
    a.step()
    assert latest_selection()["rect"] == first  # nothing new was captured


def around(a, rect) -> Rect:
    """Where the marker goes for a target at `rect` ([x, y, w, h]): just outside it, as around a control."""
    from gazebox.selection import marker_rect

    return marker_rect(Rect(*rect), a.screen_w, a.screen_h, a.settings.marker_scale)


@pytest.mark.parametrize("size", [(120, 40), (240, 64), (60, 20)], ids=lambda s: f"{s[0] // 2}x{s[1] // 2}")
def test_the_marker_around_one_of_claude_s_targets_leaves_the_target_itself_clear(monkeypatch, qt_app, model, size):
    """A target may be a button 60 px wide and 20 high. The marker's line is 6 px wide with as much white under
    it: on the target's own edge it would paint over most of such a button. So it stands outside, as it does
    around a control gazebox named itself."""
    from gazebox import marker

    cands = [Candidate("OK button", 40, 80, *size), Candidate("Cancel button", 400, 300, 120, 40)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands, mode="skydive")
    a.shown.frame = picture(a, 1)
    select_and_snap(a, monkeypatch)
    target = Rect(*latest_selection()["rect"])
    assert (target.w, target.h) == (size[0] // 2, size[1] // 2) and a.state.pin == around(a, target.as_list())
    reach = marker.reach_px(a.screen_w, a.screen_h)
    assert a.state.pin.w >= target.w + 2 * reach and a.state.pin.h >= target.h + 2 * reach
    a.overlay.resize(a.screen_w, a.screen_h)
    a.overlay.state = a.state
    painted = render(a.overlay)
    on_target = [(x, y) for x in range(target.x, target.x + target.w) for y in range(target.y, target.y + target.h)]
    covered = [(x - target.x, y - target.y) for x, y in on_target if painted.pixelColor(x, y).alpha() != 0]
    # With the candidates still up, too. All that is painted on the target is the white under the frame's
    # rounded corners, a few px in each corner of the target.
    assert all(min(x, target.w - 1 - x) < 4 and min(y, target.h - 1 - y) < 4 for x, y in covered) and len(covered) <= 40
    edge = painted.pixelColor(a.state.pin.x + a.state.pin.w // 2, a.state.pin.y)
    assert (edge.red(), edge.green(), edge.blue()) == config.MARKER_RGB  # and the frame is where the app says
    # What is looked at later is the target, less a margin, however small the target is.
    a.clock.t += a.settings.review_timeout_s + 0.1
    pass_time(a, 1.0)
    assert a.state.pin == around(a, target.as_list()) and a.watch is not None and a.watch.reference is not None


def test_the_marker_follows_each_candidate_taken(monkeypatch, qt_app, model):
    cands = [Candidate("OK button", 20, 40, 60, 20), Candidate("Cancel button", 120, 40, 60, 20)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands, pin_s=20.0)
    region = select_region(a, monkeypatch, 0.5, 0.5)
    assert a.state.pin is None  # Claude is still looking: nothing to mark yet
    a.pending.result(timeout=5)
    a.step()
    first = latest_selection()["rect"]
    assert first != region and a.state.pin == around(a, first)  # the target, not the whole region
    assert a.state.flash is None and a.state.status == "tap = next · Esc = whole region"

    tap(a)
    second = latest_selection()["rect"]
    assert second != first and a.state.pin == around(a, second)

    a.clock.t += a.settings.review_timeout_s + 0.1
    a.step()  # the other candidates go, the marker stays where it is
    assert a.state.candidates == [] and a.state.status == ""
    assert a.state.pin == around(a, second)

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
    assert a.state.pin == around(a, latest_selection()["rect"])
    # The selection's screenshot was kept for it: this marker too is compared with what was selected.
    assert a.shot is not None and a.watch.reference is not None


def test_escape_during_review_moves_the_marker_back_to_the_region(monkeypatch, qt_app, model):
    cands = [Candidate("OK button", 20, 40, 60, 20)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands, pin_s=20.0)
    region = select_and_snap(a, monkeypatch)
    assert latest_selection()["rect"] != region and a.state.pin == around(a, latest_selection()["rect"])
    a.keys.put(("esc", a.clock.t))
    a.step()
    assert latest_selection()["kind"] == "region"
    assert a.state.pin.as_list() == region and a.state.status == "Region copied · marked"
    a.keys.put(("esc", a.clock.t))  # a second Esc has nothing left to cancel, and the marker is not its to clear
    a.step()
    assert a.state.pin.as_list() == region and latest_selection()["kind"] == "region"


# ---- a marker goes when what it frames has been replaced ----------------------------------


def picture(a, seed):
    """A screenshot with something else on it everywhere for each `seed`: a mosaic of small tiles, 2 px to the point.

    The tiles are 3 points a side. Larger ones would be the same pattern for
    every seed, the same edges in other colours, which is what a marker stays for.
    """
    rng = np.random.default_rng(seed)
    cells = rng.integers(0, 256, (a.screen_h // 3 + 1, a.screen_w // 3 + 1, 3), dtype=np.uint8)
    full = np.kron(cells, np.ones((6, 6, 1), dtype=np.uint8))
    return np.ascontiguousarray(full[: a.screen_h * 2, : a.screen_w * 2])


def screen_with_overlay(a, desktop):
    """What a grab shows on a Mac: `desktop` (2 px to the point) with everything gazebox's overlay paints on top."""
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QColor, QImage, QRegion

    a.overlay.resize(a.screen_w, a.screen_h)
    image = QImage(a.overlay.size() * 2, QImage.Format.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(2)
    image.fill(QColor(0, 0, 0, 0))
    a.overlay.render(image, QPoint(), QRegion(), QtWidgets.QWidget.RenderFlag.DrawChildren)
    h, w = image.height(), image.width()
    painted = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(h, image.bytesPerLine())[:, : w * 4]
    painted = painted.reshape(h, w, 4).astype(np.float32)  # blue, green, red, alpha, the colours times the alpha
    through = 1.0 - painted[:, :, 3:4] / 255.0
    return np.clip(painted[:, :, 2::-1] + through * desktop, 0, 255).astype(np.uint8)


def pass_time(a, seconds, each=0.05, change=None):
    """Run the loop for `seconds`. `change(i)`, when given, is called before each turn of it."""
    for i in range(round(seconds / each)):
        if change is not None:
            change(i)
        a.clock.t += each
        a.step()


def mark(a, monkeypatch, seed=1):
    """Put `picture(a, seed)` on the screen and select a region of it. Returns the marker's rect."""
    a.shown.frame = picture(a, seed)
    rect = select_region(a, monkeypatch)
    a.step()  # the turn of the loop in which the marker is first seen to be up
    assert a.state.pin.as_list() == rect
    return rect


def test_the_marker_stays_while_what_it_frames_stays(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, mode="skydive")
    rect = mark(a, monkeypatch)
    looks = []
    monkeypatch.setattr(app_mod, "grab_primary", lambda: looks.append(a.clock.t) or a.shown.frame)
    pass_time(a, 30.0, each=0.1)
    assert a.state.pin.as_list() == rect and capsys.readouterr().out.count("The marker went") == 0
    # It was looked at about twice a second, and a look is a thumbnail of the inside of the frame.
    assert 50 <= len(looks) <= 62
    assert all(later - earlier >= app_mod.LOOK_S - 1e-6 for earlier, later in zip(looks, looks[1:]))
    from gazebox import marker

    inside = rect[2] - 2 * marker.inset_px(a.screen_w, a.screen_h)  # what the marker's own line leaves free
    cells = round(inside / marker.CELL_PX)
    assert a.watch.reference.shape == (cells, cells, 3) and cells == inside // 2 and a.watched == a.state.pin


def test_the_marker_goes_once_what_it_framed_has_been_replaced_and_the_new_picture_has_settled(
    monkeypatch, qt_app, model, capsys
):
    a = make_app(monkeypatch, qt_app, model, mode="skydive")
    mark(a, monkeypatch)
    pass_time(a, 3.0)
    capsys.readouterr()
    a.shown.frame = picture(a, 2)  # the page changed, or scrolled
    pass_time(a, 0.55)
    assert a.state.pin is not None  # not at once: it may be on its way somewhere else
    pass_time(a, 0.75)
    assert a.state.pin is None and a.pin_until == 0.0 and a.state.status == ""
    assert capsys.readouterr().out == app_mod.CONTENT_GONE_TEXT + "\n"
    assert "--no-marker-follows-content" in app_mod.CONTENT_GONE_TEXT

    # The next selection is marked on what is there now, and why a marker went is only said the first time.
    rect = select_region(a, monkeypatch)
    pass_time(a, 3.0)
    assert a.state.pin.as_list() == rect
    a.shown.frame = picture(a, 3)
    pass_time(a, 1.5)
    assert a.state.pin is None and capsys.readouterr().out == ""


def test_a_look_under_a_marker_grabs_what_the_marker_frames_and_not_the_whole_screen(monkeypatch, qt_app, model):
    from gazebox.selection import marker_inside

    a = make_app(monkeypatch, qt_app, model, mode="skydive")
    rect = mark(a, monkeypatch)
    parts = []
    whole = a.shown.frame

    def grab_part(part):
        parts.append(part)
        return capture.crop(whole, part, 2.0)

    monkeypatch.setattr(app_mod, "grab_part", grab_part)
    monkeypatch.setattr(app_mod, "grab_primary", lambda: pytest.fail("a look grabbed the whole screen"))
    pass_time(a, 5.0, each=0.1)
    assert a.state.pin.as_list() == rect  # what was grabbed is what the selection's screenshot shows there
    # Every look asked for the inside of the frame, where nothing of the marker is painted, and for no more.
    inside = marker_inside(a.state.pin, a.screen_w, a.screen_h, a.settings.marker_scale)
    assert len(parts) >= 8 and all(part == inside for part in parts)
    assert inside.w < rect[2] and inside.h < rect[3]


def test_the_marker_never_goes_in_its_first_second_and_a_half(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, mode="skydive")
    mark(a, monkeypatch)
    went_up = a.clock.t
    pass_time(a, 0.3)  # long enough for the first look, which is what the later ones are compared with
    a.shown.frame = picture(a, 2)
    while a.clock.t < went_up + 1.45:
        pass_time(a, 0.05)
        assert a.state.pin is not None, a.clock.t - went_up
    pass_time(a, 0.5)
    assert a.state.pin is None


def test_a_video_under_the_marker_does_not_clear_it_and_the_end_of_the_video_does(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, mode="skydive")
    rect = mark(a, monkeypatch)
    frames = [picture(a, seed) for seed in range(10, 22)]

    def play(i):
        a.shown.frame = frames[i % len(frames)]

    looks = []
    monkeypatch.setattr(app_mod, "grab_primary", lambda: looks.append(a.clock.t) or a.shown.frame)
    pass_time(a, 20.0, each=0.1, change=play)
    assert a.state.pin.as_list() == rect
    # While something else is there and it is not known whether it stays, it is looked at more often.
    assert (app_mod.LOOK_S, app_mod.LOOK_AGAIN_S) == (0.5, 0.2) and 95 <= len(looks) <= 101
    pass_time(a, 1.5)  # it stops on a frame that is not what was marked
    assert a.state.pin is None


def test_a_small_change_inside_the_frame_does_not_clear_the_marker(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, mode="skydive")
    x, y, w, h = mark(a, monkeypatch)
    pass_time(a, 2.0)
    hovered = a.shown.frame.copy()
    hovered[2 * (y + 60) : 2 * (y + 92), 2 * (x + 40) : 2 * (x + 160)] = (64, 156, 255)  # a button lights up
    a.shown.frame = hovered
    pass_time(a, 10.0, each=0.1)
    assert a.state.pin.as_list() == [x, y, w, h]
    # Nor does anything that happens outside the frame, right up to its line.
    around = picture(a, 5)
    around[2 * y : 2 * (y + h), 2 * x : 2 * (x + w)] = hovered[2 * y : 2 * (y + h), 2 * x : 2 * (x + w)]
    a.shown.frame = around
    pass_time(a, 10.0, each=0.1)
    assert a.state.pin.as_list() == [x, y, w, h]


def test_with_marker_follows_content_off_the_marker_stays_its_time_and_the_screen_is_not_looked_at(
    monkeypatch, qt_app, model, capsys
):
    assert config.Settings().marker_follows_content is True
    a = make_app(monkeypatch, qt_app, model, mode="skydive", marker_follows_content=False)
    rect = mark(a, monkeypatch)
    looks = []
    monkeypatch.setattr(app_mod, "grab_primary", lambda: looks.append(1) or picture(a, 2))
    pass_time(a, 50.0, each=0.25)
    assert a.state.pin.as_list() == rect and looks == [] and a.watch is None
    pass_time(a, 11.0, each=0.25)
    assert a.state.pin is None and "The marker went" not in capsys.readouterr().out  # its minute was up


def test_a_screen_that_cannot_be_looked_at_leaves_the_marker_its_time_and_is_said_once(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, pin_s=8.0)
    rect = mark(a, monkeypatch)
    tries = []

    def refused():
        tries.append(1)
        raise RuntimeError("the screen could not be grabbed")

    capsys.readouterr()
    monkeypatch.setattr(app_mod, "grab_primary", refused)
    pass_time(a, 5.0)
    assert a.state.pin.as_list() == rect and len(tries) == 1  # it is not tried over and over for this marker
    said = capsys.readouterr().out
    assert said == (
        "Could not look at the screen under the marker (the screen could not be grabbed), "
        "so the marker stays until its time is up.\n"
    )
    pass_time(a, 4.0)
    assert a.state.pin is None and capsys.readouterr().out == ""


def test_the_first_look_waits_for_the_marker_to_be_painted_and_none_is_taken_with_the_key_down(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, pin_s=20.0)
    a.shown.frame = picture(a, 1)
    select_region(a, monkeypatch)
    looks = []
    monkeypatch.setattr(app_mod, "grab_primary", lambda: looks.append(a.clock.t) or a.shown.frame)
    went_up = a.clock.t
    pass_time(a, 0.2, each=0.02)
    assert looks == [] and a.watch.reference is not None  # what it is compared with is the selection's own screenshot
    pass_time(a, 0.1, each=0.02)
    assert len(looks) == 1 and looks[0] - went_up >= app_mod.FIRST_LOOK_S

    pass_time(a, 2.0)
    seen = len(looks)
    a.keys.put(("down", a.clock.t))  # a press that may be a tap on the marker, or the next hold
    a.machine.min_hold = 5.0  # for as long as this test holds it
    pass_time(a, 2.0)
    assert len(looks) == seen and a.state.pin is not None


def test_a_look_that_was_on_its_way_for_another_marker_is_not_taken_for_this_one(monkeypatch, qt_app, model):
    class Slow:
        """A worker whose looks come back when the test says so."""

        def __init__(self):
            self.asked = []

        def submit(self, fn, *args, **kwargs):
            self.asked.append((Future(), lambda: fn(*args, **kwargs)))
            return self.asked[-1][0]

        def shutdown(self, *args, **kwargs):
            pass

    a = make_app(monkeypatch, qt_app, model, pin_s=20.0)
    a.sampler = Slow()
    a.shown.frame = picture(a, 1)
    first = select_region(a, monkeypatch)
    pass_time(a, 0.5)
    (future, look), = a.sampler.asked  # one look, still on its way; nothing more is asked meanwhile
    assert a.looking is future

    a.shown.frame = picture(a, 2)
    assert select_region(a, monkeypatch) == first  # the same place again, with something else on the screen
    a.step()
    assert a.looking is None and not a.watch.unsettled  # a new marker, to be looked at afresh
    a.shown.frame = picture(a, 1)
    stale = look()  # the old look comes back now, showing what the marker before was on
    a.shown.frame = picture(a, 2)
    future.set_result(stale)
    pass_time(a, 0.5)
    late = a.sampler.asked[1:]
    assert len(late) == 1 and not a.watch.unsettled  # the old look is no part of it
    late[0][0].set_result(late[0][1]())
    pass_time(a, 5.0)
    assert a.state.pin.as_list() == first  # and so the marker stays on what it was put on


def test_a_candidate_s_marker_is_watched_once_the_other_candidates_have_left_the_screen(monkeypatch, qt_app, model):
    """While Claude's candidates are up, their outlines are on the screen, and one may lie inside the marked
    one. They are gazebox's own drawing and no change in what was selected, so nothing is looked at until
    they have gone."""
    cands = [Candidate("OK button", 20, 40, 120, 60), Candidate("Cancel button", 220, 40, 120, 60)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands, pin_s=20.0, review_timeout_s=4.0)
    a.shown.frame = picture(a, 1)
    select_and_snap(a, monkeypatch)
    marked = a.state.pin
    assert marked is not None and len(a.state.candidates) == 2
    looks = []
    monkeypatch.setattr(app_mod, "grab_primary", lambda: looks.append(a.clock.t) or a.shown.frame)
    a.shown.frame = picture(a, 2)  # the page under them changes
    pass_time(a, 3.0)
    assert a.watched == marked and looks == [] and a.state.pin == marked and len(a.state.candidates) == 2
    pass_time(a, 1.2)  # the review is over
    assert a.state.candidates == [] and looks
    pass_time(a, 1.0)
    assert a.state.pin is None  # and what the marker frames is no longer what was selected


@pytest.mark.parametrize("change_at", ["the release", "the marker", "claude's answer"])
def test_a_marker_is_compared_with_what_was_there_when_the_selection_was_made(monkeypatch, qt_app, model, capsys, change_at):
    """Not with what is there a moment later, when the marker has gone up: a page can change in that moment,
    and Claude takes seconds to name a target."""
    snap = change_at == "claude's answer"
    cands = [Candidate("OK button", 20, 40, 120, 60)] if snap else None
    a = make_app(monkeypatch, qt_app, model, snap=snap, candidates=cands, mode="skydive", review_timeout_s=0.5)
    a.shown.frame = picture(a, 1)
    if change_at == "the release":
        look_and_hold(a, a.screen_w * 0.4, a.screen_h * 0.5)
        release(a, monkeypatch)  # the screenshot is taken ...
        a.shown.frame = picture(a, 2)  # ... and the page changes before the loop has turned once
    else:
        select_region(a, monkeypatch)
        if snap:
            a.shown.frame = picture(a, 2)  # while Claude is looking
            a.pending.result(timeout=5)
        a.step()
        assert a.state.pin is not None
        a.clock.t += 0.1
        a.shown.frame = picture(a, 2)  # a tenth of a second after the marker went up
    went_up = a.clock.t
    while a.state.pin is not None and a.clock.t < went_up + 10.0:
        pass_time(a, 0.05)
    # Not in its first second and a half, and soon after.
    assert a.state.pin is None and 1.5 - 1e-6 <= a.clock.t - went_up <= 2.6
    assert app_mod.CONTENT_GONE_TEXT in capsys.readouterr().out


def test_the_screenshot_is_kept_only_while_a_marker_may_still_need_it(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, pin_s=5.0)
    a.shown.frame = picture(a, 1)
    select_region(a, monkeypatch)
    pass_time(a, 1.0)
    assert a.shot is a.shown.frame and a.state.pin is not None
    pass_time(a, 4.5)
    assert a.state.pin is None and a.shot is None  # the marker's time was up
    # With no marker to come, or one that is not compared with anything, it is not kept at all.
    for how in (dict(pin_s=0.0), dict(pin_s=5.0, marker_follows_content=False)):
        b = make_app(monkeypatch, qt_app, model, **how)
        select_region(b, monkeypatch)
        pass_time(b, 0.5)
        assert b.shot is None, how


def test_what_gazebox_itself_draws_during_a_review_is_not_a_change_under_the_marker(monkeypatch, qt_app, model, capsys):
    """On a Mac a grab of the screen shows gazebox's overlay too. One of Claude's candidates may lie inside the
    one that is marked: its outline is in the frame while the candidates are up and gone when they go. On an
    empty part of a window that outline is all there is to see."""
    cands = [Candidate("Toolbar", 60, 120, 400, 140), Candidate("Save button", 120, 150, 130, 70)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands, mode="skydive")
    desktop = np.full((a.screen_h * 2, a.screen_w * 2, 3), 255, dtype=np.uint8)
    monkeypatch.setattr(app_mod, "grab_primary", lambda: screen_with_overlay(a, desktop))
    select_and_snap(a, monkeypatch, 0.5, 0.5)
    marked = a.state.pin
    assert marked is not None and len(a.state.candidates) == 2
    pass_time(a, 1.9)
    assert a.state.candidates and a.state.pin == marked  # the review is still on
    pass_time(a, 5.0, each=0.1)
    assert a.state.candidates == [] and a.state.pin == marked
    assert "The marker went" not in capsys.readouterr().out
    # The marker and its tag are in every one of those grabs as well, and are no change either.
    assert a.watch is not None and not a.watch.unsettled


@pytest.mark.parametrize("width", [120, 320])
def test_a_marker_as_tall_as_the_screen_is_not_taken_down_by_its_own_tag(monkeypatch, qt_app, model, capsys, width):
    """Such a frame has no room for its tag above or below, so the tag goes inside it, and a grab of the screen
    shows it there. On an empty stretch of a window the tag is all there is to see in the frame, and the
    selection's screenshot, which every look is compared with, has no tag in it."""
    a = make_app(monkeypatch, qt_app, model, pin_s=60.0)
    desktop = np.full((a.screen_h * 2, a.screen_w * 2, 3), 255, dtype=np.uint8)
    monkeypatch.setattr(app_mod, "grab_primary", lambda: screen_with_overlay(a, desktop))
    a.shot = desktop  # as a selection leaves it
    tall = Rect(300, 0, width, a.screen_h)
    a.state = a._State(pin=tall, pin_label="Sidebar", status="Sidebar copied · marked")
    a.flash_until, a.pin_until = a.clock.t + app_mod.FLASH_S, a.clock.t + 60.0
    a.overlay.resize(a.screen_w, a.screen_h)
    tag = a.overlay.tag_rect(tall, "Sidebar")
    assert tag.y > tall.y and tag.y + tag.h < tall.y + tall.h and tag.x >= tall.x  # the tag is inside the frame
    pass_time(a, 5.0, each=0.1)
    assert a.state.pin == tall and "The marker went" not in capsys.readouterr().out
    assert a.watch is not None and not a.watch.unsettled and a.watch.reference.shape[0] < (a.screen_h - tag.h) // 2
    # What is under the tag is not looked at; the rest of the frame is, and the marker goes when that changes.
    desktop[tag.y * 2 + 200 :, tall.x * 2 : (tall.x + width) * 2] = picture(a, 2)[tag.y * 2 + 200 :, tall.x * 2 : (tall.x + width) * 2]
    pass_time(a, 1.5)
    assert a.state.pin is None


def test_the_show_gaze_dot_inside_a_marker_is_not_a_change_under_it(monkeypatch, qt_app, model, capsys):
    """--show-gaze draws a dot where the gaze is, which is on the thing just selected more often than not. In
    the frame around a small control the dot is most of what there is to see."""
    a = make_app(monkeypatch, qt_app, model, pin_s=60.0, show_gaze=True)
    desktop = np.full((a.screen_h * 2, a.screen_w * 2, 3), 255, dtype=np.uint8)
    looks = []
    monkeypatch.setattr(app_mod, "grab_primary", lambda: looks.append(a.clock.t) or screen_with_overlay(a, desktop))
    a.shot = desktop
    small = Rect(400, 300, 48, 36)
    a.state = a._State(pin=small, pin_label="OK")
    a.pin_until = a.clock.t + 60.0

    def gaze_at(x, y, seconds):
        for _ in range(round(seconds * 30)):
            a.tracker.q.put((a.clock.t, synthetic_features(x, y)))
            a.clock.t += 1 / 30
            a.step()

    gaze_at(100, 100, 2.0)  # elsewhere: the frame is looked at as usual
    assert looks and a.state.pin == small
    seen = len(looks)
    gaze_at(small.x + 20, small.y + 18, 4.0)  # in the frame, and still
    assert a.state.gaze is not None and abs(a.state.gaze[0] - (small.x + 20)) < 30
    assert a.state.pin == small and "The marker went" not in capsys.readouterr().out
    assert len(looks) <= seen + 2  # not looked at while the dot is in the picture
    gaze_at(100, 100, 2.0)
    assert len(looks) > seen + 2 and a.state.pin == small


def test_real_text_that_scrolls_by_whole_lines_under_the_marker_takes_it_down(monkeypatch, qt_app, model):
    """A terminal prints a line and everything moves up by one: the lines of text are where lines were."""
    import made_up_screens as screens

    a = make_app(monkeypatch, qt_app, model, mode="skydive")
    page = screens.page("terminal", lines=120)
    a.shown.frame = screens.tiled(page, 0, a.screen_w, a.screen_h)
    for lines in (1, 3, 10):
        rect = select_region(a, monkeypatch)
        pass_time(a, 3.0)
        assert a.state.pin.as_list() == rect, lines
        a.shown.frame = screens.tiled(page, 17 * lines, a.screen_w, a.screen_h)
        pass_time(a, 0.5)
        assert a.state.pin is not None, lines  # it may still be scrolling
        pass_time(a, 0.8)
        assert a.state.pin is None, lines
        a.shown.frame = screens.tiled(page, 0, a.screen_w, a.screen_h)
    # Another page of text on the same lines.
    a.shown.frame = screens.tiled(screens.page("prose", 1, lines=60), 0, a.screen_w, a.screen_h)
    select_region(a, monkeypatch)
    pass_time(a, 3.0)
    a.shown.frame = screens.tiled(screens.page("prose", 2, lines=60), 0, a.screen_w, a.screen_h)
    pass_time(a, 1.3)
    assert a.state.pin is None


def test_a_row_that_skydive_selects_under_the_marker_leaves_the_marker_up(monkeypatch, qt_app, model):
    """What a click does to a list: the row takes the accent colour. Then the user clicks elsewhere and it goes grey."""
    import made_up_screens as screens

    a = make_app(monkeypatch, qt_app, model, mode="skydive")
    rows = a.screen_h // screens.FILE_PITCH + 1

    def shown(**how):
        return screens.tiled(screens.file_list(1, rows=rows, **how), 0, a.screen_w, a.screen_h)

    a.shown.frame = shown()
    rect = select_region(a, monkeypatch)
    row = (rect[1] + rect[3] // 2) // screens.FILE_PITCH  # a row in the middle of the box
    for how in (dict(selected=row), dict(selected=row, key=False), dict(selected=row + 2), {}):
        pass_time(a, 3.0)
        a.shown.frame = shown(**how)
    pass_time(a, 5.0)
    assert a.state.pin.as_list() == rect


def test_quitting_ends_the_worker_that_looks_under_the_marker(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, pin_s=20.0)
    ended = []
    a.sampler.shutdown = lambda *args, **kwargs: ended.append(kwargs)
    a.shutdown()
    assert ended == [{"wait": False, "cancel_futures": True}]


def test_looking_under_the_marker_runs_on_a_thread_of_its_own(monkeypatch, qt_app, model):
    """With the real worker: the grab is made off the thread the app runs on, and its answer is taken in."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    a = make_app(monkeypatch, qt_app, model, pin_s=20.0)
    a.sampler = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gazebox-marker")
    a.shown.frame = picture(a, 1)
    rect = select_region(a, monkeypatch)
    threads = []
    monkeypatch.setattr(app_mod, "grab_primary", lambda: threads.append(threading.current_thread().name) or a.shown.frame)

    def run(seconds):
        for _ in range(round(seconds / 0.1)):
            pass_time(a, 0.1)
            if a.looking is not None:
                a.looking.result(timeout=5)  # the worker's answer is there before the loop turns again

    run(1.0)
    assert a.watch.reference is not None and a.state.pin.as_list() == rect
    assert threads and all(name.startswith("gazebox-marker") for name in threads)
    a.shown.frame = picture(a, 2)
    run(4.0)
    assert a.state.pin is None
    a.shutdown()


def test_a_snap_that_fails_keeps_the_region_and_says_why_where_it_can_be_read(monkeypatch, qt_app, model, capsys):
    """For less than a second on the overlay was all there was, and the reason is a sentence with a remedy in it."""
    import gazebox.snap

    why = "no Claude API credentials. Set ANTHROPIC_API_KEY, or run `ant auth login`."

    def fail(rgb, model, effort):
        raise gazebox.snap.SnapError(why)

    def select_and_fail(fx, fy):
        region = select_region(a, monkeypatch, fx, fy)
        assert isinstance(a.pending.exception(timeout=5), gazebox.snap.SnapError)
        a.clock.t += 0.3
        a.step()
        return region

    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=[], pin_s=20.0)
    monkeypatch.setattr(gazebox.snap, "find_candidates", fail)
    capsys.readouterr()
    region = select_and_fail(0.5, 0.5)
    assert latest_selection()["kind"] == "region" and a.state.pin.as_list() == region
    assert capsys.readouterr().out == f"AI snap failed: {why}\n"
    # The overlay has what is wrong, in its first few words, and keeps it up for as long as a notice.
    assert a.state.status == "AI failed (no Claude API credentials); region kept · marked"
    wait(a, app_mod.NOTICE_S - 0.5)
    assert a.state.status.startswith("AI failed (no Claude API credentials)")
    wait(a, 1.0)
    assert a.state.status == "" and a.state.pin.as_list() == region
    # The next selection fails the same way: the overlay says so again, the terminal has it already.
    a.clock.t += 1.0
    select_and_fail(0.4, 0.4)
    assert a.state.status.startswith("AI failed (no Claude API credentials)") and capsys.readouterr().out == ""


def test_start_up_says_so_when_snap_is_on_and_the_package_it_needs_is_not_there(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=[], recenter="off")
    start_app(a, monkeypatch)
    out = capsys.readouterr().out
    assert "AI snap is on (" in out and "anthropic package" not in out  # it is installed where the tests run
    monkeypatch.setitem(sys.modules, "anthropic", None)  # as where gazebox was installed without its snap extra
    assert app_mod.snap_blocked() == (
        "AI snap needs the anthropic package, which is not installed here. "
        f"To get it: {config.install_command('anthropic')}\n"
    )
    b = make_app(monkeypatch, qt_app, model, snap=True, candidates=[], recenter="off")
    start_app(b, monkeypatch)
    out = capsys.readouterr().out
    assert "AI snap needs the anthropic package, which is not installed here. To get it: " in out
    assert "AI snap is on (" not in out
    # With snap off nobody is told about a package they do not need.
    c = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(c, monkeypatch)
    assert "anthropic" not in capsys.readouterr().out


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


def render(o, background=(0, 0, 0, 0), pixels_per_point=1):
    """What the overlay paints, over `background`. With 2 pixels to the point it is painted as on a Retina screen."""
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QColor, QImage, QRegion

    img = QImage(o.size() * pixels_per_point, QImage.Format.Format_ARGB32_Premultiplied)
    img.setDevicePixelRatio(pixels_per_point)
    img.fill(QColor(*background))
    o.render(img, QPoint(), QRegion(), QtWidgets.QWidget.RenderFlag.DrawChildren)
    img.setDevicePixelRatio(1)
    return img


def in_marker_colour(colour) -> bool:
    """The marker's own colour, and not that colour thinned out into what is next to it."""
    r, g, b = config.MARKER_RGB
    return abs(colour.red() - r) + abs(colour.green() - g) + abs(colour.blue() - b) <= 30


def longest_run(img, x, y0, y1) -> int:
    """How many pixels in a row are in the marker's colour, going down column `x` from `y0` to `y1`."""
    best = run = 0
    for y in range(y0, y1):
        run = run + 1 if in_marker_colour(img.pixelColor(x, y)) else 0
        best = max(best, run)
    return best


VIDEO_SCALE = 0.44  # what is left of a Retina screen, each way, in the picture a model is given of it


def as_a_model_sees_it(o, pin, background, pixels_per_point):
    """The marker on `pin`, scaled down as a screen video is: (how wide its line is, how tall its tag is), in px."""
    from PySide6.QtCore import Qt

    from gazebox.overlay import OverlayState

    o.state = OverlayState(pin=pin)
    full = render(o, background, pixels_per_point)
    small = full.scaled(
        round(full.width() * VIDEO_SCALE),
        round(full.height() * VIDEO_SCALE),
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    k = pixels_per_point * VIDEO_SCALE
    tag = o._tag_rect(o._q(pin))
    assert tag.right() < pin.x + pin.w - 60, "the line is measured to the right of the tag"
    line = longest_run(small, round((pin.x + pin.w - 30) * k), round((pin.y - 20) * k), round((pin.y + 20) * k))
    # Down the tag's left padding, where no letter is in the way.
    tall = longest_run(small, round((tag.left() + 1.2 * o._stroke()) * k), round((tag.top() - 10) * k), round((tag.bottom() + 10) * k))
    return line, tall


def at_five_heights(overlay, background, pixels_per_point):
    """(line, tag) in px for a frame at each of five heights, so that the line falls on the pixels every way."""
    x, y = overlay.width() // 2 - 250, overlay.height() // 2 - 100
    return [as_a_model_sees_it(overlay, Rect(x, y + down, 500, 200), background, pixels_per_point) for down in range(5)]


BACKGROUNDS = pytest.mark.parametrize(
    "background", [(255, 255, 255, 255), (30, 31, 36, 255), (128, 128, 128, 255)], ids=["light", "dark", "grey"]
)


@BACKGROUNDS
@pytest.mark.parametrize("screen", [(1512, 982), (2560, 1440)], ids=lambda s: f"{s[0]}x{s[1]}")
def test_the_marker_is_still_there_in_a_screen_video_scaled_down(qt_app, background, screen):
    """A model that watches the screen gets it scaled down. A 14 pt label has been seen not to be read by
    Skydive, and a 20 pt label on a 6 pt line to be read, so those are the sizes."""
    from gazebox import marker
    from gazebox.overlay import Overlay

    o = Overlay(qt_app.primaryScreen())
    o.resize(*screen)
    assert o._stroke() == marker.stroke_px(*screen) >= 6.0 and o._tag_font().pointSizeF() == marker.tag_pt(*screen) >= 20.0
    assert o._tag_font().bold()
    # A Retina screen: after the downscale the line is still 3 px of its own colour and the tag 10 px tall.
    assert all(line >= 3 and tall >= 10 for line, tall in at_five_heights(o, background, 2))
    # A screen with one pixel to the point, or a video made from points: thinner. Wherever the line falls it
    # keeps a row of its own colour, and mostly two.
    at_one = at_five_heights(o, background, 1)
    assert all(line >= 1 and tall >= 10 for line, tall in at_one) and max(line for line, _ in at_one) >= 2


@BACKGROUNDS
def test_at_two_thirds_of_its_size_the_line_is_one_row_at_most(qt_app, background):
    """What marker_scale costs when it is turned down. A 4 px line on a laptop screen is never more than one
    row of the marker's colour in the scaled-down picture, where the 6 px line is two in most places."""
    from gazebox.overlay import Overlay

    small, full = Overlay(qt_app.primaryScreen(), marker_scale=0.65), Overlay(qt_app.primaryScreen())
    small.resize(1512, 982)
    full.resize(1512, 982)
    assert small._stroke() == pytest.approx(3.9) and small._tag_font().pointSizeF() == pytest.approx(13.0)
    thin = [line for line, _ in at_five_heights(small, background, 1)]
    thick = [line for line, _ in at_five_heights(full, background, 1)]
    assert max(thin) <= 1 and sum(thin) < sum(thick) and max(thick) == 2


def test_marker_scale_scales_the_line_and_the_tag_together(qt_app):
    from gazebox.overlay import Overlay

    sizes = {}
    for scale in (0.5, 1.0, 2.0):
        o = Overlay(qt_app.primaryScreen(), marker_scale=scale)
        o.resize(800, 600)
        sizes[scale] = (o._stroke(), o._tag_font().pointSizeF(), o._tag_rect(o._q(Rect(200, 300, 300, 200))).height())
    assert sizes[1.0][:2] == (6.0, 20.0) and sizes[0.5][:2] == (3.0, 10.0) and sizes[2.0][:2] == (12.0, 40.0)
    assert sizes[0.5][2] < sizes[1.0][2] < sizes[2.0][2]
    assert Overlay(qt_app.primaryScreen()).marker_scale == 1.0 == config.Settings().marker_scale


def test_the_app_draws_the_marker_at_the_size_the_settings_ask_for(monkeypatch, qt_app, model):
    assert make_app(monkeypatch, qt_app, model).overlay.marker_scale == 1.0
    assert make_app(monkeypatch, qt_app, model, marker_scale=1.5).overlay.marker_scale == 1.5


def test_the_marker_keeps_its_inside_clear_its_tag_outside_and_its_light_edge(qt_app):
    from gazebox import marker
    from gazebox.overlay import Overlay, OverlayState

    o = Overlay(qt_app.primaryScreen())
    o.resize(800, 600)
    pin = Rect(200, 200, 300, 200)
    o.state = OverlayState(pin=pin)
    img = render(o)
    reach, inset = marker.reach_px(800, 600), marker.inset_px(800, 600)
    assert (reach, inset) == (6, 9)
    # Nothing is painted further than `reach` from the frame's rectangle, the tag apart ...
    tag = o._tag_rect(o._q(pin)).toAlignedRect()
    assert tag.bottom() < pin.y - reach and tag.left() >= pin.x - reach  # above the frame, clear of its line
    for x in range(0, 800, 3):
        for y in range(0, 600, 3):
            inside_tag = tag.left() - 2 <= x <= tag.right() + 2 and tag.top() - 2 <= y <= tag.bottom() + 2
            outside = x < pin.x - reach - 1 or x > pin.x + pin.w + reach + 1 or y < pin.y - reach - 1 or y > pin.y + pin.h + reach + 1
            if outside and not inside_tag:
                assert img.pixelColor(x, y).alpha() == 0, (x, y)
    # ... and nothing at all from `inset` inwards, the rounded corners included: that is where the app looks
    # to see whether what was selected is still there.
    for x in range(pin.x + inset, pin.x + pin.w - inset + 1):
        for y in range(pin.y + inset, pin.y + pin.h - inset + 1):
            if x in (pin.x + inset, pin.x + pin.w - inset) or y in (pin.y + inset, pin.y + pin.h - inset) or (x + y) % 7 == 0:
                assert img.pixelColor(x, y).alpha() == 0, (x, y)
    # The white under the colour shows on both sides of the line, for a frame on a dark or a magenta screen.
    for y in (pin.y - reach + 1, pin.y + reach - 1):
        edge = img.pixelColor(350, y)
        assert (edge.red(), edge.green(), edge.blue()) == (255, 255, 255) and edge.alpha() > 200


@pytest.mark.parametrize(
    "pin",
    [Rect(200, 200, 300, 200), Rect(300, 0, 200, 120), Rect(240, 380, 300, 220), Rect(100, 0, 300, 600), Rect(0, 560, 60, 40)],
    ids=["in the middle", "at the top", "at the bottom", "as tall as the screen", "small, in the corner"],
)
def test_the_status_text_never_lies_on_the_marker(qt_app, pin):
    """The text that says what was copied is up for a moment. On the frame it would be in the picture the app
    keeps of what was selected, and on the tag it would hide what a screen agent looks for."""
    from PySide6.QtCore import QRectF

    from gazebox import marker
    from gazebox.overlay import Overlay, OverlayState

    o = Overlay(qt_app.primaryScreen())
    o.resize(800, 600)
    o.state = OverlayState(pin=pin)
    alone = render(o)
    o.state = OverlayState(pin=pin, status="Region copied · marked")
    with_text = render(o)
    changed = [(x, y) for x in range(800) for y in range(0, 600, 2) if alone.pixel(x, y) != with_text.pixel(x, y)]
    assert changed, "the status text was not drawn"
    reach = marker.reach_px(800, 600)
    tag = o._tag_rect(o._q(pin))
    frame = QRectF(pin.x - reach, pin.y - reach, pin.w + 2 * reach, pin.h + 2 * reach)
    if pin.h < 600:
        assert not any(frame.contains(x, y) or tag.contains(x, y) for x, y in changed)
    else:  # no room above or below: the text may lie in the frame, and still never on the tag
        assert not any(tag.contains(x, y) for x, y in changed)


@pytest.mark.parametrize("outside", [True, False], ids=["around the candidate", "on its edge"])
def test_a_candidate_label_never_covers_the_marker_tag(qt_app, outside):
    from gazebox.overlay import Overlay, OverlayState
    from gazebox.selection import marker_rect

    o = Overlay(qt_app.primaryScreen())
    o.resize(800, 600)
    region = Rect(100, 150, 600, 300)  # wide enough for its own outline to pass clear of either tag
    candidates = [(Rect(40, 70, 120, 50), "Run button"), (Rect(220, 70, 120, 50), "Stop button")]
    for active, long_label in ((0, False), (1, False), (1, True)):
        if long_label:
            candidates[1] = (candidates[1][0], "a very long label " * 8)
        rect = candidates[active][0]
        marked = Rect(region.x + rect.x, region.y + rect.y, rect.w, rect.h)
        if outside:  # where the app puts the marker for a candidate
            marked = marker_rect(marked, 800, 600)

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


def start_app(a, monkeypatch, front=None):
    """What run_app does first: print the hints and, unless switched off, put the re-centre dot up.

    `front` stands in for the app that was in front before Qt started, as run_app notes it.
    """
    monkeypatch.setattr(app_mod.signal, "signal", lambda *args: None)
    a.start(front)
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


# ---- the hold key that is not heard, and the camera that gives no picture --------------------

NO_INPUT_MONITORING = (
    "gazebox cannot see the hold key: Input Monitoring is off for Terminal.\n"
    "Turn it on in System Settings > Privacy & Security > Input Monitoring, then quit Terminal and start gazebox."
)


def test_ctrl_c_in_the_terminal_ends_the_event_loop(monkeypatch, qt_app, model, capsys):
    """Start-up prints "Ctrl+C to quit.", and with --no-menu that is the only way out. The signal reaches
    Python only between two of its own instructions, which the app's timer sees to while Qt's loop runs."""
    from PySide6.QtCore import QTimer

    a = make_app(monkeypatch, qt_app, model, recenter="off")
    before = signal.getsignal(signal.SIGINT)
    ended_by_the_guard = []
    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(lambda: ended_by_the_guard.append(True) or qt_app.quit())
    try:
        a.start()  # with the handler the app really installs
        assert signal.getsignal(signal.SIGINT) is not before
        QTimer.singleShot(50, lambda: os.kill(os.getpid(), signal.SIGINT))
        guard.start(10000)
        began = time.monotonic()
        qt_app.exec()
        assert not ended_by_the_guard and time.monotonic() - began < 5.0
    finally:
        guard.stop()
        signal.signal(signal.SIGINT, before)
        a.shutdown()
    assert "Ctrl+C to quit." in capsys.readouterr().out


def test_quitting_gives_ctrl_c_back_to_whoever_had_it(monkeypatch, qt_app, model):
    """While the app runs, Ctrl+C asks Qt to quit. Once it has quit that would do nothing, and whatever is
    still finishing could not be interrupted at all."""
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    before = signal.getsignal(signal.SIGINT)
    try:
        a.start()
        a.timer.stop()
        assert signal.getsignal(signal.SIGINT) is not before
        a.shutdown()
        assert signal.getsignal(signal.SIGINT) is before
    finally:
        signal.signal(signal.SIGINT, before)
    # An app that was never started has taken nothing, and gives nothing back.
    b = make_app(monkeypatch, qt_app, model, recenter="off")
    took = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        b.shutdown()
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, took)


def test_a_call_to_claude_holds_up_neither_the_next_call_nor_the_end_of_the_process(monkeypatch, qt_app, model):
    """A request that is out cannot be stopped. On a pool of one thread the next selection's request would
    wait behind one that was cancelled, with "Claude is looking…" up all the while, and Python waits for a
    pool's threads before it exits. Each call has a daemon thread of its own."""
    import threading

    import gazebox.snap

    first_may_answer, threads, started = threading.Event(), [], []

    def find(rgb, model_name, effort):
        threads.append(threading.current_thread())
        started.append(len(started) + 1)
        if started[-1] == 1:
            assert first_may_answer.wait(10), "nobody let the first call go"
        return []

    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=[])
    monkeypatch.setattr(gazebox.snap, "find_candidates", find)
    try:
        select_region(a, monkeypatch)
        first = a.pending
        a.keys.put(("esc", a.clock.t))  # cancelled; the request is still out
        a.step()
        a.clock.t += 1.0
        select_region(a, monkeypatch, fx=0.6)
        second = a.pending
        assert second is not first
        assert second.result(timeout=5) == [] and not first.done()  # answered while the first is still out
        assert len(threads) == 2 and all(thread.daemon for thread in threads)
        a.step()
        assert a.state.status.startswith("No clear target; region kept")
    finally:
        first_may_answer.set()
    assert first.result(timeout=5) == []
    a.shutdown()
    with pytest.raises(RuntimeError):
        a.executor.submit(find, None, "", "")  # nothing is started once gazebox is quitting


def test_the_app_listens_with_the_listener_the_settings_name(monkeypatch, qt_app, model):
    assert make_app(monkeypatch, qt_app, model).listener.backend == "pynput"
    a = make_app(monkeypatch, qt_app, model, hotkey="f13", hotkey_backend="quartz")
    assert (a.listener.key_name, a.listener.backend) == ("f13", "quartz")
    start_app(a, monkeypatch)
    assert a.listener.started


def test_a_key_that_is_not_heard_is_said_once_in_the_terminal_and_shown_on_the_overlay(
    monkeypatch, qt_app, model, capsys
):
    a = make_app(monkeypatch, qt_app, model)
    a.listener.problem = NO_INPUT_MONITORING
    start_app(a, monkeypatch)
    out = capsys.readouterr().out
    assert out.count(NO_INPUT_MONITORING) == 1
    assert out.index("gazebox running.") < out.index(NO_INPUT_MONITORING)  # last, where it is seen
    assert a.state.status == "gazebox cannot see the hold key: Input Monitoring is off for Terminal."
    # The dot would wait for a tap that cannot come.
    assert a.state.dot is None and not a.invite_until
    assert a.status_text == a.state.status

    # It stays up long enough to be noticed, and is not said over and over.
    wait(a, app_mod.PROBLEM_S - 0.5)
    assert a.state.status.startswith("gazebox cannot see the hold key")
    wait(a, 1.0)
    assert a.state.status == "" and capsys.readouterr().out == ""


DOT_LINE = "Look at the dot in the middle of the screen and tap [alt_r]"


@pytest.mark.parametrize("mode", ["plain", "skydive"])
def test_start_up_says_that_each_selection_is_copied(monkeypatch, qt_app, model, capsys, mode):
    """Whatever the clipboard held is replaced by every selection, in Skydive mode as in any other, and the
    text that lists what is kept of a selection is where someone would look for that."""
    a = make_app(monkeypatch, qt_app, model, recenter="off", mode=mode)
    start_app(a, monkeypatch)
    out = capsys.readouterr().out
    assert "Hold [alt_r] while looking at something, release to select. Each selection is copied to the clipboard.\n" in out
    copied = QtWidgets.QApplication.clipboard()
    copied.setText("Invoice 4471")
    select_region(a, monkeypatch)
    assert copied.text() == "" and clipboard_size() == (2 * a.box_wh[0], 2 * a.box_wh[1])


def test_start_up_promises_the_dot_only_when_it_puts_one_up(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model)
    start_app(a, monkeypatch)
    assert DOT_LINE in capsys.readouterr().out and a.state.dot == dot_of(a)
    # With the key not heard there is no dot, and no line that says there is one.
    a = make_app(monkeypatch, qt_app, model)
    a.listener.problem = NO_INPUT_MONITORING
    start_app(a, monkeypatch)
    assert DOT_LINE not in capsys.readouterr().out and a.state.dot is None
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    assert DOT_LINE not in capsys.readouterr().out and a.state.dot is None


def test_once_the_key_is_heard_with_a_tap_the_notice_goes_and_the_dot_that_start_up_held_back_comes(
    monkeypatch, qt_app, model, capsys
):
    """Input Monitoring can read as off while the key comes through all the same, by way of Accessibility.
    Start-up then holds the dot back, since a tap could not be counted on, and the first tap shows that it can."""
    a = make_app(monkeypatch, qt_app, model)
    a.listener.problem = NO_INPUT_MONITORING
    start_app(a, monkeypatch)
    capsys.readouterr()
    assert a.state.status.startswith("gazebox cannot see the hold key")
    wait(a, 1.0)
    tap(a)
    # The notice is taken back at once, and does not sit out its eight seconds over a key that works.
    assert a.listener.problem is None and a.status_text.startswith("Ready")
    assert not a.state.status.startswith("gazebox cannot see the hold key")
    assert a.state.dot == dot_of(a) and a.state.dot_text == app_mod.RECENTER_INVITE and a.recentering is None
    out = capsys.readouterr().out
    assert "[alt_r] is heard." in out and DOT_LINE in out
    # The dot is the one from start-up: it waits for a tap, measures on that tap, and is offered once.
    tap(a)
    assert a.recentering is not None and a.state.dot_text == app_mod.RECENTER_PROMPT
    a.keys.put(("esc", a.clock.t))
    a.step()
    wait(a, 1.0)
    tap(a)
    assert a.state.dot is None and capsys.readouterr().out == ""


def test_a_key_first_heard_with_a_hold_makes_a_selection_and_the_dot_is_left_to_a_double_tap(
    monkeypatch, qt_app, model, capsys
):
    a = make_app(monkeypatch, qt_app, model)
    a.listener.problem = NO_INPUT_MONITORING
    start_app(a, monkeypatch)
    capsys.readouterr()
    look_and_hold(a, 500, 400)
    assert a.state.box is not None and not a.state.status.startswith("gazebox cannot see")
    release(a, monkeypatch)
    assert latest_selection()["kind"] == "region" and a.state.dot is None
    wait(a, 3.0)
    tap(a)
    assert a.state.dot is None  # somebody at work is not shown a dot they did not ask for
    assert DOT_LINE not in capsys.readouterr().out


def test_with_the_dot_switched_off_a_key_that_turns_out_to_be_heard_brings_none(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    a.listener.problem = NO_INPUT_MONITORING
    start_app(a, monkeypatch)
    wait(a, 1.0)
    capsys.readouterr()
    tap(a)
    assert a.state.dot is None and a.state.status == "" and capsys.readouterr().out == ""


def test_secure_keyboard_entry_is_said_at_start_and_nothing_is_held_back_for_it(monkeypatch, qt_app, model, capsys):
    """Whether it stops a bare modifier key is not certain, so the app says it and goes on as usual."""
    warning = "Secure Keyboard Entry is on, and it blocks the hold key.\nTurn it off: in Terminal it is in the Terminal menu."
    a = make_app(monkeypatch, qt_app, model)
    a.listener.warning = warning
    start_app(a, monkeypatch)
    out = capsys.readouterr().out
    assert out.count(warning) == 1 and out.index("gazebox running.") < out.index(warning)
    assert a.state.dot == dot_of(a) and a.status_text.startswith("Ready")  # the dot is up, as on any start
    a.step()
    assert capsys.readouterr().out == ""
    # With the key not heard at all, that is what is said, and once.
    a = make_app(monkeypatch, qt_app, model)
    a.listener.problem, a.listener.warning = NO_INPUT_MONITORING, None
    start_app(a, monkeypatch)
    assert "Secure Keyboard Entry" not in capsys.readouterr().out


def test_a_key_that_turns_out_to_be_heard_takes_the_notice_back(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model)
    a.listener.problem = NO_INPUT_MONITORING
    start_app(a, monkeypatch)
    capsys.readouterr()
    look_and_hold(a, 500, 400)
    assert a.listener.problem is None and a.status_text == "Ready, calibration error 80 px"
    assert a.machine.selecting and a.state.box is not None  # and the hold is a hold
    release(a, monkeypatch)
    assert latest_selection()["kind"] == "region"


def test_a_listener_that_ends_while_gazebox_runs_is_reported_the_same_way(monkeypatch, qt_app, model, capsys):
    from gazebox import hotkey

    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    capsys.readouterr()
    a.step()
    assert capsys.readouterr().out == "" and a.status_text.startswith("Ready")

    a.listener.problem = hotkey.LISTENER_ENDED
    a.step()
    assert capsys.readouterr().out == hotkey.LISTENER_ENDED + "\n"
    assert a.state.status == "gazebox no longer hears the hold key: its key listener has stopped."
    assert a.status_text == a.state.status
    a.step()
    a.step()
    assert capsys.readouterr().out == ""  # once


def test_a_listener_that_ends_during_a_hold_drops_the_hold_and_shows_why(monkeypatch, qt_app, model, capsys):
    """The key-up that would end the hold cannot arrive, so the box must not go on following the eyes."""
    from gazebox import hotkey

    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    look_and_hold(a, 400, 400)
    assert a.machine.selecting and a.state.box is not None
    capsys.readouterr()

    a.listener.problem = hotkey.LISTENER_ENDED
    a.clock.t += 0.1
    a.step()
    assert capsys.readouterr().out == hotkey.LISTENER_ENDED + "\n"
    assert not a.machine.holding and a.state.box is None
    assert a.state.status == "gazebox no longer hears the hold key: its key listener has stopped."
    # It stays up as long as it does when nothing was held, and no selection comes of the hold.
    wait(a, app_mod.PROBLEM_S - 0.5)
    assert a.state.status.startswith("gazebox no longer hears the hold key") and a.state.box is None
    wait(a, 1.0)
    assert a.state.status == "" and latest_selection() is None


def test_a_camera_error_is_what_a_hold_shows_in_place_of_a_guess(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model)
    error = "Camera access is off for Terminal.\nTurn it on in System Settings > Privacy & Security > Camera."
    a.tracker.error = error
    a.step()
    assert f"error: {error}" in capsys.readouterr().out
    assert a.status_text == "Camera access is off for Terminal."

    a.keys.put(("down", a.clock.t))
    a.clock.t += 1.0
    a.step()
    assert a.state.status == "Camera access is off for Terminal."  # not "is your face in view?"
    a.keys.put(("up", a.clock.t))
    a.step()
    assert a.state.status == "Camera access is off for Terminal."
    assert capsys.readouterr().out == "Camera access is off for Terminal.\n"


# ---- Screen Recording off: every capture shows the desktop picture and nothing else -----------

NO_SCREEN_RECORDING = (
    "Screen Recording is off for Terminal, so a capture shows only the desktop picture.\n"
    "Turn it on in System Settings > Privacy & Security > Screen & System Audio Recording. Then, or if it is on "
    "there already, quit Terminal, open it again and start gazebox."
)
NO_SCREEN_RECORDING_SHORT = "Screen Recording is off for Terminal, so a capture shows only the desktop picture."


def test_screen_recording_off_is_said_once_at_start_in_the_menu_and_with_every_selection(
    monkeypatch, qt_app, model, capsys
):
    a = make_app(monkeypatch, qt_app, model, recenter="off", pin_s=20.0)
    asked = []
    monkeypatch.setattr(app_mod, "capture_blocked", lambda: asked.append(1) or NO_SCREEN_RECORDING)
    start_app(a, monkeypatch)
    out = capsys.readouterr().out
    assert out.count(NO_SCREEN_RECORDING) == 1
    assert out.index("Ctrl+C to quit.") < out.index(NO_SCREEN_RECORDING)  # last, where it is seen
    assert a.status_text == NO_SCREEN_RECORDING_SHORT
    assert a.state.status == ""  # nothing is on the screen about it until something is captured

    # The selection is made and kept as ever, and says what its picture is in place of "Region copied".
    rect = select_region(a, monkeypatch)
    assert latest_selection()["kind"] == "region" and a.state.pin.as_list() == rect
    assert a.state.status == NO_SCREEN_RECORDING_SHORT
    # It stays up long enough to be read, and the marker stays after it.
    wait(a, app_mod.NOTICE_S - 0.5)
    assert app_mod.NOTICE_S - 0.5 > app_mod.FLASH_S and a.state.status == NO_SCREEN_RECORDING_SHORT
    wait(a, 1.0)
    assert a.state.status == "" and a.state.pin.as_list() == rect
    # With the next selection again. The terminal has it once, and macOS is asked once: its answer does not change.
    a.clock.t += 2.0
    select_region(a, monkeypatch, 0.6, 0.4)
    assert a.state.status == NO_SCREEN_RECORDING_SHORT
    assert capsys.readouterr().out == "" and asked == [1]


def test_with_screen_recording_on_nothing_is_said_about_it(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    monkeypatch.setattr(app_mod, "capture_blocked", lambda: None)
    start_app(a, monkeypatch)
    assert "Screen Recording" not in capsys.readouterr().out and a.status_text == "Ready, calibration error 80 px"
    select_region(a, monkeypatch)
    assert a.state.status == "Region copied"
    wait(a, app_mod.FLASH_S + 0.1)
    assert a.state.status == ""


def test_a_camera_or_a_key_that_does_not_work_comes_before_screen_recording_in_the_menu(monkeypatch, qt_app, model):
    """Without the camera or the key there is no selection at all, so that is what the one line says."""
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    monkeypatch.setattr(app_mod, "capture_blocked", lambda: NO_SCREEN_RECORDING)
    start_app(a, monkeypatch)
    assert a.status_text == NO_SCREEN_RECORDING_SHORT
    a.listener.problem = NO_INPUT_MONITORING
    a.step()
    assert a.status_text == "gazebox cannot see the hold key: Input Monitoring is off for Terminal."
    a.tracker.error = "Camera access is off for Terminal.\nTurn it on."
    a.step()
    assert a.status_text == "Camera access is off for Terminal."


def test_with_snap_the_region_that_is_kept_says_what_its_picture_is_too(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=[], recenter="off")
    monkeypatch.setattr(app_mod, "capture_blocked", lambda: NO_SCREEN_RECORDING)
    start_app(a, monkeypatch)
    select_and_snap(a, monkeypatch)
    assert a.state.status == NO_SCREEN_RECORDING_SHORT
    wait(a, app_mod.NOTICE_S - 0.5)
    assert a.state.status == NO_SCREEN_RECORDING_SHORT


def test_capture_blocked_reads_the_permission_and_says_what_to_do(monkeypatch):
    from gazebox import permissions

    monkeypatch.setattr(permissions, "host_name", lambda: "Terminal")
    monkeypatch.setattr(permissions, "screen_recording", lambda: permissions.DENIED)
    assert app_mod.capture_blocked() == NO_SCREEN_RECORDING
    assert app_mod.headline(NO_SCREEN_RECORDING) == NO_SCREEN_RECORDING_SHORT
    assert permissions.settings_path("screen_recording") in NO_SCREEN_RECORDING
    # Only a plain no counts: on, not a Mac, and an answer that could not be read all say nothing.
    for status in (permissions.GRANTED, permissions.UNSUPPORTED, permissions.UNKNOWN):
        monkeypatch.setattr(permissions, "screen_recording", lambda status=status: status)
        assert app_mod.capture_blocked() is None

    def broken():
        raise OSError("no such framework")

    monkeypatch.setattr(permissions, "screen_recording", broken)
    assert app_mod.capture_blocked() is None  # a question about a permission never stops the app


def test_anywhere_but_a_mac_there_is_no_screen_recording_to_be_off(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert app_mod.capture_blocked() is None  # the real question, with nothing standing in for macOS


# ---- the app that was in front keeps the keyboard ---------------------------------------------


def the_front(monkeypatch, active, comes=True):
    """macOS as far as the front goes: whether gazebox is in front, and who it asked to have the front back."""
    mac = types.SimpleNamespace(active=active, comes=comes, asked=[])

    def activate(app):
        mac.asked.append(app)
        mac.active = not mac.comes
        return mac.comes

    monkeypatch.setattr(app_mod.macos, "is_active", lambda: mac.active)
    monkeypatch.setattr(app_mod.macos, "activate", activate)
    return mac


def test_the_app_that_was_in_front_gets_the_front_back_once_qt_has_taken_it(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    mac = the_front(monkeypatch, active=False)
    start_app(a, monkeypatch, front="Terminal")
    # Qt asks macOS for the front as the event loop starts, and macOS gives it a moment later.
    wait(a, 0.2)
    assert mac.asked == [] and a.handed_back is None
    mac.active = True
    a.clock.t += 1 / 60
    a.step()
    assert mac.asked == ["Terminal"] and a.handed_back is True  # at once, on the very next step
    # That was all: the terminal is in front again and is not asked for a second time.
    wait(a, 2 * app_mod.FRONT_WATCH_S)
    assert mac.asked == ["Terminal"]


def test_a_front_that_does_not_come_back_is_asked_for_again_a_few_times_and_then_no_more(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    mac = the_front(monkeypatch, active=True, comes=False)
    start_app(a, monkeypatch, front="Terminal")
    a.step()
    assert mac.asked == ["Terminal"] and a.handed_back is False
    a.clock.t += app_mod.FRONT_ASK_S / 2
    a.step()
    assert len(mac.asked) == 1  # not on every frame
    wait(a, app_mod.FRONT_WATCH_S + 1)
    asked = len(mac.asked)
    assert 3 <= asked <= app_mod.FRONT_WATCH_S / app_mod.FRONT_ASK_S + 1 and set(mac.asked) == {"Terminal"}
    wait(a, 5.0)
    assert len(mac.asked) == asked


def test_gazebox_in_front_long_after_start_is_left_there(monkeypatch, qt_app, model):
    """By then the app that was noted at start may not be the one the user is in, and Qt no longer brings
    gazebox to the front: whoever did, meant it."""
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    mac = the_front(monkeypatch, active=False)
    start_app(a, monkeypatch, front="Terminal")
    wait(a, app_mod.FRONT_WATCH_S + 0.1)
    mac.active = True
    wait(a, 2.0)
    assert mac.asked == [] and a.handed_back is None


def test_with_nobody_noted_in_front_macos_is_not_asked_about_the_front(monkeypatch, qt_app, model):
    def unasked(*args):
        raise AssertionError("asked macOS about the front with nobody to give it back to")

    a = make_app(monkeypatch, qt_app, model, recenter="off")
    monkeypatch.setattr(app_mod.macos, "is_active", unasked)
    monkeypatch.setattr(app_mod.macos, "activate", unasked)
    start_app(a, monkeypatch)  # as anywhere but on a Mac, and as the tests and scenarios that pass no app
    wait(a, 1.0)
    assert a.handed_back is None


# ---- the menu bar item ----------------------------------------------------------------------


class MenuTray:
    """Stands in for QSystemTrayIcon, which the offscreen platform does not have."""

    made = []

    def __init__(self, icon):
        self.menu, self.tooltip, self.shown = None, None, False
        MenuTray.made.append(self)

    @staticmethod
    def isSystemTrayAvailable():
        return True

    def setContextMenu(self, menu):
        self.menu = menu

    def setToolTip(self, text):
        self.tooltip = text

    def setIcon(self, icon):
        pass

    def show(self):
        self.shown = True

    def hide(self):
        self.shown = False

    def isVisible(self):
        return self.shown


@pytest.fixture
def tray(monkeypatch):
    MenuTray.made = []
    monkeypatch.setattr(QtWidgets, "QSystemTrayIcon", MenuTray)
    return MenuTray


def menu_texts(a):
    return ["-" if action.isSeparator() else action.text() for action in a.menu.menu.actions()]


def test_the_app_has_everything_the_menu_asks_of_a_controller(monkeypatch, qt_app, model):
    from gazebox import menubar

    a = make_app(monkeypatch, qt_app, model)
    for attribute in ("status_text", "paused", "skydive"):
        assert attribute in menubar.Controller.__annotations__ and hasattr(a, attribute)
    for method in ("toggle_pause", "recentre", "recalibrate", "set_skydive", "open_config", "quit"):
        assert callable(getattr(menubar.Controller, method)) and callable(getattr(a, method))
    assert a.status_text == "Ready, calibration error 80 px" and a.paused is False and a.skydive is False
    model.error_px = None
    assert a.status_text == "Ready, calibration error unknown"


def test_the_item_is_made_at_start_and_start_up_says_what_it_does(monkeypatch, qt_app, model, capsys, tray):
    a = make_app(monkeypatch, qt_app, model, menu_bar=True)
    assert a.menu is None  # not before start
    start_app(a, monkeypatch)
    out = capsys.readouterr().out
    assert "The gazebox item in the menu bar pauses, re-centres, recalibrates and quits (--no-menu: no item).\n" in out
    [item] = tray.made
    assert item.shown and a.menu.tray is item and a.menu.error is None
    assert menu_texts(a)[0] == "gazebox: Ready, calibration error 80 px"
    assert item.tooltip == "gazebox: Ready, calibration error 80 px"
    a.shutdown()
    assert not item.shown  # the item leaves the menu bar with gazebox


def test_no_item_when_the_menu_is_switched_off(monkeypatch, qt_app, model, capsys, tray):
    a = make_app(monkeypatch, qt_app, model, menu_bar=False)
    start_app(a, monkeypatch)
    assert a.menu is None and tray.made == [] and "menu bar" not in capsys.readouterr().out
    a.toggle_pause()  # what the menu does still works without one
    assert a.paused
    a.shutdown()


def test_without_a_menu_bar_gazebox_says_so_once_and_runs(monkeypatch, qt_app, model, capsys):
    """The offscreen platform has no system tray, like a Mac on which the item cannot be made."""
    a = make_app(monkeypatch, qt_app, model, menu_bar=True)
    start_app(a, monkeypatch)
    out = capsys.readouterr().out
    assert out.count("There is no menu bar or system tray here. gazebox runs without its menu.") == 1
    assert "The gazebox item in the menu bar" not in out and "Ctrl+C to quit." in out
    assert a.state.dot == dot_of(a)  # everything else is as it would be
    for _ in range(3):
        a.step()
    a.toggle_pause()
    a.toggle_pause()
    assert "menu bar or system tray" not in capsys.readouterr().out
    assert select_region(a, monkeypatch)


def test_a_menu_that_cannot_be_built_at_all_does_not_stop_gazebox(monkeypatch, qt_app, model, capsys):
    def broken(*args):
        raise RuntimeError("no menus today")

    monkeypatch.setattr(QtWidgets, "QMenu", broken)
    a = make_app(monkeypatch, qt_app, model, menu_bar=True)
    start_app(a, monkeypatch)
    out = capsys.readouterr().out
    assert "The menu bar item could not be created (no menus today). gazebox runs without it." in out
    a.toggle_pause()
    assert a.paused
    a.toggle_pause()
    assert select_region(a, monkeypatch) is not None


def test_choosing_from_the_menu_reaches_the_app_and_the_menu_follows(monkeypatch, qt_app, model, capsys, tray):
    a = make_app(monkeypatch, qt_app, model, menu_bar=True, recenter="off")
    start_app(a, monkeypatch)
    capsys.readouterr()
    actions = a.menu.actions

    actions["pause"].trigger()
    assert a.paused and actions["pause"].text() == "Resume tracking" and not actions["recentre"].isEnabled()
    assert actions["status"].text() == "gazebox: Paused" and tray.made[0].tooltip == "gazebox: Paused"
    actions["pause"].trigger()
    assert not a.paused and actions["pause"].text() == "Pause tracking"
    assert actions["status"].text() == "gazebox: Ready, calibration error 80 px"

    actions["skydive"].trigger()
    assert a.skydive and a.pin_s == config.SKYDIVE_PIN_S and actions["skydive"].isChecked()
    assert a.settings.mode == "skydive"
    actions["recentre"].trigger()
    assert a.state.dot == dot_of(a)
    quits = []
    monkeypatch.setattr(a, "qt_app", types.SimpleNamespace(quit=lambda: quits.append(1)))
    actions["quit"].trigger()
    assert quits == [1]
    out = capsys.readouterr().out  # all of it was said in the terminal as it happened
    for said in ("Paused: the camera is off.", "Tracking again.", "Skydive mode on:", "Re-centre: look at the dot", "Quitting gazebox."):
        assert said in out

    # A problem shows at the top of the menu as soon as it is known, and goes when it does.
    a.listener.problem = NO_INPUT_MONITORING
    a.step()
    assert actions["status"].text() == "gazebox: gazebox cannot see the hold key: Input Monitoring is off for Terminal."
    a.listener.problem = None
    a.step()
    assert actions["status"].text() == "gazebox: Ready, calibration error 80 px"
    a.tracker.error = "Camera 0 did not open: another app is using it, or there is no camera 0.\nClose it."
    a.step()
    assert actions["status"].text().startswith("gazebox: Camera 0 did not open")


# ---- pause and resume -----------------------------------------------------------------------


def test_pause_stops_the_tracker_so_the_camera_goes_off_and_resume_starts_it_again(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    assert a.tracker.calls == ["start"]
    capsys.readouterr()

    a.toggle_pause()
    assert a.paused and a.tracker.calls == ["start", "stop"] and a.status_text == "Paused"
    assert capsys.readouterr().out == (
        "Paused: the camera is off. Resume tracking in the gazebox menu switches it back on.\n"
    )
    a.toggle_pause()
    assert not a.paused and a.tracker.calls == ["start", "stop", "start"]
    assert capsys.readouterr().out == "Tracking again.\n" and a.status_text.startswith("Ready")
    assert select_region(a, monkeypatch) is not None


def test_a_hold_while_paused_says_so_and_captures_nothing(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    # The eyes were on a spot just before the pause. That is not where they are afterwards.
    watch(a, synthetic_features(300, 300), 1.0)
    assert len(a.raw_history) > 20
    a.toggle_pause()
    assert len(a.raw_history) == 0
    capsys.readouterr()
    monkeypatch.setattr(app_mod, "grab_primary", lambda: pytest.fail("captured while paused"))
    # Frames that were on their way when the tracker stopped are not taken either. They are stamped
    # during the hold, where a frame that got through would give the hold a box: one from before the
    # key went down is passed over in any case.
    look_and_hold(a, 300, 300)
    assert len(a.raw_history) == 0
    assert a.state.box is None and a.state.status == app_mod.PAUSED_TEXT
    assert a.state.status == "Paused: choose Resume tracking in the gazebox menu"
    a.keys.put(("up", a.clock.t))
    a.step()
    assert a.state.status == app_mod.PAUSED_TEXT and latest_selection() is None
    assert capsys.readouterr().out == app_mod.PAUSED_TEXT + "\n"


@pytest.mark.parametrize("state", ["paused", "calibrating", "camera error"])
def test_a_double_tap_with_no_camera_says_why_and_puts_no_dot_up(monkeypatch, qt_app, model, capsys, state):
    """The dot would sit there for its eight seconds with the camera off, and then blame a face that is not
    in view. A hold in the same state names the real reason, and so does this."""
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    if state == "paused":
        a.toggle_pause()
        reason = app_mod.PAUSED_TEXT
    elif state == "calibrating":
        monkeypatch.setattr(app_mod.subprocess, "Popen", lambda cmd, **options: Child(cmd, **options))
        a.recalibrate()
        reason = app_mod.CALIBRATING_TEXT
    else:
        a.tracker.error = "Camera access is off for Terminal.\nTurn it on in System Settings."
        a.step()
        reason = "Camera access is off for Terminal."
    capsys.readouterr()
    double_tap(a)
    assert a.state.dot is None and a.recentering is None and a.state.status == reason
    assert capsys.readouterr().out == reason + "\n"
    wait(a, 9.0)  # longer than a dot waits for a face
    assert "No face in view" not in capsys.readouterr().out and a.state.dot is None


def test_recentre_from_the_menu_with_a_camera_that_does_not_work_says_so_and_puts_no_dot_up(
    monkeypatch, qt_app, model, capsys
):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    a.tracker.error = "Camera access is off for Terminal.\nTurn it on in System Settings."
    a.step()
    wait(a, 1.0)
    capsys.readouterr()
    a.recentre()
    assert a.state.dot is None and not a.invite_until
    assert a.state.status == "Camera access is off for Terminal."
    assert capsys.readouterr().out == "Camera access is off for Terminal.\nTurn it on in System Settings.\n"


def test_pause_takes_down_whatever_is_on_screen(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, pin_s=20.0, recenter="off")
    start_app(a, monkeypatch)
    select_region(a, monkeypatch)
    assert a.state.pin is not None
    look_and_hold(a, 400, 300)  # and the key is down again
    assert a.machine.selecting
    a.toggle_pause()
    assert a.state.pin is None and a.state.box is None and not a.machine.holding
    a.keys.put(("up", a.clock.t))  # the release of that hold is nothing now
    a.step()
    assert a.state.box is None and a.state.flash is None

    a.toggle_pause()
    a.recentre()
    assert a.state.dot is not None
    a.toggle_pause()
    assert a.state.dot is None and not a.invite_until


def test_a_camera_that_fails_after_resume_is_reported_again(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    a.tracker.error = "Camera 0 did not open: another app is using it, or there is no camera 0.\nClose it."
    a.step()
    assert "error: Camera 0 did not open" in capsys.readouterr().out
    a.toggle_pause()
    a.tracker.error = None
    a.toggle_pause()
    a.step()
    assert "error:" not in capsys.readouterr().out
    a.tracker.error = "Camera access is off for Terminal.\nTurn it on."
    a.step()
    assert "error: Camera access is off for Terminal." in capsys.readouterr().out


# ---- re-centre from the menu ------------------------------------------------------------------


def test_recentre_from_the_menu_puts_the_dot_up_and_waits_for_the_tap(monkeypatch, qt_app, model, capsys):
    """The eyes are on the menu when the item is chosen, so nothing is measured until the user taps."""
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    capsys.readouterr()
    a.recentre()
    assert capsys.readouterr().out == (
        "Re-centre: look at the dot in the middle of the screen and tap [alt_r]. Esc skips it.\n"
    )
    assert a.state.dot == dot_of(a) and a.state.dot_text == INVITE and a.recentering is None
    a.recentre()  # chosen again while the dot is up: nothing new
    assert capsys.readouterr().out == "" and a.recentering is None
    watch(a, seen(dot_of(a)[0], 10), 2.0)  # looking at the menu bar
    assert a.recentering is None and a.offset == (0.0, 0.0)
    watch(a, seen(*dot_of(a)), 0.4)
    tap(a)
    assert a.recentering is not None
    watch(a, seen(*dot_of(a)), 2.0)
    assert a.offset != (0.0, 0.0) and a.state.dot is None


def test_recentre_from_the_menu_clears_a_marker_first(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, pin_s=20.0, recenter="off")
    start_app(a, monkeypatch)
    select_region(a, monkeypatch)
    assert a.state.pin is not None
    a.recentre()
    assert a.state.pin is None and a.state.dot == dot_of(a)
    tap(a)  # the tap is for the dot, not for a marker that is no longer there
    assert a.recentering is not None


def test_recentre_says_why_it_cannot_when_paused_or_when_the_key_is_not_heard(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    a.toggle_pause()
    capsys.readouterr()
    a.recentre()
    assert capsys.readouterr().out == "Re-centre needs the camera: resume tracking first.\n" and a.state.dot is None
    a.toggle_pause()

    a.listener.problem = NO_INPUT_MONITORING
    a.step()
    wait(a, app_mod.PROBLEM_S + 1)
    capsys.readouterr()
    a.recentre()  # the dot would wait for a tap that cannot come
    assert a.state.dot is None and a.state.status.startswith("gazebox cannot see the hold key")
    assert capsys.readouterr().out == NO_INPUT_MONITORING + "\n"


# ---- recalibrate ------------------------------------------------------------------------------


class Child:
    """Stands in for the `gazebox calibrate` process."""

    def __init__(self, cmd, **options):
        self.cmd, self.options, self.returncode, self.terminated = cmd, options, None, False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True


@pytest.fixture
def children(monkeypatch):
    started = []
    monkeypatch.setattr(
        app_mod.subprocess, "Popen", lambda cmd, **options: started.append(Child(cmd, **options)) or started[-1]
    )
    return started


def test_recalibrate_runs_gazebox_calibrate_with_tracking_paused_and_takes_up_the_result(
    monkeypatch, qt_app, model, capsys, children
):
    a = make_app(monkeypatch, qt_app, model, camera_index=1, recenter="off", screen=SCREEN)
    start_app(a, monkeypatch)
    a.offset = (30.0, -12.0)  # from a re-centre under the old calibration
    box_before = a.box_wh
    capsys.readouterr()

    a.recalibrate()
    [child] = children
    assert child.cmd == [sys.executable, "-m", "gazebox", "calibrate", "--camera", "1"]
    # Started in gazebox's own folder, and not in whatever project the terminal happens to be in.
    assert child.options == {"cwd": config.child_cwd(), "env": config.child_env()}
    assert a.tracker.calls == ["start", "stop"]  # the calibration needs the camera
    assert a.paused and a.status_text == "Calibrating"
    assert capsys.readouterr().out == "Recalibrating: tracking is paused until the calibration window closes.\n"

    # While its window is open the app goes on running, and the other items say what is going on.
    a.step()
    a.toggle_pause()
    a.recalibrate()
    a.recentre()
    assert len(children) == 1 and a.paused and a.tracker.calls == ["start", "stop"]
    out = capsys.readouterr().out
    assert out.count("Calibration is running: gazebox carries on when its window closes.") == 2
    assert "Re-centre needs the camera" in out
    a.keys.put(("down", a.clock.t))
    a.clock.t += 1.0
    a.step()
    assert a.state.status == app_mod.CALIBRATING_TEXT
    a.keys.put(("up", a.clock.t))
    a.step()
    capsys.readouterr()

    # The child saves a finer calibration and ends.
    finer = dataclasses.replace(model, error_px=40.0, rms_x_px=30.0, rms_y_px=34.0)
    finer.save(config.calibration_path())
    child.returncode = 0
    a.step()
    assert a.calibrating is None and not a.paused and a.tracker.calls == ["start", "stop", "start"]
    assert a.model.error_px == 40.0 and a.box_wh != box_before and a.box_wh == a.estimator.box_wh
    assert a.offset == (0.0, 0.0)  # the old offset belonged to the old calibration
    out = capsys.readouterr().out
    assert out.startswith(f"Using the new calibration: error 40 px, box {a.box_wh[0]} x {a.box_wh[1]} px.\n")
    assert out.endswith("Tracking again.\n") and a.status_text == "Ready, calibration error 40 px"
    rect = select_region(a, monkeypatch)
    assert tuple(rect[2:]) == a.box_wh and latest_selection()["calibration_error_px"] == 40.0


def test_a_calibration_that_was_not_finished_leaves_the_one_from_before(monkeypatch, qt_app, model, capsys, children):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    a.recalibrate()
    capsys.readouterr()
    children[0].returncode = 1  # Esc in the calibration window
    a.step()
    assert a.model is model and not a.paused and a.tracker.calls == ["start", "stop", "start"]
    assert capsys.readouterr().out == (
        "No new calibration was saved, so the one from before stays in use. Tracking again.\n"
    )


def test_a_new_calibration_that_cannot_be_read_leaves_the_one_from_before(monkeypatch, qt_app, model, capsys, children):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    a.recalibrate()
    capsys.readouterr()
    config.calibration_path().parent.mkdir(parents=True, exist_ok=True)
    config.calibration_path().write_text('{"version": 99}')
    children[0].returncode = 0
    a.step()
    assert a.model is model and not a.paused
    out = capsys.readouterr().out
    assert out.startswith(f"The new calibration in {config.calibration_path()} cannot be used (")
    assert out.endswith("so the one from before stays in use. Tracking again.\n")


def test_a_calibration_that_cannot_be_started_resumes_at_once(monkeypatch, qt_app, model, capsys):
    def refuse(cmd, **options):
        raise OSError("cannot fork")

    monkeypatch.setattr(app_mod.subprocess, "Popen", refuse)
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    capsys.readouterr()
    a.recalibrate()
    assert a.calibrating is None and not a.paused and a.tracker.calls == ["start", "stop", "start"]
    assert capsys.readouterr().out == "The calibration could not be started (cannot fork).\n"


def test_quitting_while_the_calibration_runs_ends_it_too(monkeypatch, qt_app, model, children):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    a.recalibrate()
    a.shutdown()
    assert children[0].terminated
    assert a.listener.stopped and a.tracker.calls[-1] == "stop"


# ---- a calibration saved while gazebox runs, by `gazebox calibrate` in another terminal --------


def finer_than(model):
    return dataclasses.replace(model, error_px=40.0, rms_x_px=30.0, rms_y_px=34.0)


def calibrated_app(monkeypatch, qt_app, model, **settings):
    """The app as run_app starts it: on the calibration that is in the file."""
    model.save(config.calibration_path())
    a = make_app(monkeypatch, qt_app, model, recenter="off", screen=SCREEN, **settings)
    start_app(a, monkeypatch)
    return a


def test_a_calibration_saved_in_another_terminal_is_taken_up_without_a_restart(monkeypatch, qt_app, model, capsys):
    """The app's own messages send the user to `gazebox calibrate`, and the terminal gazebox runs in is taken,
    so the command is run in another one. What it saves has to count here."""
    a = calibrated_app(monkeypatch, qt_app, model)
    a.offset = (30.0, -12.0)  # from a re-centre under the old calibration
    box_before = a.box_wh
    capsys.readouterr()
    wait(a, 3 * app_mod.CALIBRATION_LOOK_S)
    assert a.model is model and capsys.readouterr().out == ""  # the file is as it was, and so is everything else

    finer_than(model).save(config.calibration_path())
    wait(a, app_mod.CALIBRATION_LOOK_S + 0.1)
    assert a.model.error_px == 40.0 and a.box_wh != box_before and a.box_wh == a.estimator.box_wh
    assert a.offset == (0.0, 0.0)  # the old offset belonged to the old calibration
    # Said as the menu's Recalibrate says it: in the terminal, in the menu, and on the overlay, since the
    # user is looking at another terminal.
    assert capsys.readouterr().out == (
        f"Using the new calibration: error 40 px, box {a.box_wh[0]} x {a.box_wh[1]} px.\n"
    )
    assert a.status_text == "Ready, calibration error 40 px"
    assert a.state.status == "Using the new calibration: error 40 px"
    wait(a, app_mod.NOTICE_S + 0.1)
    assert a.state.status == ""
    # Once: the file is not read again until it changes again.
    wait(a, 5 * app_mod.CALIBRATION_LOOK_S)
    assert capsys.readouterr().out == "" and not a.paused and a.tracker.calls == ["start"]
    rect = select_region(a, monkeypatch)
    assert tuple(rect[2:]) == a.box_wh and latest_selection()["calibration_error_px"] == 40.0


def test_a_calibration_that_comes_during_a_selection_waits_until_the_selection_is_done(monkeypatch, qt_app, model):
    """The box that was up is the box that is captured, and its record says what it was made with."""
    a = calibrated_app(monkeypatch, qt_app, model)
    look_and_hold(a, 500, 400)
    shown = a.state.box
    finer_than(model).save(config.calibration_path())
    a.clock.t += 2 * app_mod.CALIBRATION_LOOK_S
    a.step()
    assert a.model is model and a.state.box == shown  # the key is still down
    release(a, monkeypatch)
    assert a.model is model and a.capture is not None  # its record is not final yet
    saved = latest_selection()
    assert saved["rect"] == shown.as_list() and saved["calibration_error_px"] == 80.0
    wait(a, app_mod.CALIBRATION_LOOK_S + 0.1)
    assert a.capture is None and a.model.error_px == 40.0
    assert latest_selection()["calibration_error_px"] == 80.0  # the record still says what it was made with


def test_a_marker_on_the_screen_is_not_taken_down_to_say_that_a_calibration_came(monkeypatch, qt_app, model, capsys):
    a = calibrated_app(monkeypatch, qt_app, model, pin_s=30.0, marker_follows_content=False)
    rect = select_region(a, monkeypatch)
    wait(a, 1.5)  # the selection is settled and says so no longer; its marker is up
    assert a.state.pin.as_list() == rect and a.state.status == ""
    capsys.readouterr()
    finer_than(model).save(config.calibration_path())
    wait(a, app_mod.CALIBRATION_LOOK_S + 0.1)
    assert a.model.error_px == 40.0 and "Using the new calibration: error 40 px" in capsys.readouterr().out
    assert a.state.pin.as_list() == rect and a.state.status == ""


def test_a_calibration_file_that_cannot_be_used_is_said_once_and_the_one_in_use_stays(monkeypatch, qt_app, model, capsys):
    a = calibrated_app(monkeypatch, qt_app, model)
    capsys.readouterr()
    config.calibration_path().write_text('{"version": 99}')
    wait(a, app_mod.CALIBRATION_LOOK_S + 0.1)
    out = capsys.readouterr().out
    assert a.model is model and a.status_text == "Ready, calibration error 80 px"
    assert out.startswith(f"The calibration now in {config.calibration_path()} cannot be used (")
    assert out.endswith("so the one from before stays in use. Run `gazebox calibrate` again.\n")
    wait(a, 5 * app_mod.CALIBRATION_LOOK_S)
    assert capsys.readouterr().out == ""  # once
    # A good one that follows is taken up as any other.
    finer_than(model).save(config.calibration_path())
    wait(a, app_mod.CALIBRATION_LOOK_S + 0.1)
    assert a.model.error_px == 40.0 and capsys.readouterr().out.startswith("Using the new calibration: error 40 px")


def test_a_calibration_file_that_goes_away_changes_nothing(monkeypatch, qt_app, model, capsys):
    a = calibrated_app(monkeypatch, qt_app, model)
    capsys.readouterr()
    config.calibration_path().unlink()
    wait(a, 2 * app_mod.CALIBRATION_LOOK_S)
    assert a.model is model and capsys.readouterr().out == ""
    rect = select_region(a, monkeypatch)
    assert tuple(rect[2:]) == a.box_wh
    # And one that is put there afterwards is a new one.
    finer_than(model).save(config.calibration_path())
    wait(a, app_mod.CALIBRATION_LOOK_S + 0.1)
    assert a.model.error_px == 40.0


def test_what_the_menu_s_recalibrate_saved_is_taken_up_once(monkeypatch, qt_app, model, capsys, children):
    """Its result is taken up when its window closes. The look at the file must not take it up a second time."""
    a = calibrated_app(monkeypatch, qt_app, model)
    a.recalibrate()
    finer_than(model).save(config.calibration_path())
    wait(a, 2 * app_mod.CALIBRATION_LOOK_S)
    assert a.model is model and a.calibrating is not None  # its window is still open: nothing is taken up yet
    capsys.readouterr()
    children[0].returncode = 0
    a.step()
    assert a.model.error_px == 40.0 and capsys.readouterr().out.count("Using the new calibration") == 1
    in_use = a.model
    wait(a, 5 * app_mod.CALIBRATION_LOOK_S)
    assert a.model is in_use and capsys.readouterr().out == ""


def test_the_calibration_file_is_looked_at_about_once_a_second_and_not_on_every_frame(monkeypatch, qt_app, model):
    a = calibrated_app(monkeypatch, qt_app, model)
    looks = []
    stamp = app_mod.calibration_stamp
    monkeypatch.setattr(app_mod, "calibration_stamp", lambda: looks.append(1) or stamp())
    wait(a, 10.0)  # 300 steps
    assert 9 <= len(looks) <= 11


def test_calibration_stamp_tells_one_saved_file_from_the_next(model):
    assert app_mod.calibration_stamp() is None  # no file
    model.save(config.calibration_path())
    first = app_mod.calibration_stamp()
    assert first is not None and app_mod.calibration_stamp() == first
    model.save(config.calibration_path())  # the same calibration, saved again: still another file
    assert app_mod.calibration_stamp() != first


# ---- Skydive mode, the config file, quit ------------------------------------------------------


def test_the_skydive_switch_turns_the_marker_on_and_off_for_this_run(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    capsys.readouterr()
    a.set_skydive(True)
    assert a.skydive and a.pin_s == config.SKYDIVE_PIN_S == 60.0
    assert a.settings.mode == "skydive" and a.settings.pin_s is None  # what `mode` in the config file sets
    out = capsys.readouterr().out
    assert out.startswith("Skydive mode on: each selection stays marked for up to 60 s.")
    assert "`gazebox skydive`" in out
    assert 'It stays on until gazebox quits. To start in it every time, set mode = "skydive" in the config file.' in out
    select_region(a, monkeypatch)
    assert a.state.pin is not None

    a.set_skydive(False)
    assert not a.skydive and a.pin_s == 0.0 and a.settings.mode == "plain"
    assert a.state.pin is None  # the marker of the last selection goes with the mode
    assert capsys.readouterr().out == (
        "Skydive mode off: selections are not marked. "
        "It stays off until gazebox quits, whether or not Skydive is running.\n"
    )


def test_a_marker_time_the_user_set_stays_whatever_the_switch_says(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, pin_s=5.0, recenter="off")
    a.set_skydive(True)
    assert a.skydive and a.pin_s == 5.0
    assert "each selection stays marked for up to 5 s" in capsys.readouterr().out
    a.set_skydive(False)
    assert a.pin_s == 5.0
    assert capsys.readouterr().out.startswith("Skydive mode off: each selection stays marked for up to 5 s.")

    a = make_app(monkeypatch, qt_app, model, mode="skydive", pin_s=0.0, recenter="off")  # --skydive --pin 0
    a.set_skydive(False)
    a.set_skydive(True)
    assert a.pin_s == 0.0 and "Skydive mode on, but selections are not marked: the marker time is set to 0" in capsys.readouterr().out
    # --pin 0 says no marker, and that holds in every mode: the switch does not bring one back.
    a = make_app(monkeypatch, qt_app, model, pin_s=0.0, recenter="off")
    a.set_skydive(True)
    assert a.skydive and a.pin_s == 0.0
    select_region(a, monkeypatch)
    assert a.state.pin is None and a.state.flash is not None


# ---- marking selections for Skydive: the mode, and Skydive coming and going --------------------


def wait_for_check(a):
    """Let the time pass after which gazebox looks again whether Skydive is running."""
    a.clock.t += app_mod.SKYDIVE_CHECK_S + 0.01
    a.step()


def test_skydive_mode_keeps_the_marker_for_a_minute_and_a_tap_or_a_selection_takes_it_sooner(monkeypatch, qt_app, model):
    assert config.SKYDIVE_PIN_S == 60.0
    a = make_app(monkeypatch, qt_app, model, mode="skydive")
    rect = select_region(a, monkeypatch)
    assert a.state.pin.as_list() == rect and a.state.status == "Region copied · marked"
    a.clock.t += 59.0
    a.step()
    assert a.state.pin.as_list() == rect  # long after a spoken request has been heard and begun
    a.clock.t += 1.1
    a.step()
    assert a.state.pin is None

    select_region(a, monkeypatch)
    a.clock.t += 5.0
    tap(a)
    assert a.state.pin is None
    first = select_region(a, monkeypatch, 0.3, 0.3)
    a.clock.t += 5.0
    second = select_region(a, monkeypatch, 0.7, 0.7)
    assert a.state.pin.as_list() == second != first


def test_in_auto_mode_selections_are_marked_while_skydive_is_running(monkeypatch, qt_app, model, capsys):
    assert config.Settings().mode == "auto" and config.Settings().pin_s is None
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    start_app(a, monkeypatch)
    said = capsys.readouterr().out
    assert "When Skydive is running, each selection stays marked for it (--mode plain: never).\n" in said
    assert "stays marked for up to" not in said and "custom instructions" not in said
    select_region(a, monkeypatch)
    assert not a.skydive and a.state.pin is None and a.state.flash is not None  # as without Skydive

    a.mac.skydive_running = True
    wait_for_check(a)
    assert a.skydive and a.pin_s == 60.0 and a.settings.mode == "auto"
    said = capsys.readouterr().out
    assert said == (
        "Skydive is running: each selection stays marked for up to 60 s. To stop that: start gazebox with "
        "--mode plain. Select first, then tell Skydive what to do with it. Run `gazebox skydive` once for the "
        "custom instructions to paste into Skydive.\n"
    )
    rect = select_region(a, monkeypatch)
    assert a.state.pin.as_list() == rect and a.state.status == "Region copied · marked"
    for _ in range(3):
        wait_for_check(a)
    assert capsys.readouterr().out == "" and a.state.pin.as_list() == rect  # said once, and nothing changes

    a.mac.skydive_running = False
    wait_for_check(a)
    assert not a.skydive and a.pin_s == 0.0
    assert a.state.pin is None  # nobody is watching the screen for it any more
    assert capsys.readouterr().out == "Skydive is no longer running: selections are not marked.\n"
    select_region(a, monkeypatch)
    assert a.state.pin is None and a.state.flash is not None
    a.shutdown()


def test_skydive_is_looked_for_every_few_seconds_and_not_on_every_frame(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    asked = []
    monkeypatch.setattr(app_mod.macos, "skydive_running", lambda: asked.append(a.clock.t) or False)
    for _ in range(10 * 60):  # ten seconds of the loop
        a.clock.t += 1 / 60
        a.step()
    assert 3 <= len(asked) <= 5
    assert all(later - earlier >= app_mod.SKYDIVE_CHECK_S for earlier, later in zip(asked, asked[1:]))


def test_a_lookup_for_skydive_that_fails_counts_as_not_running(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model)

    def broken():
        raise OSError("no window server")

    monkeypatch.setattr(app_mod.macos, "skydive_running", broken)
    start_app(a, monkeypatch)
    wait_for_check(a)
    assert not a.skydive and "Traceback" not in capsys.readouterr().out
    a.shutdown()


def test_started_while_skydive_runs_gazebox_says_so_in_its_start_up_text_and_only_there(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    a.mac.skydive_running = True
    start_app(a, monkeypatch)
    said = capsys.readouterr().out
    assert a.skydive
    assert (
        'Each selection stays marked for up to 60 s, or until what it frames changes (magenta frame tagged '
        '"gazebox: this"). Tap the key to clear it.\n'
    ) in said
    assert (
        "Skydive is running, so selections are marked for it. To stop that: start gazebox with --mode plain.\n"
        "Select first, then tell Skydive what to do with it. Run `gazebox skydive` once"
    ) in said
    assert "Esc to clear" not in said
    wait_for_check(a)
    assert capsys.readouterr().out == ""
    a.shutdown()


def test_with_a_menu_the_lines_about_skydive_running_name_its_switch_as_the_way_to_stop(monkeypatch, qt_app, model, capsys, tray):
    """Skydive is most likely running whenever it is installed, whether or not it is in use. Someone at
    work with another agent has to be told how to be rid of a marker on every selection."""
    stop = "To stop that: untick Skydive mode in the gazebox menu, or start gazebox with --mode plain."
    a = make_app(monkeypatch, qt_app, model, recenter="off", menu_bar=True)
    a.mac.skydive_running = True
    start_app(a, monkeypatch)
    assert f"Skydive is running, so selections are marked for it. {stop}\n" in capsys.readouterr().out
    a.shutdown()

    a = make_app(monkeypatch, qt_app, model, recenter="off", menu_bar=True, warp=True)
    start_app(a, monkeypatch)
    capsys.readouterr()
    a.mac.skydive_running = True
    wait_for_check(a)
    said = capsys.readouterr().out
    assert said.startswith(f"Skydive is running: each selection stays marked for up to 60 s. {stop} Select first")
    assert said.endswith("The pointer is not moved while it runs.\n")
    a.menu.actions["skydive"].trigger()  # and the switch does stop it
    assert not a.skydive and a.settings.mode == "plain"
    a.shutdown()

    # A menu bar item that could not be made is not named.
    monkeypatch.setattr(tray, "isSystemTrayAvailable", staticmethod(lambda: False))
    a = make_app(monkeypatch, qt_app, model, recenter="off", menu_bar=True)
    a.mac.skydive_running = True
    start_app(a, monkeypatch)
    said = capsys.readouterr().out
    assert "To stop that: start gazebox with --mode plain.\n" in said and "untick" not in said
    a.shutdown()


@pytest.mark.parametrize("seconds", [0.0, 8.0])
def test_a_marker_time_the_user_set_is_not_put_down_to_skydive(monkeypatch, qt_app, model, capsys, seconds):
    """--pin holds in every mode. With --pin 0 nothing is marked although Skydive runs, and no line may say
    that it is; with --pin 8 everything is marked whether or not it runs, and --mode plain would not stop it."""
    marked = "selections are not marked" if seconds == 0 else "each selection stays marked for up to 8 s"
    a = make_app(monkeypatch, qt_app, model, recenter="off", pin_s=seconds)
    a.mac.skydive_running = True
    start_app(a, monkeypatch)
    said = capsys.readouterr().out
    assert a.skydive and "so selections are marked for it" not in said and "To stop that" not in said
    if seconds == 0:
        line = "Skydive is running, but selections are not marked: the marker time is set to 0 (--pin, or pin_seconds in the config file).\n"
        assert line in said and "tell Skydive what to do" not in said
    else:
        assert "Skydive is running. Select first, then tell Skydive what to do with it." in said
    a.shutdown()

    a = make_app(monkeypatch, qt_app, model, recenter="off", pin_s=seconds, warp=True)  # Skydive starts later
    a.step()
    capsys.readouterr()
    a.mac.skydive_running = True
    wait_for_check(a)
    said = capsys.readouterr().out
    assert said.startswith(f"Skydive is running{', but' if seconds == 0 else ':'} {marked}") and "To stop that" not in said
    assert ("tell Skydive what to do" in said) is (seconds > 0)
    assert said.endswith("The pointer is not moved while it runs.\n")  # which is what its running still changes

    a = make_app(monkeypatch, qt_app, model, recenter="off", pin_s=seconds, mode="skydive")
    start_app(a, monkeypatch)
    said = capsys.readouterr().out
    if seconds == 0:
        assert "Skydive mode, but selections are not marked: the marker time is set to 0 (--pin, or pin_seconds" in said
        assert "tell Skydive what to do" not in said
    else:
        assert "Skydive mode. Select first, then tell Skydive what to do with it." in said
    a.set_skydive(False)
    capsys.readouterr()
    a.set_skydive(True)
    said = capsys.readouterr().out
    assert said.startswith(f"Skydive mode on{', but' if seconds == 0 else ':'} {marked}")
    assert ("tell Skydive what to do" in said) is (seconds > 0) and "It stays on until gazebox quits." in said
    a.shutdown()


@pytest.mark.parametrize("mode, marked", [("skydive", True), ("plain", False)])
def test_a_mode_that_was_chosen_does_not_ask_whether_skydive_is_running(monkeypatch, qt_app, model, capsys, mode, marked):
    a = make_app(monkeypatch, qt_app, model, mode=mode, recenter="off")
    monkeypatch.setattr(app_mod.macos, "skydive_running", lambda: pytest.fail("asked whether Skydive is running"))
    a.mac.skydive_running = not marked  # whatever Skydive does, the mode stands
    start_app(a, monkeypatch)
    said = capsys.readouterr().out
    assert ("Skydive mode. Select first" in said) is marked and "When Skydive is running" not in said
    wait_for_check(a)
    select_region(a, monkeypatch)
    assert (a.state.pin is not None) is marked and a.skydive is marked
    assert capsys.readouterr().out == ""
    a.shutdown()


def test_the_switch_in_the_menu_outlasts_what_skydive_does(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, recenter="off")
    a.mac.skydive_running = True
    wait_for_check(a)
    assert a.skydive
    a.set_skydive(False)  # the user says no, with Skydive running
    capsys.readouterr()
    for _ in range(3):
        wait_for_check(a)
    assert not a.skydive and a.settings.mode == "plain" and capsys.readouterr().out == ""

    b = make_app(monkeypatch, qt_app, model, recenter="off")
    b.set_skydive(True)  # and yes, with Skydive not running
    capsys.readouterr()
    for _ in range(3):
        wait_for_check(b)
    assert b.skydive and b.settings.mode == "skydive" and capsys.readouterr().out == ""


def test_pin_alone_marks_for_any_agent_and_a_pin_of_zero_never_marks(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, pin_s=8.0, mode="plain")
    select_region(a, monkeypatch)
    assert a.state.pin is not None and not a.skydive
    a.clock.t += 8.1
    a.step()
    assert a.state.pin is None

    # In auto mode too, and start-up then makes no promise about Skydive that the figure has already settled.
    for seconds, line in ((8.0, "Each selection stays marked for up to 8 s"), (0.0, None)):
        a = make_app(monkeypatch, qt_app, model, pin_s=seconds, recenter="off")
        start_app(a, monkeypatch)
        said = capsys.readouterr().out
        assert "When Skydive is running" not in said and (line is None or line in said)
        assert ("stays marked" in said) is (line is not None)
        a.shutdown()

    a = make_app(monkeypatch, qt_app, model, pin_s=0.0)  # --pin 0 in auto mode
    a.mac.skydive_running = True
    wait_for_check(a)
    select_region(a, monkeypatch)
    assert a.skydive and a.state.pin is None and a.state.status == "Region copied"


def test_an_unknown_mode_is_refused(monkeypatch, qt_app, model):
    with pytest.raises(ValueError, match="mode must be one of auto, skydive, plain"):
        make_app(monkeypatch, qt_app, model, mode="freefall")


# ---- the pointer stays where it is while selections are marked for Skydive ---------------------


def test_the_pointer_is_never_moved_in_skydive_mode_even_with_warp(monkeypatch, qt_app, model, capsys):
    cands = [Candidate("OK button", 20, 40, 60, 20), Candidate("Cancel button", 120, 40, 60, 20)]
    a = make_app(monkeypatch, qt_app, model, warp=True, mode="skydive", recenter="off", snap=True, candidates=cands)
    start_app(a, monkeypatch)
    said = capsys.readouterr().out
    line = "The pointer is not moved in Skydive mode, even with --warp: Skydive takes a moving pointer for you taking over.\n"
    assert said.count(line) == 1 and "The pointer moves to each selection" not in said
    select_and_snap(a, monkeypatch)
    tap(a)  # the next candidate
    a.keys.put(("esc", a.clock.t))  # and back to the whole region
    a.step()
    assert a.state.status == "Region copied · marked"  # and it does not claim to have moved it
    assert a.moved == []
    a.shutdown()


def test_in_auto_mode_warp_moves_the_pointer_only_while_skydive_is_not_running(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, warp=True, recenter="off")
    start_app(a, monkeypatch)
    said = capsys.readouterr().out
    assert (
        "The pointer moves to each selection (--warp), but never while Skydive is running: "
        "Skydive takes a moving pointer for you taking over.\n"
    ) in said
    rect = select_region(a, monkeypatch)
    assert a.moved == [Rect(*rect).center] and a.state.status == "Region copied · pointer moved"

    a.mac.skydive_running = True
    wait_for_check(a)
    assert capsys.readouterr().out.rstrip().endswith("The pointer is not moved while it runs.")
    select_region(a, monkeypatch, 0.6, 0.6)
    assert len(a.moved) == 1 and a.state.status == "Region copied · marked"

    a.mac.skydive_running = False
    wait_for_check(a)
    assert capsys.readouterr().out.rstrip().endswith("The pointer moves to each selection again.")
    select_region(a, monkeypatch, 0.5, 0.5)
    assert len(a.moved) == 2
    a.shutdown()


def test_in_plain_mode_warp_is_as_it_was(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, warp=True, mode="plain", pin_s=8.0, recenter="off")
    a.mac.skydive_running = True
    start_app(a, monkeypatch)
    assert "The pointer moves to each selection (--warp).\n" in capsys.readouterr().out
    rect = select_region(a, monkeypatch)
    assert a.moved == [Rect(*rect).center] and a.state.status == "Region copied · pointer moved · marked"
    a.shutdown()


def test_the_switch_in_the_menu_says_what_becomes_of_the_pointer_under_warp(monkeypatch, qt_app, model, capsys):
    """Start-up promised that the pointer never moves while Skydive runs. Unticking Skydive mode takes that
    back, with Skydive still running, so the line that says it is off says that too."""
    a = make_app(monkeypatch, qt_app, model, warp=True)
    a.mac.skydive_running = True
    start_app(a, monkeypatch)
    assert "never while Skydive is running" in capsys.readouterr().out
    select_region(a, monkeypatch)
    assert a.moved == []

    a.set_skydive(False)
    out = capsys.readouterr().out
    assert "Skydive mode off: selections are not marked." in out
    assert "The pointer moves to each selection from now on (--warp), also while Skydive is running." in out
    a.clock.t += 2.0
    select_region(a, monkeypatch, fx=0.6)
    assert len(a.moved) == 1

    a.set_skydive(True)
    out = capsys.readouterr().out
    assert "Skydive mode on" in out and "The pointer is not moved while it is on, even with --warp." in out
    a.clock.t += 2.0
    select_region(a, monkeypatch)
    assert len(a.moved) == 1

    # Without --warp there is no pointer to speak of.
    b = make_app(monkeypatch, qt_app, model)
    b.set_skydive(True)
    b.set_skydive(False)
    assert "pointer" not in capsys.readouterr().out


def test_open_config_opens_the_file_the_way_gazebox_config_edit_does(monkeypatch, qt_app, model, capsys):
    from gazebox import cli

    monkeypatch.setattr(cli.platform, "system", lambda: "Linux")
    a = make_app(monkeypatch, qt_app, model)
    a.open_config()
    out = capsys.readouterr().out
    assert config.config_path().read_text() == config.config_template()
    assert f"Created {config.config_path()}." in out and "then start gazebox again" in out


def test_quit_says_so_and_ends_the_event_loop(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, screen=SCREEN)
    quits = []
    a.qt_app = types.SimpleNamespace(quit=lambda: quits.append(1))
    a.quit()
    assert quits == [1] and capsys.readouterr().out == "Quitting gazebox.\n"


# ---- run_app ------------------------------------------------------------------------------------


@pytest.fixture
def running(monkeypatch, qt_app, model):
    """run_app with a fake camera and fake keys. `go(settings)` runs it until the event loop has turned once."""
    from PySide6.QtCore import QTimer

    from gazebox import macos, setup

    import gazebox.tracker

    seen_while_running = {}
    monkeypatch.setattr(app_mod, "HotkeyListener", FakeKeys)
    monkeypatch.setattr(app_mod, "can_enrich", lambda: False)  # no selection is made here, and nothing is warmed up
    monkeypatch.setattr(gazebox.tracker, "GazeTracker", FakeTracker)
    monkeypatch.setattr(app_mod.signal, "signal", lambda *args: None)
    monkeypatch.setattr(macos, "hide_dock_icon", lambda: seen_while_running.setdefault("dock_hidden", True))
    monkeypatch.setattr(macos, "skydive_running", lambda: False)  # the app asks as it starts
    monkeypatch.setattr(macos, "frontmost_app", lambda: None)  # and who is in front, and about Screen Recording
    monkeypatch.setattr(app_mod, "capture_blocked", lambda: None)

    def go(settings=None, calibrated=True, stay=False):
        """With `stay` the event loop goes on until the test quits the application, or 20 s are over."""
        if calibrated:
            model.save(config.calibration_path())

        def look_and_quit():
            seen_while_running["pid_file"] = config.pid_path().read_text() if config.pid_path().exists() else None
            seen_while_running["other"] = setup.other_instance()
            qt_app.quit()

        if not stay:
            QTimer.singleShot(0, look_and_quit)
        guard = QTimer()
        guard.setSingleShot(True)
        guard.timeout.connect(qt_app.quit)
        guard.start(20000)
        try:
            return app_mod.run_app(settings or config.Settings(recenter="off", menu_bar=False))
        finally:
            guard.stop()

    go.seen = seen_while_running
    return go


def test_run_app_keeps_a_pid_file_for_as_long_as_it_runs(running, capsys):
    assert running() == 0
    assert running.seen["pid_file"] == f"{os.getpid()}\n" and running.seen["other"] is None
    assert not config.pid_path().exists()  # gone with the app
    assert "gazebox running." in capsys.readouterr().out
    assert QtWidgets.QApplication.instance().quitOnLastWindowClosed() is False


def test_run_app_hides_the_dock_icon_only_as_a_menu_bar_app(running):
    assert running(config.Settings(recenter="off", menu_bar=False)) == 0
    assert "dock_hidden" not in running.seen  # no menu: a program in the terminal, with its icon in the Dock
    assert running(config.Settings(recenter="off", menu_bar=True)) == 0
    assert running.seen["dock_hidden"] is True


def test_run_app_hides_the_dock_icon_after_the_application_object_is_there_and_before_the_app(running, monkeypatch):
    """Qt puts the icon in the Dock when it makes the application object, so hiding it earlier is undone."""
    from gazebox import macos

    order = []
    real = QtWidgets.QApplication

    class Application:
        """Stands in for the class as run_app imports it, and notes when it is asked for the object."""

        def instance(self):
            order.append("application object")
            return real.instance()

        def __call__(self, argv):
            order.append("application object")
            return real.instance() or real(argv)

        def __getattr__(self, name):
            return getattr(real, name)

    made = app_mod.GazeboxApp.__init__

    def make(self, *args, **kwargs):
        order.append("app")
        made(self, *args, **kwargs)

    monkeypatch.setattr(QtWidgets, "QApplication", Application())
    monkeypatch.setattr(macos, "hide_dock_icon", lambda: order.append("dock icon hidden"))
    monkeypatch.setattr(app_mod.GazeboxApp, "__init__", make)
    assert running(config.Settings(recenter="off", menu_bar=True)) == 0
    assert order[:3] == ["application object", "dock icon hidden", "app"]


def test_run_app_notes_who_is_in_front_before_qt_starts_and_gives_the_front_back_from_the_event_loop(
    running, monkeypatch, qt_app
):
    """On macOS Qt brings the process to the front when its event loop starts. The terminal gazebox was
    started from has to be noted before that, and has the keyboard back a moment after."""
    from gazebox import macos

    order, asked = [], []
    real = QtWidgets.QApplication

    class Application:
        def instance(self):
            order.append("application object")
            return real.instance()

        def __call__(self, argv):
            order.append("application object")
            return real.instance() or real(argv)

        def __getattr__(self, name):
            return getattr(real, name)

    def activate(app):
        asked.append(app)
        qt_app.quit()
        return True

    monkeypatch.setattr(QtWidgets, "QApplication", Application())
    monkeypatch.setattr(macos, "frontmost_app", lambda: order.append("front noted") or "Terminal")
    monkeypatch.setattr(macos, "is_active", lambda: True)  # Qt has brought gazebox to the front
    monkeypatch.setattr(macos, "activate", activate)
    assert running(stay=True) == 0
    assert order[:2] == ["front noted", "application object"]
    assert asked == ["Terminal"]


def test_run_app_without_a_calibration_says_what_to_run(running, capsys):
    assert running(calibrated=False) == 1
    assert capsys.readouterr().out == "No calibration yet. Run `gazebox calibrate` first.\n"
    assert not config.pid_path().exists()


@pytest.mark.parametrize("content", ['{"version": 0}', "{not json", '{"version": 1, "mean": [1]}', "[1, 2]", "null"])
def test_a_calibration_file_that_cannot_be_used_ends_with_what_to_run_and_no_traceback(running, capsys, content):
    config.calibration_path().parent.mkdir(parents=True, exist_ok=True)
    config.calibration_path().write_text(content)
    assert running(calibrated=False) == 1
    out = capsys.readouterr().out
    assert out.startswith(f"The calibration in {config.calibration_path()} cannot be used (")
    assert out.rstrip().endswith("Run `gazebox calibrate`.")


def test_a_calibration_file_from_version_1_still_loads(running, model, capsys):
    assert running() == 0  # `model.save` writes format version 1, the one users have on disk
    import json

    assert json.loads(config.calibration_path().read_text())["version"] == 1
    assert "gazebox running. Calibration error 80 px" in capsys.readouterr().out


def test_the_pid_file_goes_even_when_the_app_cannot_start(running, monkeypatch, capsys):
    def no_start(self, front=None):
        raise RuntimeError("no camera thread")

    monkeypatch.setattr(app_mod.GazeboxApp, "start", no_start)
    with pytest.raises(RuntimeError):
        running()
    assert not config.pid_path().exists()
