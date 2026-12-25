"""Drive the whole app loop headlessly: fake camera features, fake keys, fake screenshot."""

import queue
import time

import numpy as np
import pytest

from conftest import SCREEN, synthetic_features
from gazebox import app as app_mod
from gazebox import config
from gazebox.model import GazeModel
from gazebox.selection import latest_selection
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


def make_app(monkeypatch, qt_app, model, snap=False, candidates=None, warp=False, pin_s=0.0):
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
    settings = config.Settings(snap=snap, min_hold_s=0.1, warp=warp, pin_s=pin_s)
    a = app_mod.GazeboxApp(settings, model, qt_app)
    a.moved = moved
    return a


def look_and_hold(a, x, y, t0):
    """Stream gaze at (x, y) for one second while holding the key."""
    a.keys.put(("down", t0))
    for i in range(30):
        a.tracker.q.put((t0 + i / 30, synthetic_features(x, y)))
    return t0 + 1.0


def test_hold_release_captures_region(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    sx, sy = a.screen_w * 0.4, a.screen_h * 0.5
    a.machine.min_hold = 0.0
    t_end = look_and_hold(a, sx, sy, t0=time.monotonic() - 2.0)
    a.step()
    a.step()
    assert a.machine.selecting and a.state.box is not None
    cx, cy = a.state.box.center
    assert abs(cx - sx) < 60 and abs(cy - sy) < 60

    captured = {}
    monkeypatch.setattr(
        "PySide6.QtCore.QTimer.singleShot", lambda ms, fn: captured.setdefault("fn", fn)
    )
    a.keys.put(("up", t_end))
    a.step()
    captured["fn"]()
    rec = latest_selection()
    assert rec["kind"] == "region"
    x, y, w, h = rec["rect"]
    assert w == a.box_px and abs(x + w / 2 - sx) < 60
    clip = QtWidgets.QApplication.clipboard().image()
    assert clip.width() == 2 * w  # Retina-style 2x frame
    assert a.moved == []  # pointer untouched without --warp


def test_warp_moves_pointer_to_region_and_to_confirmed_target(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, warp=True)
    a.machine.min_hold = 0.0
    t_end = look_and_hold(a, a.screen_w * 0.3, a.screen_h * 0.6, t0=time.monotonic() - 2.0)
    a.step()
    a.step()
    captured = {}
    monkeypatch.setattr("PySide6.QtCore.QTimer.singleShot", lambda ms, fn: captured.setdefault("fn", fn))
    a.keys.put(("up", t_end))
    a.step()
    captured["fn"]()
    x, y, w, h = latest_selection()["rect"]
    assert a.moved == [(x + w / 2, y + h / 2)]
    assert "pointer moved" in a.state.status

    cands = [Candidate("OK button", 20, 40, 60, 20)]
    b = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands, warp=True)
    b.machine.min_hold = 0.0
    t_end = look_and_hold(b, b.screen_w * 0.5, b.screen_h * 0.5, t0=time.monotonic() - 2.0)
    b.step()
    b.step()
    captured.clear()
    b.keys.put(("up", t_end))
    b.step()
    captured["fn"]()
    b.pending.result(timeout=5)
    b.step()
    assert b.moved == []  # nothing moves while you are still choosing
    b._confirm()
    tx, ty, tw, th = latest_selection()["rect"]
    assert b.moved == [(tx + tw / 2, ty + th / 2)]
    assert (tw, th) == (30, 10)  # 60x20 physical px at 2x


def test_snap_review_and_confirm(monkeypatch, qt_app, model):
    cands = [Candidate("Run button", 10, 10, 80, 40), Candidate("Stop button", 100, 10, 80, 40)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands)
    a.machine.min_hold = 0.0
    t_end = look_and_hold(a, a.screen_w * 0.6, a.screen_h * 0.3, t0=time.monotonic() - 2.0)
    a.step()
    a.step()
    captured = {}
    monkeypatch.setattr("PySide6.QtCore.QTimer.singleShot", lambda ms, fn: captured.setdefault("fn", fn))
    a.keys.put(("up", t_end))
    a.step()
    captured["fn"]()
    a.pending.result(timeout=5)
    a.step()
    assert [label for _, label in a.state.candidates] == ["Run button", "Stop button"]

    # tap: next candidate
    a.keys.put(("down", t_end + 1.0))
    a.keys.put(("up", t_end + 1.05))
    a.step()
    assert a.active == 1

    a._confirm()
    rec = latest_selection()
    assert rec["kind"] == "target" and rec["label"] == "Stop button"
    assert rec["other_candidates"] == ["Run button"]
    assert rec["rect"][2] == 40  # 80 physical px at 2x
    assert rec["region_image"]


def select_region(a, monkeypatch, fx=0.4, fy=0.5):
    """Hold, look and release once; returns the selected rect as a list."""
    a.machine.min_hold = 0.0
    t_end = look_and_hold(a, a.screen_w * fx, a.screen_h * fy, t0=time.monotonic() - 2.0)
    a.step()
    a.step()
    captured = {}
    monkeypatch.setattr("PySide6.QtCore.QTimer.singleShot", lambda ms, fn: captured.setdefault("fn", fn))
    a.keys.put(("up", t_end))
    a.step()
    captured["fn"]()
    return latest_selection()["rect"], t_end


def test_pin_keeps_a_marker_after_the_status_text_goes(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, pin_s=20.0)
    rect, _ = select_region(a, monkeypatch)
    assert a.state.pin is not None and a.state.pin.as_list() == rect
    assert a.state.flash is None and a.state.status == "Region copied · marked"
    assert a.moved == []  # the pointer stays put: Skydive reads pointer movement as a takeover

    a.flash_until = time.monotonic() - 0.01  # the status text has had its moment
    a.step()
    assert a.state.status == "" and a.state.pin.as_list() == rect

    a.pin_until = time.monotonic() - 0.01  # and now the marker's time is up
    a.step()
    assert a.state.pin is None


def test_no_marker_without_pin(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)
    select_region(a, monkeypatch)
    assert a.state.pin is None and a.state.flash is not None and a.state.status == "Region copied"


def test_tap_escape_and_a_new_selection_all_clear_the_marker(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, pin_s=20.0)
    _, t_end = select_region(a, monkeypatch)
    a.machine.min_hold = 0.2
    a.keys.put(("down", t_end + 1.0))
    a.keys.put(("up", t_end + 1.05))  # a quick tap
    a.step()
    assert a.state.pin is None and a.pin_until == 0.0

    select_region(a, monkeypatch)
    assert a.state.pin is not None
    a.keys.put(("esc", time.monotonic()))
    a.step()
    assert a.state.pin is None

    select_region(a, monkeypatch)
    assert a.state.pin is not None
    a.machine.min_hold = 0.0
    a.keys.put(("down", time.monotonic()))
    a.step()  # a new hold starts: the old marker must not end up in the next screenshot
    assert a.state.pin is None and a.machine.selecting


def test_pin_marks_the_confirmed_target_not_the_whole_region(monkeypatch, qt_app, model):
    cands = [Candidate("OK button", 20, 40, 60, 20)]
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=cands, pin_s=20.0)
    region, _ = select_region(a, monkeypatch, 0.5, 0.5)
    a.pending.result(timeout=5)
    a.step()
    assert a.state.pin is None  # still choosing
    a._confirm()
    target = latest_selection()["rect"]
    assert a.state.pin.as_list() == target and target != region
    assert a.state.status == "Copied: OK button · marked"


def test_escape_cancels_while_claude_is_looking(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=[])
    a.machine.min_hold = 0.0
    t_end = look_and_hold(a, a.screen_w * 0.5, a.screen_h * 0.5, t0=time.monotonic() - 2.0)
    a.step()
    a.step()
    captured = {}
    monkeypatch.setattr("PySide6.QtCore.QTimer.singleShot", lambda ms, fn: captured.setdefault("fn", fn))
    a.keys.put(("up", t_end))
    a.step()
    captured["fn"]()
    assert a.state.region is not None and "looking" in a.state.status
    a.keys.put(("esc", t_end + 0.5))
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
