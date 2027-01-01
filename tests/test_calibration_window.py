"""Run the real calibration window offscreen, with a fake camera and a clock the test turns."""

import time as real_time
import types

import numpy as np
import pytest

from conftest import SCREEN, synthetic_features
from gazebox import calibration as cal
from gazebox import config
from gazebox.model import GazeModel

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

N_DOTS = len(cal.CALIBRATION_POINTS)


def run_window(monkeypatch, face_visible, record=False, quit_after_close=True):
    """`gazebox calibrate` from Space to the key that closes the window.

    `face_visible(slot, dot)` says whether the camera sees the face while dot
    number `dot` is up in time slot `slot`. When it does, the eyes are on the
    dot. With `record` it is `gazebox calibrate --record`. Returns the exit
    code, the message the window ended on, the session and the fake camera.

    Without `quit_after_close` nothing but the closing of the window ends the
    event loop, as when a person runs it.
    """
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QKeyEvent

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    clock = types.SimpleNamespace(t=500.0)
    monkeypatch.setattr(cal, "time", types.SimpleNamespace(monotonic=lambda: clock.t, strftime=real_time.strftime))

    sessions, cameras = [], []

    class Session(cal.CalibrationSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            sessions.append(self)

    monkeypatch.setattr(cal, "CalibrationSession", Session)
    rng = np.random.default_rng(0)

    class Camera:
        """Thirty frames for every second of the test's clock, of the face looking at the dot that is up."""

        def __init__(self, camera_index=0, record=False):
            self.error = None
            self.face_visible = True
            self.stopped = False
            self.record = record
            self._last = None
            self._raw = []
            cameras.append(self)

        def start(self):
            pass

        def stop(self):
            self.stopped = True

        def drain(self):
            s = sessions[0]
            if not s.started or s.done:
                return []
            if self._last is None:
                self._last = clock.t
            out = []
            while self._last + 1 / 30 <= clock.t:
                self._last += 1 / 30
                slot = s._slot_at(self._last)
                if slot >= len(s.slots):
                    continue  # between the last dot and the window finding out what to repeat
                dot = s.slots[slot]
                self.face_visible = face_visible(slot, dot)
                if self.face_visible:
                    x, y = s.points[dot]
                    on_the_dot = synthetic_features(x / s.screen[0] * SCREEN[0], y / s.screen[1] * SCREEN[1], rng, 0.003)
                    out.append((self._last, on_the_dot))
                    if self.record:
                        landmarks = np.full((478, 3), self._last, dtype=np.float32)
                        self._raw.append((self._last, landmarks, np.eye(4, dtype=np.float32), (1280, 720)))
            return out

        def drain_raw(self):
            out, self._raw = self._raw, []
            return out

    import gazebox.tracker

    monkeypatch.setattr(gazebox.tracker, "GazeTracker", Camera)
    seen = {}

    def drive():
        window = next(w for w in app.topLevelWidgets() if w.windowTitle() == "gazebox calibration")
        window.timer.stop()  # the test steps the window, so that no real time has to pass

        def press(key):
            app.sendEvent(window, QKeyEvent(QKeyEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier))

        seen["before"] = window.message
        press(Qt.Key.Key_Space)
        for _ in range(2000):
            if window.finished:
                break
            clock.t += 0.1
            window.step()
            if clock.t % 5 < 0.1:
                window.grab()  # paint a dot now and then
        window.grab()
        seen["message"] = window.message
        press(Qt.Key.Key_A)  # any key closes it
        if quit_after_close:
            QTimer.singleShot(0, app.quit)

    def give_up():
        seen["gave_up"] = True
        app.quit()

    QTimer.singleShot(0, drive)
    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(give_up)  # a window that never finishes must not hang the suite
    guard.start(30000)
    try:
        code = cal.run_calibration_window(0, record=True) if record else cal.run_calibration_window(0)
    finally:
        guard.stop()
    assert "Press Space to start" in seen["before"]
    assert "gave_up" not in seen, "the calibration window did not end the event loop when it closed"
    return code, seen.get("message"), sessions[0], cameras[0]


def test_the_window_runs_the_repeats_and_reports_what_the_calibration_measured(monkeypatch, capsys):
    # A long blink while dot 5 is up: the camera gets nothing for it the first time round.
    code, message, session, camera = run_window(monkeypatch, lambda slot, dot: not (dot == 5 and slot < N_DOTS))
    assert code == 0 and camera.stopped
    # The dot that got no frames was shown once more, after the others, and used.
    assert session.slots == list(range(N_DOTS)) + [5] and len(session.samples[5]) >= 25

    path = config.calibration_path()
    assert message.startswith(f"Saved to {path}")
    assert "17 of 17 dots used, 1 shown twice" in message
    assert "Accuracy: " in message and "each dot tested with a fit that left it out" in message
    assert "Typical error across: " in message and "Frame-to-frame jitter: " in message
    assert message.endswith("The selection box is sized from this error. Press any key to close.")
    assert message in capsys.readouterr().out  # the terminal gets it too

    model = GazeModel.load(path)
    assert model.error_px < 40 and model.rms_x_px and model.rms_y_px
    assert model.head_mean is not None and model.head_std is not None
    assert model.meta["camera_index"] == 0


def test_the_window_says_why_when_the_camera_saw_no_face(monkeypatch):
    code, message, session, camera = run_window(monkeypatch, lambda slot, dot: False)
    assert code == 1 and camera.stopped
    assert session.slots == list(range(N_DOTS))  # nothing is shown again when no dot got anything
    assert message.startswith("Calibration failed: only 0 of 17 dots got enough face samples.")
    assert "Check lighting" in message and message.endswith("Press any key to close.")
    assert not config.calibration_path().exists()


def test_calibrate_record_saves_what_the_camera_measured_and_says_where(monkeypatch, capsys):
    code, message, session, camera = run_window(monkeypatch, lambda slot, dot: True, record=True)
    assert code == 0 and camera.record
    [path] = config.recordings_dir().iterdir()
    assert path.suffix == ".npz" and len(path.stem) == len("20261231-235959")

    out = capsys.readouterr().out
    said_first = out.splitlines()[0]
    assert said_first.startswith("Recording is on:") and str(config.recordings_dir()) in said_first
    assert "never an image" in said_first
    # The window and the terminal both say where it went, between the result and the last line.
    assert f"Recording saved to {path}" in message and "`gazebox eval`" in message
    assert message.startswith(f"Saved to {config.calibration_path()}")
    assert message.endswith("The selection box is sized from this error. Press any key to close.")
    assert message in out

    rec = cal.load_recording(path)
    assert len(rec.t) > 17 * 1.7 * 30 and rec.screen == session.screen
    assert rec.landmarks.shape == (len(rec.t), 478, 3) and rec.matrix.shape == (len(rec.t), 4, 4)
    assert np.allclose(rec.landmarks[:, 0, 0], rec.t)  # each frame has its own measurements
    for dot in range(N_DOTS):
        assert np.array_equal(rec.features[(rec.dot == dot) & rec.collect], np.array(session.samples[dot]))
    # Fitting the recording again gives the calibration that was saved.
    model = GazeModel.load(config.calibration_path())
    again, report = cal.refit(rec)
    assert report.error_px == pytest.approx(model.error_px) and np.allclose(again.weights, model.weights)


def test_a_failed_calibration_is_recorded_too_and_an_empty_one_is_not(monkeypatch, capsys):
    # The face is in view for the first five dots only, repeats included.
    code, message, session, camera = run_window(monkeypatch, lambda slot, dot: dot < 5, record=True)
    assert code == 1 and message.startswith("Calibration failed: only 5 of 17 dots")
    [path] = config.recordings_dir().iterdir()
    assert f"Recording saved to {path}" in message and message.endswith("Press any key to close.")
    assert f"Recording saved to {path}" in capsys.readouterr().out
    assert set(cal.load_recording(path).dot) == set(range(5))
    path.unlink()

    code, message, session, camera = run_window(monkeypatch, lambda slot, dot: False, record=True)
    assert code == 1 and "Nothing was recorded: the camera saw no face while the dots were up." in message
    assert list(config.recordings_dir().iterdir()) == []


def test_nothing_is_recorded_unless_asked_for(monkeypatch, capsys):
    code, message, session, camera = run_window(monkeypatch, lambda slot, dot: True)
    assert code == 0 and not camera.record
    assert not config.recordings_dir().exists()
    assert "Recording" not in message and "Recording" not in capsys.readouterr().out


# ---- calibration and the app, one after the other in one process ------------------------------


class Keys:
    """Stands in for the key listener of the app."""

    problem = None
    warning = None
    alive = True

    def __init__(self, key_name, events, backend="pynput"):
        pass

    def start(self):
        return True

    def stop(self):
        pass


def run_the_app(monkeypatch):
    """run_app on the application object that is there, until its event loop has turned once."""
    from PySide6.QtCore import QTimer

    from gazebox import app as app_mod

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(app_mod, "HotkeyListener", Keys)
    monkeypatch.setattr(app_mod, "can_enrich", lambda: False)  # nothing is selected here, so nothing is read
    monkeypatch.setattr(app_mod.macos, "skydive_running", lambda: False)  # the app asks as it starts
    monkeypatch.setattr(app_mod.macos, "frontmost_app", lambda: None)  # and who is in front, and about Screen Recording
    monkeypatch.setattr(app_mod, "capture_blocked", lambda: None)
    monkeypatch.setattr(app_mod.signal, "signal", lambda *args: None)
    QTimer.singleShot(0, app.quit)
    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(app.quit)
    guard.start(20000)
    try:
        return app_mod.run_app(config.Settings(recenter="off", menu_bar=False))
    finally:
        guard.stop()


def calibration_windows():
    return [w for w in QtWidgets.QApplication.instance().topLevelWidgets() if w.windowTitle() == "gazebox calibration"]


def test_the_app_starts_on_the_application_object_the_calibration_ran_on(monkeypatch, capsys):
    """A calibration and then the app, in one process: nothing of the window is left in the app's way."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setQuitOnLastWindowClosed(True)  # as a new application object has it
    code, message, session, camera = run_window(monkeypatch, lambda slot, dot: True, quit_after_close=False)
    assert code == 0 and camera.stopped and config.calibration_path().exists()
    # Nothing of the calibration window lives on into the app: it is hidden and its timer has stopped.
    assert all(not w.isVisible() and not w.timer.isActive() for w in calibration_windows())
    capsys.readouterr()

    assert run_the_app(monkeypatch) == 0
    out = capsys.readouterr().out
    assert "gazebox running. Calibration error " in out and "warning" not in out  # the calibration fits this screen
    assert not config.pid_path().exists()


def test_the_calibration_window_ends_its_event_loop_after_the_app_has_run_too(monkeypatch, capsys):
    """The app tells Qt not to quit when the last window closes. A calibration after it must still come back."""
    from conftest import SCREEN
    from gazebox.model import GazeModel

    rng = np.random.default_rng(0)
    GazeModel.fit(rng.normal(size=(40, 8)), rng.uniform(0, 800, size=(40, 2)), SCREEN).save(config.calibration_path())
    import gazebox.tracker

    class NoCamera:
        error = None

        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        def stop(self):
            pass

        def drain(self):
            return []

    with monkeypatch.context() as patch:
        patch.setattr(gazebox.tracker, "GazeTracker", NoCamera)
        assert run_the_app(patch) == 0
    assert QtWidgets.QApplication.instance().quitOnLastWindowClosed() is False

    code, message, session, camera = run_window(monkeypatch, lambda slot, dot: True, quit_after_close=False)
    assert code == 0 and message.startswith(f"Saved to {config.calibration_path()}")
    # And once more the other way, on the same application object.
    assert run_the_app(monkeypatch) == 0
