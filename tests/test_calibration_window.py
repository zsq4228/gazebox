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


def run_window(monkeypatch, face_visible):
    """`gazebox calibrate` from Space to the key that closes the window.

    `face_visible(slot, dot)` says whether the camera sees the face while dot
    number `dot` is up in time slot `slot`. When it does, the eyes are on the
    dot. Returns the exit code, the message the window ended on, the session
    and the fake camera.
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

        def __init__(self, camera_index=0):
            self.error = None
            self.face_visible = True
            self.stopped = False
            self._last = None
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
        QTimer.singleShot(0, app.quit)

    QTimer.singleShot(0, drive)
    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(app.quit)  # a window that never finishes must not hang the suite
    guard.start(30000)
    try:
        code = cal.run_calibration_window(0)
    finally:
        guard.stop()
    assert "Press Space to start" in seen["before"]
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
