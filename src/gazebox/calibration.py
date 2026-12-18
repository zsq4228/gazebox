"""Calibration: look at dots, fit the gaze model, measure its error on unseen dots."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from gazebox.model import GazeModel

# 3x3 grid plus 4 inner points for fitting, then 4 fresh points for validation.
FIT_POINTS = [(fx, fy) for fy in (0.08, 0.5, 0.92) for fx in (0.08, 0.5, 0.92)] + [
    (0.29, 0.29),
    (0.71, 0.29),
    (0.29, 0.71),
    (0.71, 0.71),
]
VALIDATION_POINTS = [(0.35, 0.18), (0.82, 0.42), (0.18, 0.62), (0.6, 0.84)]
SETTLE_S = 0.8  # eyes jump to the dot and settle; samples ignored
COLLECT_S = 1.0  # samples used
MIN_SAMPLES_PER_POINT = 6
MIN_FIT_POINTS = 9


class CalibrationError(RuntimeError):
    pass


@dataclass
class CalibrationReport:
    error_px: float  # mean distance between median prediction and dot, on validation dots
    jitter_px: float  # median spread of single-frame predictions around their median
    samples: int
    fit_points: int
    validation_points: int


class CalibrationSession:
    """Pure timing and fitting logic. The window only draws current_target()."""

    def __init__(self, screen_w: int, screen_h: int, settle: float = SETTLE_S, collect: float = COLLECT_S):
        self.screen = (screen_w, screen_h)
        self.settle = settle
        self.collect = collect
        self.targets = [("fit", fx * screen_w, fy * screen_h) for fx, fy in FIT_POINTS] + [
            ("val", fx * screen_w, fy * screen_h) for fx, fy in VALIDATION_POINTS
        ]
        self.samples: list[list[np.ndarray]] = [[] for _ in self.targets]
        self.index = 0
        self._t0: float | None = None

    @property
    def started(self) -> bool:
        return self._t0 is not None

    @property
    def done(self) -> bool:
        return self.index >= len(self.targets)

    def start(self, t: float) -> None:
        self._t0 = t
        self.index = 0

    def _point_start(self, i: int) -> float:
        return self._t0 + i * (self.settle + self.collect)

    def current_target(self) -> tuple[float, float] | None:
        if self.done:
            return None
        _, x, y = self.targets[self.index]
        return x, y

    def phase(self, t: float) -> tuple[str, float]:
        """('settle'|'collect', 0..1 progress within that phase)."""
        if not self.started or self.done:
            return "settle", 0.0
        elapsed = t - self._point_start(self.index)
        if elapsed < self.settle:
            return "settle", elapsed / self.settle
        return "collect", min(1.0, (elapsed - self.settle) / self.collect)

    def feed(self, t: float, features: np.ndarray) -> None:
        if not self.started:
            return
        i = int((t - self._t0) // (self.settle + self.collect))
        if 0 <= i < len(self.targets) and t - self._point_start(i) >= self.settle:
            self.samples[i].append(features)

    def tick(self, t: float) -> None:
        if self.started:
            self.index = min(len(self.targets), int((t - self._t0) // (self.settle + self.collect)))

    def finish(self) -> tuple[GazeModel, CalibrationReport]:
        fit_f, fit_y, fit_points = [], [], 0
        for (kind, x, y), s in zip(self.targets, self.samples):
            if kind == "fit" and len(s) >= MIN_SAMPLES_PER_POINT:
                fit_f.extend(s)
                fit_y.extend([(x, y)] * len(s))
                fit_points += 1
        if fit_points < MIN_FIT_POINTS:
            raise CalibrationError(
                f"only {fit_points} of {len(FIT_POINTS)} dots got enough face samples. "
                "Check lighting and that your face is fully in the camera view."
            )
        model = GazeModel.fit(np.array(fit_f), np.array(fit_y), self.screen)

        errors, spreads, val_points = [], [], 0
        for (kind, x, y), s in zip(self.targets, self.samples):
            if kind != "val" or len(s) < MIN_SAMPLES_PER_POINT:
                continue
            pred = model.predict(np.array(s))
            med = np.median(pred, axis=0)
            errors.append(float(np.hypot(med[0] - x, med[1] - y)))
            spreads.append(float(np.median(np.hypot(*(pred - med).T))))
            val_points += 1
        if not errors:
            raise CalibrationError("no validation dot got enough face samples; try again")
        report = CalibrationReport(
            error_px=float(np.mean(errors)),
            jitter_px=float(np.median(spreads)),
            samples=len(fit_f),
            fit_points=fit_points,
            validation_points=val_points,
        )
        model.error_px = report.error_px
        model.jitter_px = report.jitter_px
        return model, report


def px_to_cm_and_deg(px: float, mm_per_px: float, distance_mm: float = 600.0) -> tuple[float, float]:
    """Convert an on-screen error to cm and visual degrees at a typical laptop distance."""
    mm = px * mm_per_px
    return mm / 10, math.degrees(math.atan2(mm, distance_mm))


def run_calibration_window(camera_index: int = 0) -> int:
    """Full-screen calibration UI. Returns a process exit code."""
    from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
    from PySide6.QtGui import QColor, QFont, QPainter
    from PySide6.QtWidgets import QApplication, QWidget

    from gazebox import config
    from gazebox.tracker import GazeTracker

    app = QApplication.instance() or QApplication([])
    screen = app.primaryScreen()
    geo = screen.geometry()
    mm_per_px = screen.physicalSize().width() / max(1, geo.width())

    tracker = GazeTracker(camera_index)
    tracker.start()
    session = CalibrationSession(geo.width(), geo.height())

    class Window(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("gazebox calibration")
            self.message = (
                "Keep your head roughly still and follow the dot with your eyes.\n"
                "Press Space to start. Esc to quit."
            )
            self.finished = False
            self.saved = False
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.step)
            self.timer.start(16)

        def step(self):
            now = time.monotonic()
            for t, f in tracker.drain():
                session.feed(t, f)
            if tracker.error and not self.finished:
                self.message = tracker.error + "\n\nPress any key to close."
                self.finished = True
            if session.started and not self.finished:
                session.tick(now)
                if session.done:
                    self.finish()
            self.update()

        def finish(self):
            self.finished = True
            try:
                model, report = session.finish()
            except CalibrationError as e:
                self.message = f"Calibration failed: {e}\n\nPress any key to close."
                return
            model.meta = {"camera_index": camera_index, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
            model.save(config.calibration_path())
            self.saved = True
            cm, deg = px_to_cm_and_deg(report.error_px, mm_per_px)
            jcm, _ = px_to_cm_and_deg(report.jitter_px, mm_per_px)
            self.message = (
                f"Saved to {config.calibration_path()}\n\n"
                f"Accuracy on new dots: {report.error_px:.0f} px  (~{cm:.1f} cm, ~{deg:.1f}° at 60 cm)\n"
                f"Frame-to-frame jitter: {report.jitter_px:.0f} px  (~{jcm:.1f} cm)\n"
                f"{report.samples} samples, {report.fit_points} fit dots, "
                f"{report.validation_points} test dots\n\n"
                "The selection box will be sized from this error. Press any key to close."
            )
            print(self.message)

        def keyPressEvent(self, event):
            if self.finished or event.key() == Qt.Key.Key_Escape:
                self.close()
            elif event.key() == Qt.Key.Key_Space and not session.started:
                session.start(time.monotonic())
                self.message = ""

        def paintEvent(self, _):
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.fillRect(self.rect(), QColor(17, 17, 20))
            target = session.current_target() if session.started and not self.finished else None
            if target is not None:
                phase, frac = session.phase(time.monotonic())
                centre = QPointF(*target)
                if phase == "settle":
                    r = 28 - 18 * frac
                    p.setPen(QColor(120, 190, 255))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawEllipse(centre, r, r)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(255, 255, 255) if phase == "collect" else QColor(120, 190, 255))
                p.drawEllipse(centre, 6, 6)
                if not tracker.face_visible:
                    p.setPen(QColor(255, 120, 120))
                    p.drawText(QRectF(0, 20, self.width(), 30), Qt.AlignmentFlag.AlignHCenter, "No face detected")
            if self.message:
                p.setPen(QColor(230, 230, 235))
                font = QFont()
                font.setPointSize(16)
                p.setFont(font)
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
            p.end()

    window = Window()
    window.showFullScreen()
    window.raise_()
    window.activateWindow()
    try:
        app.exec()
    finally:
        tracker.stop()
    return 0 if window.saved else 1
