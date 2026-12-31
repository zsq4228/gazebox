"""Calibration: look at dots, fit the gaze model, measure its error on each dot in turn.

Also the one-dot re-centre that `gazebox run` uses when the user sits differently
from how they sat during calibration.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from gazebox.features import FEATURE_NAMES, HEAD_FEATURES
from gazebox.model import GazeModel, design

# A 3x3 grid, four points between its centre and its corners, and four more
# between those. Every dot is used for the fit, and every dot is also a test:
# its error is measured with a model fitted on the other dots.
CALIBRATION_POINTS = [(fx, fy) for fy in (0.08, 0.5, 0.92) for fx in (0.08, 0.5, 0.92)] + [
    (0.29, 0.29),
    (0.71, 0.29),
    (0.29, 0.71),
    (0.71, 0.71),
    (0.35, 0.18),
    (0.82, 0.42),
    (0.18, 0.62),
    (0.6, 0.84),
]
SETTLE_S = 0.8  # eyes jump to the dot and settle; samples ignored
COLLECT_S = 1.0  # samples used
MIN_SAMPLES_PER_POINT = 6
MIN_FIT_POINTS = 9
# A frame goes when its iris offset is this many scaled MADs from the median
# of its dot. 1.4826 scales a MAD to the standard deviation of Gaussian data.
OUTLIER_MADS = 3.0
MAD_TO_SD = 1.4826
# Frames this close to the median (in eye widths) always stay. With only a few
# frames the MAD can come out far too small, and the dot would lose good frames.
MIN_SPREAD = 0.002

# One-dot re-centre. Once it is collecting, the dot waits this long for the camera's first frame.
RECENTER_WAIT_S = 8.0
# The eyes were not resting on the dot when single frames scatter around their
# median by more than this many times the calibration's jitter. For a calibration
# with very little jitter the limit is half its error instead.
RECENTER_SPREAD = 2.0
# An offset larger than this many times the calibration error is not a matter
# of posture any more. A moderate change of posture moves the estimate by about
# a quarter of the screen height whatever the calibration error is
# (simulation), so the limit is never below a little more than that.
RECENTER_REACH = 3.0
RECENTER_MIN_REACH = 0.3  # of the smaller screen side
# One look cannot tell eyes on the dot after a change of posture from eyes
# resting somewhere else in an unchanged one: both are a steady gaze some way
# from the dot. A look that would move the estimate by more than this many
# times the calibration error is therefore only believed when there is a
# reason for it: the head has moved, or a second look says the same. With the
# head where it was, what a look at the dot measures is the model's error at
# one dot, and that passes 1.5 times the mean error in about one look in fifty
# (simulation). The same figure says when two looks agree.
RECENTER_PLAIN = 1.5
# What one dot measures is the shift plus the error the model has at any one
# dot anyway. The offset is scaled down as if that error were this many times
# the mean calibration error. In simulation it is nearer 0.65, but taking off
# that much leaves a moderate shift half uncorrected; 0.5 corrects it as well
# as the unscaled offset does and still removes most of the harm when nothing
# has moved.
RECENTER_NOISE = 0.5


class CalibrationError(RuntimeError):
    pass


@dataclass
class CalibrationReport:
    error_px: float  # mean distance from a dot to the median prediction of a model fitted without it
    rms_x_px: float  # the same errors on each axis, root mean square
    rms_y_px: float
    jitter_px: float  # median spread of single-frame predictions around their median
    samples: int  # frames the model was fitted on
    dots_used: int
    dots_total: int
    dots_repeated: int  # dots shown a second time because the first showing gave too few frames


def clean_samples(samples) -> np.ndarray:
    """The frames of one dot, without those where the eyes were plainly somewhere else.

    A blink that slipped through, a glance away or a bad landmark fit puts the
    iris far from where it is in the other frames of the same dot. A frame is
    dropped when its mean iris offset (the model's h and v) is more than
    OUTLIER_MADS scaled median absolute deviations from the dot's median on
    either axis. The MAD is used because the frames to be removed would
    inflate a standard deviation.
    """
    frames = np.asarray(samples, dtype=float).reshape(-1, len(FEATURE_NAMES))
    if len(frames) < 3:
        return frames
    iris = design(frames)[:, :2]
    centre = np.median(iris, axis=0)
    spread = MAD_TO_SD * np.median(np.abs(iris - centre), axis=0)
    keep = np.all(np.abs(iris - centre) <= OUTLIER_MADS * np.maximum(spread, MIN_SPREAD), axis=1)
    return frames[keep]


def fit_dots(dots, screen: tuple[int, int]) -> GazeModel:
    """Fit the model on `dots`, a list of ((x, y), frames), and note where the head was.

    The head position is the mean over the dots of each dot's median head
    features, and its spread is taken over those medians too, so that it shows
    how much the head moved from dot to dot and not the frame noise.
    """
    features = np.vstack([frames for _, frames in dots])
    targets = np.vstack([np.tile(np.asarray(target, dtype=float), (len(frames), 1)) for target, frames in dots])
    model = GazeModel.fit(features, targets, screen)
    head = np.array([np.median(frames[:, HEAD_FEATURES], axis=0) for _, frames in dots])
    model.head_mean = head.mean(axis=0)
    model.head_std = head.std(axis=0)
    return model


def leave_one_dot_out(dots, screen: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Test every dot with a model that has not seen it.

    `dots` is a list of ((x, y), frames). For each dot the model is fitted on
    the others and predicts that dot's frames. Returns, per dot, where the
    median prediction fell relative to the dot, shape (n, 2), and the median
    distance of single frames from that median, shape (n,).

    Every dot is a test this way, and none is kept out of the final fit. The
    box is sized from this error, so it has to be steady: measured on only
    four held-out dots it varies by a quarter from one calibration to the next.
    """
    residuals, scatter = [], []
    for i, (target, frames) in enumerate(dots):
        model = fit_dots(dots[:i] + dots[i + 1 :], screen)
        predicted = model.predict(frames)
        centre = np.median(predicted, axis=0)
        residuals.append(centre - np.asarray(target, dtype=float))
        scatter.append(float(np.median(np.hypot(*(predicted - centre).T))))
    return np.array(residuals), np.array(scatter)


class CalibrationSession:
    """Pure timing and fitting logic. The window only draws current_target().

    The dots are shown one after the other. A dot that got too few usable
    frames (a blink, a look away, the face out of view) is shown once more
    after the last one, and the frames of both showings are used together.
    """

    def __init__(self, screen_w: int, screen_h: int, settle: float = SETTLE_S, collect: float = COLLECT_S):
        self.screen = (screen_w, screen_h)
        self.settle = settle
        self.collect = collect
        self.points = [(fx * screen_w, fy * screen_h) for fx, fy in CALIBRATION_POINTS]
        self.samples: list[list[np.ndarray]] = [[] for _ in self.points]
        # Which dot is shown in each time slot. Repeats are added at the end.
        self.slots = list(range(len(self.points)))
        self.index = 0
        self._t0: float | None = None
        self._repeats_chosen = False

    @property
    def started(self) -> bool:
        return self._t0 is not None

    @property
    def done(self) -> bool:
        return self.index >= len(self.slots)

    @property
    def repeated(self) -> int:
        """How many dots are being, or were, shown a second time."""
        return len(self.slots) - len(self.points)

    def start(self, t: float) -> None:
        self._t0 = t
        self.index = 0

    def _slot_at(self, t: float) -> int:
        return int((t - self._t0) // (self.settle + self.collect))

    def _slot_start(self, i: int) -> float:
        return self._t0 + i * (self.settle + self.collect)

    def current_target(self) -> tuple[float, float] | None:
        if self.done:
            return None
        return self.points[self.slots[self.index]]

    def phase(self, t: float) -> tuple[str, float]:
        """('settle'|'collect', 0..1 progress within that phase)."""
        if not self.started or self.done:
            return "settle", 0.0
        elapsed = t - self._slot_start(self.index)
        if elapsed < self.settle:
            return "settle", elapsed / self.settle
        return "collect", min(1.0, (elapsed - self.settle) / self.collect)

    def feed(self, t: float, features: np.ndarray) -> None:
        if not self.started:
            return
        i = self._slot_at(t)
        if 0 <= i < len(self.slots) and t - self._slot_start(i) >= self.settle:
            self.samples[self.slots[i]].append(features)

    def tick(self, t: float) -> None:
        if not self.started:
            return
        slot = self._slot_at(t)
        if slot >= len(self.slots) and not self._repeats_chosen:
            # The last dot is over. Any frame of it still on its way from the
            # camera will be added to it when it arrives, repeated or not.
            self._repeats_chosen = True
            self.slots += self._dots_to_repeat()
        self.index = min(len(self.slots), slot)

    def _usable(self) -> list[np.ndarray | None]:
        """Per dot: its frames with the outliers removed, or None when too few are left."""
        cleaned = [clean_samples(s) for s in self.samples]
        return [frames if len(frames) >= MIN_SAMPLES_PER_POINT else None for frames in cleaned]

    def _dots_to_repeat(self) -> list[int]:
        usable = self._usable()
        if all(frames is None for frames in usable):
            # The camera has not seen the face at all. Another round of dots
            # would only keep the user waiting for the same failure.
            return []
        return [i for i, frames in enumerate(usable) if frames is None]

    def finish(self) -> tuple[GazeModel, CalibrationReport]:
        dots = [(point, frames) for point, frames in zip(self.points, self._usable()) if frames is not None]
        if len(dots) < MIN_FIT_POINTS:
            raise CalibrationError(
                f"only {len(dots)} of {len(self.points)} dots got enough face samples. "
                "Check lighting and that your face is fully in the camera view."
            )
        model = fit_dots(dots, self.screen)
        residuals, scatter = leave_one_dot_out(dots, self.screen)
        report = CalibrationReport(
            error_px=float(np.mean(np.hypot(*residuals.T))),
            rms_x_px=float(np.sqrt(np.mean(residuals[:, 0] ** 2))),
            rms_y_px=float(np.sqrt(np.mean(residuals[:, 1] ** 2))),
            jitter_px=float(np.median(scatter)),
            samples=sum(len(frames) for _, frames in dots),
            dots_used=len(dots),
            dots_total=len(self.points),
            dots_repeated=self.repeated,
        )
        model.error_px = report.error_px
        model.rms_x_px = report.rms_x_px
        model.rms_y_px = report.rms_y_px
        model.jitter_px = report.jitter_px
        return model, report


def report_text(report: CalibrationReport, mm_per_px: float) -> str:
    """What the calibration window says about a finished calibration."""
    cm, deg = px_to_cm_and_deg(report.error_px, mm_per_px)
    jcm, _ = px_to_cm_and_deg(report.jitter_px, mm_per_px)
    dots = f"{report.dots_used} of {report.dots_total} dots used"
    if report.dots_repeated:
        dots += f", {report.dots_repeated} shown twice"
    accuracy = (
        f"Accuracy: {report.error_px:.0f} px  (~{cm:.1f} cm, ~{deg:.1f}° at 60 cm), "
        "each dot tested with a fit that left it out"
    )
    lines = [
        accuracy,
        f"Typical error across: {report.rms_x_px:.0f} px, up and down: {report.rms_y_px:.0f} px",
        f"Frame-to-frame jitter: {report.jitter_px:.0f} px  (~{jcm:.1f} cm)",
        f"{dots}, {report.samples} samples",
    ]
    unused = report.dots_total - report.dots_used
    if unused:
        lines.append(
            f"{unused} {'dot' if unused == 1 else 'dots'} gave too few samples. "
            "For a better fit, check the lighting and calibrate again."
        )
    return "\n".join(lines)


class RecenterSession:
    """Timing for the one-dot re-centre: a dot, a moment for the eyes to land, then frames.

    `now` is when collecting begins: the dot going up, or the tap that a dot
    already up was waiting for. The clock starts with the first camera frame
    stamped after that, so that a camera still warming up does not use up the
    time. `done` also turns true when no frame has come for `wait` seconds.
    """

    def __init__(
        self,
        target: tuple[float, float],
        now: float,
        settle: float = SETTLE_S,
        collect: float = COLLECT_S,
        wait: float = RECENTER_WAIT_S,
    ):
        self.target = target
        self.begun_t = now
        self.settle = settle
        self.collect = collect
        self.wait = wait
        self.start_t: float | None = None
        self.samples: list[np.ndarray] = []

    def feed(self, t: float, features: np.ndarray) -> None:
        if t < self.begun_t:
            return  # a frame from before, when nobody had been asked to look at the dot
        if self.start_t is None:
            self.start_t = t
        if self.settle <= t - self.start_t <= self.settle + self.collect:
            self.samples.append(features)

    def done(self, now: float) -> bool:
        if self.start_t is None:
            return now - self.begun_t >= self.wait
        return now - self.start_t >= self.settle + self.collect

    def progress(self, now: float) -> float:
        """0..1 through the settle and collect time; 0 while waiting for the camera."""
        if self.start_t is None:
            return 0.0
        return float(np.clip((now - self.start_t) / (self.settle + self.collect), 0.0, 1.0))


@dataclass(frozen=True)
class RecenterLook:
    """What one look at the re-centre dot gave."""

    # What to add to every prediction from now on. None when the look is not to be used.
    offset: tuple[float, float] | None
    # The dot minus the median prediction, before any scaling. None when the frames
    # were no use at all (too few, or the eyes were moving about).
    measured: tuple[float, float] | None = None
    # The look was steady and within reach, and is held back only because nothing
    # explains so large a change. Another look that measures the same is believed.
    unsure: bool = False


def recenter_look(
    samples,
    target: tuple[float, float],
    model: GazeModel,
    current: tuple[float, float] = (0.0, 0.0),
    head_moved: bool = True,
    earlier: tuple[float, float] | None = None,
) -> RecenterLook:
    """Judge one look at the re-centre dot: frames of the user looking at `target`.

    Sitting differently from how one sat during calibration moves every
    prediction by about the same distance, and one dot is enough to measure
    it: `target` minus the median prediction of `samples`, the feature vectors
    collected once the eyes had settled on the dot.

    The look is refused outright (no offset, not unsure) when the frames
    cannot be trusted: too few of them, the eyes were not resting anywhere
    (single frames scatter too far around their median), or the offset is so
    large that the calibration no longer fits and `gazebox calibrate` is the
    remedy.

    A steady look within reach is still not proof that the eyes were on the
    dot. So a look that would move the estimate a long way from where
    `current`, the offset in use, has it (more than RECENTER_PLAIN times the
    calibration error) is held back as `unsure` unless `head_moved` says the
    head is no longer where it was when that offset was set, or `earlier`,
    what the look before this one measured, is no further from it than that.
    Two looks that agree are averaged.

    The measured offset also contains the error the model has at any one dot
    anyway. Applying that part would make later selections worse (in
    simulation, by a fifth when the user had not moved at all). So the offset
    is scaled down by the share of its squared length that such an error
    accounts for, taking the error as RECENTER_NOISE times the calibration
    error: a large offset stays almost as measured, and one no larger than
    that becomes (0, 0).
    """
    frames = np.asarray(samples, dtype=float).reshape(-1, len(FEATURE_NAMES))
    if len(frames) < MIN_SAMPLES_PER_POINT:
        return RecenterLook(None)
    predicted = model.predict(frames)
    centre = np.median(predicted, axis=0)
    error = float(model.error_px or 0.0)

    spread = float(np.median(np.hypot(*(predicted - centre).T)))
    steady = max(RECENTER_SPREAD * float(model.jitter_px or 0.0), 0.5 * error)
    if steady and spread > steady:
        return RecenterLook(None)

    offset = np.asarray(target, dtype=float) - centre
    measured = (float(offset[0]), float(offset[1]))
    if float(np.hypot(*offset)) > max(RECENTER_REACH * error, RECENTER_MIN_REACH * min(model.screen)):
        return RecenterLook(None, measured)

    plain = RECENTER_PLAIN * error  # 0 without an error figure: nothing to call a large change by
    if plain and not head_moved and float(np.hypot(*(offset - np.asarray(current, dtype=float)))) > plain:
        if earlier is None or float(np.hypot(*(offset - np.asarray(earlier, dtype=float)))) > plain:
            return RecenterLook(None, measured, unsure=True)
        offset = (offset + np.asarray(earlier, dtype=float)) / 2
        measured = (float(offset[0]), float(offset[1]))

    length = float(np.hypot(*offset))
    noise = RECENTER_NOISE * error
    keep = max(0.0, 1.0 - (noise / length) ** 2) if length > 0 else 0.0
    return RecenterLook((float(offset[0] * keep), float(offset[1] * keep)), measured)


def recenter_offset(samples, target: tuple[float, float], model: GazeModel) -> tuple[float, float] | None:
    """What to add to every prediction, from frames of the user looking at `target`, or None.

    This goes by the frames alone, as if the user were known to have been on
    the dot; see `recenter_look` for the checks and for what the app does when
    it cannot be sure of that.
    """
    return recenter_look(samples, target, model).offset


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
            self.message = (
                f"Saved to {config.calibration_path()}\n\n"
                f"{report_text(report, mm_per_px)}\n\n"
                "The selection box is sized from this error. Press any key to close."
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
