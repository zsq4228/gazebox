"""Replayable traces of selections.

With --trace (or `trace = true` in config.toml) every selection writes a small
JSON file to the traces folder: where the gaze estimate was over the last
seconds, when the key went down and came up, where the box was on every
frame, and what was captured. There are no pixels in it and nothing about
which key it was.

The people who write gazebox cannot run it on a Mac. A trace of a hold that
went wrong lets them run that hold again anywhere: `replay` feeds it to the
estimator the app itself uses (selection.HoldEstimator) and returns what
today's code captures, so a recorded session can be kept as a regression test.

The file (trace_version 1):

  gazebox        the version that wrote it
  created_at     UTC, ISO 8601
  screen         [width, height] in logical pixels
  settings       the settings that decide the box, as they were (ESTIMATOR_SETTINGS)
  model          the calibration's error figures: error_px, rms_x_px, rms_y_px, jitter_px
  offset         [dx, dy], the re-centre offset that was in use
  moved          whether the posture monitor said the user had moved (the box is wider then)
  posture_shift  how far the head was from its reference, in the monitor's units
  key_down       when the key went down and came up. All times are seconds on
  key_up         the monotonic clock of that run and only mean something
                 relative to each other.
  box_wh         [width, height] of the box of this hold
  samples        one row per camera frame, SAMPLE_COLUMNS: when the frame was
                 taken, the unfiltered gaze estimate (the offset is already
                 in it), when the app's loop received it, and the four head
                 features. They cover the last KEEP_S seconds before key_up,
                 or the whole hold and a moment before it when that is longer.
  frames         one row per turn of the app's loop while the box was live,
                 FRAME_COLUMNS: the time and the centre the box was given
                 (null while there was no estimate). The box painted is
                 box_wh around that centre, moved to stay on the screen.
  centre         the centre a release captured, and the rectangle around it;
  rect           both null when there was no gaze from inside the hold
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from gazebox import __version__, config
from gazebox.filters import OneEuroFilter
from gazebox.model import axis_rms
from gazebox.selection import HoldEstimator, Rect

TRACE_VERSION = 1
KEEP_TRACES = 200
# How much gaze from before the key came up goes into a trace ...
KEEP_S = 3.0
# ... and, for a hold longer than that, how much from before the key went
# down: enough to show the eyes arriving.
LEAD_IN_S = 0.5
# A hold is cut off after max_hold_s (15 s) unless that limit is taken off,
# so these are not reached in ordinary use. They keep a recorder that is
# never told about a release from growing.
MAX_SAMPLES = 4096
MAX_FRAMES = 4096
SAMPLE_COLUMNS = ("t", "x", "y", "seen", "face_x", "face_y", "yaw", "pitch")
FRAME_COLUMNS = ("t", "x", "y")
# The settings a HoldEstimator reads, and the shortest hold that counts as one.
ESTIMATOR_SETTINGS = (
    "box_follow",
    "settle_window_s",
    "settle_skip_s",
    "settle_lead_s",
    "box_coverage",
    "box_min",
    "box_max_frac",
    "box_default",
    "sticky_ratio",
    "sticky_jitter",
    "posture_widen",
    "min_hold_s",
)


@dataclass
class Trace:
    """One hold of the key, as the app saw it. The module docstring describes the fields."""

    screen: tuple[int, int]
    key_down: float
    key_up: float
    samples: list[list[float]]
    frames: list[list[float | None]]
    box_wh: tuple[int, int]
    centre: tuple[float, float] | None
    rect: Rect | None
    settings: dict = field(default_factory=dict)
    model: dict = field(default_factory=dict)
    offset: tuple[float, float] = (0.0, 0.0)
    moved: bool = False
    posture_shift: float = 0.0
    gazebox: str = __version__
    created_at: str = ""

    def recorded_settings(self) -> config.Settings:
        """The settings the hold was made with, as far as the trace holds them; the rest are today's defaults.

        A setting that this version of gazebox no longer has is left out.
        """
        known = {f.name for f in dataclasses.fields(config.Settings)}
        return dataclasses.replace(config.Settings(), **{k: v for k, v in self.settings.items() if k in known})

    def to_dict(self) -> dict:
        return {
            "trace_version": TRACE_VERSION,
            "gazebox": self.gazebox,
            "created_at": self.created_at,
            "screen": list(self.screen),
            "settings": self.settings,
            "model": self.model,
            "offset": list(self.offset),
            "moved": self.moved,
            "posture_shift": self.posture_shift,
            "key_down": self.key_down,
            "key_up": self.key_up,
            "box_wh": list(self.box_wh),
            "centre": None if self.centre is None else list(self.centre),
            "rect": None if self.rect is None else self.rect.as_list(),
            "sample_columns": list(SAMPLE_COLUMNS),
            "samples": self.samples,
            "frame_columns": list(FRAME_COLUMNS),
            "frames": self.frames,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Trace":
        if d.get("trace_version") != TRACE_VERSION:
            raise ValueError(
                f"not a trace this gazebox can read: trace_version is {d.get('trace_version')!r}, "
                f"and this version reads {TRACE_VERSION}"
            )
        if tuple(d.get("sample_columns", ())) != SAMPLE_COLUMNS or tuple(d.get("frame_columns", ())) != FRAME_COLUMNS:
            raise ValueError("not a trace this gazebox can read: its columns are not the ones of trace_version 1")
        return cls(
            screen=(int(d["screen"][0]), int(d["screen"][1])),
            key_down=float(d["key_down"]),
            key_up=float(d["key_up"]),
            samples=[list(row) for row in d["samples"]],
            frames=[list(row) for row in d["frames"]],
            box_wh=(int(d["box_wh"][0]), int(d["box_wh"][1])),
            centre=None if d.get("centre") is None else (float(d["centre"][0]), float(d["centre"][1])),
            rect=None if d.get("rect") is None else Rect(*(int(v) for v in d["rect"])),
            settings=dict(d.get("settings", {})),
            model=dict(d.get("model", {})),
            offset=(float(d["offset"][0]), float(d["offset"][1])) if d.get("offset") else (0.0, 0.0),
            moved=bool(d.get("moved", False)),
            posture_shift=float(d.get("posture_shift", 0.0)),
            gazebox=str(d.get("gazebox", "")),
            created_at=str(d.get("created_at", "")),
        )


class Recorder:
    """Collects what a trace needs while the app runs. Pure: the app says what happened and when.

    Between holds it keeps the last KEEP_S seconds of gaze. During a hold it
    keeps everything, because where a steady box sits depends on all the gaze
    since the hold began.
    """

    def __init__(self, settings: config.Settings, screen: tuple[int, int], model_figures: dict):
        self.settings = {name: getattr(settings, name) for name in ESTIMATOR_SETTINGS}
        self.screen = (int(screen[0]), int(screen[1]))
        self.model = dict(model_figures)
        self.samples: deque[list[float]] = deque(maxlen=MAX_SAMPLES)
        self.frames: list[list[float | None]] = []
        self.press_t: float | None = None
        self.moved = False
        self.posture_shift = 0.0
        self.offset = (0.0, 0.0)

    def sample(self, seen: float, t: float, x: float, y: float, head) -> None:
        """One camera frame: taken at `t`, received by the loop at `seen`, gaze estimate (x, y), head features."""
        self.samples.append([float(t), float(x), float(y), float(seen), *(round(float(v), 6) for v in head)])
        if self.press_t is None:
            while self.samples[0][0] < t - KEEP_S:
                self.samples.popleft()

    def clear(self) -> None:
        """Forget the gaze so far: it was estimated with an offset that is no longer in use."""
        self.samples.clear()

    def press(self, press_t: float, moved: bool, posture_shift: float, offset: tuple[float, float]) -> None:
        """A hold has become a selection. The key went down at `press_t`."""
        self.press_t = press_t
        self.moved = bool(moved)
        self.posture_shift = float(posture_shift)
        self.offset = (float(offset[0]), float(offset[1]))
        self.frames = []

    def frame(self, now: float, centre: tuple[float, float] | None) -> None:
        """The loop gave the box `centre` at `now` (None: there was no estimate yet)."""
        if self.press_t is None or len(self.frames) >= MAX_FRAMES:
            return
        self.frames.append([float(now), None, None] if centre is None else [float(now), float(centre[0]), float(centre[1])])

    def cancel(self) -> None:
        """The hold was dropped (Esc, another key, held too long): there is no selection to trace."""
        self.press_t = None
        self.frames = []

    def release(
        self,
        key_up: float,
        centre: tuple[float, float] | None,
        rect: Rect | None,
        box_wh: tuple[int, int],
    ) -> Trace:
        """The key came up at `key_up` and `rect` around `centre` was captured. Returns the finished trace."""
        if self.press_t is None:
            raise ValueError("release without a press")
        since = min(key_up - KEEP_S, self.press_t - LEAD_IN_S)
        trace = Trace(
            screen=self.screen,
            key_down=float(self.press_t),
            key_up=float(key_up),
            samples=[row for row in self.samples if row[0] >= since],
            frames=self.frames,
            box_wh=(int(box_wh[0]), int(box_wh[1])),
            centre=None if centre is None else (float(centre[0]), float(centre[1])),
            rect=rect,
            settings=dict(self.settings),
            model=dict(self.model),
            offset=self.offset,
            moved=self.moved,
            posture_shift=self.posture_shift,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.press_t = None
        self.frames = []
        return trace


def _dumps(d: dict) -> str:
    """JSON with one sample or frame to a line, so that a trace can be read and compared by eye."""
    parts = []
    for key, value in d.items():
        if key in ("samples", "frames") and value:
            rows = ",\n    ".join(json.dumps(row) for row in value)
            parts.append(f"  {json.dumps(key)}: [\n    {rows}\n  ]")
        else:
            parts.append(f"  {json.dumps(key)}: {json.dumps(value)}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


def save(trace: Trace, folder: Path | None = None) -> Path:
    """Write `trace` to the traces folder (or `folder`) and keep only the newest KEEP_TRACES there."""
    folder = folder or config.traces_dir()
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    path = folder / f"{stamp}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(_dumps(trace.to_dict()), encoding="utf-8")
    tmp.replace(path)
    for old in sorted(folder.glob("*.json"))[:-KEEP_TRACES]:
        old.unlink(missing_ok=True)
    return path


def load(path) -> Trace:
    """Read a trace file. ValueError when it is not a trace this version can read."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not a trace: {e}") from None
    if not isinstance(d, dict):
        raise ValueError(f"{path} is not a trace")
    try:
        return Trace.from_dict(d)
    except KeyError as e:
        raise ValueError(f"{path} is not a whole trace: {e} is missing") from None
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None


@dataclass
class Replayed:
    """What a replay gave: every centre the box was given, as (time, centre or None), and what a release captured."""

    painted: list[tuple[float, tuple[float, float] | None]]
    centre: tuple[float, float] | None
    rect: Rect | None


def replay_hold(trace: Trace, settings: config.Settings | None = None) -> Replayed:
    """Run the hold in `trace` through the estimator again, frame by frame.

    The estimator is the app's own, and it is driven the way the app's loop
    drives it: on every recorded frame it is given the gaze samples the loop
    had received by then, and the release reads all of them. With no
    `settings`, the ones in the trace are used.

    A box in "drag" mode follows the filtered gaze. The filter is started
    afresh at the first sample of the trace, so those boxes come out close to
    the ones that were shown but not identical. What a release captures does
    not depend on them.
    """
    settings = settings or trace.recorded_settings()
    figures = trace.model
    rms = axis_rms(figures.get("error_px"), figures.get("rms_x_px"), figures.get("rms_y_px"))
    estimator = HoldEstimator(settings, trace.screen, rms, figures.get("jitter_px"))
    estimator.press(trace.key_down, trace.moved)

    smooth = OneEuroFilter() if settings.box_follow == "drag" else None
    waiting = deque(trace.samples)
    received: list[tuple[float, float, float]] = []
    smoothed = None

    def receive(until: float) -> None:
        nonlocal smoothed
        while waiting and waiting[0][3] <= until:
            t, x, y = waiting.popleft()[:3]
            received.append((t, x, y))
            if smooth is not None:
                sx, sy = smooth(t, (x, y))
                smoothed = (float(sx), float(sy))

    painted = []
    for now, *_ in trace.frames:
        receive(now)
        painted.append((now, estimator.frame(now, received, smoothed)))
    receive(math.inf)  # whatever is in the trace had been received when the key came up
    centre = estimator.release(trace.key_up, received)
    return Replayed(painted, centre, None if centre is None else estimator.rect(centre))


def replay(trace: Trace, settings: config.Settings | None = None) -> Rect | None:
    """The rectangle that a release captures when the hold in `trace` happens again.

    With no `settings` the hold is replayed with the settings it was recorded
    with, and the answer is the `rect` in the trace for as long as the
    estimator behaves as it did then. With `settings` (config.Settings() for
    today's defaults) it is what those would have captured from the same eyes
    and the same key. None when there was no gaze from inside the hold.
    """
    return replay_hold(trace, settings).rect
