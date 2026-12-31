"""Paths and runtime settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


# The marker left on a selection. Skydive's custom instructions (skydive.py)
# describe it with these same words, so change them together.
MARKER_TAG = "gazebox: this"
MARKER_RGB = (255, 0, 170)
MARKER_COLOR_NAME = "magenta"
SKYDIVE_PIN_S = 20.0


def home() -> Path:
    """Data directory. Override with GAZEBOX_HOME (the tests do)."""
    return Path(os.environ.get("GAZEBOX_HOME", Path.home() / ".gazebox"))


def calibration_path() -> Path:
    return home() / "calibration.json"


def selections_dir() -> Path:
    return home() / "selections"


def latest_path() -> Path:
    return home() / "latest.json"


def face_model_path() -> Path:
    return home() / "models" / "face_landmarker.task"


def python_path_file() -> Path:
    """Where gazebox records which Python it runs under (see record_python)."""
    return home() / "python"


def record_python() -> None:
    """Remember this interpreter so the Codex plugin's launcher can find gazebox.

    Apps started from the Dock don't see your shell's PATH or virtualenv, so the
    plugin can't just run `gazebox`. It reads this file instead.
    """
    import sys

    try:
        path = python_path_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text().strip() != sys.executable:
            path.write_text(sys.executable + "\n")
    except OSError:
        pass


@dataclass
class Settings:
    camera_index: int = 0
    # pynput key name (alt_r = right Option on a Mac keyboard) or a single character.
    hotkey: str = "alt_r"
    # A press shorter than this is a tap, not a selection.
    min_hold_s: float = 0.18
    # A hold longer than this is dropped. If a key-up gets lost, the box must not
    # follow the eyes for ever.
    max_hold_s: float = 15.0
    # Another key pressed during a hold drops the hold: right Option plus a letter
    # types an accented character, and that is typing, not a selection.
    chord_cancel: bool = True
    # With --snap the first candidate is taken at once. The others stay on screen,
    # one tap away, until this long after the last tap.
    review_timeout_s: float = 2.0
    # The box is sized to contain the point being looked at this often, from the
    # error that calibration measured on each axis (2.24 x the RMS error either
    # side of the centre for 0.95). A smaller figure gives a tighter box that
    # misses more often.
    box_coverage: float = 0.95
    # Each side is at least box_min px and at most box_max_frac of the screen
    # height (--box-max-frac). A box at that cap covers less than box_coverage,
    # and `gazebox run` says so when it starts.
    box_min: int = 160
    box_max_frac: float = 0.6
    # Side of the (square) box when the calibration file holds no error at all.
    box_default: int = 360
    # The box only moves once gaze leaves a dead zone of this fraction of its
    # shorter side. This keeps the eyes from chasing the box.
    sticky_ratio: float = 0.25
    # For a steady box the dead zone is also at least this many times the jitter
    # that calibration measured (and at most 0.4 of that side). With less, a
    # jittery gaze makes the box hop while the eyes are still. 0 turns it off.
    sticky_jitter: float = 2.0
    # How the box moves once gaze has left the dead zone, and what a release captures.
    #   "steady"  The box jumps to where the gaze has settled, about 0.2 s after
    #             the eyes land. A release captures the box that was on screen.
    #   "drag"    The box is pulled along by its edge at once and trails the
    #             gaze. A release captures the median gaze inside the hold,
    #             which is a little ahead of that box.
    box_follow: str = "steady"
    # A steady box sits on the median gaze over this window. A release captures
    # the box that was on screen settle_skip_s earlier, because the eyes often
    # move away just as the key comes up. For a dragged box the same window,
    # ending settle_skip_s before the release, gives the capture.
    settle_window_s: float = 0.35
    settle_skip_s: float = 0.08
    # Gaze from the first moments of a hold is not used: people press before
    # their eyes have landed (about 80 ms), and the camera is about two frames behind.
    settle_lead_s: float = 0.14
    # Re-centre: one look at a dot in the middle of the screen measures how far
    # the gaze estimate is off today (people sit differently every time), and
    # that offset is added to every prediction until gazebox quits.
    #   "start"  Show the dot when `gazebox run` starts. It waits for a tap of
    #            the key, which says the user is looking at it, and goes away
    #            by itself when none comes.
    #   "off"    Do not. A double tap of the key still re-centres.
    recenter: str = "start"
    # Two taps of the key this close together (key-down to key-down), with
    # nothing on screen, ask for a re-centre. 0 turns the double tap off
    # (--double-tap 0); the dot at start-up does not depend on it.
    double_tap_s: float = 0.45
    # The user has moved when their head stays further than this from where it
    # was at calibration (or at the last re-centre) for a few seconds. The unit
    # is the model's head scale; see posture.py. The box is then made
    # posture_widen times larger, within its cap, and the next hold says so.
    # 1.0 is where the simulated error has grown by about 100 px, which takes
    # about 3 cm sideways or a turn of 3 to 4 degrees. It is provisional: the
    # simulated head sways far less than a person does, and the right figure
    # has to come from traces recorded with a real camera. 0 turns it off.
    # The same measure, at half this distance, decides whether one look at the
    # re-centre dot is enough for a large correction (the head has moved, so
    # there is a reason for one) or the dot asks for a second look. Turned
    # off, any steady look within reach is taken.
    posture_threshold: float = 1.0
    posture_widen: float = 1.5
    # Ask Claude to pick the most likely target inside the box.
    snap: bool = False
    model: str = "claude-opus-5-5"
    effort: str = "low"
    show_gaze: bool = False
    # Move the system pointer to each finished selection (MAGIC pointing), so any
    # tool that treats the pointer as "here" gets it.
    warp: bool = False
    # Keep a marker on each finished selection for this many seconds (0 = off).
    # A screen agent that watches the display, such as Skydive, sees the marker
    # and knows what "this" means.
    pin_s: float = 0.0
    # Skydive preset: pin the marker and print Skydive hints.
    skydive: bool = False
