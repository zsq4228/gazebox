"""Paths and runtime settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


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


@dataclass
class Settings:
    camera_index: int = 0
    # pynput key name (alt_r = right Option on a Mac keyboard) or a single character.
    hotkey: str = "alt_r"
    # A press shorter than this is a tap, not a selection.
    min_hold_s: float = 0.18
    # In review mode, the highlighted candidate is accepted after this much idle time.
    review_timeout_s: float = 2.0
    # The box side is box_scale x 2 x the calibration error, clamped to [box_min, box_max].
    box_scale: float = 1.5
    box_min: int = 160
    box_max: int = 640
    box_default: int = 360
    # The box only moves once gaze leaves a dead zone of this fraction of its side.
    # This keeps the eyes from chasing the box.
    sticky_ratio: float = 0.25
    # At release, take the median gaze over this window, skipping the last few ms
    # (the eyes often move away just as the key comes up).
    settle_window_s: float = 0.35
    settle_skip_s: float = 0.08
    # Ask Claude to pick the most likely target inside the box.
    snap: bool = False
    model: str = "claude-opus-5-5"
    effort: str = "low"
    show_gaze: bool = False
    # Move the system pointer to each finished selection (MAGIC pointing), so any
    # tool that treats the pointer as "here" (Freefall, voice agents) gets it.
    warp: bool = False
    # Freefall preset: warp plus hints for Freefall's push-to-talk.
    freefall: bool = False
