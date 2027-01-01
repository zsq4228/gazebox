"""A made-up Mac for the tests of first run and the doctor.

`facts()` is what setup.report() says on a Mac where everything is in place.
`install()` makes setup.report() read such a Mac: every answer it would get
from macOS is one the test can set, so nothing reaches the machine the tests
run on.
"""

import copy
import sys
import types

import numpy as np

from gazebox import __version__, config, macos, permissions, setup, tracker
from gazebox.model import GazeModel

HOST = {"name": "Terminal", "bundle_id": "com.apple.Terminal", "pid": 501}
CALIBRATION = {
    "path": "/home/me/.gazebox/calibration.json",
    "present": True,
    "usable": True,
    "error_px": 80.0,
    "created": "2026-12-28 09:00:00",
    "age_days": 3.2,
    "screen": [1440, 900],
    "current_screen": [1440, 900],
    "for_this_screen": True,
    "problem": None,
}
NO_CALIBRATION = dict(CALIBRATION, present=False, usable=False, error_px=None, created=None, age_days=None, screen=None,
                      for_this_screen=None)  # fmt: skip
HOTKEY = {
    "key": "alt_r", "label": "right Option", "backend": "pynput", "can_listen": True, "problem": None,
    "test_due": False,
}  # fmt: skip


def facts(**changes) -> dict:
    """What setup.report() says on a Mac where everything is in place, with `changes` on top."""
    report = {
        "platform": "darwin",
        "macos": "26.1",
        "machine": "arm64",
        "gazebox": __version__,
        "python": "3.12.3",
        "requires": setup.REQUIRES,
        "supported": True,
        "unsupported": None,
        "host_app": dict(HOST),
        "camera": "granted",
        "input_monitoring": "granted",
        "screen_recording": "granted",
        "accessibility": "denied",
        "secure_input": False,
        "data_dir": "/home/me/.gazebox",
        "running_pid": None,
        "camera_index": 0,
        "camera_opens": True,
        "face_model": {"path": "/home/me/.gazebox/models/face_landmarker.task", "present": True},
        "calibration": dict(CALIBRATION),
        "hotkey": dict(HOTKEY),
        "skydive": {"installed": True, "running": False},
        "config": {"path": "/home/me/.gazebox/config.toml", "present": False, "sets": [], "problem": None},
        "claude_credentials": False,
    }
    report.update(copy.deepcopy(changes))
    report["missing"] = setup.unmet(report)
    report["ready"] = not report["missing"]
    return report


def save_calibration(screen=(1440, 900), error_px=80.0, created="2026-12-28 09:00:00"):
    rng = np.random.default_rng(0)
    model = GazeModel.fit(rng.normal(size=(40, 8)), rng.uniform(0, 900, size=(40, 2)), screen)
    model.error_px = error_px
    model.meta = {"camera_index": 0, "created": created} if created else {}
    model.save(config.calibration_path())
    return model


def everything_in_place():
    """Put a face model and a calibration for the made-up Mac's screen into the data directory."""
    config.face_model_path().parent.mkdir(parents=True, exist_ok=True)
    config.face_model_path().write_bytes(b"model")
    return save_calibration()


def install(monkeypatch):
    """Make this machine answer setup.report() like a Mac. Returns the answers, for the test to change.

    It needs the fake_pynput fixture as well: the report looks the hold key up.
    """
    answers = types.SimpleNamespace(
        summary={
            "platform": "darwin", "macos": "26.1", "host_app": dict(HOST), "camera": "granted",
            "input_monitoring": "granted", "screen_recording": "granted", "accessibility": "denied",
            "secure_input": False,
        },  # fmt: skip
        screen=(1440, 900),
        opened=[],
        opens=True,
        skydive=(False, False),
    )

    def open_camera(index, wait_s=5.0, stop=None):
        answers.opened.append(index)
        return types.SimpleNamespace(release=lambda: None) if answers.opens else None

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(setup.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(setup.platform, "mac_ver", lambda: ("26.1", ("", "", ""), "arm64"))
    monkeypatch.setattr(permissions, "summary", lambda: copy.deepcopy(answers.summary))
    monkeypatch.setattr(macos, "main_display_size", lambda: answers.screen)
    monkeypatch.setattr(macos, "skydive_installed", lambda: answers.skydive[0])
    monkeypatch.setattr(macos, "skydive_running", lambda: answers.skydive[1])
    monkeypatch.setattr(tracker, "open_camera", open_camera)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    return answers
