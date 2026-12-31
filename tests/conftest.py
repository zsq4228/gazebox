import enum
import os
import re
import sys
import types
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def gazebox_home(tmp_path, monkeypatch):
    monkeypatch.setenv("GAZEBOX_HOME", str(tmp_path / "gazebox-home"))
    monkeypatch.delenv("GAZEBOX_FACE_MODEL", raising=False)
    return tmp_path / "gazebox-home"


@pytest.fixture(autouse=True)
def no_real_first_run(monkeypatch):
    """The first-run walk-through asks macOS for permissions, downloads, opens windows and waits for keys.

    A test that reaches it has to bring its own machine (see test_setup.py).
    One that forgets fails here at once, and neither hangs the suite nor puts
    a permission prompt on the screen of whoever runs it.
    """
    from gazebox import setup

    def refuse(name):
        def reached(self, *args, **kwargs):
            raise AssertionError(f"a test reached the real setup.System.{name}; give the walk-through a stand-in")

        return reached

    for name in ("request", "open_settings", "download_model", "calibrate", "key_heard", "screen_recording_now"):
        monkeypatch.setattr(setup.System, name, refuse(name))


def pynput_mac_key_names() -> list[str]:
    """The key names pynput has on macOS, read from its source: the module itself only imports on a Mac."""
    source = Path(find_spec("pynput").origin).parent / "keyboard" / "_darwin.py"
    body = source.read_text().split("class Key(enum.Enum):")[1].split("\nclass ")[0]
    return re.findall(r"^    (\w+) = KeyCode\.", body, flags=re.MULTILINE)


@pytest.fixture
def fake_pynput(monkeypatch):
    """A pynput.keyboard with the keys of the macOS one, for a machine with no keyboard to listen to."""
    Key = enum.Enum("Key", {name: f"<{name}>" for name in pynput_mac_key_names()})

    class KeyCode:
        @staticmethod
        def from_char(char):
            return ("char", char)

    keyboard = types.ModuleType("pynput.keyboard")
    keyboard.Key, keyboard.KeyCode = Key, KeyCode
    package = types.ModuleType("pynput")
    package.keyboard = keyboard
    monkeypatch.setitem(sys.modules, "pynput", package)
    monkeypatch.setitem(sys.modules, "pynput.keyboard", keyboard)
    return keyboard


SCREEN = (1440, 900)


def synthetic_features(x: float, y: float, rng=None, noise: float = 0.0, head=(0.5, 0.45, 0.0, 0.6)) -> np.ndarray:
    """A made-up but smooth, slightly nonlinear map from a screen point to gaze features."""
    nx = (x / SCREEN[0]) - 0.5
    ny = (y / SCREEN[1]) - 0.5
    h = 0.22 * nx + 0.03 * nx * nx
    v = 0.12 * ny + 0.02 * nx * ny
    f = np.array([h, v, h + 0.004, v - 0.003, *head], dtype=float)
    if rng is not None and noise:
        f[:4] += rng.normal(0, noise, 4)
        f[4:] += rng.normal(0, noise / 4, 4)
    return f
