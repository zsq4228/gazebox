import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def gazebox_home(tmp_path, monkeypatch):
    monkeypatch.setenv("GAZEBOX_HOME", str(tmp_path / "gazebox-home"))
    return tmp_path / "gazebox-home"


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
