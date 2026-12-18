import numpy as np
import pytest

from conftest import SCREEN, synthetic_features
from gazebox.model import GazeModel


def calibration_data(rng, per_point=25, noise=0.003):
    feats, targets = [], []
    for fy in (0.08, 0.29, 0.5, 0.71, 0.92):
        for fx in (0.08, 0.29, 0.5, 0.71, 0.92):
            x, y = fx * SCREEN[0], fy * SCREEN[1]
            for _ in range(per_point):
                feats.append(synthetic_features(x, y, rng, noise))
                targets.append((x, y))
    return np.array(feats), np.array(targets)


def test_fit_recovers_mapping_on_unseen_points():
    rng = np.random.default_rng(0)
    f, y = calibration_data(rng)
    model = GazeModel.fit(f, y, SCREEN)
    for x, yy in [(300, 200), (1000, 650), (720, 450), (1300, 120)]:
        pred = model.predict(np.array([synthetic_features(x, yy, rng, 0.003) for _ in range(30)]))
        err = np.hypot(*(np.median(pred, axis=0) - (x, yy)))
        assert err < 40, err


def test_small_head_shift_does_not_explode():
    rng = np.random.default_rng(1)
    f, y = calibration_data(rng)
    model = GazeModel.fit(f, y, SCREEN)
    base = synthetic_features(720, 450)
    moved = synthetic_features(720, 450, head=(0.52, 0.46, 0.01, 0.61))
    jump = np.hypot(*(model.predict(moved)[0] - model.predict(base)[0]))
    assert jump < 200, jump


def test_predict_point_clamps_to_screen():
    rng = np.random.default_rng(2)
    f, y = calibration_data(rng)
    model = GazeModel.fit(f, y, SCREEN)
    x, yy = model.predict_point(synthetic_features(5000, -900))
    assert 0 <= x <= SCREEN[0] - 1 and 0 <= yy <= SCREEN[1] - 1


def test_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    f, y = calibration_data(rng)
    model = GazeModel.fit(f, y, SCREEN)
    model.error_px = 87.5
    path = tmp_path / "cal.json"
    model.save(path)
    loaded = GazeModel.load(path)
    probe = synthetic_features(400, 300)
    np.testing.assert_allclose(loaded.predict(probe), model.predict(probe))
    assert loaded.error_px == 87.5 and loaded.screen == SCREEN


def test_fit_rejects_too_little_data():
    with pytest.raises(ValueError):
        GazeModel.fit(np.zeros((5, 8)), np.zeros((5, 2)), SCREEN)
