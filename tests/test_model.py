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


def test_offset_moves_the_point_and_the_result_stays_on_screen():
    rng = np.random.default_rng(4)
    f, y = calibration_data(rng)
    model = GazeModel.fit(f, y, SCREEN)
    probe = synthetic_features(400, 300)
    x0, y0 = model.predict_point(probe)
    assert model.predict_point(probe, (120.0, -45.0)) == pytest.approx((x0 + 120, y0 - 45))
    assert model.predict_point(probe, (5000.0, -5000.0)) == (SCREEN[0] - 1, 0.0)


def test_per_axis_error_and_head_position_survive_save_and_load(tmp_path):
    rng = np.random.default_rng(5)
    f, y = calibration_data(rng)
    model = GazeModel.fit(f, y, SCREEN)
    model.error_px, model.rms_x_px, model.rms_y_px = 90.0, 61.5, 88.25
    model.head_mean = np.array([0.51, 0.44, 0.01, 0.6])
    model.head_std = np.array([0.004, 0.006, 0.01, 0.012])
    path = tmp_path / "cal.json"
    model.save(path)
    loaded = GazeModel.load(path)
    assert loaded.axis_rms() == (61.5, 88.25)
    np.testing.assert_allclose(loaded.head_reference(), model.head_mean)
    np.testing.assert_allclose(loaded.head_std, model.head_std)


def test_a_calibration_file_from_before_the_per_axis_error_still_loads(tmp_path):
    import json

    rng = np.random.default_rng(6)
    f, y = calibration_data(rng)
    model = GazeModel.fit(f, y, SCREEN)
    model.error_px, model.jitter_px = 100.0, 30.0
    old = model.to_dict()
    for key in ("rms_x_px", "rms_y_px", "head_mean", "head_std"):
        del old[key]  # what gazebox 0.3 wrote
    assert old["version"] == 1
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(old))

    loaded = GazeModel.load(path)
    assert loaded.rms_x_px is None and loaded.head_mean is None and loaded.head_std is None
    np.testing.assert_allclose(loaded.predict(synthetic_features(400, 300)), model.predict(synthetic_features(400, 300)))
    # Only the mean distance is known: the same error on both axes, and for a
    # Gaussian error the mean distance is sqrt(pi / 2) times that.
    rms_x, rms_y = loaded.axis_rms()
    assert rms_x == rms_y == pytest.approx(100 / np.sqrt(np.pi / 2))
    assert np.mean(np.hypot(*np.random.default_rng(0).normal(0, rms_x, (2, 200_000)))) == pytest.approx(100, abs=0.5)
    # Where the head was is the mean the regression centres its head columns on.
    np.testing.assert_allclose(loaded.head_reference(), f[:, 4:8].mean(axis=0))


def test_a_model_with_no_error_figure_has_no_axis_error():
    rng = np.random.default_rng(7)
    f, y = calibration_data(rng)
    assert GazeModel.fit(f, y, SCREEN).axis_rms() is None
