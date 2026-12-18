import numpy as np
import pytest

from conftest import SCREEN, synthetic_features
from gazebox.calibration import CalibrationError, CalibrationSession, px_to_cm_and_deg


def run_session(face_visible=lambda t: True, noise=0.003, seed=0):
    rng = np.random.default_rng(seed)
    s = CalibrationSession(*SCREEN)
    t = 100.0
    s.start(t)
    while not s.done:
        target = s.current_target()
        phase, _ = s.phase(t)
        if face_visible(t):
            # during "settle" the eyes are still travelling: feed garbage that must be ignored
            gx, gy = target if phase == "collect" else (0.0, 0.0)
            s.feed(t, synthetic_features(gx, gy, rng, noise))
        t += 1 / 30
        s.tick(t)
    return s


def test_full_session_fits_and_reports_validation_error():
    s = run_session()
    model, report = s.finish()
    assert report.fit_points == 13 and report.validation_points == 4
    assert report.error_px < 40
    assert model.error_px == report.error_px
    assert report.jitter_px > 0


def test_session_fails_cleanly_without_a_face():
    s = run_session(face_visible=lambda t: False)
    with pytest.raises(CalibrationError):
        s.finish()


def test_settle_phase_samples_are_ignored():
    s = CalibrationSession(*SCREEN, settle=1.0, collect=1.0)
    s.start(0.0)
    s.feed(0.5, np.zeros(8))  # settling on dot 0
    s.feed(1.5, np.ones(8))  # collecting on dot 0
    s.feed(2.2, np.ones(8))  # settling on dot 1
    assert len(s.samples[0]) == 1 and len(s.samples[1]) == 0


def test_unit_conversion():
    cm, deg = px_to_cm_and_deg(100, mm_per_px=0.2)
    assert cm == pytest.approx(2.0)
    assert deg == pytest.approx(1.909, abs=0.01)
