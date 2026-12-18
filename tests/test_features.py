import numpy as np

from gazebox.features import EYES, IRIS_CENTERS, NOSE_TIP, N_LANDMARKS, extract_features

W, H = 1280, 720


def face(iris_dx=0.0, iris_dy=0.0, lid_gap=12.0, swap_iris=False):
    """Landmarks for a frontal face; iris offsets are in eye widths."""
    pts = np.zeros((N_LANDMARKS, 2))
    eye_centres = [(560.0, 340.0), (720.0, 340.0)]
    width = 60.0
    for eye, (cx, cy) in zip(EYES, eye_centres):
        pts[eye["corners"][0]] = (cx - width / 2, cy)
        pts[eye["corners"][1]] = (cx + width / 2, cy)
        pts[eye["lids"][0]] = (cx, cy - lid_gap / 2)
        pts[eye["lids"][1]] = (cx, cy + lid_gap / 2)
    irises = [(cx + iris_dx * width, cy + iris_dy * width) for cx, cy in eye_centres]
    if swap_iris:
        irises.reverse()
    for idx, p in zip(IRIS_CENTERS, irises):
        pts[idx] = p
    pts[NOSE_TIP] = (640.0, 420.0)
    return pts


def test_centred_iris_gives_zero_offsets():
    f = extract_features(face(), W, H)
    assert f is not None and f.shape == (8,)
    np.testing.assert_allclose(f[:4], 0, atol=1e-9)
    assert abs(f[4] - 0.5) < 1e-9  # face centred horizontally
    assert abs(f[6]) < 1e-9 and f[7] > 0  # nose straight below the eyes


def test_iris_offsets_are_in_eye_widths_and_same_sign_for_both_eyes():
    f = extract_features(face(iris_dx=0.1, iris_dy=-0.05), W, H)
    np.testing.assert_allclose(f[[0, 2]], 0.1, atol=1e-9)
    np.testing.assert_allclose(f[[1, 3]], -0.05, atol=1e-9)


def test_iris_index_convention_does_not_matter():
    a = extract_features(face(iris_dx=0.08), W, H)
    b = extract_features(face(iris_dx=0.08, swap_iris=True), W, H)
    np.testing.assert_allclose(a, b)


def test_blink_and_bad_input_are_dropped():
    assert extract_features(face(lid_gap=3.0), W, H) is None
    assert extract_features(np.zeros((468, 2)), W, H) is None
