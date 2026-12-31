import numpy as np
import pytest

from gazebox.filters import OneEuroFilter, StickyBox


def test_one_euro_reduces_jitter_at_rest():
    rng = np.random.default_rng(0)
    f = OneEuroFilter()
    raw, out = [], []
    for i in range(300):
        p = np.array([700.0, 400.0]) + rng.normal(0, 30, 2)
        raw.append(p)
        out.append(f(i / 30, p))
    raw, out = np.array(raw[60:]), np.array(out[60:])
    assert out.std(axis=0).max() < raw.std(axis=0).min() * 0.4


def test_one_euro_follows_a_jump():
    f = OneEuroFilter()
    for i in range(30):
        f(i / 30, (100.0, 100.0))
    for i in range(30, 45):  # half a second after a saccade
        last = f(i / 30, (900.0, 600.0))
    assert np.hypot(*(last - (900, 600))) < 60


def test_one_euro_ignores_non_increasing_time():
    f = OneEuroFilter()
    a = f(1.0, (10.0, 10.0))
    b = f(1.0, (500.0, 500.0))
    np.testing.assert_allclose(a, b)


def test_sticky_box_holds_inside_dead_zone_and_jumps_to_the_gaze_outside():
    s = StickyBox(dead_zone=50)
    s.update((100, 100))
    np.testing.assert_allclose(s.update((130, 120)), (100, 100))
    np.testing.assert_allclose(s.update((300, 100)), (300, 100))  # re-centred, not trailing
    np.testing.assert_allclose(s.update((320, 110)), (300, 100))


def test_sticky_box_can_still_be_dragged_by_its_edge():
    s = StickyBox(dead_zone=50, follow="drag")
    s.update((100, 100))
    np.testing.assert_allclose(s.update((130, 120)), (100, 100))
    c = s.update((300, 100))
    np.testing.assert_allclose(c, (250, 100))


def test_sticky_box_rejects_an_unknown_follow_mode():
    with pytest.raises(ValueError, match="steady, drag"):
        StickyBox(dead_zone=50, follow="glide")


def test_sticky_box_remembers_where_it_was():
    s = StickyBox(dead_zone=50)
    assert s.at(1.0) is None
    s.update((100, 100), t=1.00)
    s.update((110, 100), t=1.02)
    s.update((400, 300), t=1.04)
    assert s.at(0.99) is None  # there was no box yet
    np.testing.assert_allclose(s.at(1.00), (100, 100))
    np.testing.assert_allclose(s.at(1.03), (100, 100))
    np.testing.assert_allclose(s.at(1.04), (400, 300))
    np.testing.assert_allclose(s.at(9.0), (400, 300))
    s.reset()
    assert s.at(9.0) is None and s.center is None
