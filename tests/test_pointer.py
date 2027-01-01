"""Moving the pointer to a selection (--warp): directly where macOS allows it, through pynput where not."""

import sys
import types

import pytest

from gazebox import macos, pointer


@pytest.fixture
def pynput_mouse(monkeypatch):
    """A pynput.mouse whose Controller records where it was told to put the pointer."""
    moves = []

    class Controller:
        @property
        def position(self):
            return moves[-1] if moves else (0, 0)

        @position.setter
        def position(self, point):
            moves.append(point)

    mouse = types.ModuleType("pynput.mouse")
    mouse.Controller = Controller
    package = types.ModuleType("pynput")
    package.mouse = mouse
    monkeypatch.setitem(sys.modules, "pynput", package)
    monkeypatch.setitem(sys.modules, "pynput.mouse", mouse)
    return moves


def test_the_pointer_is_placed_directly_which_needs_no_permission(monkeypatch, pynput_mouse):
    placed = []
    monkeypatch.setattr(macos, "warp_pointer", lambda x, y: placed.append((x, y)) or True)
    pointer.warp_cursor(640.4, 359.6)
    assert placed == [(640, 360)] and pynput_mouse == []  # no mouse event is posted, so Accessibility is not needed


def test_where_that_is_not_possible_pynput_moves_it(monkeypatch, pynput_mouse):
    """Off macOS, or when Core Graphics says no. This is the way that needs Accessibility."""
    tried = []
    monkeypatch.setattr(macos, "warp_pointer", lambda x, y: tried.append((x, y)) and False)
    pointer.warp_cursor(100.0, 200.7)
    assert tried == [(100, 201)] and pynput_mouse == [(100, 201)]


def test_a_failure_of_both_reaches_the_caller(monkeypatch):
    """The app prints it and carries on with the selection."""
    monkeypatch.setattr(macos, "warp_pointer", lambda x, y: False)
    # Both names: on a Mac an earlier test may have imported the real pynput.mouse,
    # and Python then hands it over without looking at its parent package again.
    monkeypatch.setitem(sys.modules, "pynput", None)
    monkeypatch.setitem(sys.modules, "pynput.mouse", None)
    with pytest.raises(ImportError):
        pointer.warp_cursor(1, 2)
