"""Move the system pointer to where you looked (MAGIC pointing, Zhai et al. 1999).

Many tools treat the mouse pointer as "here". Freefall is one: a spoken
"click" lands at the pointer, and its planner is told "Cursor at X Y" on every
step. Moving the pointer to the gaze target hands "here" to all of them
without any integration on their side.
"""

from __future__ import annotations


def warp_cursor(x: float, y: float) -> None:
    """Move the pointer to global screen point (x, y) (logical points, main display origin)."""
    from pynput.mouse import Controller

    Controller().position = (round(x), round(y))
