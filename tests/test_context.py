"""What is under the gaze: ranking, labelling and sorting on plain values, then the macOS reads against stand-ins.

The stand-ins answer in the forms the real frameworks used on GitHub's macOS 15
and 26 runners: out-parameters come back as (error, value) tuples, and an
attribute an element lacks comes back as an error value, not as None. The
recorded answers from those runs are the fixtures. tests/macos/ makes the same
calls on a real Mac.
"""

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from gazebox import context
from gazebox.context import (
    chain_document,
    chain_url,
    clean_url,
    describe,
    distance_to_frame,
    element_path,
    nearest_lines,
    pick,
    pick_window,
    rank_elements,
    ring_points,
    unique_elements,
)

ROOT = Path(__file__).resolve().parent.parent

# ---- recorded on macOS 26.7.3 and 15 (the probe's helper window) ------------

# Process ids no real process has (they are above every system's limit). gazebox leaves its own
# windows out, so a made-up app with the id of the process running these tests would vanish.
# The helper's id on the runner was 1753.
HELPER_PID = 7_000_001
APP_A, APP_B = 7_000_008, 7_000_009
# What Quartz listed under the helper's button, front to back.
RECORDED_WINDOWS = [
    {"pid": 355, "app": "Dock", "title": "Dock", "layer": 20, "alpha": 1.0, "bounds": [0.0, 0.0, 1024.0, 768.0]},
    {
        "pid": HELPER_PID,
        "app": "Python",
        "title": "Probe Window - invoice.txt",
        "layer": 0,
        "alpha": 1.0,
        "bounds": [200.0, 172.0, 420.0, 268.0],
    },
]
BUTTON_CENTRE = (409.0, 370.0)
# The accessibility hit-test at that point, without the application element that ends it.
BUTTON = {
    "role": "AXButton",
    "subrole": None,
    "title": "Export report",
    "value": None,
    "frame": [220.0, 355.0, 380.0, 32.0],
}
WINDOW = {
    "role": "AXWindow",
    "subrole": "AXStandardWindow",
    "title": "Probe Window - invoice.txt",
    "value": None,
    "frame": [200.0, 172.0, 420.0, 268.0],
}
RECORDED_CHAIN = [BUTTON, WINDOW]
# Vision's lines for a 900 x 260 image of DRAWN, with Chinese listed before English: text, confidence,
# and the box as Vision gives it (origin bottom left). The brackets and the colon of the two lines of
# code came back full-width.
DRAWN = ["def refund(order, amount):", "    raise RefundTooLarge(order.id, amount)", "退款金额 Refund total: 30.00"]
RECORDED_OCR = [
    ("def refund（order, amount）：", 0.5, (0.022, 0.746, 0.347, 0.085)),
    ("raise RefundTooLarge（order.id, amount）", 0.5, (0.078, 0.508, 0.504, 0.1)),
    ("退款金额 Refund total: 30.00", 0.5, (0.02, 0.285, 0.36, 0.1)),
]
OCR_IMAGE = (900, 260)


def element(role, frame, title=None, **more):
    return {"role": role, "subrole": None, "title": title, "value": None, "frame": list(frame), **more}


def labels(elements):
    return [describe(e) for e in elements]


def flat(points):
    return [value for point in points for value in point]


# ---- the module itself ----------------------------------------------------


def test_importing_it_loads_no_gui_and_no_macos_framework():
    code = (
        "import sys, gazebox.context\n"
        "heavy = ('PySide6', 'cv2', 'numpy', 'mediapipe', 'Quartz', 'AppKit', 'ApplicationServices', 'Vision')\n"
        "print([name for name in heavy if name in sys.modules])"
    )
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert done.stdout.strip() == "[]", done.stdout + done.stderr


def test_it_only_reads():
    """No call that changes another app, lists a whole tree, or runs a script in an app."""
    source = (ROOT / "src" / "gazebox" / "context.py").read_text()
    for name in (
        "AXManualAccessibility",
        "AXEnhancedUserInterface",
        "SetAttributeValue",
        "PerformAction",
        "AXChildren",
        "AXVisibleChildren",
        "CreateSystemWide",
        "AppleScript",
        "osascript",
    ):
        assert name not in source, name


def test_vision_is_an_optional_macos_only_dependency():
    pyproject = (ROOT / "pyproject.toml").read_text()
    extras = pyproject.split("[project.optional-dependencies]")[1].split("\n[")[0]
    vision = r"\"pyobjc-framework-Vision\s*;\s*sys_platform\s*==\s*'darwin'\""
    assert re.search(rf"^ocr = \[{vision}\]$", extras, re.M)
    assert re.search(rf"^all = \[.*{vision}.*\]$", extras, re.M)
    required = pyproject.split("\ndependencies = [")[1].split("\n]")[0]
    assert "Vision" not in required


# ---- windows --------------------------------------------------------------


def test_the_dock_window_over_the_whole_screen_does_not_count():
    assert pick_window(RECORDED_WINDOWS, *BUTTON_CENTRE)["title"] == "Probe Window - invoice.txt"


def test_no_window_under_the_point():
    assert pick_window(RECORDED_WINDOWS, 50, 50) is None  # only the Dock's layer-20 window is there
    assert pick_window([], 50, 50) is None


def test_window_edges():
    window = RECORDED_WINDOWS[1]
    assert pick_window([window], 200, 172) is window
    assert pick_window([window], 619.9, 439.9) is window
    assert pick_window([window], 620, 300) is None
    assert pick_window([window], 300, 440) is None
    assert pick_window([window], 199.9, 300) is None


def test_the_front_window_wins_and_own_and_invisible_windows_are_skipped():
    def window(pid, title, **more):
        return {"pid": pid, "title": title, "layer": 0, "alpha": 1.0, "bounds": [0.0, 0.0, 500.0, 500.0], **more}

    front, back = window(1, "front"), window(2, "back")
    assert pick_window([front, back], 10, 10) is front
    assert pick_window([front, back], 10, 10, own_pid=1) is back  # gazebox's own window is never the answer
    assert pick_window([window(1, "see-through", alpha=0.0), back], 10, 10) is back
    assert pick_window([window(1, "overlay", layer=8), back], 10, 10) is back
    minimal = {"pid": 3, "bounds": [0.0, 0.0, 500.0, 500.0]}  # layer and alpha missing: an ordinary window
    assert pick_window([minimal], 10, 10) is minimal


# ---- geometry -------------------------------------------------------------


def test_distance_to_frame():
    frame = [100, 100, 200, 50]
    assert distance_to_frame((150, 120), frame) == 0
    assert distance_to_frame((100, 100), frame) == 0
    assert distance_to_frame((300, 150), frame) == 0
    assert distance_to_frame((150, 60), frame) == 40  # above
    assert distance_to_frame((150, 190), frame) == 40  # below
    assert distance_to_frame((70, 120), frame) == 30  # left
    assert distance_to_frame((330, 190), frame) == pytest.approx(50)  # off the corner: 30 across, 40 down


def test_ring_points():
    points = ring_points((400, 300), 50)
    assert points[0] == (400.0, 300.0)
    assert len(points) == 9
    assert all(math.hypot(x - 400, y - 300) == pytest.approx(50) for x, y in points[1:])
    angles = sorted(math.degrees(math.atan2(y - 300, x - 400)) % 360 for x, y in points[1:])
    assert angles == pytest.approx([0, 45, 90, 135, 180, 225, 270, 315], abs=1e-6)
    assert ring_points((400, 300), 0) == [(400.0, 300.0)]


def test_a_rival_matters_out_to_where_its_score_is_what_the_margin_leaves():
    """Under the gaze a control scores 1. A second one keeps it from winning while it scores more than 1 - margin."""
    reach = context.rival_reach()
    assert reach == pytest.approx(math.sqrt(2 * math.log(2)))  # 1.18 sigma at the default margin of 0.5
    under = element("AXButton", [450, 390, 100, 30], "Save")

    def winner_with_a_button_at(distance):
        other = element("AXButton", [450, GAZE[1] + distance, 100, 30], "Delete")
        return pick(rank_elements([under, other], GAZE, 100, BOX))[0]

    assert winner_with_a_button_at(reach * 100 - 1) is None
    assert describe(winner_with_a_button_at(reach * 100 + 1)) == "Save (button)"
    assert context.rival_reach(0.3) == pytest.approx(math.sqrt(-2 * math.log(0.7)))
    assert context.rival_reach(0) == 0 and context.rival_reach(-1) == 0  # no margin, no rivals
    # However large the margin, never past two sigma.
    assert context.rival_reach(0.99) == context.rival_reach(1) == context.rival_reach(2) == 2.0


def test_a_lookup_looks_at_the_gaze_point_and_three_rings_out_to_where_a_rival_matters():
    points = context.look_points((400, 300), 120)
    assert len(points) == 1 + 3 * 8
    assert points[:9] == ring_points((400, 300), 60)  # the gaze point, then a ring at half the error
    radii = [math.hypot(x - 400, y - 300) for x, y in points]
    reach = context.rival_reach() * 120
    assert radii[9:17] == pytest.approx([(60 + reach) / 2] * 8)
    assert radii[17:] == pytest.approx([reach] * 8)
    # Nearest first, so that a lookup cut short by its deadline has seen what is closest.
    assert [round(r, 6) for r in radii] == sorted(round(r, 6) for r in radii)
    # The same eight directions on every ring: along the row and the column the gaze is in, and the diagonals.
    for ring in (points[9:17], points[17:]):
        angles = [math.degrees(math.atan2(y - 300, x - 400)) % 360 for x, y in ring]
        assert angles == pytest.approx([0, 45, 90, 135, 180, 225, 270, 315], abs=1e-6)


def test_the_rings_follow_the_margin():
    radii = [math.hypot(x - 400, y - 300) for x, y in context.look_points((400, 300), 120, margin=0.3)]
    assert max(radii) == pytest.approx(context.rival_reach(0.3) * 120)
    # With a margin so small that a rival only matters close by, the first ring is enough.
    assert context.rival_reach(0.05) < 0.5
    assert context.look_points((400, 300), 120, margin=0.05) == ring_points((400, 300), 60)
    assert context.look_points((400, 300), 0) == [(400.0, 300.0)]


# ---- describe -------------------------------------------------------------


def test_describe_the_recorded_button_and_window():
    assert describe(BUTTON) == "Export report (button)"
    assert describe(WINDOW) == "Probe Window - invoice.txt (window)"


@pytest.mark.parametrize(
    "item, label",
    [
        ({"role": "AXStaticText", "title": None, "value": "Quarterly invoice total"}, "Quarterly invoice total (text)"),
        ({"role": "AXTextField", "title": None, "value": "refund amount 30.00"}, "refund amount 30.00 (text field)"),
        ({"role": "AXTextField", "title": "Email", "value": "me@example.com"}, "Email (text field)"),
        ({"role": "AXTextField", "subrole": "AXSecureTextField", "title": "Password"}, "Password (password field)"),
        ({"role": "AXSecureTextField"}, "password field"),
        ({"role": "AXTextField", "subrole": "AXSearchField"}, "search field"),
        ({"role": "AXButton", "subrole": "AXCloseButton"}, "close button"),
        ({"role": "AXButton"}, "button"),
        ({"role": "AXCheckBox", "title": "Remember me", "value": 1}, "Remember me (checkbox)"),
        ({"role": "AXCheckBox", "value": 1}, "checkbox"),  # a number is a state, not a name
        ({"role": "AXPopUpButton", "title": "Format"}, "Format (pop-up button)"),
        ({"role": "AXWebArea", "title": "Pricing"}, "Pricing (web page)"),
        ({"role": "AXDisclosureTriangle"}, "disclosure triangle"),
        ({"role": "AXLink", "title": "Read  the\n docs "}, "Read the docs (link)"),
        ({"role": None}, "element"),
        ({}, "element"),
    ],
)
def test_describe(item, label):
    assert describe(item) == label


def test_describe_cuts_a_long_name():
    label = describe({"role": "AXStaticText", "value": "word " * 40})
    assert label.endswith("… (text)")
    assert len(label) <= 60 + len(" (text)")


# ---- rank_elements --------------------------------------------------------

GAZE = (500.0, 400.0)
BOX = [320, 220, 360, 360]


def test_score_is_role_weight_times_a_gaussian_of_the_distance_to_the_frame():
    under = element("AXButton", [450, 380, 100, 40], "Under")  # the gaze point is inside
    near = element("AXButton", [450, 460, 100, 40], "Near")  # 60 below
    far = element("AXButton", [650, 380, 100, 40], "Far")  # 150 to the right
    ranked = rank_elements([far, near, under], GAZE, 100, BOX)
    assert labels(ranked) == ["Under (button)", "Near (button)", "Far (button)"]
    assert [e["distance"] for e in ranked] == [0, 60, 150]
    assert [e["score"] for e in ranked] == pytest.approx([1.0, math.exp(-0.18), math.exp(-1.125)])
    assert "score" not in under  # the elements passed in are left as they were


def test_sigma_is_the_calibration_error():
    """The same miss costs less when the tracker is known to be coarse."""
    near = element("AXButton", [450, 460, 100, 40])  # 60 below the gaze
    fine = rank_elements([near], GAZE, 40, BOX)[0]["score"]
    coarse = rank_elements([near], GAZE, 160, BOX)[0]["score"]
    assert fine == pytest.approx(math.exp(-0.5 * 1.5**2))
    assert coarse == pytest.approx(math.exp(-0.5 * 0.375**2))


@pytest.mark.parametrize("role", ["AXButton", "AXLink", "AXTextField", "AXRow", "AXCell"])
@pytest.mark.parametrize("container", ["AXGroup", "AXScrollArea"])
def test_controls_rank_above_the_containers_they_sit_in(role, container):
    control = element(role, [460, 390, 80, 30])
    around = element(container, [420, 360, 200, 120])
    ranked = rank_elements([around, control], GAZE, 100, BOX)
    assert [e["role"] for e in ranked] == [role, container]
    assert ranked[0]["score"] > 2 * ranked[1]["score"]


def test_role_weights_in_order():
    def score(role):
        return rank_elements([element(role, [460, 390, 80, 30])], GAZE, 100, BOX)[0]["score"]

    assert score("AXButton") == score("AXLink") == score("AXTextField") == score("AXRow") == score("AXCell") == 1.0
    assert score("AXButton") > score("AXStaticText") == score("AXImage")
    assert score("AXStaticText") > score("AXSomethingNew") > score("AXGroup") == score("AXScrollArea")
    assert score("AXGroup") > score("AXWindow")
    # A password field is a control, whichever way the toolkit spells it.
    assert score("AXSecureTextField") == 1.0
    secure = element("AXTextField", [460, 390, 80, 30], subrole="AXSecureTextField")
    assert rank_elements([secure], GAZE, 100, BOX)[0]["score"] == 1.0


def test_a_control_just_off_the_gaze_beats_the_group_under_it():
    group = element("AXGroup", [300, 300, 400, 200])  # contains the gaze point
    button = element("AXButton", [540, 390, 80, 30], "Save")  # 40 to the right of it
    assert labels(rank_elements([group, button], GAZE, 100, BOX)) == ["Save (button)", "group"]


def test_tiny_and_huge_frames_are_dropped():
    def kept(frame):
        return bool(rank_elements([element("AXButton", frame)], GAZE, 100, BOX))

    assert kept([496, 396, 8, 8])
    assert not kept([496, 396, 7, 40])  # a separator
    assert not kept([496, 396, 40, 7])
    assert not kept([496, 396, 0, 0])
    assert kept([0, 0, 720, 720])  # exactly four times the 360 x 360 box
    assert not kept([0, 0, 721, 720])  # a whole pane
    assert not kept([0, 0, 1440, 900])


def test_without_a_box_the_size_limit_follows_sigma():
    """gazebox draws a box three times the error on a side."""
    pane = element("AXGroup", [0, 0, 620, 620])
    assert rank_elements([pane], (300, 300), 120) != []  # under four 360 x 360 boxes
    assert rank_elements([pane], (300, 300), 100) == []  # over four 300 x 300 boxes


def test_elements_without_a_usable_frame_are_dropped():
    broken = [
        {"role": "AXButton", "frame": None},
        {"role": "AXButton"},
        {"role": "AXButton", "frame": [1, 2, 3]},
        {"role": "AXButton", "frame": [0, 0, float("nan"), 40]},
        {"role": "AXButton", "frame": [0, 0, -50, 40]},
        {"role": "AXButton", "frame": "nowhere"},
    ]
    assert rank_elements(broken, GAZE, 100, BOX) == []
    assert rank_elements([], GAZE, 100, BOX) == []


def test_equal_scores_put_the_more_specific_frame_first():
    row = element("AXRow", [300, 380, 400, 40], "Row 3")
    cell = element("AXCell", [450, 380, 120, 40], "Amount")
    assert labels(rank_elements([row, cell], GAZE, 100, BOX)) == ["Amount (cell)", "Row 3 (row)"]
    assert labels(rank_elements([cell, row], GAZE, 100, BOX)) == ["Amount (cell)", "Row 3 (row)"]


def test_a_missing_or_zero_sigma_does_not_divide_by_zero():
    button = element("AXButton", [450, 480, 100, 40])
    assert rank_elements([button], GAZE, 0, BOX)[0]["score"] == pytest.approx(0.0)
    assert rank_elements([button], GAZE, None, BOX)[0]["score"] == pytest.approx(0.0)


def test_the_box_can_be_a_rect_object():
    rect = types.SimpleNamespace(x=320, y=220, w=360, h=360)
    assert rank_elements([element("AXGroup", [0, 0, 721, 720])], GAZE, 100, rect) == []
    assert rank_elements([element("AXGroup", [0, 0, 720, 720])], GAZE, 100, rect) != []


# ---- pick -----------------------------------------------------------------


def ranked_buttons(*offsets, sigma=100):
    """Buttons whose near edge is `offset` px below the gaze point, ranked."""
    buttons = [element("AXButton", [450 + 110 * i, 400 + off, 100, 30], f"B{i}") for i, off in enumerate(offsets)]
    return rank_elements(buttons, (500 + 0, 400), sigma, BOX)


def test_nothing_to_pick_from():
    assert pick([]) == (None, [])


def test_a_lone_control_under_the_gaze_wins():
    winner, shortlist = pick(rank_elements([BUTTON], BUTTON_CENTRE, 100))
    assert describe(winner) == "Export report (button)"
    assert shortlist == [winner]


def test_a_lone_control_far_from_the_gaze_does_not_win():
    """Being the only candidate is not enough: at 1.5 sigma the score is 0.32."""
    far = element("AXButton", [450, 550, 100, 30], "Far")
    winner, shortlist = pick(rank_elements([far], GAZE, 100, BOX))
    assert winner is None
    assert labels(shortlist) == ["Far (button)"]


def test_two_controls_about_as_near_give_no_winner():
    under = element("AXButton", [450, 390, 100, 30], "Save")
    beside = element("AXButton", [560, 390, 100, 30], "Delete")  # 60 px from the gaze
    winner, shortlist = pick(rank_elements([under, beside], GAZE, 100, BOX))
    assert winner is None  # naming Save here would be a guess
    assert labels(shortlist) == ["Save (button)", "Delete (button)"]


def test_the_winner_must_lead_by_the_margin():
    under = element("AXButton", [450, 390, 100, 30], "Save")
    rival = element("AXButton", [450, 520, 100, 30], "Delete")  # 120 px below: scores 0.487
    ranked = rank_elements([under, rival], GAZE, 100, BOX)
    assert ranked[0]["score"] - ranked[1]["score"] == pytest.approx(1 - math.exp(-0.72))
    assert describe(pick(ranked)[0]) == "Save (button)"  # the default margin is 0.5
    assert pick(ranked, margin=0.52)[0] is None
    assert describe(pick(ranked, margin=0.51)[0]) == "Save (button)"


def test_what_a_winner_sits_in_is_not_its_rival():
    cell = element("AXCell", [450, 380, 120, 40], "Amount")
    row = element("AXRow", [300, 380, 400, 40], "Row 3")
    group = element("AXGroup", [300, 300, 400, 200])
    text = element("AXStaticText", [455, 385, 60, 30], value="30.00")
    ranked = rank_elements([group, row, text, cell], GAZE, 100, BOX)
    winner, shortlist = pick(ranked)
    # All four contain the gaze point. They are one target at four sizes, so
    # the cell wins outright and nothing else is offered as an alternative.
    assert describe(winner) == "Amount (cell)"
    assert labels(shortlist) == ["Amount (cell)"]


def test_the_shortlist_is_three_different_things():
    toolbar = element("AXToolbar", [300, 380, 420, 50])
    buttons = [element("AXButton", [310 + 100 * i, 390, 90, 30], name) for i, name in enumerate("ABCD")]
    winner, shortlist = pick(rank_elements([toolbar, *buttons], (455, 405), 100, BOX))
    assert winner is None
    # B is under the gaze, A and C are 55 px off on either side, D is 155 px off.
    assert labels(shortlist) == ["B (button)", "A (button)", "C (button)"]
    assert all(e["role"] != "AXToolbar" for e in shortlist)


def test_a_container_alone_never_wins():
    group = element("AXGroup", [450, 380, 120, 40])
    winner, shortlist = pick(rank_elements([group], GAZE, 100, BOX))
    assert winner is None and labels(shortlist) == ["group"]


def test_the_helper_window_scene_picks_the_button_from_40_px_off():
    """The case the macOS smoke test runs for real."""
    gaze = (410.0, BUTTON["frame"][1] + BUTTON["frame"][3] + 40)
    winner, shortlist = pick(rank_elements(RECORDED_CHAIN, gaze, 120, [210, 227, 400, 400]))
    assert describe(winner) == "Export report (button)"
    assert winner["distance"] == 40
    assert winner["score"] == pytest.approx(math.exp(-0.5 * (40 / 120) ** 2))
    assert labels(shortlist) == ["Export report (button)"]  # the window around it is not an alternative


# ---- unique elements and paths ---------------------------------------------


def test_unique_elements_by_role_and_frame():
    again = dict(BUTTON, title="read a second time")
    moved = dict(BUTTON, frame=[220.0, 400.0, 380.0, 32.0])
    other_role = dict(BUTTON, role="AXGroup")
    no_frame = {"role": "AXApplication", "title": "Python", "frame": None}
    chains = [[BUTTON, WINDOW], [again, WINDOW, no_frame], [moved, other_role]]
    assert unique_elements(chains) == [BUTTON, WINDOW, moved, other_role]
    assert unique_elements([]) == []


def test_frames_a_fraction_of_a_point_apart_are_the_same_element():
    assert unique_elements([[BUTTON], [dict(BUTTON, frame=[220.2, 354.8, 380.0, 32.1])]]) == [BUTTON]


def test_unusable_frames_are_left_out_and_do_not_raise():
    odd = [dict(BUTTON, frame=frame) for frame in ([0, 0, float("nan"), 40], [0, 0, float("inf"), 40], [1, 2, 3], "x")]
    assert unique_elements([odd, [BUTTON]]) == [BUTTON]
    assert rank_elements(odd, GAZE, 100, BOX) == []
    assert element_path(odd[0], [[BUTTON], odd])[-1] == "Export report (button)"


def test_element_path_runs_from_the_window_down():
    assert element_path(BUTTON, [RECORDED_CHAIN]) == ["Probe Window - invoice.txt (window)", "Export report (button)"]


def test_element_path_leaves_out_unnamed_containers_and_keeps_the_innermost_five():
    link = element("AXLink", [10, 10, 80, 20], "Pricing")
    chain = [
        link,
        element("AXGroup", [0, 0, 100, 40]),
        element("AXGroup", [0, 0, 300, 40], "Navigation"),
        element("AXGroup", [0, 0, 900, 600]),
        element("AXWebArea", [0, 0, 900, 600], "Acme"),
        element("AXScrollArea", [0, 0, 900, 600]),
        element("AXTabGroup", [0, 0, 900, 640], "Tabs"),
        element("AXSplitGroup", [0, 0, 900, 640], "Split"),
        element("AXWindow", [0, 0, 900, 700], "Acme - Browser"),
    ]
    assert element_path(link, [[element("AXButton", [0, 0, 10, 10])], chain]) == [
        "Split (split group)",
        "Tabs (tabs)",
        "Acme (web page)",
        "Navigation (group)",
        "Pricing (link)",
    ]


def test_element_path_of_an_element_met_as_an_ancestor():
    assert element_path(WINDOW, [RECORDED_CHAIN]) == ["Probe Window - invoice.txt (window)"]
    stray = element("AXButton", [0, 0, 10, 10], "Stray")
    assert element_path(stray, [RECORDED_CHAIN]) == ["Stray (button)"]


# ---- URL and document -----------------------------------------------------


@pytest.mark.parametrize(
    "url, cleaned",
    [
        ("https://example.com/docs/page?token=abc123#top", "https://example.com/docs/page"),
        ("https://example.com", "https://example.com"),
        ("http://localhost:8080/app/#/route?x=1", "http://localhost:8080/app/"),
        ("https://user:secret@example.com/private", "https://example.com/private"),
        ("https://[::1]:8443/x?y", "https://[::1]:8443/x"),
        # A session id written into the path is as much a token as one in the query.
        ("https://shop.example.com/cart;jsessionid=1A2B3C4D5E?x=1", "https://shop.example.com/cart"),
        ("https://example.com/a;v=1/b;k=2;j=3", "https://example.com/a/b"),
        ("https://en.example.org/wiki/Foo;bar", "https://en.example.org/wiki/Foo;bar"),  # a name, and not a parameter
        ("file:///Users/me/My%20Notes/invoice.txt", "file:///Users/me/My%20Notes/invoice.txt"),
        ("  https://example.com/a b  ", "https://example.com/a b"),
        ("about:blank", None),
        ("chrome://settings/passwords", None),
        ("javascript:alert(1)", None),
        ("data:text/html;base64,AAAA", None),
        ("https:///no-host", None),
        ("https://example.com:notaport/", None),
        ("not a url", None),
        ("", None),
        (None, None),
        (42, None),
        ("https://example.com/" + "a" * 600, None),
    ],
)
def test_clean_url(url, cleaned):
    assert clean_url(url) == cleaned


def test_url_is_the_first_one_on_the_way_up():
    chain = [
        element("AXStaticText", [0, 0, 50, 20]),
        element("AXLink", [0, 0, 50, 20], url="https://example.com/next?ref=home"),
        element("AXWebArea", [0, 0, 900, 600], url="https://example.com/pricing?utm=x#plans"),
        element("AXWindow", [0, 0, 900, 700], document="https://example.com/pricing?utm=x"),
    ]
    assert chain_url(chain) == "https://example.com/next"
    assert chain_url(chain[2:]) == "https://example.com/pricing"


def test_url_falls_back_to_a_web_document_on_the_window():
    chain = [
        element("AXGroup", [0, 0, 50, 20], url="about:blank"),
        element("AXWindow", [0, 0, 900, 700], document="https://example.com/pricing?utm=x#plans"),
    ]
    assert chain_url(chain) == "https://example.com/pricing"
    assert chain_document(chain) is None


def test_document_is_the_path_of_a_file_url():
    chain = [BUTTON, dict(WINDOW, document="file:///Users/me/My%20Notes/invoice.txt")]
    assert chain_document(chain) == "/Users/me/My Notes/invoice.txt"
    assert chain_url(chain) is None
    assert chain_document([dict(WINDOW, document="file://localhost/tmp/a.txt")]) == "/tmp/a.txt"


def test_no_url_and_no_document():
    assert chain_url(RECORDED_CHAIN) is None
    assert chain_document(RECORDED_CHAIN) is None
    assert chain_url([]) is None and chain_document([]) is None
    assert chain_document([dict(WINDOW, document="Untitled")]) is None
    assert chain_document([dict(WINDOW, document=7)]) is None


# ---- nearest_lines --------------------------------------------------------


def recorded_lines():
    """The recorded OCR lines as `ocr_lines` returns them: boxes with the origin at the top left."""
    return [
        {"text": drawn.strip(), "confidence": conf, "box": [x, round(1 - y - h, 4), w, h]}
        for drawn, (_, conf, (x, y, w, h)) in zip(DRAWN, RECORDED_OCR)
    ]


def texts(lines):
    return [line["text"] for line in lines]


def test_lines_come_nearest_first():
    lines = recorded_lines()
    w, h = OCR_IMAGE
    first, second, third = (line.strip() for line in DRAWN)
    on_the_last = nearest_lines(lines, (0.1 * w, 0.66 * h), size=OCR_IMAGE)
    assert texts(on_the_last) == [third, second, first]
    on_the_first = nearest_lines(lines, (0.2 * w, 0.2 * h), size=OCR_IMAGE)
    assert texts(on_the_first) == [first, second, third]
    assert on_the_first[0] is lines[0]  # the lines themselves, boxes and all


def test_distance_is_to_the_line_not_to_its_middle():
    long_line = {"text": "a long line that starts under the gaze", "box": [0.0, 0.50, 0.9, 0.05]}
    short_line = {"text": "short", "box": [0.30, 0.35, 0.1, 0.05]}
    # The gaze is on the left end of the long line; the short line's middle is closer than the long line's.
    assert texts(nearest_lines([short_line, long_line], (0.05, 0.52))) == [long_line["text"], "short"]


def test_distances_are_measured_on_screen_not_in_fractions():
    left = {"text": "left", "box": [0.30, 0.45, 0.10, 0.10]}  # ends 0.10 of the width before the gaze
    above = {"text": "above", "box": [0.45, 0.25, 0.10, 0.10]}  # ends 0.15 of the height above it
    assert texts(nearest_lines([left, above], (0.5, 0.5))) == ["left", "above"]
    # In a crop four times as wide as it is high, "above" is the nearer one: 15 px against 40.
    assert texts(nearest_lines([left, above], (200, 50), size=(400, 100))) == ["above", "left"]


def test_lines_at_the_same_distance_keep_reading_order():
    inside_a = {"text": "first", "box": [0.1, 0.40, 0.8, 0.10]}
    inside_b = {"text": "second", "box": [0.1, 0.50, 0.8, 0.10]}
    assert texts(nearest_lines([inside_b, inside_a], (0.5, 0.5))) == ["first", "second"]


def test_at_most_twelve_lines_and_a_thousand_characters():
    lines = [{"text": f"line {i:02d}", "box": [0.1, i / 40, 0.5, 0.02]} for i in range(30)]
    near = nearest_lines(lines, (0.2, 0.0))
    assert texts(near) == [f"line {i:02d}" for i in range(12)]
    assert texts(nearest_lines(lines, (0.2, 0.0), limit=3)) == ["line 00", "line 01", "line 02"]
    assert nearest_lines(lines, (0.2, 0.0), limit=0) == []

    wide = [{"text": "x" * 400, "box": [0.1, i / 10, 0.5, 0.05]} for i in range(5)]
    capped = nearest_lines(wide, (0.2, 0.0))
    assert [len(t) for t in texts(capped)] == [400, 400, 200]
    assert sum(len(t) for t in texts(capped)) == 1000
    assert len(wide[2]["text"]) == 400  # the caller's line is not cut
    assert [len(t) for t in texts(nearest_lines(wide, (0.2, 0.0), max_chars=400))] == [400]
    assert [len(t) for t in texts(nearest_lines(wide, (0.2, 0.0), max_chars=50))] == [50]


def test_empty_lines_are_dropped_and_boxless_ones_go_last():
    lines = [
        {"text": "no box"},
        {"text": "   ", "box": [0.1, 0.1, 0.5, 0.05]},
        {"text": "", "box": [0.1, 0.1, 0.5, 0.05]},
        {"text": "far", "box": [0.1, 0.9, 0.5, 0.05]},
        {"text": "near", "box": [0.1, 0.1, 0.5, 0.05]},
    ]
    assert texts(nearest_lines(lines, (0.2, 0.1))) == ["near", "far", "no box"]
    assert nearest_lines([], (0.5, 0.5)) == []


def test_without_a_gaze_point_the_middle_of_the_crop_is_used():
    lines = [{"text": "top", "box": [0.1, 0.0, 0.5, 0.05]}, {"text": "middle", "box": [0.1, 0.48, 0.5, 0.05]}]
    assert texts(nearest_lines(lines, None)) == ["middle", "top"]


@pytest.mark.parametrize(
    "seen, meant",
    [
        ("def refund（order, amount）：", "def refund(order, amount):"),
        ("raise RefundTooLarge（order.id, amount）", "raise RefundTooLarge(order.id, amount)"),
        ("ｘ ＝ ［１，２］；", "x = [1,2];"),
        ("plain ASCII: (stays) as it is", "plain ASCII: (stays) as it is"),
        ("naïve café — déjà vu", "naïve café — déjà vu"),
        # In a line of Chinese, Japanese or Korean the full-width forms are what was written.
        ("退款金额：30.00（含税）", "退款金额：30.00（含税）"),
        ("退款金额 Refund total: 30.00", "退款金额 Refund total: 30.00"),
        ("こんにちは（テスト）", "こんにちは（テスト）"),
        ("안녕하세요（테스트）", "안녕하세요（테스트）"),
        ("", ""),
    ],
)
def test_full_width_punctuation_in_a_line_of_code_becomes_ascii(seen, meant):
    assert context.plain_punctuation(seen) == meant


# ---- assemble -------------------------------------------------------------

HELPER_WINDOW = dict(RECORDED_WINDOWS[1], bundle_id="org.python.python", id=77)


def test_assemble_the_recorded_scene():
    lines = [
        {"text": "refund amount 30.00", "box": [0.03, 0.44, 0.33, 0.05]},
        {"text": "Export report", "box": [0.42, 0.37, 0.24, 0.05]},
    ]
    record = context.assemble(
        BUTTON_CENTRE, [229, 190, 360, 360], HELPER_WINDOW, RECORDED_CHAIN, [RECORDED_CHAIN], lines, 100
    )
    assert record == {
        "gaze_point": [409, 370],
        "app": {"name": "Python", "bundle_id": "org.python.python", "pid": HELPER_PID},
        "window_title": "Probe Window - invoice.txt",
        "window_rect": [200.0, 172.0, 420.0, 268.0],
        "url": None,
        "document": None,
        "element": {
            "label": "Export report (button)",
            "role": "AXButton",
            "subrole": None,
            "title": "Export report",
            "value": None,
            "frame": [220.0, 355.0, 380.0, 32.0],
            "score": 1.0,
        },
        "element_path": ["Probe Window - invoice.txt (window)", "Export report (button)"],
        "candidates": [
            {
                "label": "Export report (button)",
                "role": "AXButton",
                "subrole": None,
                "title": "Export report",
                "value": None,
                "frame": [220.0, 355.0, 380.0, 32.0],
                "score": 1.0,
            }
        ],
        "text_lines": ["Export report", "refund amount 30.00"],
    }
    json.dumps(record)


def test_assemble_with_nothing_found():
    record = context.assemble((10.4, 20.6), None, None, [], [], [], 100)
    assert record == {
        "gaze_point": [10, 21],
        "app": None,
        "window_title": None,
        "window_rect": None,
        "url": None,
        "document": None,
        "element": None,
        "element_path": None,
        "candidates": [],
        "text_lines": [],
    }


def test_assemble_without_a_winner_lists_candidates_and_no_path():
    save = element("AXButton", [450, 390, 100, 30], "Save")
    delete = element("AXButton", [560, 390, 100, 30], "Delete")
    window = element("AXWindow", [300, 300, 400, 300], "Editor")
    chains = [[save, window], [delete, window]]
    record = context.assemble(GAZE, BOX, {"pid": 9, "app": "Editor", "title": None}, chains[0], chains, [], 100)
    assert record["element"] is None and record["element_path"] is None
    assert [c["label"] for c in record["candidates"]] == ["Save (button)", "Delete (button)"]
    assert [c["score"] for c in record["candidates"]] == [1.0, 0.835]
    assert record["app"] == {"name": "Editor", "bundle_id": None, "pid": 9}


def test_assemble_names_no_winner_when_the_lookup_did_not_see_everything():
    """A candidate that only looks alone because the search around it stopped early."""
    args = (BUTTON_CENTRE, [229, 190, 360, 360], HELPER_WINDOW, RECORDED_CHAIN, [RECORDED_CHAIN], [], 100)
    assert context.assemble(*args)["element"]["label"] == "Export report (button)"
    record = context.assemble(*args, complete=False)
    assert record["element"] is None and record["element_path"] is None
    assert [c["label"] for c in record["candidates"]] == ["Export report (button)"]  # still offered
    assert record["window_title"] == "Probe Window - invoice.txt"


def test_assemble_takes_url_and_document_from_the_chain_under_the_gaze():
    text = element("AXStaticText", [450, 390, 100, 20], value="Plans")
    page = element("AXWebArea", [0, 0, 5000, 5000], "Pricing", url="https://example.com/pricing?utm=x")
    window = element("AXWindow", [0, 0, 5000, 5000], "Pricing", document="file:///Users/me/site/pricing.html")
    other = [element("AXButton", [600, 390, 60, 20], url="https://example.com/elsewhere")]
    record = context.assemble(GAZE, BOX, None, [text, page, window], [other, [text, page, window]], [], 100)
    assert record["url"] == "https://example.com/pricing"
    assert record["document"] == "/Users/me/site/pricing.html"


def test_text_drawn_beside_a_password_field_is_still_read():
    # Text recognition reads what is drawn, and a password field draws bullets.
    # Leaving out all text near one would empty every sign-in page and hide nothing.
    secure = element("AXTextField", [450, 390, 100, 30], "Password", subrole="AXSecureTextField")
    lines = [{"text": "Sign in to Acme", "box": [0.4, 0.5, 0.2, 0.05]}]
    record = context.assemble(
        GAZE, BOX, None, [], [[element("AXButton", [450, 300, 100, 30], "Sign in")], [secure]], lines, 100
    )
    assert record["text_lines"] == ["Sign in to Acme"]


def test_a_value_that_is_only_masking_characters_marks_a_password_field():
    assert context.is_masked("\u2022" * 8) and context.is_masked("*****") and context.is_masked("\u25cf\u25cf")
    assert not context.is_masked("") and not context.is_masked(None) and not context.is_masked("pa**word")
    qt_style = {"role": "AXTextField", "subrole": None, "title": None, "value": None, "masked": True}
    assert context.is_secure(qt_style)
    assert describe(qt_style) == "password field"
    assert not context.is_secure({"role": "AXTextField", "value": "refund amount 30.00"})


def test_assemble_orders_text_by_distance_from_the_gaze_in_the_box():
    lines = [
        {"text": "top of the box", "box": [0.1, 0.0, 0.5, 0.05]},
        {"text": "bottom of the box", "box": [0.1, 0.9, 0.5, 0.05]},
    ]
    low = context.assemble((500, 560), BOX, None, [], [], lines, 100)
    high = context.assemble((500, 240), BOX, None, [], [], lines, 100)
    assert low["text_lines"] == ["bottom of the box", "top of the box"]
    assert high["text_lines"] == ["top of the box", "bottom of the box"]


# ---- stand-ins for the macOS frameworks ------------------------------------

FRAMEWORKS = ("Quartz", "AppKit", "ApplicationServices", "Vision")
NO_VALUE = -25212
ABSENT = object()  # the error value a batch read returns for an attribute the element does not have


class Element:
    """One node of a made-up accessibility tree."""

    def __init__(self, role, frame=None, *, title=ABSENT, description=ABSENT, subrole=ABSENT, value=ABSENT,
                 url=None, document=ABSENT, children=(), pid=None):  # fmt: skip
        self.role, self.frame, self.pid = role, frame, pid
        self.attributes = {
            "AXRole": role,
            "AXSubrole": subrole,
            "AXTitle": title,
            "AXDescription": description,
            "AXValue": value,
            "AXDocument": document,
            "AXURL": types.SimpleNamespace(absoluteString=lambda: url) if url else ABSENT,
            "AXPosition": ("point", types.SimpleNamespace(x=frame[0], y=frame[1])) if frame else ABSENT,
            "AXSize": ("size", types.SimpleNamespace(width=frame[2], height=frame[3])) if frame else ABSENT,
        }
        self.parent = None
        self.children = list(children)
        for child in self.children:
            child.parent = self

    def at(self, x, y):
        """The deepest element under a point, the way a hit-test answers."""
        if self.frame is not None:
            fx, fy, fw, fh = self.frame
            if not (fx <= x < fx + fw and fy <= y < fy + fh):
                return None
        for child in self.children:
            hit = child.at(x, y)
            if hit is not None:
                return hit
        return self if self.frame is not None else None

    def __repr__(self):
        return f"<{self.role} {self.attributes['AXTitle'] if self.attributes['AXTitle'] is not ABSENT else ''}>"


class FakeAX:
    """ApplicationServices, as far as context.py uses it. `log` records every message sent to an app."""

    kAXValueCGPointType = "point"
    kAXValueCGSizeType = "size"

    def __init__(self, *apps, clock=None, cost=0.0):
        self.apps = {app.pid: app for app in apps}
        self.log = []
        self.timeouts = []
        self.errors = {}  # pid -> the error every hit-test on that app returns
        self.clock, self.cost = clock, cost
        self.hold = None  # an Event a hit-test waits on, to play an app that never answers
        self.leftover = Element("AXButton", [0, 0, 50, 50], title="Not an answer")  # what an error leaves behind

    def _sent(self, what, target, detail=None):
        self.log.append((what, target, detail))
        if self.clock is not None:
            self.clock.advance(self.cost)

    def count(self, what, target=None):
        return sum(1 for w, t, _ in self.log if w == what and (target is None or t is target))

    def AXUIElementCreateApplication(self, pid):
        return self.apps.setdefault(pid, Element("AXApplication", pid=pid))

    def AXUIElementSetMessagingTimeout(self, element, seconds):
        self.timeouts.append(seconds)
        return 0

    def AXUIElementCopyElementAtPosition(self, app, x, y, out):
        assert out is None and isinstance(x, float) and isinstance(y, float)
        self._sent("hit", app, (x, y))
        if self.hold is not None:
            self.hold.wait(5)
        if app.pid in self.errors:
            return self.errors[app.pid], None
        hit = app.at(x, y)
        return (0, hit) if hit is not None else (NO_VALUE, self.leftover)

    def AXUIElementCopyMultipleAttributeValues(self, element, names, options, out):
        assert options == 0 and out is None
        self._sent("read", element, tuple(names))
        return 0, [element.attributes.get(name, ABSENT) for name in names]

    def AXUIElementCopyAttributeValue(self, element, name, out):
        assert out is None
        self._sent(name, element)
        value = element.parent if name == "AXParent" else element.attributes.get(name, ABSENT)
        return (NO_VALUE, None) if value is ABSENT or value is None else (0, value)

    def AXValueGetValue(self, value, kind, out):
        assert out is None
        if isinstance(value, tuple) and value[0] == kind:
            return True, value[1]
        return False, None


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def fake_quartz(windows, seen=None):
    """Quartz with an on-screen window list. `windows` are (pid, app, title, layer, bounds[, alpha])."""

    def info(pid, app, title, layer, bounds, alpha=1.0):
        entry = {
            "kCGWindowOwnerPID": pid,
            "kCGWindowOwnerName": app,
            "kCGWindowLayer": layer,
            "kCGWindowAlpha": alpha,
            "kCGWindowNumber": 40 + pid,
            "kCGWindowBounds": dict(zip(("X", "Y", "Width", "Height"), bounds)),
        }
        if title is not None:  # without Screen Recording the list has no titles
            entry["kCGWindowName"] = title
        return entry

    def copy_window_info(options, relative_to):
        if seen is not None:
            seen.append((options, relative_to))
        return [info(*w) for w in windows]

    return dict(
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=copy_window_info,
    )


def fake_appkit(bundles):
    class NSRunningApplication:
        @staticmethod
        def runningApplicationWithProcessIdentifier_(pid):
            if pid not in bundles:
                return None
            name, bundle_id = bundles[pid]
            return types.SimpleNamespace(localizedName=lambda: name, bundleIdentifier=lambda: bundle_id)

    return dict(NSRunningApplication=NSRunningApplication)


class FakeVision:
    """Vision's text request, answering with recorded observations."""

    def __init__(self, observations=RECORDED_OCR, answer=None, delay=0.0):
        self.requests, self.images = [], []
        vision = self

        class VNRecognizeTextRequest:
            @classmethod
            def alloc(cls):
                return cls()

            def init(self):
                self.settings, self.found = {}, None
                vision.requests.append(self)
                return self

            def setRecognitionLevel_(self, level):
                self.settings["level"] = level

            def setUsesLanguageCorrection_(self, on):
                self.settings["correction"] = on

            def setRecognitionLanguages_(self, languages):
                self.settings["languages"] = list(languages)

            def setMinimumTextHeight_(self, fraction):
                self.settings["min_height"] = fraction

            def results(self):
                return self.found

        class VNImageRequestHandler:
            @classmethod
            def alloc(cls):
                return cls()

            def initWithData_options_(self, data, options):
                assert options is None
                vision.images.append(data)
                return self

            def performRequests_error_(self, requests, error):
                assert error is None and len(requests) == 1
                time.sleep(delay)
                requests[0].found = [vision.observation(*o) for o in observations]
                return (True, None) if answer is None else answer

        self.VNRecognizeTextRequest = VNRecognizeTextRequest
        self.VNImageRequestHandler = VNImageRequestHandler

    @staticmethod
    def observation(text, confidence, box):
        x, y, w, h = box
        candidate = types.SimpleNamespace(string=lambda: text, confidence=lambda: confidence)
        return types.SimpleNamespace(
            topCandidates_=lambda n: [candidate][:n] if text is not None else [],
            boundingBox=lambda: types.SimpleNamespace(
                origin=types.SimpleNamespace(x=x, y=y), size=types.SimpleNamespace(width=w, height=h)
            ),
        )


@pytest.fixture
def mac(monkeypatch):
    """Pretend to be on macOS with none of the frameworks installed; returns a function that adds one."""
    monkeypatch.setattr(sys, "platform", "darwin")
    for name in FRAMEWORKS:
        monkeypatch.setitem(sys.modules, name, None)  # makes `import name` fail

    def install(name, module=None, **attrs):
        if module is None:
            module = types.ModuleType(name)
            for key, value in attrs.items():
                setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    return install


@pytest.fixture(autouse=True)
def no_leftover_jobs():
    """Background calls one test left behind must not count against the next."""
    yield
    with context._jobs_lock:
        leftover = [job for jobs in context._jobs.values() for job in jobs]
        for jobs in context._jobs.values():
            jobs.clear()
    for job in leftover:
        job.thread.join(5)


HELPER_FRAME = [200, 81, 420, 478]


def helper_app(pid=HELPER_PID, **window_attributes):
    """The smoke tests' helper window as an accessibility tree: a label, space, a button, more space, two fields.

    The button stands alone: the label ends 96 px above it and the fields start 206 px below it.
    """
    label = Element("AXStaticText", [220, 121, 380, 24], value="Quarterly invoice total")
    button = Element("AXButton", [220, 241, 380, 32], title="Export report", description="")
    field = Element("AXTextField", [220, 479, 380, 21], value="refund amount 30.00")
    secret = Element("AXTextField", [220, 506, 380, 21], subrole="AXSecureTextField", value="hunter2")
    window = Element(
        "AXWindow",
        HELPER_FRAME,
        title="Probe Window - invoice.txt",
        subrole="AXStandardWindow",
        children=[label, button, field, secret],
        **window_attributes,
    )
    app = Element("AXApplication", title="Python", children=[window], pid=pid)
    app.window, app.label, app.button, app.field, app.secret = window, label, button, field, secret
    return app


HELPER_SCREEN = [
    (355, "Dock", "Dock", 20, [0, 0, 1024, 768]),
    (HELPER_PID, "Python", "Probe Window - invoice.txt", 0, HELPER_FRAME),
]
ON_BUTTON = (410.0, 257.0)
BELOW_BUTTON = (410.0, 313.0)  # 40 px under the button's bottom edge, on empty window
ON_SECRET = (410.0, 516.0)


# ---- off macOS, and without the frameworks ---------------------------------


def test_off_macos_everything_is_empty_and_no_framework_is_touched(monkeypatch):
    touched = []

    class Tripwire(types.ModuleType):
        def __getattr__(self, attribute):
            touched.append(f"{self.__name__}.{attribute}")
            raise AttributeError(attribute)

    monkeypatch.setattr(sys, "platform", "linux")
    for name in FRAMEWORKS:
        monkeypatch.setitem(sys.modules, name, Tripwire(name))
    monkeypatch.setattr(context, "_start", lambda *a, **k: pytest.fail("must not start a thread"))
    assert context.window_at(409, 370) is None
    assert context.element_chain(HELPER_PID, 409, 370) == []
    assert context.candidates_near(HELPER_PID, (409, 370), 50) == []
    assert context.ocr_lines(b"\x89PNG") == []
    assert context.ocr_available() is False
    assert context.warm_up() is None
    early = []
    record = context.collect((409, 370), [229, 190, 360, 360], b"\x89PNG", early=early.append)
    assert early == []  # nothing is looked up here, so there is nothing to hand over ahead of the text
    assert record["gaze_point"] == [409, 370]
    assert [record[k] for k in ("app", "window_title", "url", "document", "element", "element_path")] == [None] * 6
    assert record["candidates"] == [] and record["text_lines"] == []
    assert record["timing_ms"] == {} and record["skipped"] == {}
    assert touched == []


def test_without_the_frameworks_everything_is_empty_and_nothing_raises(mac):
    assert context.window_at(409, 370) is None
    assert context.element_chain(HELPER_PID, 409, 370) == []
    assert context.candidates_near(HELPER_PID, (409, 370), 50) == []
    assert context.ocr_lines(b"\x89PNG") == []
    assert context.ocr_available() is False
    warming = context.warm_up()  # nothing to load, and no harm in trying
    warming.join(5)
    assert not warming.is_alive()
    record = context.collect((409, 370), [229, 190, 360, 360], b"\x89PNG")
    assert record["app"] is None and record["element"] is None and record["text_lines"] == []
    assert record["skipped"] == {"ocr": context._NO_OCR, "elements": context._NO_FRAMEWORK}
    json.dumps(record)


# ---- window_at ------------------------------------------------------------


def test_window_at_names_the_app_and_the_window(mac):
    seen = []
    mac("Quartz", **fake_quartz(HELPER_SCREEN, seen))
    mac("AppKit", **fake_appkit({HELPER_PID: ("Python", "org.python.python")}))
    window = context.window_at(409, 370)
    assert window["app"] == "Python"
    assert window["bundle_id"] == "org.python.python"
    assert window["pid"] == HELPER_PID
    assert window["title"] == "Probe Window - invoice.txt"
    assert window["bounds"] == [200.0, 81.0, 420.0, 478.0]
    assert window["id"] == 40 + HELPER_PID
    assert seen == [(1 | 16, 0)]  # on-screen windows without the desktop, front to back
    assert context.window_at(50, 50) is None  # the Dock's window does not count
    json.dumps(window)


def test_window_at_without_screen_recording_or_appkit(mac):
    """No title in the list, and no way to ask for the bundle id: the rest still comes back."""
    mac("Quartz", **fake_quartz([(HELPER_PID, "Python", None, 0, [200, 172, 420, 340])]))
    window = context.window_at(409, 370)
    assert (window["app"], window["title"], window["bundle_id"]) == ("Python", None, None)


def test_window_at_takes_the_app_name_from_appkit_when_the_list_has_none(mac):
    mac("Quartz", **fake_quartz([(HELPER_PID, None, "Untitled", 0, [0, 0, 500, 500])]))
    mac("AppKit", **fake_appkit({HELPER_PID: ("TextEdit", "com.apple.TextEdit")}))
    assert context.window_at(10, 10)["app"] == "TextEdit"


def test_window_at_skips_gazebox_itself(mac):
    mac("Quartz", **fake_quartz([(os.getpid(), "Python", "gazebox calibration", 0, [0, 0, 1024, 768]), *HELPER_SCREEN]))
    assert context.window_at(409, 370)["pid"] == HELPER_PID


def test_window_at_survives_odd_entries(mac):
    def copy_window_info(options, relative_to):
        return [
            {"kCGWindowOwnerPID": 5},  # no bounds
            {"kCGWindowBounds": {"X": 0, "Y": 0, "Width": 900, "Height": 900}},  # no owner
            {"kCGWindowOwnerPID": 6, "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 900}},
            {"kCGWindowOwnerPID": 7, "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 900, "Height": 900}},
        ]

    mac("Quartz", **dict(fake_quartz([]), CGWindowListCopyWindowInfo=copy_window_info))
    window = context.window_at(10, 10)
    assert window["pid"] == 7 and window["title"] is None and window["layer"] == 0
    mac("Quartz", **dict(fake_quartz([]), CGWindowListCopyWindowInfo=lambda *a: None))
    assert context.window_at(10, 10) is None


# ---- element_chain --------------------------------------------------------


def test_element_chain_reads_the_button_and_its_window(mac):
    app = helper_app()
    ax = mac("ApplicationServices", FakeAX(app))
    chain = context.element_chain(HELPER_PID, *ON_BUTTON)
    assert chain == [
        {
            "role": "AXButton",
            "subrole": None,
            "title": "Export report",
            "value": None,
            "frame": [220.0, 241.0, 380.0, 32.0],
        },
        {
            "role": "AXWindow",
            "subrole": "AXStandardWindow",
            "title": "Probe Window - invoice.txt",
            "value": None,
            "frame": [200.0, 81.0, 420.0, 478.0],
        },
    ]
    assert describe(chain[0]) == "Export report (button)"
    json.dumps(chain)
    # One hit-test on the app's element, then each element read once and the button asked for its parent.
    assert [(what, target) for what, target, _ in ax.log] == [
        ("hit", app),
        ("read", app.button),
        ("AXParent", app.button),
        ("read", app.window),
    ]
    assert ax.log[0][2] == ON_BUTTON
    assert ax.count("read", app) == 0  # the chain ends at the window; the app above it is not read


def test_every_message_has_a_timeout_that_is_never_zero(mac):
    ax = mac("ApplicationServices", FakeAX(helper_app()))
    context.element_chain(HELPER_PID, *ON_BUTTON)
    assert len(ax.timeouts) == len(ax.log) == 4
    assert all(context.MIN_CALL_TIMEOUT_S <= t <= context.CALL_TIMEOUT_S for t in ax.timeouts)
    ax.timeouts.clear()
    context.element_chain(HELPER_PID, *ON_BUTTON, deadline_s=0.03)
    assert ax.timeouts and all(context.MIN_CALL_TIMEOUT_S <= t <= 0.03 for t in ax.timeouts)


def test_title_falls_back_to_the_description(mac):
    icon = Element("AXButton", [10, 10, 30, 30], title="", description="Close tab")
    both = Element("AXButton", [50, 10, 30, 30], title="Save", description="Saves the file")
    window = Element("AXWindow", [0, 0, 400, 300], children=[icon, both])
    mac("ApplicationServices", FakeAX(Element("AXApplication", children=[window], pid=APP_A)))
    assert context.element_chain(APP_A, 20, 20)[0]["title"] == "Close tab"
    assert context.element_chain(APP_A, 60, 20)[0]["title"] == "Save"
    assert context.element_chain(APP_A, 200, 200)[0]["title"] is None  # the window has neither
    icon.attributes["AXTitle"] = "   "  # blank is as good as missing
    mac("ApplicationServices", FakeAX(Element("AXApplication", children=[window], pid=APP_A)))
    assert context.element_chain(APP_A, 20, 20)[0]["title"] == "Close tab"
    icon.attributes["AXDescription"] = " "
    mac("ApplicationServices", FakeAX(Element("AXApplication", children=[window], pid=APP_A)))
    assert context.element_chain(APP_A, 20, 20)[0]["title"] is None


def test_an_element_with_half_a_frame_has_none(mac):
    button = Element("AXButton", [10, 10, 30, 30], title="Save")
    window = Element("AXWindow", [0, 0, 400, 300], children=[button])
    mac("ApplicationServices", FakeAX(Element("AXApplication", children=[window], pid=APP_A)))
    assert context.element_chain(APP_A, 20, 20)[0]["frame"] == [10.0, 10.0, 30.0, 30.0]
    button.attributes["AXSize"] = ABSENT
    mac("ApplicationServices", FakeAX(Element("AXApplication", children=[window], pid=APP_A)))
    chain = context.element_chain(APP_A, 20, 20)
    assert chain[0]["frame"] is None and chain[0]["title"] == "Save"
    assert unique_elements([chain]) == [chain[1]]  # and so it cannot be a candidate


def test_values_are_read_for_text_and_fields_only(mac):
    app = helper_app()
    area = Element("AXTextArea", [220, 300, 380, 100], value="the whole document " * 500)
    check = Element("AXCheckBox", [220, 410, 100, 20], title="Remember me", value=1)
    slider = Element("AXSlider", [340, 410, 100, 20], value=0.25)
    app.window.children += [area, check, slider]
    for child in (area, check, slider):
        child.parent = app.window
    ax = mac("ApplicationServices", FakeAX(app))

    def value_at(x, y):
        return context.element_chain(HELPER_PID, x, y)[0]["value"]

    assert value_at(410, 133) == "Quarterly invoice total"
    assert value_at(410, 489) == "refund amount 30.00"
    assert value_at(230, 420) == 1 and type(value_at(230, 420)) is int
    assert value_at(350, 420) == 0.25
    assert value_at(410, 350) is None  # a text area's value is its whole text
    assert ax.count("AXValue", area) == 0
    assert ax.count("AXValue", app.button) == 0 and ax.count("AXValue", app.window) == 0


@pytest.mark.parametrize(
    "value, kept",
    [
        ("accounts.example.com/reset?token=4f9c1e77aa21&email=me%40example.com", "accounts.example.com/reset"),
        ("https://accounts.example.com/reset?token=4f9c1e77aa21", "https://accounts.example.com/reset"),
        ("https://example.com/app/#/route?x=1", "https://example.com/app/"),
        ("example.com/cart;jsessionid=1A2B?x=1", "example.com/cart"),
        ("localhost:8080/admin?key=abc", "localhost:8080/admin"),
        ("https://example.com/docs/page", "https://example.com/docs/page"),
        # Anything that is not one address stays word for word.
        ("refund amount 30.00", "refund amount 30.00"),
        ("Is example.com/x?y=1 the page?", "Is example.com/x?y=1 the page?"),
        ("What?", "What?"),
        ("x.y?z:w", "x.y?z:w"),
        ("total=a.b?c", "total=a.b?c"),
        ("#1", "#1"),
        ("", ""),
        (1, 1),
        (None, None),
    ],
)
def test_a_value_that_is_a_web_address_loses_its_query_and_nothing_else_is_touched(value, kept):
    assert context.address_without_query(value) == kept


def test_the_address_field_of_a_browser_is_stored_without_the_query_the_url_is_stored_without(mac):
    """The page's address is kept without its query, where session tokens and search terms live. A browser's
    address field is a text field like any other, and its value is that same address with the query on it."""
    full = "accounts.example.com/reset?token=4f9c1e77aa21&email=me%40example.com"
    field = Element("AXTextField", [20, 52, 900, 30], title="Address and search bar", value=full)
    bare = Element("AXTextField", [20, 100, 900, 30], value=full)  # no title: the value is its name
    mac("ApplicationServices", FakeAX(Element("AXApplication", children=[field, bare], pid=APP_A)))
    read = context.element_chain(APP_A, 30, 60)[0]
    assert read["value"] == "accounts.example.com/reset"
    named = context.element_chain(APP_A, 30, 110)[0]
    assert named["value"] == "accounts.example.com/reset" and "token" not in context.describe(named)


def test_a_long_value_is_cut(mac):
    text = Element("AXStaticText", [0, 0, 400, 300], value="x" * 5000)
    mac("ApplicationServices", FakeAX(Element("AXApplication", children=[text], pid=APP_A)))
    assert context.element_chain(APP_A, 10, 10)[0]["value"] == "x" * 200


@pytest.mark.parametrize(
    "spelling",
    [dict(role="AXTextField", subrole="AXSecureTextField"), dict(role="AXSecureTextField")],
    ids=["as AppKit and Qt report it", "as the role"],
)
def test_a_password_field_is_never_asked_for_its_value(mac, spelling):
    secret = Element(spelling["role"], [220, 482, 380, 21], subrole=spelling.get("subrole", ABSENT),
                     title="Password", value="hunter2")  # fmt: skip
    window = Element("AXWindow", [200, 172, 420, 340], children=[secret])
    ax = mac("ApplicationServices", FakeAX(Element("AXApplication", children=[window], pid=APP_A)))
    chain = context.element_chain(APP_A, 410, 492)
    assert context.is_secure(chain[0])
    assert chain[0]["value"] is None and chain[0]["title"] == "Password"
    assert describe(chain[0]) == "Password (password field)"
    assert "hunter2" not in json.dumps(chain)
    # Dropping the value after reading it would not do: the question is never put.
    assert ax.count("AXValue") == 0
    assert all("AXValue" not in (detail or ()) for _, _, detail in ax.log)


def test_url_and_document_come_with_the_chain(mac):
    text = Element("AXStaticText", [20, 120, 200, 20], value="Plans and pricing")
    page = Element(
        "AXWebArea", [0, 100, 900, 500], title="Pricing", url="https://example.com/pricing?utm=x#plans", children=[text]
    )
    window = Element(
        "AXWindow",
        [0, 0, 900, 700],
        title="Pricing",
        document="file:///Users/me/My%20Site/pricing.html",
        children=[page],
    )
    mac("ApplicationServices", FakeAX(Element("AXApplication", children=[window], pid=APP_A)))
    chain = context.element_chain(APP_A, 30, 130)
    assert [item.get("url") for item in chain] == [None, "https://example.com/pricing?utm=x#plans", None]
    assert chain[2]["document"] == "file:///Users/me/My%20Site/pricing.html"
    assert chain_url(chain) == "https://example.com/pricing"
    assert chain_document(chain) == "/Users/me/My Site/pricing.html"
    assert "url" not in chain[0] and "document" not in chain[0]


def test_a_chain_outside_any_window_ends_below_the_application(mac):
    item = Element("AXMenuItem", [20, 30, 150, 20], title="Export…")
    menu = Element("AXMenu", [20, 24, 150, 200], children=[item])
    bar_item = Element("AXMenuBarItem", [20, 0, 40, 24], title="File", children=[menu])
    bar = Element("AXMenuBar", [0, 0, 1024, 24], children=[bar_item])
    bar.at = lambda x, y: item  # the menu hangs below the bar's own frame
    ax = mac("ApplicationServices", FakeAX(Element("AXApplication", title="Notes", children=[bar], pid=APP_A)))
    chain = context.element_chain(APP_A, 30, 40)
    assert [e["role"] for e in chain] == ["AXMenuItem", "AXMenu", "AXMenuBarItem", "AXMenuBar"]
    assert ax.count("read") == 5  # the application was read, recognised, and left out


def test_a_deep_or_circular_tree_stops_at_the_depth_limit(mac):
    inner = Element("AXStaticText", [0, 0, 50, 20], value="deep")
    node = inner
    for _ in range(60):
        node = Element("AXGroup", [0, 0, 500, 500], children=[node])
    mac("ApplicationServices", FakeAX(Element("AXApplication", children=[node], pid=APP_A)))
    assert len(context.element_chain(APP_A, 10, 10)) == context.CHAIN_DEPTH

    a = Element("AXGroup", [0, 0, 100, 100])
    b = Element("AXGroup", [0, 0, 200, 200])
    a.parent, b.parent = b, a
    app = Element("AXApplication", pid=APP_B)
    app.at = lambda x, y: a
    ax = mac("ApplicationServices", FakeAX(app))
    assert len(context.element_chain(APP_B, 10, 10)) == context.CHAIN_DEPTH
    assert ax.count("read") == 2  # round and round, but each element is only read once


def test_element_chain_with_nothing_under_the_point(mac):
    ax = mac("ApplicationServices", FakeAX(helper_app()))
    assert context.element_chain(HELPER_PID, 900, 700) == []
    assert ax.count("hit") == 1 and ax.count("read") == 0


def test_element_chain_never_asks_gazebox_about_itself(mac):
    """A process that sends itself an accessibility message waits for its own answer."""
    ax = mac("ApplicationServices", FakeAX(helper_app(pid=os.getpid())))
    assert context.element_chain(os.getpid(), *ON_BUTTON) == []
    assert ax.log == []


def test_an_element_that_does_not_answer_ends_the_chain(mac):
    app = helper_app()
    ax = FakeAX(app)
    real = ax.AXUIElementCopyMultipleAttributeValues

    def window_times_out(element, names, options, out):
        if element is app.window:
            ax._sent("read", element)
            return -25204, None
        return real(element, names, options, out)

    ax.AXUIElementCopyMultipleAttributeValues = window_times_out
    mac("ApplicationServices", ax)
    assert [e["role"] for e in context.element_chain(HELPER_PID, *ON_BUTTON)] == ["AXButton"]


# ---- candidates_near ------------------------------------------------------


def test_candidates_near_finds_the_button_from_40_px_below_it(mac):
    """The gaze is on empty window; one point of the ring reaches up into the button."""
    app = helper_app()
    ax = mac("ApplicationServices", FakeAX(app))
    mac("Quartz", **fake_quartz(HELPER_SCREEN))
    candidates = context.candidates_near(HELPER_PID, BELOW_BUTTON, 60)
    assert labels(candidates) == ["Probe Window - invoice.txt (window)", "Export report (button)"]
    winner, shortlist = pick(rank_elements(candidates, BELOW_BUTTON, 120, [210, 113, 400, 400]))
    assert describe(winner) == "Export report (button)"
    assert winner["distance"] == 40
    # Nine hit-tests, but the window they all end in was read once.
    assert ax.count("hit") == 9
    assert ax.count("read", app.window) == 1 and ax.count("read", app.button) == 1
    assert ax.count("AXParent", app.button) == 1
    assert len(ax.log) == 9 + 2 + 1


def test_candidates_near_hit_tests_the_point_and_eight_points_around_it(mac):
    ax = mac("ApplicationServices", FakeAX(helper_app()))
    mac("Quartz", **fake_quartz(HELPER_SCREEN))
    context.candidates_near(HELPER_PID, BELOW_BUTTON, 60)
    asked = [detail for what, _, detail in ax.log if what == "hit"]
    assert asked[0] == BELOW_BUTTON and len(asked) == 9
    assert flat(asked) == pytest.approx(flat(ring_points(BELOW_BUTTON, 60)))


def test_candidates_come_once_each_with_their_ancestors(mac):
    save = Element("AXButton", [300, 300, 80, 30], title="Save")
    delete = Element("AXButton", [400, 300, 80, 30], title="Delete")
    toolbar = Element("AXToolbar", [280, 290, 400, 50], children=[save, delete])
    window = Element("AXWindow", [200, 200, 600, 400], title="Editor", children=[toolbar])
    ax = mac("ApplicationServices", FakeAX(Element("AXApplication", children=[window], pid=APP_A)))
    mac("Quartz", **fake_quartz([(APP_A, "Editor", "Editor", 0, [200, 200, 600, 400])]))
    candidates = context.candidates_near(APP_A, (390, 315), 30)  # between the two buttons
    assert labels(candidates) == ["toolbar", "Editor (window)", "Delete (button)", "Save (button)"]
    assert ax.count("read") == 4


def test_ring_points_on_another_apps_window_are_not_asked_of_this_app(mac):
    """Asked there, the app would answer with a button the other window covers."""
    hidden = Element("AXButton", [520, 300, 80, 30], title="Hidden")
    shown = Element("AXButton", [380, 300, 80, 30], title="Shown")
    window = Element("AXWindow", [200, 200, 600, 400], title="Behind", children=[hidden, shown])
    app = Element("AXApplication", children=[window], pid=APP_A)
    ax = mac("ApplicationServices", FakeAX(app))
    in_front = (APP_B, "Notes", "In front", 0, [500, 100, 400, 600])
    mac("Quartz", **fake_quartz([in_front, (APP_A, "Editor", "Behind", 0, [200, 200, 600, 400])]))
    candidates = context.candidates_near(APP_A, (470, 315), 60)
    assert "Hidden (button)" not in labels(candidates) and "Shown (button)" in labels(candidates)
    asked = [detail for what, _, detail in ax.log if what == "hit"]
    assert asked and all(x < 500 for x, _ in asked)
    assert len(asked) == 6  # the three points of the ring at x >= 500 belong to the window in front


def test_candidates_near_without_a_window_list_asks_the_app_everywhere(mac):
    ax = mac("ApplicationServices", FakeAX(helper_app()))  # no Quartz: the window list cannot be read
    assert "Export report (button)" in labels(context.candidates_near(HELPER_PID, BELOW_BUTTON, 60))
    assert ax.count("hit") == 9


def test_the_lookup_stops_at_its_deadline_and_keeps_what_it_has(mac, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(context, "_now", clock)
    app = helper_app()
    ax = mac("ApplicationServices", FakeAX(app, clock=clock, cost=0.06))  # an app that takes 60 ms a message
    mac("Quartz", **fake_quartz(HELPER_SCREEN))
    candidates = context.candidates_near(HELPER_PID, ON_BUTTON, 10)
    # 0.25 s buys four messages: the hit-test, the button, its parent, the window. A fifth is sent
    # just inside the deadline and then nothing more, though eight ring points are still to do.
    assert labels(candidates) == ["Export report (button)", "Probe Window - invoice.txt (window)"]
    assert len(ax.log) == 5
    # Each message was given no longer than the time that was left.
    assert ax.timeouts == pytest.approx([0.1, 0.1, 0.1, 0.07, 0.02], abs=1e-6)


def test_a_spent_budget_sends_nothing(mac, monkeypatch):
    ax = mac("ApplicationServices", FakeAX(helper_app()))
    mac("Quartz", **fake_quartz(HELPER_SCREEN))
    assert context.candidates_near(HELPER_PID, ON_BUTTON, 10, deadline_s=0) == []
    assert context.element_chain(HELPER_PID, *ON_BUTTON, deadline_s=0) == []
    assert ax.log == []


def test_without_accessibility_permission_the_lookup_stops_at_once(mac):
    ax = FakeAX(helper_app())
    ax.errors[HELPER_PID] = -25211  # kAXErrorAPIDisabled
    mac("ApplicationServices", ax)
    mac("Quartz", **fake_quartz(HELPER_SCREEN))
    assert context.candidates_near(HELPER_PID, ON_BUTTON, 10) == []
    assert len(ax.log) == 1


def test_an_app_that_times_out_twice_is_left_alone(mac):
    busy, fine = Element("AXApplication", pid=APP_A), helper_app()
    ax = FakeAX(busy, fine)
    ax.errors[APP_A] = -25204  # kAXErrorCannotComplete
    mac("ApplicationServices", ax)
    mac("Quartz", **fake_quartz([(APP_A, "Busy", "Busy", 0, [0, 0, 1024, 768])]))
    assert context.candidates_near(APP_A, (400, 300), 50) == []
    assert ax.count("hit") == 2  # not nine timeouts in a row


# ---- ocr_lines ------------------------------------------------------------


def test_ocr_lines_returns_text_with_boxes_measured_from_the_top(mac):
    vision = mac("Vision", FakeVision())
    lines = context.ocr_lines(b"\x89PNG...")
    # What was drawn, although Vision spelled the brackets and the colon full-width.
    assert lines == [
        {"text": "def refund(order, amount):", "confidence": 0.5, "box": [0.022, 0.169, 0.347, 0.085]},
        {"text": "raise RefundTooLarge(order.id, amount)", "confidence": 0.5, "box": [0.078, 0.392, 0.504, 0.1]},
        {"text": "退款金额 Refund total: 30.00", "confidence": 0.5, "box": [0.02, 0.615, 0.36, 0.1]},
    ]
    assert [line["text"] for line in lines] == [line.strip() for line in DRAWN]
    json.dumps(lines)
    assert vision.images == [b"\x89PNG..."]
    # Accurate level, no language correction (it rewrites code), and the language order that was
    # seen to read both Chinese and English on macOS 15 and 26: Chinese first.
    assert vision.requests[0].settings == {"level": 0, "correction": False, "languages": ["zh-Hans", "en-US"]}
    assert context.ocr_available() is True


def test_the_recorded_lines_come_out_as_drawn_with_the_default_language_order():
    """Chinese first is what RECORDED_OCR was read with. Its price, full-width punctuation in code, is repaired."""
    assert context.OCR_LANGUAGES == ("zh-Hans", "en-US")
    assert [context.plain_punctuation(text) for text, _, _ in RECORDED_OCR] == [line.strip() for line in DRAWN]


def test_ocr_lines_takes_other_languages(mac):
    vision = mac("Vision", FakeVision())
    context.ocr_lines(b"png", languages=("ja-JP",))
    assert vision.requests[0].settings["languages"] == ["ja-JP"]


def test_ocr_lines_can_ask_for_smaller_text(mac, monkeypatch):
    vision = mac("Vision", FakeVision())
    monkeypatch.setattr(context, "OCR_MIN_TEXT_HEIGHT", 1 / 64)
    assert len(context.ocr_lines(b"png")) == 3
    assert vision.requests[0].settings["min_height"] == 1 / 64
    # A Vision that will not take the setting still reads.
    del vision.VNRecognizeTextRequest.setMinimumTextHeight_
    assert len(context.ocr_lines(b"png")) == 3
    assert "min_height" not in vision.requests[1].settings


@pytest.mark.parametrize("answer", [True, (True, None)])
def test_ocr_lines_accepts_either_form_of_success(mac, answer):
    mac("Vision", FakeVision(answer=answer))
    assert len(context.ocr_lines(b"png")) == 3


@pytest.mark.parametrize("answer", [False, (False, "NSError: could not decode")])
def test_ocr_lines_is_empty_when_vision_fails(mac, answer):
    mac("Vision", FakeVision(answer=answer))
    assert context.ocr_lines(b"png") == []


def test_ocr_lines_skips_empty_observations(mac):
    observations = [(None, 0.0, (0, 0, 0, 0)), ("  ", 0.3, (0.1, 0.1, 0.1, 0.1)), ("kept", 1.0, (0.1, 0.5, 0.2, 0.1))]
    mac("Vision", FakeVision(observations))
    assert [line["text"] for line in context.ocr_lines(b"png")] == ["kept"]


def test_ocr_lines_with_no_image_or_a_broken_vision(mac):
    vision = mac("Vision", FakeVision())
    assert context.ocr_lines(b"") == [] and context.ocr_lines(None) == []
    assert vision.requests == []
    vision.VNImageRequestHandler = None  # any failure inside reads as "no text"
    assert context.ocr_lines(b"png") == []


def test_warm_up_runs_a_first_recognition_in_the_background(mac):
    pytest.importorskip("cv2")
    vision = mac("Vision", FakeVision(delay=0.05))
    thread = context.warm_up()
    assert isinstance(thread, threading.Thread) and thread.daemon
    thread.join(5)
    assert not thread.is_alive()
    assert len(vision.images) == 1 and vision.images[0].startswith(b"\x89PNG\r\n")


def test_the_frameworks_are_loaded_before_the_lookups_clock_starts(mac, monkeypatch):
    """Their first import can take longer than the whole deadline, which would cost the first selection its element."""
    helper_mac(mac)
    order = []
    monkeypatch.setattr(context, "_load_frameworks", lambda: order.append("load"))
    real_look = context._look
    monkeypatch.setattr(context, "_look", lambda *args, **kwargs: (order.append("look"), real_look(*args, **kwargs)))
    context.collect(BELOW_BUTTON, CROP, None, error_px=120)
    assert order == ["load", "look"]


def test_loading_the_frameworks_imports_them_and_shrugs_off_a_missing_one(mac, monkeypatch):
    imported = []
    real_import = __import__

    def spy(name, *args, **kwargs):
        imported.append(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", spy)
    mac("Quartz")  # AppKit and ApplicationServices stay missing
    context._load_frameworks()
    assert [name for name in imported if name in FRAMEWORKS] == ["Quartz", "AppKit", "ApplicationServices"]


def test_the_warm_up_image_is_a_small_png_with_something_on_it():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    image = cv2.imdecode(np.frombuffer(context._warm_up_png(), np.uint8), cv2.IMREAD_GRAYSCALE)
    assert image.shape == (64, 256)
    assert image.max() == 255 and (image < 128).sum() > 200  # dark strokes on white


# ---- collect --------------------------------------------------------------

CROP = [210, 113, 400, 400]  # the box around BELOW_BUTTON
# Lines as Vision would return them for that crop, bottom-left origin: the button's caption
# is 56 px above the gaze point, the field's text 170 px below it.
CROP_OCR = [
    ("refund amount 30.00", 1.0, (0.03, 0.035, 0.33, 0.04)),
    ("Export report", 1.0, (0.42, 0.62, 0.22, 0.04)),
    ("Probe Window - invoice.txt", 1.0, (0.30, 0.81, 0.42, 0.04)),
]


def helper_mac(mac, vision=None, **window_attributes):
    app = helper_app(**window_attributes)
    ax = mac("ApplicationServices", FakeAX(app))
    mac("Quartz", **fake_quartz(HELPER_SCREEN))
    mac("AppKit", **fake_appkit({HELPER_PID: ("Python", "org.python.python")}))
    if vision is not False:
        mac("Vision", vision or FakeVision(CROP_OCR))
    return app, ax


def test_collect_puts_the_whole_record_together(mac):
    app, ax = helper_mac(mac, document="file:///Users/me/Documents/invoice.txt")
    record = context.collect(BELOW_BUTTON, CROP, b"\x89PNG", error_px=120)
    timing = record.pop("timing_ms")
    assert record == {
        "gaze_point": [410, 313],
        "app": {"name": "Python", "bundle_id": "org.python.python", "pid": HELPER_PID},
        "window_title": "Probe Window - invoice.txt",
        "window_rect": [200.0, 81.0, 420.0, 478.0],
        "url": None,
        "document": "/Users/me/Documents/invoice.txt",
        "element": {
            "label": "Export report (button)",
            "role": "AXButton",
            "subrole": None,
            "title": "Export report",
            "value": None,
            "frame": [220.0, 241.0, 380.0, 32.0],
            "score": 0.946,
        },
        "element_path": ["Probe Window - invoice.txt (window)", "Export report (button)"],
        "candidates": [
            {
                "label": "Export report (button)",
                "role": "AXButton",
                "subrole": None,
                "title": "Export report",
                "value": None,
                "frame": [220.0, 241.0, 380.0, 32.0],
                "score": 0.946,
            }
        ],
        "text_lines": ["Export report", "Probe Window - invoice.txt", "refund amount 30.00"],
        "skipped": {},
    }
    assert set(timing) == {"elements", "ocr"} and all(isinstance(ms, int) and ms >= 0 for ms in timing.values())
    json.dumps(record)
    # The gaze point and three rings around it: half the calibration error out, then on to where
    # another control would stop being a rival.
    asked = [detail for what, _, detail in ax.log if what == "hit"]
    assert len(asked) == 25
    assert flat(asked) == pytest.approx(flat(context.look_points(BELOW_BUTTON, 120)))


def test_collect_takes_a_rect_object_and_sizes_the_ring_from_the_box_without_an_error(mac):
    app, ax = helper_mac(mac)
    rect = types.SimpleNamespace(x=230, y=133, w=360, h=360)
    record = context.collect(BELOW_BUTTON, rect, None)
    assert record["element"]["label"] == "Export report (button)"
    asked = [detail for what, _, detail in ax.log if what == "hit"]
    # The box is three errors wide.
    assert flat(asked) == pytest.approx(flat(context.look_points(BELOW_BUTTON, 360 / 3)))


def test_collect_without_an_image_does_no_text_recognition(mac):
    vision = FakeVision(CROP_OCR)
    helper_mac(mac, vision)
    record = context.collect(BELOW_BUTTON, CROP, None, error_px=120)
    assert record["text_lines"] == [] and record["skipped"] == {} and "ocr" not in record["timing_ms"]
    assert vision.requests == []


def test_collect_without_vision_says_that_the_text_was_not_read_and_not_how_to_get_it(mac):
    helper_mac(mac, vision=False)
    record = context.collect(BELOW_BUTTON, CROP, b"\x89PNG", error_px=120)
    assert record["text_lines"] == []
    assert record["skipped"] == {"ocr": "Text recognition is not installed."}
    assert record["skipped"]["ocr"] == context._NO_OCR
    assert record["element"]["label"] == "Export report (button)"


def test_a_reason_says_what_is_missing_and_leaves_what_to_do_about_it_to_the_terminal():
    """A record goes, reasons and all, to whatever agent asks for the selection. A command to run there, with
    the path of this Python in it, or a switch to flip in System Settings, is advice for the person at the
    terminal: an agent with a shell may act on it. Start-up prints that advice (app.controls_blocked,
    app.text_blocked)."""
    reasons = [
        value for name, value in vars(context).items() if name.startswith("_NO_") or name in ("_OUT_OF_TIME", "_LOOKUP_FAILED")
    ]
    assert {context._NO_OCR, context._NO_PERMISSION, context._NO_FRAMEWORK} <= set(reasons) and len(reasons) >= 6
    command = context.ocr_install_command()
    for reason in reasons:
        assert isinstance(reason, str) and reason.endswith(".")
        for advice in (command, sys.executable, "pip", "Run", "run ", "System Settings", "Reinstall", "turn it on"):
            assert advice not in reason, reason


def test_the_command_for_text_recognition_names_this_python_and_the_package(monkeypatch):
    """Not `pip install 'gazebox[ocr]'`: an install made from a clone before the extra existed does not know
    it, pip then installs nothing, and the `pip` on the path may belong to another Python altogether."""
    monkeypatch.setattr(context.sys, "executable", "/Users/me/gazebox/.venv/bin/python")
    monkeypatch.setattr(context, "_has_pip", lambda: True)
    assert context.ocr_install_command() == "/Users/me/gazebox/.venv/bin/python -m pip install pyobjc-framework-Vision"
    # The package is the one the `ocr` extra names.
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert f'ocr = ["{context.OCR_PACKAGE}; ' in pyproject
    # A path with a space in it is still one argument when the line is pasted into a shell.
    monkeypatch.setattr(context.sys, "executable", "/Users/me/My Code/gazebox/.venv/bin/python")
    assert context.ocr_install_command().startswith("'/Users/me/My Code/gazebox/.venv/bin/python' -m pip install ")


def test_an_environment_without_pip_gets_the_command_that_works_there(monkeypatch):
    """uv makes environments with no pip in them, where `python -m pip` only says "No module named pip"."""
    monkeypatch.setattr(context.sys, "executable", "/Users/me/gazebox/.venv/bin/python")
    monkeypatch.setattr(context, "_has_pip", lambda: False)
    assert context.ocr_install_command() == (
        "uv pip install --python /Users/me/gazebox/.venv/bin/python pyobjc-framework-Vision"
    )


def test_whether_pip_is_there_is_asked_of_this_python(monkeypatch):
    asked = []
    monkeypatch.setattr(context.importlib.util, "find_spec", lambda name: asked.append(name) or object())
    assert context._has_pip() is True and asked == ["pip"]
    monkeypatch.setattr(context.importlib.util, "find_spec", lambda name: None)
    assert context._has_pip() is False

    def broken(name):
        raise ValueError("pip.__spec__ is None")

    monkeypatch.setattr(context.importlib.util, "find_spec", broken)
    assert context._has_pip() is True  # when that cannot be told, the usual command is the better guess


def test_collect_without_accessibility_still_names_the_window_and_reads_the_text(mac):
    app, ax = helper_mac(mac)
    ax.errors[HELPER_PID] = -25211
    record = context.collect(BELOW_BUTTON, CROP, b"\x89PNG", error_px=120)
    assert record["app"]["name"] == "Python" and record["window_title"] == "Probe Window - invoice.txt"
    assert record["element"] is None and record["candidates"] == []
    assert record["text_lines"][0] == "Export report"
    assert record["skipped"] == {"elements": context._NO_PERMISSION} == {"elements": "Accessibility is off."}


def trusting(ax, trusted):
    """Give the stand-in the call that says, without a prompt, whether macOS lets this process ask. Returns what
    it was asked with."""
    asked = []
    ax.kAXTrustedCheckOptionPrompt = "AXTrustedCheckOptionPrompt"
    ax.AXIsProcessTrustedWithOptions = lambda options: asked.append(dict(options)) or trusted
    return asked


def test_with_accessibility_off_no_message_is_sent_to_any_app(mac):
    """What macOS does with an accessibility message from a process it does not trust has only been read
    about, never seen. So the permission is asked for first, with the call that never prompts, and when the
    answer is no nothing is sent at all."""
    app, ax = helper_mac(mac)
    asked = trusting(ax, False)
    record = context.collect(BELOW_BUTTON, CROP, b"\x89PNG", error_px=120)
    assert asked == [{"AXTrustedCheckOptionPrompt": False}]  # once for the whole lookup, and told not to prompt
    assert ax.log == [] and ax.timeouts == []
    assert record["skipped"] == {"elements": context._NO_PERMISSION}
    assert record["element"] is None and record["candidates"] == []
    # What needs no accessibility is all there.
    assert record["app"]["name"] == "Python" and record["window_title"] == "Probe Window - invoice.txt"
    assert record["text_lines"][0] == "Export report"
    assert context.element_chain(HELPER_PID, *ON_BUTTON) == [] and ax.log == []
    assert context.candidates_near(HELPER_PID, BELOW_BUTTON, 60) == [] and ax.log == []


def test_with_accessibility_on_the_lookup_goes_ahead(mac):
    app, ax = helper_mac(mac)
    asked = trusting(ax, True)
    record = context.collect(BELOW_BUTTON, CROP, None, error_px=120)
    assert len(asked) == 1 and ax.count("hit") == 25
    assert record["element"]["label"] == "Export report (button)" and record["skipped"] == {}


def test_a_permission_that_cannot_be_read_does_not_stop_the_lookup(mac, monkeypatch):
    from gazebox import permissions

    def broken():
        raise RuntimeError("tccd is not answering")

    app, ax = helper_mac(mac)
    monkeypatch.setattr(permissions, "accessibility", broken)
    record = context.collect(BELOW_BUTTON, CROP, None, error_px=120)
    assert record["element"]["label"] == "Export report (button)"


def test_collect_on_the_desktop(mac):
    helper_mac(mac)
    record = context.collect((900, 600), [720, 420, 300, 300], None, error_px=100)
    assert record["app"] is None and record["window_title"] is None and record["candidates"] == []
    assert record["skipped"] == {}  # nothing there to ask is not a lookup cut short


def test_collect_asks_each_point_of_the_app_whose_window_is_on_top_there(mac):
    left = Element("AXButton", [440, 300, 50, 30], title="Left app's button")
    left_hidden = Element("AXButton", [510, 300, 50, 30], title="Hidden under the right window")
    left_window = Element(
        "AXWindow", [0, 0, 800, 600], title="L", document="file:///docs/left.txt", children=[left, left_hidden]
    )
    left_app = Element("AXApplication", pid=APP_A, children=[left_window])
    right = Element("AXButton", [510, 300, 50, 30], title="Right app's button")
    right_window = Element(
        "AXWindow", [500, 0, 500, 600], title="R", document="file:///docs/right.txt", children=[right]
    )
    right_app = Element("AXApplication", pid=APP_B, children=[right_window])
    ax = mac("ApplicationServices", FakeAX(left_app, right_app))
    mac(
        "Quartz",
        **fake_quartz([(APP_B, "Right", "R", 0, [500, 0, 500, 600]), (APP_A, "Left", "L", 0, [0, 0, 800, 600])]),
    )
    record = context.collect((495, 315), [315, 135, 360, 360], None, error_px=60)
    assert record["app"]["name"] == "Left"
    assert record["document"] == "/docs/left.txt"  # of the window the gaze point is on
    assert [c["label"] for c in record["candidates"]] == ["Left app's button (button)", "Right app's button (button)"]
    assert record["element"] is None  # two buttons, one on either side of the gaze
    for what, target, detail in ax.log:
        if what == "hit":
            assert target is (right_app if detail[0] >= 500 else left_app)


def two_buttons(mac, gap):
    """Delete and Save side by side, `gap` px between them, in an otherwise empty window."""
    delete = Element("AXButton", [300, 300, 120, 32], title="Delete")
    save = Element("AXButton", [420 + gap, 300, 120, 32], title="Save")
    window = Element("AXWindow", [100, 100, 900, 500], title="Editor", children=[delete, save])
    ax = mac("ApplicationServices", FakeAX(Element("AXApplication", children=[window], pid=APP_A)))
    mac("Quartz", **fake_quartz([(APP_A, "Editor", "Editor", 0, [100, 100, 900, 500])]))
    return ax


ON_DELETE = (360.0, 316.0)


@pytest.mark.parametrize("gap", [10, 40, 70])
def test_a_neighbour_beyond_the_first_ring_keeps_a_control_from_winning(mac, gap):
    """The calibration is 120 px off and Save starts 70 to 130 px from the gaze: Delete is a guess.

    The ring at half the error passes through the gap between the two, so only the rings further out see Save.
    """
    two_buttons(mac, gap)
    record = context.collect(ON_DELETE, [160, 116, 400, 400], None, error_px=120)
    assert [c["label"] for c in record["candidates"]] == ["Delete (button)", "Save (button)"]
    assert record["candidates"][1]["score"] > 0.5
    assert record["element"] is None and record["element_path"] is None
    assert record["skipped"] == {}


def test_a_neighbour_too_far_off_to_be_a_rival_leaves_the_winner_alone(mac):
    two_buttons(mac, 140)  # Save starts 200 px from the gaze, 1.7 times the error
    record = context.collect(ON_DELETE, [160, 116, 400, 400], None, error_px=120)
    assert record["element"]["label"] == "Delete (button)"
    assert record["skipped"] == {}


def test_with_a_fine_calibration_the_same_neighbour_is_no_rival(mac):
    ax = two_buttons(mac, 10)
    record = context.collect(ON_DELETE, [300, 256, 120, 120], None, error_px=12)
    assert record["element"]["label"] == "Delete (button)"
    asked = [detail for what, _, detail in ax.log if what == "hit"]
    assert max(x for x, _ in asked) < 420  # and nobody looked as far as Save


# ---- collect: a lookup that is cut short ------------------------------------


def test_a_lookup_that_runs_out_of_time_says_so_and_names_no_winner(mac, monkeypatch):
    """The button is found and most of the points around the gaze are still to ask: it only looks alone."""
    clock = Clock()
    monkeypatch.setattr(context, "_now", clock)
    ax = mac("ApplicationServices", FakeAX(helper_app(), clock=clock, cost=0.03))  # an app that takes 30 ms a message
    mac("Quartz", **fake_quartz(HELPER_SCREEN))
    record = context.collect(BELOW_BUTTON, CROP, None, error_px=120)
    assert len(ax.log) == 9 and ax.count("hit") == 7  # what 0.25 s buys, of 25 points to ask
    assert record["skipped"] == {"elements": context._OUT_OF_TIME}
    assert record["element"] is None and record["element_path"] is None
    assert [c["label"] for c in record["candidates"]] == ["Export report (button)"]  # what was found is kept
    assert record["window_title"] == "Probe Window - invoice.txt"


def test_a_deadline_of_nothing_asks_nothing_and_says_so(mac, monkeypatch):
    app, ax = helper_mac(mac)
    monkeypatch.setattr(context, "_GRACE_S", 1.0)  # the lookup ends at once; a busy machine may be slow to start it
    record = context.collect(ON_BUTTON, [210, 57, 400, 400], None, 0, error_px=120)
    assert ax.log == []
    assert record["skipped"] == {"elements": context._OUT_OF_TIME}
    assert record["element"] is None and record["candidates"] == []
    assert record["window_title"] == "Probe Window - invoice.txt"  # the window list needs no messages


def test_an_app_that_does_not_answer_is_given_as_the_reason(mac):
    app, ax = helper_mac(mac)
    ax.errors[HELPER_PID] = -25204  # kAXErrorCannotComplete: every hit-test times out
    record = context.collect(BELOW_BUTTON, CROP, None, error_px=120)
    assert ax.count("hit") == 2  # asked twice, then left alone
    assert record["skipped"] == {"elements": context._NO_ANSWER}
    assert record["element"] is None and record["candidates"] == []
    assert record["window_title"] == "Probe Window - invoice.txt"


def test_one_point_without_an_answer_is_enough_to_name_no_winner(mac):
    """The first message to an app is the slow one. When it times out, the point not seen is the gaze point itself."""
    app, ax = helper_mac(mac)
    answer, asked = ax.AXUIElementCopyElementAtPosition, []

    def first_one_times_out(target, x, y, out):
        asked.append((x, y))
        return (-25204, None) if len(asked) == 1 else answer(target, x, y, out)

    ax.AXUIElementCopyElementAtPosition = first_one_times_out
    record = context.collect(ON_BUTTON, [210, 57, 400, 400], None, error_px=120)
    assert len(asked) == 25  # one timeout does not end the lookup
    assert record["skipped"] == {"elements": context._NO_ANSWER}
    assert record["element"] is None
    assert [c["label"] for c in record["candidates"]] == ["Export report (button)"]


def test_an_element_that_does_not_answer_is_a_reason_too(mac):
    app, ax = helper_mac(mac)
    read = ax.AXUIElementCopyMultipleAttributeValues

    def window_times_out(target, names, options, out):
        if target is app.window:
            ax._sent("read", target)
            return -25204, None
        return read(target, names, options, out)

    ax.AXUIElementCopyMultipleAttributeValues = window_times_out
    record = context.collect(BELOW_BUTTON, CROP, None, error_px=120)
    assert record["skipped"] == {"elements": context._NO_ANSWER}
    assert record["element"] is None
    assert [c["label"] for c in record["candidates"]] == ["Export report (button)"]


def test_a_lookup_that_breaks_part_way_says_so(mac):
    app, ax = helper_mac(mac)
    answer = ax.AXUIElementCopyElementAtPosition

    def breaks_after_the_first_ring(target, x, y, out):
        if math.hypot(x - BELOW_BUTTON[0], y - BELOW_BUTTON[1]) > 61:
            raise RuntimeError("the connection to the app went away")
        return answer(target, x, y, out)

    ax.AXUIElementCopyElementAtPosition = breaks_after_the_first_ring
    record = context.collect(BELOW_BUTTON, CROP, None, error_px=120)
    assert record["skipped"] == {"elements": context._LOOKUP_FAILED}
    assert record["element"] is None
    assert [c["label"] for c in record["candidates"]] == ["Export report (button)"]


def test_no_winner_is_named_from_what_a_stuck_lookup_left_behind(mac):
    """The call that hangs is a late one: the button is already found when collect stops waiting."""
    app, ax = helper_mac(mac)
    answer, asked, hold = ax.AXUIElementCopyElementAtPosition, [], threading.Event()

    def ninth_one_hangs(target, x, y, out):
        asked.append((x, y))
        if len(asked) == 9:
            hold.wait(5)
        return answer(target, x, y, out)

    ax.AXUIElementCopyElementAtPosition = ninth_one_hangs
    try:
        record = context.collect(BELOW_BUTTON, CROP, None, 0.3, error_px=120)
        assert record["skipped"] == {"elements": "Timed out."}
        assert record["element"] is None and record["element_path"] is None
        assert [c["label"] for c in record["candidates"]] == ["Export report (button)"]
    finally:
        hold.set()


def test_collect_never_reads_the_value_of_a_password_field(mac):
    vision = FakeVision([("Password", 1.0, (0.4, 0.5, 0.2, 0.05))])
    app, ax = helper_mac(mac, vision)
    record = context.collect(ON_SECRET, [210, 316, 400, 400], b"\x89PNG", error_px=8)
    assert record["element"]["label"] == "password field"
    assert record["element"]["value"] is None
    assert record["text_lines"] == ["Password"]  # what is drawn is read as anywhere else
    assert record["skipped"] == {}
    assert "hunter2" not in json.dumps(record)
    assert ax.count("AXValue", app.secret) == 0


def test_collect_does_not_wait_for_slow_text_recognition(mac):
    helper_mac(mac, FakeVision(CROP_OCR, delay=1.5))
    start = time.monotonic()
    record = context.collect(BELOW_BUTTON, CROP, b"\x89PNG", error_px=120, ocr_deadline_s=0.1)
    assert time.monotonic() - start < 1.0
    assert record["text_lines"] == [] and record["skipped"] == {"ocr": "Timed out."}
    assert record["element"]["label"] == "Export report (button)"  # the rest is unaffected


def test_text_recognition_gets_its_own_longer_deadline(mac):
    """Slower than the whole accessibility deadline, and still read."""
    helper_mac(mac, FakeVision(CROP_OCR, delay=0.4))
    record = context.collect(BELOW_BUTTON, CROP, b"\x89PNG", error_px=120)
    assert context.DEADLINE_S < 0.4 < context.OCR_DEADLINE_S
    assert record["text_lines"][0] == "Export report" and record["timing_ms"]["ocr"] >= 400


def test_collect_hands_over_what_the_lookup_found_while_the_text_is_still_being_read(mac):
    """The control is known in a few hundredths of a second and the text in a few tenths, or in two seconds
    the first time. Whoever acts on the control (the app moves its marker and the clipboard onto it) must
    not be kept waiting for the text."""
    helper_mac(mac, FakeVision(CROP_OCR, delay=0.6), document="file:///Users/me/Documents/invoice.txt")
    early = []
    start = time.monotonic()
    record = context.collect(
        BELOW_BUTTON, CROP, b"\x89PNG", error_px=120, early=lambda seen: early.append((time.monotonic() - start, seen))
    )
    ((at, seen),) = early  # once
    assert at < 0.4 <= time.monotonic() - start
    assert seen["element"]["label"] == "Export report (button)"
    assert seen["text_lines"] == [] and set(seen["timing_ms"]) == {"elements"} and seen["skipped"] == {}
    json.dumps(seen)
    # The record returned at the end is the same one with the text in it.
    assert record["text_lines"] == ["Export report", "Probe Window - invoice.txt", "refund amount 30.00"]
    assert set(record["timing_ms"]) == {"elements", "ocr"}
    rest = [key for key in record if key not in ("text_lines", "timing_ms")]
    assert {key: seen[key] for key in rest} == {key: record[key] for key in rest} and set(seen) == set(record)


def test_what_is_handed_over_early_says_why_a_part_is_missing(mac):
    app, ax = helper_mac(mac, vision=False)
    ax.errors[HELPER_PID] = -25211
    early = []
    record = context.collect(BELOW_BUTTON, CROP, b"\x89PNG", error_px=120, early=early.append)
    (seen,) = early
    assert seen["skipped"] == {"ocr": context._NO_OCR, "elements": context._NO_PERMISSION} == record["skipped"]
    assert seen["window_title"] == "Probe Window - invoice.txt" and seen["element"] is None


def test_a_listener_that_raises_costs_collect_nothing(mac):
    helper_mac(mac)

    def broken(seen):
        raise RuntimeError("the app has gone")

    record = context.collect(BELOW_BUTTON, CROP, b"\x89PNG", error_px=120, early=broken)
    assert record["element"]["label"] == "Export report (button)" and record["text_lines"][0] == "Export report"
    assert record["skipped"] == {}


def test_collect_returns_on_time_when_an_app_never_answers(mac):
    app, ax = helper_mac(mac)
    ax.hold = threading.Event()  # every hit-test now hangs, as a call into a frozen app can
    try:
        start = time.monotonic()
        record = context.collect(BELOW_BUTTON, CROP, b"\x89PNG", 0.1, error_px=120)
        assert time.monotonic() - start < 2.0  # the stand-in would hold the call for 5 s
        assert record["skipped"] == {"elements": "Timed out."}
        assert record["element"] is None and record["candidates"] == []
        # What was known before the call hung is kept, and the text still arrives.
        assert record["app"]["name"] == "Python" and record["window_title"] == "Probe Window - invoice.txt"
        assert record["text_lines"][0] == "Export report"

        # The next selection does not start a second lookup beside the stuck one.
        start = time.monotonic()
        again = context.collect(BELOW_BUTTON, CROP, None, 0.1, error_px=120)
        assert time.monotonic() - start < 2.0
        assert again["skipped"] == {"elements": "An earlier lookup has not returned."}
        assert again["window_title"] == "Probe Window - invoice.txt"
        assert ax.count("hit") == 1
    finally:
        ax.hold.set()


def test_collect_survives_frameworks_that_raise(mac):
    def broken(*args):
        raise RuntimeError("the window server went away")

    mac("Quartz", **dict(fake_quartz([]), CGWindowListCopyWindowInfo=broken))
    ax = FakeAX(helper_app())
    ax.AXUIElementCopyElementAtPosition = broken
    mac("ApplicationServices", ax)
    vision = FakeVision()
    vision.VNRecognizeTextRequest = None
    mac("Vision", vision)
    record = context.collect(BELOW_BUTTON, CROP, b"\x89PNG", error_px=120)
    assert record["app"] is None and record["element"] is None and record["text_lines"] == []
    assert context.window_at(*BELOW_BUTTON) is None
    assert context.element_chain(HELPER_PID, *BELOW_BUTTON) == []
    assert context.candidates_near(HELPER_PID, BELOW_BUTTON, 60) == []
