"""One selection through the whole app, on a real Mac: key, overlay, screen capture, reading the screen, marker.

Skipped everywhere else (see mac_gui.py). The scenario `app_selection` runs
the real GazeboxApp once and the tests below look at what it reported. Only
the camera is replaced: a tracker reports a steady gaze 40 px under the
helper window's "Export report" button, and a calibration made for the
purpose maps it there to the pixel. tests/test_macos_scenarios.py runs the
same scenario on Linux as far as it goes.
"""

import json
from pathlib import Path

import pytest
from gui_scenarios import BOX_PX, ERROR_PX, OFF_PX
from mac_gui import requires_mac_gui, run_scenario

from gazebox import config
from gazebox.selection import Rect, marker_rect

pytestmark = requires_mac_gui

_reports: dict = {}


def report(name: str) -> dict:
    """What the scenario reported. It runs once; if it fails, every test that needs it fails the same way."""
    if name not in _reports:
        try:
            _reports[name] = run_scenario(name, timeout=150)
        except (Exception, pytest.fail.Exception) as outcome:
            _reports[name] = outcome
    if isinstance(_reports[name], BaseException):
        raise _reports[name]
    return _reports[name]


def explain(result) -> str:
    return json.dumps(result, indent=1, default=str, ensure_ascii=False)


def contains(outer, inner, slack: float = 0.0) -> bool:
    return (
        outer[0] - slack <= inner[0]
        and outer[1] - slack <= inner[1]
        and inner[0] + inner[2] <= outer[0] + outer[2] + slack
        and inner[1] + inner[3] <= outer[1] + outer[3] + slack
    )


def test_the_scenario_ran_to_its_end_on_a_mac_that_lets_it():
    run = report("app_selection")
    assert "failed" not in run, explain(run)
    assert run["accessibility"] == "granted" and run["screen_recording"] == "granted", explain(run)
    assert run["listener"] == {"active": "pynput", "problem": None}, explain(run)
    assert run["post"] == "posted" and run["tap"] == "posted", explain(run)
    assert [step[0] for step in run["steps"]] == ["start", "warm_up", "hold", "reading", "marked", "tapped"], explain(run)
    assert run["warm_up"]["finished"] is True, explain(run)
    assert run["box_wh"] == [BOX_PX, BOX_PX], explain(run)  # the box the context scenario's window was laid out for


def test_holding_the_key_puts_a_box_on_the_gaze_and_letting_go_saves_it():
    run = report("app_selection")
    assert run["heard"] == ["select_start", "select_end", "dismiss"], explain(run)
    saved, button, gaze = run.get("saved_at_release"), run["widgets"]["button"], run["gaze"]
    assert saved is not None, explain(run)
    assert saved["kind"] == "region" and saved["rect"] == run["box_while_held"], explain(run)  # the box that was up
    x, y, w, h = saved["rect"]
    assert abs(x + w / 2 - gaze[0]) <= 1 and abs(y + h / 2 - gaze[1]) <= 1, explain(run)
    assert gaze[1] == button[1] + button[3] + OFF_PX
    assert contains(saved["rect"], button), explain(run)
    assert abs(saved["gaze"][0] - gaze[0]) <= 1 and abs(saved["gaze"][1] - gaze[1]) <= 1, explain(run)
    assert saved["calibration_error_px"] == ERROR_PX
    # At that moment nothing had been read yet, and the record said so.
    assert saved["enrichment"] == {"status": "pending"} and "window_title" not in saved, explain(saved)


def test_the_record_names_the_window_and_then_the_button():
    run = report("app_selection")
    record, saved, button = run["record"], run["saved_at_release"], run["widgets"]["button"]
    assert record is not None and record["id"] == saved["id"], explain(run)
    assert record["enrichment"]["status"] == "done", explain(record)
    assert "elements" not in record["enrichment"].get("left_out", {}), explain(record)  # the lookup saw all it set out to
    assert record["app"] is not None and record["app"]["pid"] == run["helper_pid"], explain(record)
    assert record["window_title"] == "Probe Window - invoice.txt", explain(record)
    assert record["document"] is not None and record["document"].endswith("/invoice.txt"), explain(record)
    assert record["element"] is not None and record["element"]["label"] == "Export report (button)", explain(record)
    assert record["element_path"][-1] == "Export report (button)", explain(record)
    assert record["candidates"][0]["label"] == "Export report (button)", explain(record)
    # The button was the one clear control, so the selection became it. The box is kept as the wider region.
    assert record["kind"] == "element" and record["label"] == "Export report (button)", explain(record)
    assert record["rect"] == [pytest.approx(value, abs=1.5) for value in button], explain(record)
    assert record["region_rect"] == saved["rect"] and record["region_image"] == saved["image"], explain(record)
    assert contains(record["region_rect"], record["rect"]), explain(record)
    if run["ocr_available"]:
        read = ["".join(line.split()).lower() for line in record["text_lines"]]
        assert any("exportreport" in line for line in read), explain(record)
    print("first contact with the helper took", run["first_contact"].get("ms"), "ms; the reading took", run["read_s"], "s")
    print("timing reported by collect:", record.get("enrichment_ms"), "left out:", record["enrichment"].get("left_out"))


def test_the_marker_is_on_the_button_and_a_tap_takes_it_away():
    run = report("app_selection")
    record, marked, cleared = run["record"], run["marked"], run["cleared"]
    assert "failed" not in marked and "failed" not in cleared, explain(run)
    # The app's own account: the marker frames the control and its tag would name it.
    screen_w, screen_h = run["screen"]
    assert marked["pin"] == marker_rect(Rect(*record["rect"]), screen_w, screen_h).as_list(), explain(run)
    assert marked["pin_label"] == "Export report", explain(run)
    assert config.marker_tag(marked["pin_label"]) == "gazebox: this = Export report"
    # The screen's account: the marker's colour is there, a frame and a tag's worth of it, and gone after the tap.
    assert marked["marker_pixels"] >= 500, explain(run)
    assert cleared["pin"] is None and cleared["marker_pixels"] <= marked["marker_pixels"] // 50, explain(run)


def test_the_saved_crops_are_what_the_rects_and_the_screen_scale_imply_and_not_blank():
    run = report("app_selection")
    record, crops, scale = run["record"], run["crops"], run["marked"]["scale"]
    assert "failed" not in crops, explain(run)

    def size(rect) -> list:
        x, y, w, h = rect
        return [round((x + w) * scale) - round(x * scale), round((y + h) * scale) - round(y * scale)]

    assert crops["region_image"]["wh"] == size(record["region_rect"]), explain(run)  # the box, as first saved
    assert crops["image"]["wh"] == size(record["rect"]), explain(run)  # the button
    for name in ("image", "region_image", "context_image"):
        assert crops[name] is not None and crops[name]["spread"] > 2, explain(run)  # something is on them
    # The picture of the whole screen is kept small, and frames the button.
    assert max(crops["context_image"]["wh"]) <= 1568, explain(run)
    px = record["context_scale"]
    assert record["context_rect"][:2] == [round(record["rect"][0] * px), round(record["rect"][1] * px)], explain(record)
    # One selection, four files: its record, the box, the button, and the screen around them.
    kept = sorted(name.split("/", 1)[1] for name in run["home"] if name.startswith("selections/"))
    selection = record["id"]
    assert kept == sorted(
        [f"{selection}.json", f"{selection}.png", f"{selection}.element.png", Path(record["context_image"]).name]
    ), explain(run)
