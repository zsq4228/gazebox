"""Selections through the whole app, on a real Mac: key, overlay, screen capture, reading the screen, marker.

Skipped everywhere else (see mac_gui.py). The scenario `app_selection` runs
the real GazeboxApp once and the tests below look at what it reported. Only
the camera is replaced: a tracker reports a steady gaze 40 px under the
helper window's "Export report" button, and a calibration made for the
purpose maps it there to the pixel. tests/test_macos_scenarios.py runs the
same scenario on Linux as far as it goes.

The app starts cold, as `gazebox run` does. The first selection is made in a
window that has answered one accessibility message already and is asserted
on in full. The second is made in a window nobody has asked anything, as the
first selection in any app is, and what gazebox could name there in time is
printed for whoever reads the run. Its marker is then left up, and the window
is closed under it: the marker has to stay until then and go after.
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
    first = ["start", "warm_up", "hold", "reading", "marked", "tapped"]
    assert [step[0] for step in run["steps"]][: len(first)] == first, explain(run)
    assert run["warm_up"]["finished"] is True, explain(run)
    assert run["box_wh"] == [BOX_PX, BOX_PX], explain(run)  # the box the context scenario's window was laid out for


def test_the_app_that_was_in_front_is_still_in_front_when_gazebox_has_started_and_after_a_selection():
    """Qt brings a program that is not an app bundle to the front when its event loop starts, and the app the
    user was in loses the keyboard: after `gazebox` in a terminal, Ctrl+C there would do nothing until the
    terminal was clicked. gazebox notes who is in front before Qt starts and gives the front back. Here that
    app is the helper window's. Who is in front is asked in a process started for the question each time,
    which cannot be told something out of date."""
    run = report("app_selection")
    front, helper = run["front"], run["helper_pid"]
    in_front = {moment: (front[moment] or {}).get("pid") for moment in ("before", "started", "selected")}
    # Before gazebox started, the helper's window had the keyboard, and that is the app gazebox noted.
    assert in_front["before"] == helper and front["noted"] == helper, explain(front)
    # It has it when gazebox is up and running, and still after a selection was made, marked and read.
    assert in_front["started"] == helper, explain(front)
    assert in_front["selected"] == helper, explain(front)
    print("asked to give the front back to the app it had noted, macOS answered gazebox:", front["handed_back"])


def test_starting_cold_the_app_finds_what_it_reads_the_screen_with():
    """The scenario loads a macOS framework before the app does only to note who is in front, as run_app
    does, so this is the start a user gets: the two questions about what cannot be read, the text, and only
    then the warm-up on its own thread."""
    run = report("app_selection")
    said = run["start_text"]
    assert said.startswith("gazebox running.") and "Each selection is kept in" in said, said
    assert "what gazebox reads at the spot" in said and "the selection becomes that control" in said, said
    # Accessibility and Screen Recording are on for the runner, so no line may say that either is off.
    assert "Accessibility is off" not in said and "Screen Recording is off" not in said, said
    # Text recognition is installed on the runner (the workflow installs pyobjc-framework-Vision), so a line
    # saying that it is not would mean the import failed at start-up.
    assert run["ocr_available"] is True and "Text recognition is not installed" not in said, explain(run)
    print("start() took", run["start_s"], "s on the main thread; the warm-up was done", run["warm_up"]["s"], "s after it began")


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
    print("the selection had become the button", run.get("named_s"), "s after the release (looked at every 0.05 s)")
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
    # All this while the app was looking at what the marker frames, and that did not take the marker down.
    assert marked["watch"]["watching"] is True and marked["watch"]["look_failed"] is False, explain(run)


def test_the_marker_stays_while_the_window_is_there_and_goes_when_it_is_closed():
    """The second selection's marker is left up for two seconds and then the window under it is closed. The app
    looks at the screen inside the frame from a thread of its own, about twice a second. This is the only place
    where that look is at a real screen: it has to come back, to leave the marker alone while nothing changes,
    and to take it down when what it framed is gone."""
    run = report("app_selection")
    second = run["second"]
    assert "failed" not in second and "watch_after_close" in second, explain(run)  # the scenario got that far
    assert second["watch"] == {"watching": True, "has_reference": True, "look_failed": False}, explain(second)
    assert second["pin_before_close"] is not None, explain(second)  # two seconds and more, and still there
    assert second["pin_after_close"] is None, explain(second)
    assert second["said_why"] is True and second["watch_after_close"]["look_failed"] is False, explain(second)
    print("the marker went", second["waited_s"], "s after the window under it was closed")


def test_the_clipboard_holds_the_button_s_crop():
    """The release put the box's crop on the clipboard. The button's crop replaces it only while the clipboard
    still holds that one, which the app finds out by reading the clipboard back, so this also says that a
    picture gazebox copied reads back as the same picture on a Mac."""
    run = report("app_selection")
    assert run["crops"]["image"]["wh"] is not None, explain(run)
    assert run["clipboard_wh"] == run["crops"]["image"]["wh"], explain(run)
    assert run["clipboard_wh"] != run["crops"]["region_image"]["wh"], explain(run)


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
    # The box was off the screen when the screenshot was taken: the crop of the region, which is cut along
    # the line the box was painted on, has next to none of the box's colour on its edge.
    assert crops["region_image"]["box_edge"] < 0.1, explain(run)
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


def test_the_first_selection_in_an_app_nobody_has_asked_before_is_saved_and_settled():
    """What is asserted holds whatever macOS does: the selection is saved, and its record ends up saying
    whether it was read. Whether the button was named is printed and not asserted. The first accessibility
    message to an app sets up the connection, and gazebox gives a message a tenth of a second, so this run is
    how it is found out whether that is enough."""
    run = report("app_selection")
    second = run["second"]
    assert "failed" not in second, explain(run)
    assert second.get("post") == "posted" and second["helper_pid"] != run["helper_pid"], explain(run)
    record = second.get("record")
    assert record is not None and record["id"] != run["record"]["id"], explain(run)
    assert record["enrichment"]["status"] in ("done", "skipped"), explain(second)
    assert contains(record.get("region_rect") or record["rect"], second["widgets"]["button"]), explain(second)
    print("in a window nobody had asked before, the button was named:", second["named"])
    print("kind:", record["kind"], "| label:", record.get("label"), "| app:", record.get("app"))
    print("candidates:", [c.get("label") for c in record.get("candidates") or []])
    print("enrichment:", record["enrichment"], "| timing:", record.get("enrichment_ms"))
    print("named", second.get("named_s"), "s after the release; settled after", second["read_s"], "s")
