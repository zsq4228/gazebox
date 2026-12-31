"""Smoke tests for gazebox.context on a real Mac: the window list, Accessibility and Vision.

Skipped everywhere else (see mac_gui.py). Two scenarios run once each and the
tests below look at what they reported: `gaze_context` asks about a small
helper window in another process, `text_recognition` reads a rendered image.
An empty answer here means a system call is spelled wrong or behaves
differently from what the code assumes, which nothing on Linux can show.
"""

import json

import pytest
from gui_scenarios import ERROR_PX, OCR_LINES, OFF_PX, SECRET
from mac_gui import requires_mac_gui, run_scenario

from gazebox import context

pytestmark = requires_mac_gui

_reports: dict = {}


def report(name: str) -> dict:
    """What a scenario reported. It runs once; if it fails, every test that needs it fails the same way."""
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


def answer(step: dict):
    """The result of one timed step of a scenario."""
    assert "failed" not in step, explain(step)
    return step["result"]


def squeezed(text: str) -> str:
    """Text without spaces and case, since OCR is free with both."""
    return "".join(text.split()).lower()


def frame_of(widget) -> list:
    return [pytest.approx(value, abs=1.5) for value in widget]


# ---- the helper window ----------------------------------------------------


def test_the_scene_is_what_the_other_tests_assume():
    scene = report("gaze_context")
    assert scene["accessibility"] == "granted" and scene["screen_recording"] == "granted", explain(scene)
    widgets = scene["widgets"]
    assert set(widgets) == {"label", "button", "field", "secret"}, explain(scene)
    # The ring candidates_near is given has its top point inside the button.
    assert widgets["button"][3] >= ERROR_PX / 2 - OFF_PX + 4, explain(widgets)
    # collect looks further out. As far as it looks the button is the only control, with room to
    # spare, and the field's text is still inside the box that is grabbed.
    reach = context.rival_reach() * ERROR_PX
    room = scene["room"]
    assert room["above"] >= reach + 10 and room["below"] >= reach + 10, explain(scene)
    assert room["to_box_edge"] >= 10, explain(scene)


def test_window_at_names_the_helper_window():
    scene = report("gaze_context")
    window = answer(scene["window"])
    assert window is not None, explain(scene)
    assert window["pid"] == scene["helper_pid"], explain(window)
    assert window["title"] == "Probe Window - invoice.txt", explain(window)
    assert isinstance(window["app"], str) and window["app"], explain(window)
    assert window["bundle_id"] is None or isinstance(window["bundle_id"], str), explain(window)
    x, y, w, h = window["bounds"]
    bx, by, bw, bh = scene["widgets"]["button"]
    assert x <= bx and y <= by and bx + bw <= x + w and by + bh <= y + h, explain(window)


def test_element_chain_finds_the_button_by_name():
    scene = report("gaze_context")
    chain = answer(scene["chains"]["button"])
    assert chain, explain(scene["chains"])
    button = chain[0]
    assert button["role"] == "AXButton" and button["title"] == "Export report", explain(chain)
    assert context.describe(button) == "Export report (button)"
    assert button["frame"] == frame_of(scene["widgets"]["button"]), explain(chain)
    window = chain[-1]
    assert window["role"] == "AXWindow" and window["title"] == "Probe Window - invoice.txt", explain(chain)
    assert all(item["role"] != "AXApplication" for item in chain), explain(chain)


def test_values_of_text_and_fields_are_read():
    scene = report("gaze_context")
    label = answer(scene["chains"]["label"])[0]
    field = answer(scene["chains"]["field"])[0]
    assert (label["role"], label["value"]) == ("AXStaticText", "Quarterly invoice total"), explain(label)
    assert (field["role"], field["value"]) == ("AXTextField", "refund amount 30.00"), explain(field)
    assert context.describe(field) == "refund amount 30.00 (text field)"


def test_the_password_field_is_recognised_and_its_value_is_not_read():
    scene = report("gaze_context")
    secret = answer(scene["chains"]["secret"])[0]
    assert context.is_secure(secret), explain(secret)  # if not, the toolkit reports it in a way context.py misses
    assert secret["value"] is None, explain(secret)
    assert secret["frame"] == frame_of(scene["widgets"]["secret"]), explain(secret)
    assert SECRET not in json.dumps(scene, ensure_ascii=False)


def test_candidates_and_ranking_pick_the_button_from_40_px_off():
    scene = report("gaze_context")
    candidates = answer(scene["candidates"])
    assert "Export report (button)" in [context.describe(c) for c in candidates], explain(scene["candidates"])
    choice = scene["choice"]
    assert "failed" not in choice, explain(choice)
    assert choice["winner"] is not None, explain(choice)
    assert context.describe(choice["winner"]) == "Export report (button)", explain(choice)
    # The gaze point itself is on empty window: the button was reached through the ring around it.
    assert choice["winner"]["distance"] == pytest.approx(OFF_PX, abs=1.5), explain(choice)
    assert [context.describe(c) for c in choice["shortlist"]] == ["Export report (button)"], explain(choice)


# ---- collect, end to end --------------------------------------------------


def test_collect_describes_a_selection_next_to_the_button():
    scene = report("gaze_context")
    record = answer(scene["collect"])
    assert record["app"] is not None and record["app"]["pid"] == scene["helper_pid"], explain(record)
    assert record["window_title"] == "Probe Window - invoice.txt", explain(record)
    assert record["element"] is not None, explain(record)
    assert record["element"]["label"] == "Export report (button)", explain(record)
    assert record["element_path"][-1] == "Export report (button)", explain(record)
    assert record["element_path"][0] == "Probe Window - invoice.txt (window)", explain(record)
    assert record["candidates"][0]["label"] == "Export report (button)", explain(record)
    assert record["skipped"] == {}, explain(record)
    assert set(record["timing_ms"]) == {"elements", "ocr"}, explain(record)


def test_collect_reads_the_text_in_the_box():
    scene = report("gaze_context")
    assert scene["warm_up"]["started"] and scene["warm_up"]["finished"], explain(scene["warm_up"])
    record = answer(scene["collect"])
    read = [squeezed(line) for line in record["text_lines"]]
    assert any("exportreport" in line for line in read), explain(record)
    assert any("refundamount30.00" in line for line in read), explain(record)
    # Nearest first: the button's caption is 56 px from the gaze point, the field over 100 px.
    caption = next(i for i, line in enumerate(read) if "exportreport" in line)
    field = next(i for i, line in enumerate(read) if "refundamount30.00" in line)
    assert caption < field, explain(record)


def test_collect_reads_no_text_when_the_gaze_is_on_a_password_field():
    scene = report("gaze_context")
    record = answer(scene["collect_on_secret"])
    assert record["text_lines"] == [], explain(record)
    assert "password" in record["skipped"].get("ocr", ""), explain(record)
    assert record["candidates"] and "password field" in record["candidates"][0]["label"], explain(record)
    assert record["candidates"][0]["value"] is None, explain(record)


def test_the_document_path_comes_from_the_window():
    """Rests on Qt handing the window's file path to AppKit, which then reports it as AXDocument."""
    scene = report("gaze_context")
    record = answer(scene["collect"])
    assert record["document"] is not None, explain(scene["chains"]["button"])
    assert record["document"].endswith("/invoice.txt"), explain(record)
    assert record["url"] is None, explain(record)


# ---- text recognition -----------------------------------------------------


def test_ocr_reads_rendered_lines_of_code_as_written():
    reading = report("text_recognition")
    assert reading["available"] is True, explain(reading)
    lines = answer(reading["first"])
    read = [squeezed(line["text"]) for line in lines]
    for drawn in OCR_LINES[:2]:
        assert squeezed(drawn) in read, explain(reading)  # ASCII brackets and colon included
    again = [squeezed(line["text"]) for line in answer(reading["second"])]
    assert again == read, explain(reading)


def test_ocr_reads_chinese_beside_english():
    reading = report("text_recognition")
    read = "".join(squeezed(line["text"]) for line in answer(reading["first"]))
    assert "退款金额" in read and "refundtotal" in read, explain(reading)
    assert reading["chinese_read"]["chinese_first"] is True, explain(reading)  # the order gazebox uses
    # Not asserted: whether listing English first would read the Chinese too. If it does, that order
    # spares the punctuation repair and context.OCR_LANGUAGES can be turned round.
    print("Chinese read with English listed first:", reading["chinese_read"]["english_first"])
    print("English first returned:", explain(reading["raw_english_first"]))


def test_ocr_boxes_are_fractions_measured_from_the_top():
    reading = report("text_recognition")
    lines = answer(reading["first"])
    assert len(lines) >= 3, explain(reading)
    baselines = [60, 120, 180]  # px down the 260 px image, where the three lines were drawn
    found_on = set()
    for line in lines:
        x, y, w, h = line["box"]
        assert 0 <= x < x + w <= 1 and 0 <= y < y + h <= 1, explain(line)
        # A box ends just under its line's baseline. Measured from the bottom, as Vision
        # reports them, the boxes would end near 200, 140 and 80 instead.
        bottom = (y + h) * reading["size"][1]
        nearest = min(baselines, key=lambda baseline: abs(bottom - baseline))
        assert abs(bottom - nearest) <= 14, explain(reading)
        found_on.add(nearest)
    assert found_on == set(baselines), explain(reading)
    first_line = min(lines, key=lambda line: line["box"][1])
    assert "refund(order" in squeezed(first_line["text"]), explain(reading)


def test_the_line_under_the_gaze_comes_first():
    reading = report("text_recognition")
    nearest = reading["nearest_to_third_line"]
    assert isinstance(nearest, list) and len(nearest) >= 3, explain(reading)
    assert "refundtotal" in squeezed(nearest[0]) or "退款金额" in nearest[0], explain(reading)
    assert squeezed(nearest[-1]) == squeezed(OCR_LINES[0]), explain(reading)  # the line furthest up
