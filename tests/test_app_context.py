"""What the app does after a capture: the screen around the selection, what is under the gaze in words, and
the selection becoming a control when it is clear which one.

`context.collect` is macOS's doing, so a stand-in answers for it here. The app, its loop, the saved records and
the overlay state are the real ones.
"""

import concurrent.futures
import importlib.util
import json
import threading
from pathlib import Path

import numpy as np
import pytest

# Loaded here, as the machine this is: one test below plays a Mac, and a module that asks which platform
# it is on while it loads (urllib.request does, and the tracker imports it) must not load during that.
import gazebox.overlay  # noqa: F401
import gazebox.tracker  # noqa: F401
from gazebox import app as app_mod
from gazebox import config, context, context_image, store
from gazebox.selection import ELEMENT_SUFFIX, Rect, latest_selection, marker_rect
from gazebox.snap import Candidate
import test_app
import test_context
from test_app import clipboard_size, look_and_hold, make_app, release, select_region, start_app, tap
from test_context import BELOW_BUTTON, HELPER_PID, helper_mac

# Fixtures of the two test modules this one builds on: the Qt application and a fitted model, and the
# made-up Mac that context.collect is tested on (with its tidying up of lookups left behind).
qt_app, model = test_app.qt_app, test_app.model
mac, no_leftover_jobs = test_context.mac, test_context.no_leftover_jobs

QtWidgets = pytest.importorskip("PySide6.QtWidgets")


def load_scenarios():
    """tests/macos/gui_scenarios.py, for the calibration and the gaze features its selection scenario uses."""
    path = Path(__file__).resolve().parent / "macos" / "gui_scenarios.py"
    spec = importlib.util.spec_from_file_location("gui_scenarios_for_the_app", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scenarios = load_scenarios()


class Reader:
    """Stands in for context.collect.

    `answer` is what it returns: a dict, a function of (point, rect) that
    makes one, or an exception to raise. With `held`, a call does not return
    before `let_go()`, as a lookup that is still waiting for macOS.
    """

    def __init__(self, answer, held=False):
        self.answer = answer
        self.calls = []
        self._gate = threading.Event()
        if not held:
            self._gate.set()

    def let_go(self):
        self._gate.set()

    def __call__(self, point, rect, png, **options):
        self.calls.append({"point": point, "rect": rect, "png": png, **options})
        assert self._gate.wait(10), "nobody let the reading go"
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer(point, rect) if callable(self.answer) else self.answer


def button(frame, title="Export report") -> dict:
    """An element as context.collect reports it."""
    return {
        "label": f"{title} (button)", "role": "AXButton", "subrole": None, "title": title, "value": None,
        "frame": [float(v) for v in frame], "score": 0.946,
    }  # fmt: skip


def found(element=None, candidates=None, **changes) -> dict:
    """What context.collect returns."""
    record = {
        "gaze_point": [400, 400],
        "app": {"name": "Notes", "bundle_id": "com.example.notes", "pid": 77},
        "window_title": "Invoice - March",
        "window_rect": [100.0, 80.0, 600.0, 500.0],
        "url": None,
        "document": "/Users/me/invoice.txt",
        "element": element,
        "element_path": ["Invoice - March (window)", element["label"]] if element else None,
        "candidates": candidates if candidates is not None else ([element] if element else []),
        "text_lines": ["Export report", "Quarterly invoice total"],
        "timing_ms": {"elements": 41, "ocr": 180},
        "skipped": {},
    }
    return {**record, **changes}


def in_box(dx=100, dy=120, w=120, h=32, title="Export report"):
    """An answer that names a button `dx`, `dy` inside whatever box was selected."""
    return lambda point, rect: found(button([rect.x + dx, rect.y + dy, w, h], title))


def follow_up(a):
    """Let the moment after the capture pass: the picture of the screen is written, the reading starts."""
    a.clock.t += app_mod.AFTER_MARKER_S + 0.01
    a.step()


def read_screen(a):
    """The follow-up, then the reading comes back and the app takes it in."""
    follow_up(a)
    if a.reading is not None:
        concurrent.futures.wait([a.reading], timeout=10)
    a.step()


def on_disk(record) -> dict:
    return json.loads((config.selections_dir() / f"{record['id']}.json").read_text())


def context_images() -> list[Path]:
    return sorted(config.selections_dir().glob("*" + context_image.SUFFIX))


def test_the_stand_in_answers_in_the_shape_of_the_real_collect(monkeypatch):
    monkeypatch.setattr(context.sys, "platform", "linux")  # where collect asks nothing and answers with an empty record
    real = context.collect((410, 313), Rect(210, 113, 400, 400), b"png", error_px=120.0)
    assert set(found()) == set(real)
    assert set(app_mod.CONTEXT_FIELDS) < set(real) and {"timing_ms", "skipped"} < set(real)
    assert set(app_mod.SHARED_FIELDS) < set(app_mod.CONTEXT_FIELDS)
    # What the app stores is what the MCP server sends on (it reads text_lines as text).
    from gazebox.mcp_server import ALSO_SAVED_AS, PASS_THROUGH

    sent = set(PASS_THROUGH) | set(ALSO_SAVED_AS.values())
    assert set(app_mod.CONTEXT_FIELDS) <= sent and "enrichment" in sent


def test_the_app_and_the_real_collect_on_a_made_up_mac_make_the_selection_the_button(monkeypatch, qt_app, model, mac):
    """The same scene as the macOS smoke test, with macOS played by the stand-ins of test_context.py.

    Nothing of context.collect is replaced: the app calls it on its worker
    thread with what it has after a release, and uses what comes back.
    """
    screen = (1024, 768)
    _, ax = helper_mac(mac, document="file:///Users/me/Documents/invoice.txt")
    exact = scenarios.synthetic_calibration(screen, 120.0, 400)
    a = make_app(monkeypatch, qt_app, exact, collect=context.collect, pin_s=20.0, screen=screen)
    assert a.box_wh == (400, 400)

    t0 = a.clock.t
    a.keys.put(("down", t0))
    for i in range(31):
        a.tracker.q.put((t0 + i / 30, scenarios.gaze_features(BELOW_BUTTON, screen)))
    a.clock.t = t0 + 1.0
    a.step()
    release(a, monkeypatch)
    saved = latest_selection()
    assert saved["rect"] == [210, 113, 400, 400] and saved["enrichment"] == {"status": "pending"}
    assert [what for what, _, _ in ax.log] == []  # nothing was asked of the other app before the capture

    read_screen(a)
    record = latest_selection()
    assert record["id"] == saved["id"] and record["enrichment"] == {"status": "done"}
    assert record["app"] == {"name": "Python", "bundle_id": "org.python.python", "pid": HELPER_PID}
    assert record["window_title"] == "Probe Window - invoice.txt"
    assert record["document"] == "/Users/me/Documents/invoice.txt" and record["url"] is None
    assert record["text_lines"] == ["Export report", "Probe Window - invoice.txt", "refund amount 30.00"]
    assert record["element"]["label"] == "Export report (button)" and record["element"]["score"] == 0.946
    assert record["element_path"] == ["Probe Window - invoice.txt (window)", "Export report (button)"]
    assert set(record["enrichment_ms"]) == {"elements", "ocr"}
    # The button stood alone 40 px above the gaze, so the selection became the button.
    assert record["kind"] == "element" and record["label"] == "Export report (button)"
    assert record["rect"] == [220, 241, 380, 32] and record["region_rect"] == [210, 113, 400, 400]
    assert clipboard_size() == (760, 64)
    assert a.state.pin == Rect(216, 237, 388, 40) and a.state.pin_label == "Export report"
    # The app asked about the gaze point it captured and the rings around it, with the calibration's error.
    asked = [detail for what, _, detail in ax.log if what == "hit"]
    assert np.allclose(asked, context.look_points(BELOW_BUTTON, 120.0))
    json.dumps(record)


# ---- the capture comes first, everything else after it -------------------------------


def test_release_saves_copies_and_marks_before_anything_is_read(monkeypatch, qt_app, model):
    reader = Reader(found(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    rect = select_region(a, monkeypatch)
    record = latest_selection()
    # The selection is whole and usable at once: saved, on the clipboard, marked.
    assert record["kind"] == "region" and record["rect"] == rect and Path(record["image"]).is_file()
    assert clipboard_size() == (2 * a.box_wh[0], 2 * a.box_wh[1])
    assert a.state.pin.as_list() == rect and a.state.status == "Region copied · marked"
    # Nothing slower has run yet, and the record says that more is on its way.
    assert reader.calls == [] and context_images() == []
    assert record["enrichment"] == {"status": "pending"} and "context_image" not in record
    assert on_disk(record) == record

    a.step()  # the same moment: still nothing
    assert reader.calls == [] and context_images() == []

    follow_up(a)
    record = latest_selection()
    (picture,) = context_images()
    assert record["context_image"] == str(picture) and record["context_scale"] > 0
    assert record["enrichment"] == {"status": "pending"} and on_disk(record) == record
    (call,) = reader.calls
    assert call["point"] == tuple(a.capture.centre) and call["rect"].as_list() == rect
    assert call["png"] == Path(record["image"]).read_bytes() and call["error_px"] == model.error_px
    reader.let_go()


def test_what_was_read_goes_into_the_record_and_into_latest_json(monkeypatch, qt_app, model):
    save, cancel = button([300, 300, 80, 30], "Save"), button([420, 300, 80, 30], "Cancel")
    reader = Reader(found(candidates=[save, cancel]))
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    rect = select_region(a, monkeypatch)
    read_screen(a)
    record = latest_selection()
    assert on_disk(record) == record
    assert record["app"] == {"name": "Notes", "bundle_id": "com.example.notes", "pid": 77}
    assert record["window_title"] == "Invoice - March" and record["document"] == "/Users/me/invoice.txt"
    assert record["url"] is None and record["text_lines"] == ["Export report", "Quarterly invoice total"]
    assert record["candidates"] == [save, cancel]
    assert record["enrichment"] == {"status": "done"} and record["enrichment_ms"] == {"elements": 41, "ocr": 180}
    # It is not clear which control is meant, so nothing else changes: the box stays, and nothing is named.
    assert record["kind"] == "region" and record["rect"] == rect
    assert record["element"] is None and record["element_path"] is None and record["label"] is None
    assert a.state.pin.as_list() == rect and a.state.pin_label == ""
    assert clipboard_size() == (2 * a.box_wh[0], 2 * a.box_wh[1])
    assert a.capture is None and a.reading is None  # nothing is kept waiting, the screenshot least of all


def test_parts_that_could_not_be_read_are_named_with_their_reasons(monkeypatch, qt_app, model):
    left_out = {"elements": "Accessibility is off. It is optional: turn it on in System Settings to get element names."}
    a = make_app(monkeypatch, qt_app, model, collect=Reader(found(skipped=left_out, timing_ms={})))
    select_region(a, monkeypatch)
    read_screen(a)
    record = latest_selection()
    assert record["enrichment"] == {"status": "done", "left_out": left_out}
    assert "enrichment_ms" not in record and record["window_title"] == "Invoice - March"


def test_anywhere_but_a_mac_the_picture_is_kept_and_nothing_is_read(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model)  # its stand-in for collect fails the test if it is called
    rect = select_region(a, monkeypatch)
    assert latest_selection()["enrichment"] == {"status": "skipped", "reason": app_mod.NOT_MACOS}
    follow_up(a)
    record = latest_selection()
    (picture,) = context_images()
    assert record["context_image"] == str(picture) and record["rect"] == rect and on_disk(record) == record
    assert record["enrichment"] == {"status": "skipped", "reason": app_mod.NOT_MACOS}
    assert "app" not in record and a.capture is None and a.reading is None
    assert context_image.render_context(record) is not None  # the picture the MCP server draws the box into


def test_no_context_keeps_the_crop_alone(monkeypatch, qt_app, model):
    reader = Reader(found(button([300, 300, 80, 30])))
    a = make_app(monkeypatch, qt_app, model, collect=reader, context=False, pin_s=20.0)
    rect = select_region(a, monkeypatch)
    read_screen(a)
    record = latest_selection()
    assert reader.calls == [] and context_images() == []
    assert record["enrichment"] == {"status": "skipped", "reason": app_mod.CONTEXT_OFF}
    assert not {"context_image", "app", "window_title", "text_lines", "element"} & set(record)
    assert record["kind"] == "region" and a.state.pin.as_list() == rect
    assert sorted(f.name for f in config.selections_dir().iterdir()) == [f"{record['id']}.json", f"{record['id']}.png"]


def test_a_picture_that_cannot_be_written_costs_neither_the_selection_nor_the_reading(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, collect=Reader(found()))
    monkeypatch.setattr(app_mod.context_image, "save_context_image", lambda frame, rect, scale: {})
    select_region(a, monkeypatch)
    read_screen(a)
    record = latest_selection()
    assert "context_image" not in record and record["window_title"] == "Invoice - March"
    assert record["enrichment"] == {"status": "done"}


# ---- start-up: the first recognition out of the way, and what is stored -------------------


def test_start_warms_the_text_recognition_up_where_the_screen_is_read(monkeypatch, qt_app, model, capsys):
    warmed = []
    a = make_app(monkeypatch, qt_app, model, collect=Reader(found()), recenter="off")
    monkeypatch.setattr(app_mod.context, "warm_up", lambda: warmed.append("warm") or "the thread")
    start_app(a, monkeypatch)
    assert warmed == ["warm"] and a.warming == "the thread"
    out = capsys.readouterr().out
    assert f"Each selection is kept in {config.selections_dir()}, the last 50" in out
    assert "a picture of the whole screen at that moment" in out
    assert "what gazebox reads at the spot (app, window title, page or file, the control, the text in the box)" in out
    assert "--no-context keeps the crop alone." in out
    assert "the selection becomes that control (--no-snap-elements keeps the box)" in out


def test_a_warm_up_that_fails_does_not_stop_the_app(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, collect=Reader(found()), recenter="off")

    def broken():
        raise RuntimeError("no Vision here")

    monkeypatch.setattr(app_mod.context, "warm_up", broken)
    start_app(a, monkeypatch)
    assert a.warming is None and "gazebox running." in capsys.readouterr().out


@pytest.mark.parametrize("settings, reads", [({}, False), ({"context": False}, True), ({"context": False}, False)])
def test_nothing_is_warmed_up_where_nothing_will_be_read(monkeypatch, qt_app, model, capsys, settings, reads):
    warmed = []
    a = make_app(monkeypatch, qt_app, model, collect=Reader(found()) if reads else None, recenter="off", **settings)
    monkeypatch.setattr(app_mod.context, "warm_up", lambda: warmed.append("warm"))
    start_app(a, monkeypatch)
    out = capsys.readouterr().out
    assert warmed == [] and "what gazebox reads at the spot" not in out and "becomes that control" not in out
    if a.settings.context:
        assert "a picture of the whole screen at that moment. --no-context keeps the crop alone." in out
    else:
        assert f"Only the crop of each selection is kept, in {config.selections_dir()} (context is off)." in out


def test_start_up_says_what_to_do_about_what_cannot_be_read(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, collect=Reader(found()), recenter="off", snap_elements=False)
    monkeypatch.setattr(app_mod, "controls_blocked", lambda: "Accessibility is off for Terminal, so ...\n")
    monkeypatch.setattr(app_mod, "text_blocked", lambda: "Text recognition is not installed, so ...\n")
    start_app(a, monkeypatch)
    out = capsys.readouterr().out
    assert "Accessibility is off for Terminal, so ...\nText recognition is not installed, so ...\n" in out
    assert "becomes that control" not in out

    # Where nothing is read at all, neither is asked about.
    def unasked():
        raise AssertionError("asked about a permission that is of no use here")

    for settings in ({"collect": None}, {"collect": Reader(found()), "context": False}):
        b = make_app(monkeypatch, qt_app, model, recenter="off", **settings)
        monkeypatch.setattr(app_mod, "controls_blocked", unasked)
        monkeypatch.setattr(app_mod, "text_blocked", unasked)
        start_app(b, monkeypatch)
    assert "Accessibility" not in capsys.readouterr().out


def test_text_blocked_says_how_to_get_text_recognition(monkeypatch):
    monkeypatch.setattr(app_mod.context, "ocr_available", lambda: False)
    line = app_mod.text_blocked()
    assert line.startswith("Text recognition is not installed, so the text in a selection is not read.")
    assert line.endswith("pip install 'gazebox[ocr]'\n")
    monkeypatch.setattr(app_mod.context, "ocr_available", lambda: True)
    assert app_mod.text_blocked() == ""


def test_controls_blocked_reads_the_permission_and_names_the_page(monkeypatch):
    from gazebox import permissions

    monkeypatch.setattr(permissions, "host_name", lambda: "Terminal")
    monkeypatch.setattr(permissions, "accessibility", lambda: permissions.DENIED)
    line = app_mod.controls_blocked()
    assert line.startswith("Accessibility is off for Terminal, so gazebox cannot name the control you look at.")
    assert permissions.settings_path("accessibility") in line and line.endswith("start gazebox again.\n")
    monkeypatch.setattr(permissions, "accessibility", lambda: permissions.GRANTED)
    assert app_mod.controls_blocked() == ""

    def broken():
        raise OSError("no such framework")

    monkeypatch.setattr(permissions, "accessibility", broken)
    assert app_mod.controls_blocked() == ""  # a question about a permission never stops the app


# ---- a clear control becomes the selection ---------------------------------------------


def test_a_clear_control_becomes_the_selection(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, collect=Reader(in_box()), pin_s=20.0)
    x, y, w, h = select_region(a, monkeypatch)
    before = latest_selection()
    read_screen(a)
    record = latest_selection()
    frame = [x + 100, y + 120, 120, 32]
    assert record["id"] == before["id"] and on_disk(record) == record  # the same selection, now a tighter one
    assert record["kind"] == "element" and record["rect"] == frame and record["label"] == "Export report (button)"
    assert record["element"]["title"] == "Export report" and record["element_path"][-1] == "Export report (button)"
    assert record["candidates"] == [record["element"]] and record["enrichment"] == {"status": "done"}
    # Its image is a crop of the control, in a file of its own; the box stays as the wider region.
    assert record["image"].endswith(f"{record['id']}{ELEMENT_SUFFIX}") and record["image"] != before["image"]
    assert store.load_selection(record["id"]) == record  # which the MCP server reads as it reads any other
    from gazebox.mcp_server import png_size

    assert png_size(record["image"]) == (240, 64) and clipboard_size() == (240, 64)  # 2 px to the point
    assert record["region_rect"] == [x, y, w, h] and record["region_image"] == before["image"]
    assert png_size(record["region_image"]) == (2 * w, 2 * h)
    # The picture of the screen frames the control and no longer the box.
    assert record["context_rect"] == context_image.box_in_image(frame, record["context_scale"])
    _, shown = context_image.render_context(record)
    assert shown["shows"] == "screen" and shown["box_xywh"] == record["context_rect"]
    # The marker has moved onto the control, and its tag says which one.
    assert a.state.pin == marker_rect(Rect(*frame), a.screen_w, a.screen_h) and a.state.pin_label == "Export report"
    assert a.state.status == "Export report (button) copied · marked"
    assert config.marker_tag(a.state.pin_label) == "gazebox: this = Export report"


def test_the_marker_keeps_its_time_and_its_name_when_the_text_goes(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, collect=Reader(in_box()), pin_s=20.0)
    select_region(a, monkeypatch)
    marked_at = a.clock.t
    read_screen(a)
    assert a.pin_until == marked_at + 20.0  # counted from the selection, not from the name arriving
    marker = a.state.pin
    a.clock.t += app_mod.FLASH_S + 0.01
    a.step()
    assert a.state.status == "" and a.state.pin == marker and a.state.pin_label == "Export report"
    tap(a)
    assert a.state.pin is None and a.state.pin_label == ""
    assert latest_selection()["kind"] == "element"  # clearing the marker changes nothing about the selection


def test_without_a_marker_the_control_gets_the_flash(monkeypatch, qt_app, model):
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, warp=True)
    x, y, w, h = select_region(a, monkeypatch)
    assert a.state.flash.as_list() == [x, y, w, h]
    a.clock.t += 2.0  # the first flash is long over when the reading comes back
    a.step()
    assert a.state.flash is None
    reader.let_go()
    read_screen(a)
    target = Rect(x + 100, y + 120, 120, 32)
    assert a.state.flash == marker_rect(target, a.screen_w, a.screen_h) and a.state.pin is None
    assert a.state.status == "Export report (button) copied · pointer moved"
    assert a.moved[-1] == target.center  # --warp follows the selection onto the control
    a.clock.t += app_mod.FLASH_S + 0.01
    a.step()
    assert a.state.flash is None and a.state.status == ""


def test_snap_elements_off_names_the_control_and_keeps_the_box(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, collect=Reader(in_box()), pin_s=20.0, snap_elements=False)
    rect = select_region(a, monkeypatch)
    read_screen(a)
    record = latest_selection()
    assert record["kind"] == "region" and record["rect"] == rect and record["label"] is None
    assert record["element"]["label"] == "Export report (button)" and record["enrichment"] == {"status": "done"}
    assert "region_rect" not in record and not list(config.selections_dir().glob("*" + ELEMENT_SUFFIX))
    assert a.state.pin.as_list() == rect and a.state.pin_label == ""
    assert clipboard_size() == (2 * a.box_wh[0], 2 * a.box_wh[1])


@pytest.mark.parametrize(
    "why, frame",
    [
        ("larger than the box", lambda r: [r.x - 100, r.y - 100, r.w + 200, r.h + 200]),
        ("wholly outside the box", lambda r: [r.x + r.w + 5, r.y + 20, 80, 30]),
        ("off the screen", lambda r: [-500, -500, 80, 30]),
        ("no frame at all", lambda r: None),
        ("not a frame", lambda r: ["a", "b", "c", "d"]),
        ("no size", lambda r: [r.x + 10, r.y + 10, 0, 30]),
    ],
)
def test_a_named_control_that_is_no_tighter_selection_leaves_the_box(monkeypatch, qt_app, model, why, frame):
    def answer(point, rect):
        element = {**button([0, 0, 1, 1]), "frame": frame(rect)}
        return found(element)

    a = make_app(monkeypatch, qt_app, model, collect=Reader(answer), pin_s=20.0)
    rect = select_region(a, monkeypatch, 0.4, 0.4)
    read_screen(a)
    record = latest_selection()
    assert record["kind"] == "region" and record["rect"] == rect and record["label"] is None, why
    assert record["element"]["label"] == "Export report (button)"  # still named for the agent
    assert a.state.pin.as_list() == rect and a.state.pin_label == ""


def test_a_control_partly_off_the_screen_is_cut_at_the_edge(monkeypatch, qt_app, model):
    def answer(point, rect):
        return found(button([-30, rect.y + 40, 130, 30.5]))

    a = make_app(monkeypatch, qt_app, model, collect=Reader(answer), pin_s=20.0)
    x, y, _, _ = select_region(a, monkeypatch, 0.1, 0.5)
    assert x == 0  # the box sits against the left edge
    read_screen(a)
    record = latest_selection()
    assert record["kind"] == "element" and record["rect"] == [0, y + 40, 100, 31]
    assert clipboard_size() == (200, 62)


def test_a_small_control_gets_a_marker_large_enough_to_see(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, collect=Reader(in_box(w=12, h=12, title="Bold")), pin_s=20.0)
    x, y, _, _ = select_region(a, monkeypatch)
    read_screen(a)
    assert latest_selection()["rect"] == [x + 100, y + 120, 12, 12]  # the record keeps the control's own frame
    assert a.state.pin == Rect(x + 94, y + 114, 24, 24) and a.state.pin_label == "Bold"
    assert clipboard_size() == (24, 24)


def test_a_long_name_stays_off_the_tag_and_in_the_record(monkeypatch, qt_app, model):
    title = "Send the quarterly report to everyone in the finance department"
    a = make_app(monkeypatch, qt_app, model, collect=Reader(in_box(title=title)), pin_s=20.0)
    select_region(a, monkeypatch)
    read_screen(a)
    assert latest_selection()["element"]["title"] == title and a.state.pin_label == title
    assert config.marker_tag(a.state.pin_label) == config.MARKER_TAG


# ---- results that come late, or not at all -----------------------------------------------


def test_a_reading_that_comes_back_after_a_new_selection_is_dropped(monkeypatch, qt_app, model, capsys):
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    select_region(a, monkeypatch, 0.3, 0.3)
    first = latest_selection()
    follow_up(a)
    assert len(reader.calls) == 1 and a.reading is not None

    # The next hold starts while macOS is still being asked about the first selection.
    look_and_hold(a, a.screen_w * 0.7, a.screen_h * 0.7)
    assert a.reading is None and a.capture is None
    superseded = on_disk(first)
    assert superseded["enrichment"] == {"status": "skipped", "reason": app_mod.SUPERSEDED}  # no reader waits for it
    assert latest_selection() == superseded
    release(a, monkeypatch)
    second = latest_selection()
    assert second["id"] != first["id"] and second["enrichment"] == {"status": "pending"}

    reader.let_go()  # the first answer arrives now, and then the second selection's own
    read_screen(a)
    assert len(reader.calls) == 2 and reader.calls[1]["rect"].as_list() == second["rect"]
    # The first selection is as it was left: a region, nothing read into it, no crop of a control.
    assert on_disk(first) == superseded and "app" not in superseded
    assert not Path(first["image"]).with_name(first["id"] + ELEMENT_SUFFIX).exists()
    # The second became its own control, at its own place.
    now = latest_selection()
    x, y = second["rect"][:2]
    assert now["id"] == second["id"] and now["kind"] == "element" and now["rect"] == [x + 100, y + 120, 120, 32]
    assert a.state.pin == marker_rect(Rect(*now["rect"]), a.screen_w, a.screen_h)
    assert "Could not read" not in capsys.readouterr().out


def test_escape_drops_a_reading_that_is_still_on_its_way(monkeypatch, qt_app, model):
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    rect = select_region(a, monkeypatch)
    follow_up(a)
    a.keys.put(("esc", a.clock.t))
    a.step()
    assert a.state.pin is None and a.reading is None
    reader.let_go()
    a.clock.t += 1.0
    a.step()
    record = latest_selection()
    assert record["kind"] == "region" and record["rect"] == rect and "app" not in record
    assert record["enrichment"] == {"status": "skipped", "reason": app_mod.SUPERSEDED}
    assert record["context_image"] and a.state.pin is None  # the marker does not come back


def test_escape_before_the_follow_up_drops_that_too(monkeypatch, qt_app, model):
    reader = Reader(in_box())
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    select_region(a, monkeypatch)
    a.keys.put(("esc", a.clock.t))
    a.step()
    read_screen(a)
    record = latest_selection()
    assert reader.calls == [] and context_images() == [] and "context_image" not in record
    assert record["enrichment"] == {"status": "skipped", "reason": app_mod.SUPERSEDED}


def test_a_marker_tapped_away_before_the_name_arrives_stays_away(monkeypatch, qt_app, model):
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    select_region(a, monkeypatch)
    follow_up(a)
    tap(a)
    assert a.state.pin is None
    reader.let_go()
    read_screen(a)
    record = latest_selection()
    assert record["kind"] == "element" and clipboard_size() == (240, 64)  # the selection is still made tighter
    assert a.state.pin is None and a.state.flash is None and a.state.status == ""


def test_a_reading_that_arrives_while_the_key_is_down_waits_for_it(monkeypatch, qt_app, model):
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    a.machine.min_hold = 0.18
    rect = select_region(a, monkeypatch)
    follow_up(a)
    a.keys.put(("down", a.clock.t))  # a tap on the marker has begun
    a.step()
    reader.let_go()
    concurrent.futures.wait([a.reading], timeout=10)
    a.step()
    assert latest_selection()["kind"] == "region" and a.state.pin.as_list() == rect  # nothing moves under the tap
    a.clock.t += 0.05
    a.keys.put(("up", a.clock.t))
    a.step()
    assert a.state.pin is None  # the tap cleared the marker it was aimed at
    assert latest_selection()["kind"] == "element" and a.reading is None


def test_the_recentre_dot_is_not_painted_over_by_a_late_name(monkeypatch, qt_app, model):
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader)
    select_region(a, monkeypatch)
    follow_up(a)
    a.clock.t += 2.0
    a.step()  # the flash is over and the screen is empty
    tap(a)
    tap(a)  # a double tap: the re-centre dot goes up
    assert a.state.dot is not None
    reader.let_go()
    read_screen(a)
    assert latest_selection()["kind"] == "element" and a.state.dot is not None and a.state.flash is None


@pytest.mark.parametrize("answer", [RuntimeError("boom"), None, "not a record", ["a", "list"]])
def test_a_reading_that_raises_or_answers_nonsense_costs_nothing(monkeypatch, qt_app, model, capsys, answer):
    reader = Reader(answer)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    rect = select_region(a, monkeypatch)
    read_screen(a)
    record = latest_selection()
    assert record["kind"] == "region" and record["rect"] == rect and Path(record["image"]).is_file()
    assert record["enrichment"]["status"] == "skipped"
    assert record["enrichment"]["reason"].startswith("Reading the screen failed (")
    assert "boom" in record["enrichment"]["reason"] or not isinstance(answer, Exception)
    assert record["context_image"] and "app" not in record and on_disk(record) == record
    assert a.state.pin.as_list() == rect and a.capture is None
    out = capsys.readouterr().out
    assert out.count("Could not read or save what is around a selection") == 1
    assert "The selection itself was saved." in out

    select_region(a, monkeypatch, 0.6, 0.6)  # the next one fails the same way, and is not announced again
    read_screen(a)
    assert latest_selection()["id"] != record["id"] and latest_selection()["enrichment"]["status"] == "skipped"
    assert "Could not read" not in capsys.readouterr().out


def test_a_control_whose_crop_cannot_be_saved_leaves_the_box_as_it_was(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, collect=Reader(in_box()), pin_s=20.0)

    def full_disk(record, png):
        raise OSError("no space left on device")

    monkeypatch.setattr(app_mod, "save_element_crop", full_disk)
    rect = select_region(a, monkeypatch)
    read_screen(a)
    record = latest_selection()
    assert record["kind"] == "region" and record["rect"] == rect and "app" not in record
    assert record["enrichment"] == {"status": "skipped", "reason": "Reading the screen failed (no space left on device)."}
    assert a.state.pin.as_list() == rect and "no space left on device" in capsys.readouterr().out


def test_a_record_that_cannot_be_written_again_is_reported_and_the_app_goes_on(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, collect=Reader(in_box()), pin_s=20.0)
    rect = select_region(a, monkeypatch)

    def read_only(record, latest=True):
        raise OSError("read-only file system")

    monkeypatch.setattr(app_mod, "rewrite_selection", read_only)
    read_screen(a)
    assert "read-only file system" in capsys.readouterr().out
    assert latest_selection()["rect"] == rect  # what was saved at the release is still there
    assert a.capture is None and a.reading is None


def test_quitting_leaves_no_record_that_says_more_is_coming(monkeypatch, qt_app, model):
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    select_region(a, monkeypatch)
    follow_up(a)
    a.shutdown()
    reader.let_go()
    record = latest_selection()
    assert record["enrichment"] == {"status": "skipped", "reason": app_mod.QUIT} and record["kind"] == "region"


def test_pausing_from_the_menu_drops_a_reading_too(monkeypatch, qt_app, model):
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    select_region(a, monkeypatch)
    follow_up(a)
    a.toggle_pause()
    reader.let_go()
    a.step()
    assert latest_selection()["enrichment"]["status"] == "skipped" and latest_selection()["kind"] == "region"


# ---- with --snap: Claude is asked only when no control was clear ------------------------------


def asked(monkeypatch, answer):
    """Stand in for Claude. Returns the calls made to it and what lets it answer: it waits to be let go, as a
    call over the network does, so that a test sees the app while Claude is still looking."""
    import gazebox.snap

    calls, gate = [], threading.Event()

    def find(rgb, model_name, effort):
        calls.append(rgb.shape)
        assert gate.wait(10), "nobody let Claude answer"
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(gazebox.snap, "find_candidates", find)
    return calls, gate.set


def answer_arrives(a):
    """Claude's answer comes back and the app takes it in."""
    concurrent.futures.wait([a.pending], timeout=10)
    a.step()


CANDIDATES = [Candidate("Run button", 10, 10, 80, 40), Candidate("Stop button", 100, 10, 60, 30)]


def test_with_snap_a_clear_control_is_taken_and_claude_is_never_asked(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, snap=True, collect=Reader(in_box()), pin_s=20.0)
    calls, _ = asked(monkeypatch, CANDIDATES)
    x, y, w, h = select_region(a, monkeypatch)
    assert a.state.region.as_list() == [x, y, w, h] and a.state.status == app_mod.READING_TEXT
    assert a.state.pin is None and a.pending is None  # nothing is marked, and Claude waits
    assert latest_selection()["enrichment"] == {"status": "pending"}
    read_screen(a)
    record = latest_selection()
    assert calls == [] and a.pending is None
    assert record["kind"] == "element" and record["label"] == "Export report (button)"
    assert record["enrichment"] == {"status": "done"}
    assert a.state.region is None and a.state.candidates == []
    assert a.state.pin == marker_rect(Rect(x + 100, y + 120, 120, 32), a.screen_w, a.screen_h)
    assert a.pin_until == a.clock.t + 20.0  # the marker's time starts when it goes up
    tap(a)  # a plain tap: there are no candidates to step through
    assert a.state.pin is None and latest_selection()["kind"] == "element"


def test_with_snap_claude_is_asked_when_no_control_is_clear(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, snap=True, collect=Reader(found()), pin_s=20.0)
    calls, let_claude_answer = asked(monkeypatch, CANDIDATES)
    region = select_region(a, monkeypatch)
    assert calls == []  # not before the reading has had its say
    read_screen(a)
    assert len(calls) == 1 and a.state.status == app_mod.LOOKING_TEXT
    waiting = latest_selection()
    # What was read is there for a reader while Claude looks, and the record still says a target may follow.
    assert waiting["kind"] == "region" and waiting["window_title"] == "Invoice - March"
    assert waiting["enrichment"] == {"status": "pending"} and on_disk(waiting) == waiting

    let_claude_answer()
    answer_arrives(a)
    target = latest_selection()
    assert target["kind"] == "target" and target["label"] == "Run button" and target["region_rect"] == region
    assert target["app"]["name"] == "Notes" and target["window_title"] == "Invoice - March"
    assert target["document"] == "/Users/me/invoice.txt" and target["enrichment"] == {"status": "done"}
    assert "text_lines" not in target and "candidates" not in target  # those are the region's, not the target's
    assert target["context_image"] == waiting["context_image"]
    assert on_disk(waiting)["enrichment"] == {"status": "done"} and a.capture is None
    tap(a)
    assert latest_selection()["label"] == "Stop button" and latest_selection()["window_title"] == "Invoice - March"


@pytest.mark.parametrize("answer", [[], RuntimeError("no credentials")])
def test_with_snap_a_region_claude_finds_nothing_in_is_final(monkeypatch, qt_app, model, answer):
    a = make_app(monkeypatch, qt_app, model, snap=True, collect=Reader(found()), pin_s=20.0)
    _, let_claude_answer = asked(monkeypatch, answer)
    region = select_region(a, monkeypatch)
    read_screen(a)
    assert latest_selection()["enrichment"] == {"status": "pending"}
    let_claude_answer()
    answer_arrives(a)
    record = latest_selection()
    assert record["kind"] == "region" and record["rect"] == region
    assert record["enrichment"] == {"status": "done"} and on_disk(record) == record
    assert a.state.pin.as_list() == region and "region kept" in a.state.status and a.capture is None


def test_with_snap_a_reading_that_fails_still_lets_claude_have_its_turn(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, snap=True, collect=Reader(RuntimeError("boom")))
    calls, let_claude_answer = asked(monkeypatch, CANDIDATES)
    select_region(a, monkeypatch)
    read_screen(a)
    assert len(calls) == 1 and latest_selection()["enrichment"] == {"status": "pending"}
    let_claude_answer()
    answer_arrives(a)
    target = latest_selection()
    assert target["label"] == "Run button" and target["enrichment"]["status"] == "skipped"
    assert "boom" in target["enrichment"]["reason"] and "app" not in target


def test_with_snap_escape_while_the_screen_is_read_cancels_and_claude_is_not_asked(monkeypatch, qt_app, model):
    reader = Reader(found(), held=True)
    a = make_app(monkeypatch, qt_app, model, snap=True, collect=reader)
    calls, _ = asked(monkeypatch, CANDIDATES)
    select_region(a, monkeypatch)
    follow_up(a)
    a.keys.put(("esc", a.clock.t))
    a.step()
    assert a.state.region is None and a.state.status == ""
    reader.let_go()
    a.clock.t += 1.0
    a.step()
    assert calls == [] and a.pending is None
    assert latest_selection()["enrichment"] == {"status": "skipped", "reason": app_mod.SUPERSEDED}


def test_with_snap_and_no_snap_elements_claude_is_asked_at_once(monkeypatch, qt_app, model):
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, snap=True, collect=reader, snap_elements=False)
    calls, let_claude_answer = asked(monkeypatch, CANDIDATES)
    region = select_region(a, monkeypatch)
    assert a.pending is not None and a.state.status == app_mod.LOOKING_TEXT  # no waiting for the reading
    let_claude_answer()
    answer_arrives(a)  # Claude's answer beats both the follow-up and the reading
    target = latest_selection()
    assert len(calls) == 1 and target["kind"] == "target" and target["label"] == "Run button"
    assert target["enrichment"] == {"status": "skipped", "reason": app_mod.TARGET_FIRST}
    (picture,) = context_images()
    assert target["context_image"] == str(picture)  # the follow-up was brought forward for it
    region_record = store.load_selection(target["region_image"].split("/")[-1].removesuffix(".png"))
    assert region_record["enrichment"] == {"status": "pending"} and region_record["context_image"] == str(picture)

    reader.let_go()
    read_screen(a)
    region_record = store.load_selection(region_record["id"])
    assert region_record["kind"] == "region" and region_record["rect"] == region
    assert region_record["element"]["label"] == "Export report (button)"
    assert region_record["enrichment"] == {"status": "done"}
    assert latest_selection() == target  # the target is still the selection, untouched by the late reading
    assert len(a.state.candidates) == 2


def test_with_snap_where_nothing_is_read_the_region_says_pending_until_claude_answers(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, snap=True, candidates=CANDIDATES)
    select_region(a, monkeypatch)
    region = latest_selection()
    assert region["enrichment"] == {"status": "pending"}  # a target is on its way
    a.pending.result(timeout=5)
    a.step()
    target = latest_selection()
    assert target["kind"] == "target" and target["enrichment"] == {"status": "skipped", "reason": app_mod.NOT_MACOS}
    assert on_disk(region)["enrichment"] == {"status": "skipped", "reason": app_mod.NOT_MACOS}


def test_with_snap_escape_while_claude_looks_settles_the_region(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, snap=True)
    _, let_claude_answer = asked(monkeypatch, CANDIDATES)
    select_region(a, monkeypatch)
    follow_up(a)
    assert latest_selection()["enrichment"] == {"status": "pending"}
    a.keys.put(("esc", a.clock.t))
    a.step()
    record = latest_selection()
    assert record["kind"] == "region" and record["enrichment"] == {"status": "skipped", "reason": app_mod.NOT_MACOS}
    let_claude_answer()
    a.clock.t += 1.0
    a.step()
    assert latest_selection() == record and a.state.candidates == []  # the answer that came late changes nothing


# ---- the overlay draws the name ----------------------------------------------------------


def test_the_tag_grows_with_the_name_and_keeps_its_first_words(qt_app):
    from PySide6.QtCore import QRectF

    from gazebox.overlay import Overlay, OverlayState

    o = Overlay(qt_app.primaryScreen())
    frame = QRectF(300, 300, 128, 40)
    plain = o._tag_rect(frame)
    named = o._tag_rect(frame, config.marker_tag("Export report"))
    assert named.width() > plain.width() + 40 and named.height() == plain.height()
    assert named.left() == plain.left() and named.top() == plain.top()  # it starts where the plain tag starts
    o.resize(800, 800)
    o.set_state(OverlayState(pin=Rect(300, 300, 128, 40), pin_label="Export report"))
    image = o.grab().toImage()
    magenta = sum(
        1
        for x in range(int(named.left()) + 2, int(named.right()) - 2, 3)
        if image.pixelColor(x, int(named.top()) + 3).getRgb()[:3] == config.MARKER_RGB
    )
    assert magenta > named.width() / 6  # the tag's own colour runs along its whole width


# ---- what an agent gets ------------------------------------------------------------------


def test_an_agent_that_asks_through_the_mcp_server_gets_the_region_and_then_the_control(monkeypatch, qt_app, model):
    """The two halves together: the app writes a selection as it does on a Mac, the server reads it back."""
    import asyncio
    import base64

    import cv2

    from gazebox.mcp_server import build_server

    def ask(server, tool="get_gaze_selection"):
        result = asyncio.run(server.call_tool(tool, {}))
        assert not result.is_error and result.structured_content is None
        info = json.loads(result.content[0].text)
        image = cv2.imdecode(np.frombuffer(base64.b64decode(result.content[1].data), np.uint8), cv2.IMREAD_COLOR)
        return info, image

    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    x, y, w, h = select_region(a, monkeypatch)
    follow_up(a)
    server = build_server()

    info, crop = ask(server)  # the agent is quick: the reading is still on its way
    assert info["kind"] == "region" and info["screen_rect_xywh"] == [x, y, w, h] and crop.shape[:2] == (2 * h, 2 * w)
    assert info["enrichment"] == {"status": "pending"} and "Call get_gaze_selection again" in info["note"]
    assert info["returned_before"] is False and "element" not in info and "label" not in info

    reader.let_go()
    read_screen(a)
    info, crop = ask(server)
    assert info["kind"] == "element" and info["label"] == "Export report (button)"
    assert info["element"]["title"] == "Export report" and info["element_path"][-1] == "Export report (button)"
    assert info["app"]["name"] == "Notes" and info["window_title"] == "Invoice - March"
    assert info["document"] == "/Users/me/invoice.txt" and info["text"] == ["Export report", "Quarterly invoice total"]
    assert info["screen_rect_xywh"] == [x + 100, y + 120, 120, 32] and crop.shape[:2] == (64, 240)
    assert info["enrichment"] == {"status": "done"} and "again" not in info["note"]
    assert info["returned_before"] is False  # the same selection, but this is the first time it comes whole
    assert ask(server)[0]["returned_before"] is True

    shown, picture = ask(server, "get_gaze_context")
    record = latest_selection()
    assert shown["id"] == record["id"] and shown["box_xywh"] == record["context_rect"]
    _, _, bw, bh = shown["box_xywh"]
    assert picture.shape[1] == shown["image_wh"][0] and bw < w and bh < h  # it frames the control, not the box
    listing = json.loads(asyncio.run(server.call_tool("list_gaze_selections", {})).content[0].text)
    assert listing["selections"] == [
        {
            "id": record["id"], "age_seconds": listing["selections"][0]["age_seconds"], "kind": "element",
            "label": "Export report (button)", "app": "Notes", "window_title": "Invoice - March", "current": True,
        }
    ]  # fmt: skip
