"""What the app does after a capture: the screen around the selection, what is under the gaze in words, and
the selection becoming a control when it is clear which one.

`context.collect` is macOS's doing, so a stand-in answers for it here. The app, its loop, the saved records and
the overlay state are the real ones.
"""

import concurrent.futures
import importlib.util
import json
import threading
import time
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
    before `let_go()`, as a reading that is still waiting for macOS.

    With `early`, it first hands over what the lookup found, which is the
    answer without its text, as collect does when the lookup is back and the
    text is still being read. With `held`, that is where it then waits. With
    `early="held"` it hands that over only at `hand_over()`.
    """

    def __init__(self, answer, held=False, early=False):
        self.answer = answer
        self.early = early
        self.calls = []
        self.handed_over = threading.Event()
        self._gate, self._early_gate = threading.Event(), threading.Event()
        if not held:
            self._gate.set()
        if early != "held":
            self._early_gate.set()

    def let_go(self):
        self._gate.set()

    def hand_over(self):
        """Let the lookup's half through, and wait until the reading's thread has handed it over."""
        self._early_gate.set()
        assert self.handed_over.wait(10), "the reading never handed over what the lookup found"

    def _answer(self, point, rect):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer(point, rect) if callable(self.answer) else self.answer

    def __call__(self, point, rect, png, early=None, **options):
        self.calls.append({"point": point, "rect": rect, "png": png, **options})
        if self.early:
            assert self._early_gate.wait(10), "nobody let the lookup's half go"
            early(without_text(self._answer(point, rect)))
            self.handed_over.set()
        assert self._gate.wait(10), "nobody let the reading go"
        return self._answer(point, rect)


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


def without_text(record: dict) -> dict:
    """What collect hands over when the lookup is back and the text is not: the same record, no text in it yet."""
    timing = {key: ms for key, ms in record["timing_ms"].items() if key != "ocr"}
    return {**record, "text_lines": [], "timing_ms": timing}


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


def lookup_arrives(a):
    """The follow-up, then the lookup comes back while the text is still being read, and the app takes it in."""
    follow_up(a)
    give_up = time.monotonic() + 10
    while a.capture is not None and a.capture.lookup is None:
        assert time.monotonic() < give_up, "the reading never handed over what the lookup found"
        time.sleep(0.002)
        a.step()


def soon(happened) -> bool:
    """Wait a moment for something another thread is about to do; True once `happened()` is."""
    give_up = time.monotonic() + 5
    while not happened() and time.monotonic() < give_up:
        time.sleep(0.002)
    return bool(happened())


def text_arrives(a):
    """The rest of the reading comes back and the app takes it in."""
    concurrent.futures.wait([a.reading], timeout=10)
    a.step()


def copy_text(text: str):
    """The user copies something of their own. Returns the clipboard."""
    clipboard = QtWidgets.QApplication.clipboard()
    clipboard.setText(text)
    return clipboard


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
    # The marker stands as far outside the button as its line reaches inwards: 6 px on this screen.
    assert a.state.pin == Rect(214, 235, 392, 44) and a.state.pin_label == "Export report"
    # The app asked about the gaze point it captured and the rings around it, with the calibration's error.
    asked = [detail for what, _, detail in ax.log if what == "hit"]
    assert np.allclose(asked, context.look_points(BELOW_BUTTON, 120.0))
    json.dumps(record)


def test_on_the_made_up_mac_the_button_is_taken_while_the_text_is_still_being_read(monkeypatch, qt_app, model, mac):
    """The two halves that meet here: collect hands the lookup over ahead of the text, and the app acts on it."""
    screen = (1024, 768)
    slow_text = test_context.FakeVision(test_context.CROP_OCR, delay=0.8)
    helper_mac(mac, slow_text, document="file:///Users/me/Documents/invoice.txt")
    exact = scenarios.synthetic_calibration(screen, 120.0, 400)
    a = make_app(monkeypatch, qt_app, exact, collect=context.collect, pin_s=20.0, screen=screen)
    t0 = a.clock.t
    a.keys.put(("down", t0))
    for i in range(31):
        a.tracker.q.put((t0 + i / 30, scenarios.gaze_features(BELOW_BUTTON, screen)))
    a.clock.t = t0 + 1.0
    a.step()
    release(a, monkeypatch)
    started = time.monotonic()
    lookup_arrives(a)
    assert time.monotonic() - started < 0.6  # well before the text, which takes 0.8 s here
    named = latest_selection()
    assert named["kind"] == "element" and named["label"] == "Export report (button)"
    assert named["rect"] == [220, 241, 380, 32] and named["window_title"] == "Probe Window - invoice.txt"
    assert named["enrichment"] == {"status": "pending"} and "text_lines" not in named
    assert clipboard_size() == (760, 64) and a.state.pin_label == "Export report"

    text_arrives(a)
    record = latest_selection()
    assert record["text_lines"] == ["Export report", "Probe Window - invoice.txt", "refund amount 30.00"]
    assert record["enrichment"] == {"status": "done"} and set(record["enrichment_ms"]) == {"elements", "ocr"}
    assert record["kind"] == "element" and a.capture is None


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
    left_out = {"elements": context._NO_PERMISSION}
    a = make_app(monkeypatch, qt_app, model, collect=Reader(found(skipped=left_out, timing_ms={})))
    select_region(a, monkeypatch)
    read_screen(a)
    record = latest_selection()
    assert record["enrichment"] == {"status": "done", "left_out": left_out}
    assert "enrichment_ms" not in record and record["window_title"] == "Invoice - March"


def test_an_agent_is_told_which_part_is_missing_and_nothing_to_run_or_switch_on(monkeypatch, qt_app, model, mac):
    """With Accessibility off, which is how every Mac starts, and text recognition not installed, which is how
    a clone from before it existed stands after a `git pull`. What the real collect says of that goes through
    the app into the record, and from the record, as it is, to the agent that asks for the selection."""
    import asyncio
    import sys

    from gazebox import mcp_server

    _, ax = helper_mac(mac, vision=False)
    ax.errors[HELPER_PID] = -25211  # the app's answer when Accessibility is off for gazebox
    real = context.collect(BELOW_BUTTON, test_context.CROP, b"\x89PNG", error_px=120)
    assert set(real["skipped"]) == {"ocr", "elements"}

    reader = Reader(found(element=None, candidates=[], text_lines=[], skipped=real["skipped"]))
    a = make_app(monkeypatch, qt_app, model, collect=reader)
    select_region(a, monkeypatch)
    read_screen(a)
    result = asyncio.run(mcp_server.build_server().call_tool("get_gaze_selection", {"include_image": False}))
    told = json.loads(result.content[0].text)["enrichment"]
    assert told == {
        "status": "done",
        "left_out": {"ocr": "Text recognition is not installed.", "elements": "Accessibility is off."},
    }
    # The advice is for the person at the terminal, and start-up prints it there (see the tests below).
    assert sys.executable not in json.dumps(told) and "pip" not in json.dumps(told)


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


def test_start_asks_what_cannot_be_read_before_the_warm_up_has_a_thread(monkeypatch, qt_app, model, capsys):
    """Both questions import the macOS frameworks, and so does the warm-up. Asked while the warm-up's thread
    is importing them too, the start-up text would wait for that thread, which is the wait the thread is
    there to take away. So start asks, prints, and only then warms up."""
    order = []
    a = make_app(monkeypatch, qt_app, model, collect=Reader(found()), recenter="off")
    monkeypatch.setattr(app_mod, "controls_blocked", lambda: order.append("controls") or "")
    monkeypatch.setattr(app_mod, "text_blocked", lambda: order.append("text") or "")

    def warm_up():
        order.append("printed" if "gazebox running." in capsys.readouterr().out else "not printed yet")
        order.append("warm-up")

    monkeypatch.setattr(app_mod.context, "warm_up", warm_up)
    start_app(a, monkeypatch)
    assert order == ["controls", "text", "printed", "warm-up"]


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


def test_with_context_off_start_up_says_what_earlier_selections_still_hold_and_how_to_be_rid_of_it(
    monkeypatch, qt_app, model, capsys
):
    """"Only the crop of each selection is kept" is true of what is selected from now on. Pictures of the whole
    screen and text from earlier runs are still in the folder, and an agent that asks still gets them."""
    a = make_app(monkeypatch, qt_app, model, collect=Reader(found()), recenter="off")
    for fx in (0.3, 0.5, 0.7):
        select_region(a, monkeypatch, fx=fx)
        read_screen(a)
        a.clock.t += 2.0
    a.shutdown()
    assert len(context_images()) == 3 and all(record["text_lines"] for record in store.recent_selections(10))
    capsys.readouterr()

    b = make_app(monkeypatch, qt_app, model, collect=Reader(found()), recenter="off", context=False)
    start_app(b, monkeypatch)
    out = capsys.readouterr().out
    assert f"Only the crop of each selection is kept, in {config.selections_dir()} (context is off).\n" in out
    assert (
        "3 earlier selections there still have a picture of the whole screen or what was read at the spot with them. "
        "They go as new selections take their place (the last 50 are kept). To be rid of them now, delete "
        f"{config.selections_dir()} and {config.latest_path()}.\n"
    ) in out
    # One selection made with context off adds nothing of the kind, and takes nothing away.
    select_region(b, monkeypatch)
    b.shutdown()
    assert app_mod.holding_more_than_the_crop() == 3
    # One such selection is one, in words too.
    for record in store.recent_selections(10)[2:]:
        (config.selections_dir() / f"{record['id']}.json").unlink()
    assert "1 earlier selection there still has a picture" in app_mod.stored_notice(b.settings, reads=True)


def test_with_context_off_and_nothing_more_than_crops_on_disk_start_up_says_no_more(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, recenter="off", context=False)
    select_region(a, monkeypatch)
    a.shutdown()
    b = make_app(monkeypatch, qt_app, model, recenter="off", context=False)
    start_app(b, monkeypatch)
    out = capsys.readouterr().out
    assert "Only the crop of each selection is kept" in out and "earlier selection" not in out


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
    monkeypatch.setattr(app_mod.context.sys, "executable", "/Users/me/gazebox/.venv/bin/python")
    monkeypatch.setattr(app_mod.context, "_has_pip", lambda: True)
    line = app_mod.text_blocked()
    assert line.startswith("Text recognition is not installed, so the text in a selection is not read.")
    # The Python gazebox runs in and the package by name: a line that works whatever the install knows of extras.
    assert line.endswith("To get it: /Users/me/gazebox/.venv/bin/python -m pip install pyobjc-framework-Vision\n")
    assert "gazebox[" not in line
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


def test_controls_blocked_says_so_when_the_framework_the_lookup_asks_through_is_not_there(monkeypatch):
    """The permission then reads as unknown. The record of a selection only says that the framework could not
    be loaded; what to do about it is said here, at start."""
    from gazebox import permissions

    monkeypatch.setattr(permissions, "accessibility", lambda: permissions.UNKNOWN)
    monkeypatch.setattr(app_mod.context, "lookup_available", lambda: False)
    line = app_mod.controls_blocked()
    assert line.startswith("The macOS accessibility framework could not be loaded, so gazebox cannot name the control")
    assert line.endswith("Reinstall gazebox to get it back.\n")
    monkeypatch.setattr(app_mod.context, "lookup_available", lambda: True)
    assert app_mod.controls_blocked() == ""  # unknown for another reason: nothing gazebox can say about it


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


def test_a_control_taken_with_screen_recording_off_says_what_its_picture_is(monkeypatch, qt_app, model):
    """Accessibility can name the control while Screen Recording is off. The crop of it is cut from a capture
    that shows the desktop picture, so "copied" would say too much, a tenth of a second after the notice."""
    a = make_app(monkeypatch, qt_app, model, collect=Reader(in_box()), pin_s=20.0, recenter="off")
    monkeypatch.setattr(app_mod, "capture_blocked", lambda: test_app.NO_SCREEN_RECORDING)
    start_app(a, monkeypatch)
    select_region(a, monkeypatch)
    assert a.state.status == test_app.NO_SCREEN_RECORDING_SHORT
    read_screen(a)
    assert latest_selection()["kind"] == "element" and a.state.pin_label == "Export report"  # all as ever
    assert a.state.status == test_app.NO_SCREEN_RECORDING_SHORT
    assert a.flash_until - a.clock.t == pytest.approx(app_mod.NOTICE_S)  # and up long enough to be read


def test_the_control_takes_over_as_soon_as_the_lookup_is_back_and_the_text_follows(monkeypatch, qt_app, model):
    """The lookup takes hundredths of a second and the text tenths, or two seconds the first time. A marker and
    a clipboard that changed whenever the text happened to be done would change under a user who has gone on."""
    reader = Reader(in_box(), held=True, early=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0, warp=True)
    x, y, w, h = select_region(a, monkeypatch)
    lookup_arrives(a)
    frame = [x + 100, y + 120, 120, 32]
    named = latest_selection()
    assert named["kind"] == "element" and named["rect"] == frame and named["label"] == "Export report (button)"
    assert named["window_title"] == "Invoice - March" and named["element"]["title"] == "Export report"
    assert clipboard_size() == (240, 64) and a.moved[-1] == Rect(*frame).center
    assert a.state.pin == marker_rect(Rect(*frame), a.screen_w, a.screen_h) and a.state.pin_label == "Export report"
    # The text is still being read, and the record says that more is coming.
    assert named["enrichment"] == {"status": "pending"} and "text_lines" not in named and "enrichment_ms" not in named
    assert on_disk(named) == named and a.capture is not None and a.reading is not None

    clipboard = copy_text("copied after the marker moved")
    moved = list(a.moved)
    reader.let_go()
    text_arrives(a)
    final = latest_selection()
    assert final["text_lines"] == ["Export report", "Quarterly invoice total"]
    assert final["enrichment"] == {"status": "done"} and final["enrichment_ms"] == {"elements": 41, "ocr": 180}
    assert {key: final[key] for key in named if key != "enrichment"} == {
        key: named[key] for key in named if key != "enrichment"
    }  # nothing else about the selection changes a second time
    assert clipboard.text() == "copied after the marker moved" and a.moved == moved
    assert a.state.pin == marker_rect(Rect(*frame), a.screen_w, a.screen_h)
    assert on_disk(final) == final and a.capture is None and a.reading is None


def test_a_lookup_that_names_no_control_is_in_the_record_while_the_text_is_read(monkeypatch, qt_app, model):
    save, cancel = button([300, 300, 80, 30], "Save"), button([420, 300, 80, 30], "Cancel")
    reader = Reader(found(candidates=[save, cancel]), held=True, early=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    rect = select_region(a, monkeypatch)
    lookup_arrives(a)
    record = latest_selection()
    assert record["kind"] == "region" and record["rect"] == rect and record["candidates"] == [save, cancel]
    assert record["app"]["name"] == "Notes" and record["enrichment"] == {"status": "pending"}
    assert "text_lines" not in record and on_disk(record) == record
    assert a.state.pin.as_list() == rect and clipboard_size() == (2 * a.box_wh[0], 2 * a.box_wh[1])
    reader.let_go()
    text_arrives(a)
    record = latest_selection()
    assert record["text_lines"] == ["Export report", "Quarterly invoice total"]
    assert record["enrichment"] == {"status": "done"} and record["kind"] == "region" and a.capture is None


def test_what_the_lookup_found_waits_for_the_key_to_come_up(monkeypatch, qt_app, model):
    reader = Reader(in_box(), held=True, early="held")
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    a.machine.min_hold = 0.18
    rect = select_region(a, monkeypatch)
    follow_up(a)
    a.keys.put(("down", a.clock.t))  # a tap on the marker has begun
    a.step()
    reader.hand_over()
    a.step()
    assert latest_selection()["kind"] == "region" and a.state.pin.as_list() == rect  # nothing moves under the tap
    a.clock.t += 0.05
    a.keys.put(("up", a.clock.t))
    a.step()
    assert a.state.pin is None  # the tap cleared the marker it was aimed at
    assert latest_selection()["kind"] == "element" and clipboard_size() == (2 * a.box_wh[0], 2 * a.box_wh[1])
    reader.let_go()
    text_arrives(a)
    assert latest_selection()["enrichment"] == {"status": "done"} and a.state.pin is None


def test_a_control_that_cannot_be_taken_in_ends_the_reading_there(monkeypatch, qt_app, model, capsys):
    reader = Reader(in_box(), held=True, early=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)

    def full_disk(record, png):
        raise OSError("no space left on device")

    monkeypatch.setattr(app_mod, "save_element_crop", full_disk)
    rect = select_region(a, monkeypatch)
    lookup_arrives(a)
    record = latest_selection()
    assert record["kind"] == "region" and record["rect"] == rect and "app" not in record
    assert record["enrichment"] == {"status": "skipped", "reason": "Reading the screen failed (no space left on device)."}
    assert a.capture is None and a.reading is None and a.state.pin.as_list() == rect
    reader.let_go()
    a.clock.t += 1.0
    a.step()
    assert latest_selection() == record  # the text that comes back later is not waited for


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
    assert a.state.flash.as_list() == [x, y, w, h] and a.moved == [Rect(x, y, w, h).center]
    a.clock.t += 0.4  # the box is still flashing when the reading comes back
    a.step()
    assert a.state.flash is not None
    reader.let_go()
    read_screen(a)
    target = Rect(x + 100, y + 120, 120, 32)
    assert a.state.flash == marker_rect(target, a.screen_w, a.screen_h) and a.state.pin is None
    assert a.state.status == "Export report (button) copied · pointer moved"
    assert a.moved[-1] == target.center  # --warp follows the selection onto the control
    assert clipboard_size() == (240, 64)
    a.clock.t += app_mod.FLASH_S + 0.01
    a.step()
    assert a.state.flash is None and a.state.status == ""


def test_a_control_named_after_the_flash_has_gone_changes_the_record_and_nothing_else(monkeypatch, qt_app, model):
    """The selection has left the screen and the user has gone on. A second flash, a pointer that jumps and a
    clipboard that changes two seconds later would all come out of nowhere."""
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, warp=True)
    x, y, w, h = select_region(a, monkeypatch)
    follow_up(a)
    a.clock.t += 2.0
    a.step()
    assert a.state.flash is None and a.state.status == ""
    moved = list(a.moved)
    reader.let_go()
    read_screen(a)
    record = latest_selection()
    assert record["kind"] == "element" and record["rect"] == [x + 100, y + 120, 120, 32]  # for whoever asks later
    assert a.state.flash is None and a.state.pin is None and a.state.status == ""
    assert a.moved == moved and clipboard_size() == (2 * w, 2 * h)


def test_a_control_leaves_alone_what_the_user_has_copied_since(monkeypatch, qt_app, model):
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0, warp=True)
    x, y, w, h = select_region(a, monkeypatch)
    follow_up(a)
    moved = list(a.moved)
    clipboard = copy_text("my own text")  # while macOS is still being asked about the selection
    a.clock.t += 1.5
    reader.let_go()
    read_screen(a)
    assert clipboard.text() == "my own text" and clipboard.image().isNull()
    assert a.moved == moved  # whoever has copied something else is at work elsewhere: the pointer stays theirs
    # The selection is the control all the same, and the marker, which is gazebox's own, moves onto it.
    assert latest_selection()["kind"] == "element"
    assert a.state.pin == marker_rect(Rect(x + 100, y + 120, 120, 32), a.screen_w, a.screen_h)
    assert a.state.pin_label == "Export report"
    assert a.state.status == "Export report (button) · marked"  # and it does not say "copied"


def test_another_picture_on_the_clipboard_is_not_taken_for_gazebox_s_own(monkeypatch, qt_app, model):
    from PySide6.QtGui import QColor, QImage

    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    x, y, w, h = select_region(a, monkeypatch)
    follow_up(a)
    theirs = QImage(2 * w, 2 * h, QImage.Format.Format_RGB888)  # the size of the box's crop, and not it
    theirs.fill(QColor(200, 30, 30))
    QtWidgets.QApplication.clipboard().setImage(theirs)
    reader.let_go()
    read_screen(a)
    assert latest_selection()["kind"] == "element"
    assert QtWidgets.QApplication.clipboard().image().pixelColor(5, 5) == QColor(200, 30, 30)
    assert clipboard_size() == (2 * w, 2 * h) and a.state.status == "Export report (button) · marked"


def test_the_clipboard_is_gazebox_s_own_when_it_reads_back_in_another_pixel_format(monkeypatch, qt_app, model):
    """A clipboard may hand a picture back in its own format. The same pixels are still the same picture."""
    from PySide6.QtGui import QImage

    a = make_app(monkeypatch, qt_app, model, collect=Reader(in_box(), held=True), pin_s=20.0)
    select_region(a, monkeypatch)
    assert a._still_copied()
    clipboard = QtWidgets.QApplication.clipboard()
    clipboard.setImage(clipboard.image().convertToFormat(QImage.Format.Format_ARGB32))
    assert a._still_copied()
    clipboard.clear()
    assert not a._still_copied()
    a.shutdown()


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


@pytest.mark.parametrize("early", [False, "held"])
def test_a_reading_that_comes_back_after_a_new_selection_is_dropped(monkeypatch, qt_app, model, capsys, early):
    reader = Reader(in_box(), held=True, early=early)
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

    if early:
        reader.hand_over()  # what the lookup found of the first selection arrives now, and nobody takes it
        a.step()
        assert on_disk(first) == superseded and latest_selection() == second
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


def test_a_selection_overtaken_while_its_text_is_read_keeps_its_control_and_says_the_text_is_missing(
    monkeypatch, qt_app, model
):
    reader = Reader(in_box(), held=True, early=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    x, y, _, _ = select_region(a, monkeypatch, 0.3, 0.3)
    lookup_arrives(a)
    first = latest_selection()
    assert first["kind"] == "element" and first["enrichment"] == {"status": "pending"}

    look_and_hold(a, a.screen_w * 0.7, a.screen_h * 0.7)  # the next hold starts while the text is being read
    overtaken = on_disk(first)
    assert overtaken["kind"] == "element" and overtaken["rect"] == [x + 100, y + 120, 120, 32]
    assert overtaken["enrichment"] == {"status": "done", "left_out": {"ocr": app_mod.SUPERSEDED}}
    assert "text_lines" not in overtaken and a.capture is None and a.reading is None
    release(a, monkeypatch)
    reader.let_go()
    read_screen(a)
    assert on_disk(first) == overtaken and latest_selection()["id"] != first["id"]


def test_escape_leaves_a_marked_selection_and_its_reading_alone(monkeypatch, qt_app, model):
    """Esc is for Skydive when Skydive is at work. To gazebox it is not a sign that the selection is unwanted:
    the marker stays, and the reading that is on its way is taken in when it comes."""
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    x, y, w, h = select_region(a, monkeypatch)
    follow_up(a)
    for _ in range(2):
        a.keys.put(("esc", a.clock.t))
        a.step()
    assert a.state.pin.as_list() == [x, y, w, h] and a.reading is not None and a.capture is not None
    reader.let_go()
    read_screen(a)
    record = latest_selection()
    assert record["kind"] == "element" and record["rect"] == [x + 100, y + 120, 120, 32]
    assert record["enrichment"] == {"status": "done"} and record["context_image"]
    assert a.state.pin == marker_rect(Rect(*record["rect"]), a.screen_w, a.screen_h)


def test_escape_before_the_follow_up_leaves_that_alone_too(monkeypatch, qt_app, model):
    reader = Reader(in_box())
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    select_region(a, monkeypatch)
    a.keys.put(("esc", a.clock.t))
    a.step()
    assert a.state.pin is not None and a.capture is not None
    read_screen(a)
    record = latest_selection()
    assert len(reader.calls) == 1 and len(context_images()) == 1
    assert record["kind"] == "element" and record["enrichment"] == {"status": "done"}


def test_the_marker_on_a_control_is_watched_where_the_control_is(monkeypatch, qt_app, model, capsys):
    """Once the marker has moved from the box onto the control, what counts is the inside of the control's frame:
    the rest of the box may change, and the marker goes when the control does."""
    a = make_app(monkeypatch, qt_app, model, collect=Reader(in_box()), pin_s=20.0)
    a.shown.frame = test_app.picture(a, 1)
    x, y, w, h = select_region(a, monkeypatch)
    a.step()
    box = a.state.pin
    assert a.watched == box
    read_screen(a)
    control = Rect(x + 100, y + 120, 120, 32)
    frame = marker_rect(control, a.screen_w, a.screen_h)
    assert a.state.pin == frame and a.watched == frame
    # Looked at afresh, and compared with what the selection's screenshot shows inside the control's frame.
    assert a.watch.reference.shape == (13, 57, 3) and not a.watch.unsettled
    test_app.pass_time(a, 2.0)
    assert not a.watch.unsettled

    def cut(rect):
        return (slice(2 * rect.y, 2 * (rect.y + rect.h)), slice(2 * rect.x, 2 * (rect.x + rect.w)))

    scrolled = test_app.picture(a, 2)
    around = scrolled.copy()
    around[cut(frame)] = a.shown.frame[cut(frame)]  # everything but the control changes
    a.shown.frame = around
    test_app.pass_time(a, 5.0)
    assert a.state.pin == frame
    a.shown.frame = scrolled  # and now the control too
    test_app.pass_time(a, 1.5)
    assert a.state.pin is None and app_mod.CONTENT_GONE_TEXT in capsys.readouterr().out
    assert latest_selection()["kind"] == "element"  # the selection is what it was; only the marker went


def test_a_control_s_marker_is_compared_with_the_selection_s_screenshot_however_late_it_goes_up(
    monkeypatch, qt_app, model, capsys
):
    """With --snap nothing is marked while the screen is being read. When the page has changed by the time the
    control is known, the marker that then goes up frames something else, and goes again."""
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, snap=True, collect=reader, mode="skydive")
    a.shown.frame = test_app.picture(a, 1)
    select_region(a, monkeypatch)
    follow_up(a)
    assert a.state.pin is None and a.state.status == app_mod.READING_TEXT and a.shot is not None
    test_app.pass_time(a, 1.0)  # the reading takes its time, and the screenshot is still there for it
    assert a.shot is not None
    a.shown.frame = test_app.picture(a, 2)
    reader.let_go()
    read_screen(a)
    assert a.state.pin is not None and latest_selection()["kind"] == "element"
    went_up = a.clock.t
    test_app.pass_time(a, 1.4)
    assert a.state.pin is not None
    test_app.pass_time(a, 0.8)
    assert a.state.pin is None and app_mod.CONTENT_GONE_TEXT in capsys.readouterr().out
    assert a.clock.t - went_up < 2.5 and a.shot is None


def test_in_skydive_mode_a_control_that_takes_over_does_not_move_the_pointer(monkeypatch, qt_app, model):
    reader = Reader(in_box(), held=True, early=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, mode="skydive", warp=True)
    x, y, _, _ = select_region(a, monkeypatch)
    lookup_arrives(a)
    assert latest_selection()["kind"] == "element" and clipboard_size() == (240, 64)
    assert a.state.pin == marker_rect(Rect(x + 100, y + 120, 120, 32), a.screen_w, a.screen_h)
    assert a.moved == [] and a.state.status == "Export report (button) copied · marked"
    reader.let_go()
    text_arrives(a)
    assert a.moved == []


def test_the_marker_on_a_control_follows_the_marker_scale(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, collect=Reader(in_box()), pin_s=20.0, marker_scale=2.0)
    x, y, _, _ = select_region(a, monkeypatch)
    read_screen(a)
    control = Rect(x + 100, y + 120, 120, 32)
    doubled, usual = marker_rect(control, a.screen_w, a.screen_h, 2.0), marker_rect(control, a.screen_w, a.screen_h)
    assert a.state.pin == doubled and doubled.w > usual.w and doubled.h > usual.h  # a wider line stands further out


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
    assert record["kind"] == "element"  # the record is still made tighter, for whoever asks later
    assert a.state.pin is None and a.state.flash is None and a.state.status == ""


def test_once_the_marker_is_tapped_away_the_clipboard_and_the_pointer_are_the_user_s(monkeypatch, qt_app, model):
    """Tapping the marker away says the selection is done with. What comes back two seconds later must not
    put another picture on the clipboard or move the pointer again."""
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0, warp=True)
    x, y, w, h = select_region(a, monkeypatch)
    follow_up(a)
    assert a.moved == [Rect(x, y, w, h).center]
    tap(a)
    a.clock.t += 2.0
    reader.let_go()
    read_screen(a)
    assert latest_selection()["kind"] == "element"
    assert a.moved == [Rect(x, y, w, h).center] and clipboard_size() == (2 * w, 2 * h)
    assert a.state.pin is None and a.state.status == ""


def test_a_marker_that_ran_out_by_itself_is_not_brought_back_either(monkeypatch, qt_app, model):
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=1.0)
    x, y, w, h = select_region(a, monkeypatch)
    follow_up(a)
    a.clock.t += 1.5
    a.step()
    assert a.state.pin is None
    reader.let_go()
    read_screen(a)
    assert latest_selection()["kind"] == "element" and a.state.pin is None and a.state.flash is None
    assert clipboard_size() == (2 * w, 2 * h)


def test_a_notice_on_the_screen_is_not_wiped_by_a_late_control(monkeypatch, qt_app, model):
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader)
    x, y, w, h = select_region(a, monkeypatch)
    follow_up(a)
    a.listener.problem = "gazebox cannot see the hold key: Input Monitoring is off\nTurn it on."
    a.clock.t += 0.2
    a.step()
    assert a.state.status == "gazebox cannot see the hold key: Input Monitoring is off"
    reader.let_go()
    read_screen(a)
    assert latest_selection()["kind"] == "element"
    assert a.state.status == "gazebox cannot see the hold key: Input Monitoring is off" and a.state.flash is None
    assert clipboard_size() == (2 * w, 2 * h)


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
    assert clipboard_size() == (2 * a.box_wh[0], 2 * a.box_wh[1])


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


@pytest.mark.parametrize(
    "odd",
    [
        {"app": b"bytes"},
        {"candidates": {1, 2}},
        {"element": {**button([300, 300, 60, 20]), "label": object()}},
        {"timing_ms": {"elements": np.float32(3.0)}},
        {"skipped": {"ocr": object()}},
    ],
)
def test_an_answer_that_cannot_be_saved_counts_as_a_reading_that_failed(monkeypatch, qt_app, model, capsys, odd):
    """A value that cannot be written would make every write of the record fail, and the file would say for
    good that more is coming."""
    a = make_app(monkeypatch, qt_app, model, collect=Reader(found(**odd)), pin_s=20.0)
    rect = select_region(a, monkeypatch)
    read_screen(a)
    record = latest_selection()
    assert record["enrichment"]["status"] == "skipped" and "not JSON serializable" in record["enrichment"]["reason"]
    assert record["rect"] == rect and Path(record["image"]).is_file() and on_disk(record) == record
    assert a.capture is None and a.unsaved is None
    json.dumps(record)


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


def test_a_record_that_could_not_be_written_once_is_written_a_moment_later(monkeypatch, qt_app, model, capsys):
    """One failed write must not leave the record on disk saying for good that more is coming, while the
    marker and the clipboard already show the control."""
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, collect=reader, pin_s=20.0)
    select_region(a, monkeypatch)
    follow_up(a)
    reader.let_go()
    concurrent.futures.wait([a.reading], timeout=10)
    real, writes, disk_full = app_mod.rewrite_selection, [], [True]

    def flaky(record, latest=True):
        writes.append(dict(record))
        if disk_full[0]:
            raise OSError(28, "No space left on device")
        return real(record, latest=latest)

    monkeypatch.setattr(app_mod, "rewrite_selection", flaky)
    a.step()  # the reading is taken in, and what it found cannot be written
    assert latest_selection()["enrichment"] == {"status": "pending"} and a.state.pin_label == "Export report"
    assert "No space left on device" in capsys.readouterr().out and a.capture is None
    disk_full[0] = False
    tried = len(writes)
    a.clock.t += app_mod.WRITE_AGAIN_S / 2
    a.step()
    assert len(writes) == tried  # not on every turn of the loop
    a.clock.t += app_mod.WRITE_AGAIN_S
    a.step()
    record = latest_selection()
    assert len(writes) == tried + 1 and record["kind"] == "element" and record["enrichment"] == {"status": "done"}
    assert on_disk(record) == record and record["text_lines"] == ["Export report", "Quarterly invoice total"]
    a.clock.t += 10 * app_mod.WRITE_AGAIN_S
    a.step()
    assert len(writes) == tried + 1 and a.unsaved is None  # written, so that is the end of it


def test_a_record_that_can_never_be_written_is_given_up_on(monkeypatch, qt_app, model, capsys):
    a = make_app(monkeypatch, qt_app, model, collect=Reader(in_box()), pin_s=20.0)
    select_region(a, monkeypatch)
    tries = []

    def read_only(record, latest=True):
        tries.append(record["id"])
        raise OSError("read-only file system")

    monkeypatch.setattr(app_mod, "rewrite_selection", read_only)
    read_screen(a)
    first = len(tries)
    for _ in range(40):
        a.clock.t += app_mod.WRITE_AGAIN_S
        a.step()
    assert len(tries) == first + app_mod.WRITE_TRIES and a.unsaved is None
    assert capsys.readouterr().out.count("Could not read or save") == 1


def test_a_record_still_unwritten_at_quitting_gets_one_more_try(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, collect=Reader(in_box()), pin_s=20.0)
    select_region(a, monkeypatch)
    real, failing = app_mod.rewrite_selection, [True]

    def flaky(record, latest=True):
        if failing[0]:
            raise OSError("no space left on device")
        return real(record, latest=latest)

    monkeypatch.setattr(app_mod, "rewrite_selection", flaky)
    read_screen(a)
    assert latest_selection()["enrichment"] == {"status": "pending"}
    failing[0] = False
    a.shutdown()
    assert latest_selection()["kind"] == "element" and latest_selection()["enrichment"] == {"status": "done"}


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


def test_with_snap_claude_is_asked_as_soon_as_the_lookup_names_no_control(monkeypatch, qt_app, model):
    reader = Reader(found(), held=True, early=True)
    a = make_app(monkeypatch, qt_app, model, snap=True, collect=reader, pin_s=20.0)
    calls, let_claude_answer = asked(monkeypatch, CANDIDATES)
    region = select_region(a, monkeypatch)
    assert calls == [] and a.state.status == app_mod.READING_TEXT
    lookup_arrives(a)
    assert a.state.status == app_mod.LOOKING_TEXT and soon(lambda: len(calls) == 1)  # without waiting for the text
    assert latest_selection()["window_title"] == "Invoice - March"

    # Claude answers while the text is still being read. The target says what was read of the window it is
    # in, which is all of the reading a target carries.
    let_claude_answer()
    answer_arrives(a)
    target = latest_selection()
    assert target["kind"] == "target" and target["label"] == "Run button" and target["region_rect"] == region
    assert target["window_title"] == "Invoice - March" and target["enrichment"] == {"status": "done"}
    assert a.capture is not None  # the region is still waiting for its text

    reader.let_go()
    text_arrives(a)
    assert latest_selection() == target and len(a.state.candidates) == 2  # the selection is untouched by it
    region_record = store.load_selection(target["region_image"].split("/")[-1].removesuffix(".png"))
    assert region_record["text_lines"] == ["Export report", "Quarterly invoice total"]
    assert region_record["enrichment"] == {"status": "done"} and a.capture is None


def test_with_snap_a_control_from_the_lookup_is_taken_without_waiting_for_the_text(monkeypatch, qt_app, model):
    reader = Reader(in_box(), held=True, early=True)
    a = make_app(monkeypatch, qt_app, model, snap=True, collect=reader, pin_s=20.0, warp=True)
    calls, _ = asked(monkeypatch, CANDIDATES)
    x, y, w, h = select_region(a, monkeypatch)
    assert a.moved == []  # the pointer waits for the selection to be settled
    lookup_arrives(a)
    target = Rect(x + 100, y + 120, 120, 32)
    assert calls == [] and a.state.region is None
    assert a.state.pin == marker_rect(target, a.screen_w, a.screen_h) and clipboard_size() == (240, 64)
    assert a.moved == [target.center] and a.state.status == "Export report (button) copied · pointer moved · marked"
    reader.let_go()
    text_arrives(a)
    assert calls == [] and latest_selection()["enrichment"] == {"status": "done"}


def test_with_snap_the_pointer_goes_to_a_control_even_when_the_clipboard_is_no_longer_gazebox_s(
    monkeypatch, qt_app, model
):
    """With --snap nothing has been pointed at yet when the control is named, so this is the pointer's first
    move for the selection and not a second one."""
    reader = Reader(in_box(), held=True)
    a = make_app(monkeypatch, qt_app, model, snap=True, collect=reader, pin_s=20.0, warp=True)
    asked(monkeypatch, CANDIDATES)
    x, y, w, h = select_region(a, monkeypatch)
    follow_up(a)
    clipboard = copy_text("my own text")
    reader.let_go()
    read_screen(a)
    assert clipboard.text() == "my own text" and a.moved == [Rect(x + 100, y + 120, 120, 32).center]
    assert a.state.status == "Export report (button) · pointer moved · marked"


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


def one_after_the_other(*readers):
    """Stands in for context.collect over several selections: the first reading is the first reader's, and so on."""
    waiting = list(readers)

    def collect(point, rect, png, early=None, **options):
        return waiting.pop(0)(point, rect, png, early=early, **options)

    return collect


@pytest.mark.parametrize("how", ["escape first", "a new hold"])
def test_with_snap_a_call_left_over_from_the_selection_before_does_not_keep_the_next_one_pending(
    monkeypatch, qt_app, model, how
):
    """Claude is asked about a first selection, and before it answers a second one lands on a clear control,
    which needs no Claude. The second is final when its own reading ends, whatever the first call still does."""
    collect = one_after_the_other(Reader(found()), Reader(in_box()))
    a = make_app(monkeypatch, qt_app, model, snap=True, collect=collect, pin_s=20.0)
    calls, let_claude_answer = asked(monkeypatch, CANDIDATES)
    select_region(a, monkeypatch)
    read_screen(a)
    assert len(calls) == 1 and a.state.status == app_mod.LOOKING_TEXT
    left_over = a.pending
    if how == "escape first":
        a.keys.put(("esc", a.clock.t))
        a.step()
    a.clock.t += 0.5

    select_region(a, monkeypatch, fx=0.6)
    read_screen(a)
    record = latest_selection()
    assert len(calls) == 1 and not left_over.done()  # Claude was not asked again, and has not answered
    assert record["kind"] == "element" and record["text_lines"] == ["Export report", "Quarterly invoice total"]
    assert record["enrichment"] == {"status": "done"} and on_disk(record) == record
    assert a.capture is None  # nothing of it is kept waiting, the screenshot least of all
    # An agent that asks is not told to come back later.
    from gazebox import mcp_server

    assert mcp_server.PENDING_NOTE not in mcp_server.describe(record)["note"]

    let_claude_answer()
    concurrent.futures.wait([left_over], timeout=10)
    a.clock.t += 1.0
    a.step()
    assert latest_selection() == record and a.pending is None and a.state.candidates == []


def test_with_snap_escape_cancels_nothing_for_a_call_that_no_selection_is_waiting_for(monkeypatch, qt_app, model):
    """Esc cancels while Claude is looking. With a call left over from the selection before, Claude is not
    looking at this one, and Esc must not cut its reading short."""
    second = Reader(in_box(), held=True, early=True)
    collect = one_after_the_other(Reader(found()), second)
    a = make_app(monkeypatch, qt_app, model, snap=True, collect=collect)
    _, let_claude_answer = asked(monkeypatch, CANDIDATES)
    select_region(a, monkeypatch)
    read_screen(a)
    assert a.pending is not None
    a.clock.t += 0.5
    try:
        select_region(a, monkeypatch, fx=0.6)
        lookup_arrives(a)
        assert latest_selection()["kind"] == "element"
        a.clock.t += 2.0
        a.step()  # the flash is over: nothing of gazebox's is on screen
        a.keys.put(("esc", a.clock.t))
        a.step()
        second.let_go()
        text_arrives(a)
        record = latest_selection()
        assert record["enrichment"] == {"status": "done"}
        assert record["text_lines"] == ["Export report", "Quarterly invoice total"]
    finally:
        second.let_go()
        let_claude_answer()


def test_with_snap_claude_s_answer_leaves_a_clipboard_alone_that_is_no_longer_gazebox_s(monkeypatch, qt_app, model):
    """Claude takes seconds. Someone who has copied something of their own in that time is at work elsewhere:
    the target becomes the selection, and their clipboard stays theirs, through the taps and the Esc as well."""
    a = make_app(monkeypatch, qt_app, model, snap=True, collect=Reader(found()), pin_s=20.0, warp=True)
    _, let_claude_answer = asked(monkeypatch, CANDIDATES)
    region = select_region(a, monkeypatch)
    read_screen(a)
    assert a.state.status == app_mod.LOOKING_TEXT
    clipboard = copy_text("the user's own words, copied while Claude was looking")
    let_claude_answer()
    answer_arrives(a)
    target = latest_selection()
    assert target["kind"] == "target" and target["label"] == "Run button"  # the selection is the target all the same
    assert clipboard.text() == "the user's own words, copied while Claude was looking"
    assert a.state.status == "your clipboard was left alone · tap = next · Esc = whole region"
    assert a.state.pin is not None and len(a.moved) == 1  # marked, and pointed at: the pointer had not moved yet
    tap(a)
    assert latest_selection()["label"] == "Stop button"
    assert clipboard.text() == "the user's own words, copied while Claude was looking"
    a.keys.put(("esc", a.clock.t))
    a.step()
    assert latest_selection()["kind"] == "region" and latest_selection()["rect"] == region
    assert clipboard.text() == "the user's own words, copied while Claude was looking"
    assert a.state.status.startswith("Whole region; your clipboard was left alone")


def test_with_snap_a_clipboard_that_is_still_gazebox_s_follows_each_candidate_and_the_region(monkeypatch, qt_app, model):
    a = make_app(monkeypatch, qt_app, model, snap=True, collect=Reader(found()), pin_s=20.0)
    _, let_claude_answer = asked(monkeypatch, CANDIDATES)
    select_region(a, monkeypatch)
    read_screen(a)
    let_claude_answer()
    answer_arrives(a)
    assert clipboard_size() == (80, 40) and a.state.status == app_mod.REVIEW_TEXT
    tap(a)
    assert clipboard_size() == (60, 30) and a.state.status == app_mod.REVIEW_TEXT
    a.keys.put(("esc", a.clock.t))
    a.step()
    assert clipboard_size() == (2 * a.box_wh[0], 2 * a.box_wh[1]) and a.state.status == "Region copied · marked"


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
