"""The gazebox.context smoke scenarios from tests/macos/, run here as far as they go without a Mac.

What they find can only be judged on a Mac, but a slip in the scenario code
costs a CI round trip to notice. Anywhere else the helper window still opens
(offscreen), the scenario still walks through every step, and gazebox.context
answers each one with nothing.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

import test_app  # noqa: E402
from gazebox import context  # noqa: E402

# The Qt application and a fitted model, as the tests of the app have them.
qt_app, model = test_app.qt_app, test_app.model

pytestmark = pytest.mark.skipif(
    sys.platform == "darwin", reason="on a Mac these scenarios run for real in tests/macos/"
)

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = ROOT / "tests" / "macos" / "gui_scenarios.py"


@pytest.fixture(scope="module")
def scenarios():
    spec = importlib.util.spec_from_file_location("gui_scenarios_under_test", SCENARIOS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(name: str, out_dir: Path) -> dict:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), QT_QPA_PLATFORM="offscreen")
    done = subprocess.run(
        [sys.executable, str(SCENARIOS), name, str(out_dir)], capture_output=True, text=True, env=env, timeout=120
    )
    assert done.returncode == 0, done.stderr[-3000:]
    result = json.loads((out_dir / f"{name}.json").read_text())
    assert "crashed" not in result, json.dumps(result, indent=1)
    return result


def test_the_smoke_tests_ask_for_scenarios_that_exist(scenarios):
    asked = set()
    for test_file in (ROOT / "tests" / "macos").glob("test_*.py"):
        asked |= set(re.findall(r"""(?:run_scenario|report)\(\s*["'](\w+)["']""", test_file.read_text()))
    assert {"gaze_context", "text_recognition", "listener", "app_selection"} <= asked
    assert asked <= set(scenarios.SCENARIOS)


def test_the_helper_window_opens_and_says_where_its_widgets_are(scenarios, tmp_path):
    document = tmp_path / "invoice.txt"
    document.write_text("Quarterly invoice total\n")
    helper, widgets = scenarios.start_helper_window(document)
    try:
        assert helper.poll() is None  # still running, as a window does
        assert set(widgets) == {"label", "button", "field", "secret"}
        assert all(len(box) == 4 and box[2] > 0 and box[3] > 0 for box in widgets.values())
        label, button, field, secret = (widgets[name] for name in ("label", "button", "field", "secret"))
        assert label[1] < button[1] < field[1] < secret[1]
        # Of the ring candidates_near is given, one point reaches up into the button and the rest are on empty window.
        ring = scenarios.ERROR_PX / 2
        assert scenarios.OFF_PX < ring < scenarios.OFF_PX + button[3]
        # collect looks further. As far as it looks, the button is the only control, with room to spare,
        # and the field is still inside the box that is grabbed.
        reach = context.rival_reach() * scenarios.ERROR_PX
        room = scenarios.room_around_gaze(widgets)
        assert room["above"] >= reach + 10 and room["below"] >= reach + 10, room
        assert room["to_box_edge"] >= 10, room
    finally:
        helper.terminate()
        helper.wait(10)


def test_a_helper_that_dies_is_reported_and_not_waited_for(scenarios, tmp_path, monkeypatch):
    monkeypatch.setattr(scenarios, "HELPER_WINDOW", "raise SystemExit(3)")
    with pytest.raises(RuntimeError, match="did not start"):
        scenarios.start_helper_window(tmp_path / "invoice.txt")


def test_the_gaze_context_scenario_runs_to_the_end(scenarios, tmp_path):
    result = run("gaze_context", tmp_path)
    assert set(result["widgets"]) == {"label", "button", "field", "secret"}
    x, y, w, h = result["widgets"]["button"]
    assert result["gaze"] == [x + w / 2, y + h + scenarios.OFF_PX]
    assert len(result["box"]) == 4
    assert result["room"] == scenarios.room_around_gaze(result["widgets"])
    assert result["accessibility"] == "unsupported" and result["ocr_available"] is False
    assert Path(result["document"]).read_text().startswith("Quarterly invoice total")
    # Every lookup ran and found nothing, since nothing here can be asked.
    assert result["window"]["result"] is None
    assert result["first_contact"]["result"] == []
    assert {name: step["result"] for name, step in result["chains"].items()} == dict.fromkeys(result["widgets"], [])
    assert result["candidates"]["result"] == []
    assert result["choice"] == {"ranked": [], "winner": None, "shortlist": []}
    assert result["warm_up"]["started"] is False
    for step in (result["collect"], result["collect_on_secret"]):
        # Without a screen to grab the step fails and says so; with one, the record is empty.
        assert "failed" in step or step["result"]["element"] is None
    assert scenarios.SECRET not in json.dumps(result)


def test_the_text_recognition_scenario_runs_to_the_end(scenarios, tmp_path):
    result = run("text_recognition", tmp_path)
    assert (tmp_path / "ocr_input.png").read_bytes().startswith(b"\x89PNG\r\n")
    assert result["drawn"] == scenarios.OCR_LINES and result["size"] == [900, 260]
    assert result["available"] is False
    assert result["first"]["result"] == [] and result["second"]["result"] == []
    assert "failed" in result["raw_english_first"] and "failed" in result["raw_chinese_first"]
    assert result["chinese_read"] == {"english_first": None, "chinese_first": None}
    assert result["nearest_to_third_line"] == []


# ---- the scenarios of first run and the app -------------------------------------------------


def test_the_display_scenario_runs_to_the_end(tmp_path):
    result = run("display", tmp_path)
    assert result["quartz"] is None and result["pump_run_loop"] is False  # no Core Graphics here
    assert len(result["qt"]) == 2 and min(result["qt"]) > 0
    assert "failed" in result["part"]  # and no screen to grab


def test_a_part_grabbed_by_itself_is_set_beside_the_same_part_of_a_whole_grab(scenarios, monkeypatch):
    """The scenario's own sums, on a made-up screen: the smoke test that reads them passes when the two grabs
    show the same thing, and fails when the part that was grabbed by itself is of another place."""
    import numpy as np

    from gazebox import capture

    monkeypatch.syspath_prepend(str(ROOT / "tests" / "macos"))
    import test_first_run_smoke as smoke

    width, height = 1024, 768
    cells = np.random.default_rng(3).integers(0, 256, (height // 3 + 1, width // 3 + 1, 3), dtype=np.uint8)
    screen = np.kron(cells, np.ones((3, 3, 1), dtype=np.uint8))[:height, :width]
    monkeypatch.setattr(capture, "grab_primary", lambda: screen)
    monkeypatch.setattr(capture, "grab_part", lambda rect: capture.crop(screen, rect, 1.0))
    same = scenarios.part_beside_whole(width, height)
    assert same["rect"] == [347, 219, 330, 330] and same["whole_shape"] == [768, 1024, 3]
    assert same["part_shape"] == same["cut_shape"] == [330, 330, 3] and same["thumbnails"][0] == same["thumbnails"][1]
    assert same["replaced"] is False and same["windows"]["other"] == 0 and same["windows"]["showing"] > 0
    monkeypatch.setattr(smoke, "run_scenario", lambda name: {"part": same})
    smoke.test_a_part_of_the_screen_grabbed_by_itself_shows_what_a_grab_of_it_all_shows_there()

    # A part taken from somewhere else: the smoke test says so.
    monkeypatch.setattr(capture, "grab_part", lambda rect: capture.crop(screen[::-1, ::-1], rect, 1.0))
    elsewhere = scenarios.part_beside_whole(width, height)
    assert elsewhere["replaced"] is True
    monkeypatch.setattr(smoke, "run_scenario", lambda name: {"part": elsewhere})
    with pytest.raises(AssertionError):
        smoke.test_a_part_of_the_screen_grabbed_by_itself_shows_what_a_grab_of_it_all_shows_there()
    # And a grab that fails is reported, not raised.
    monkeypatch.setattr(capture, "grab_part", lambda rect: (_ for _ in ()).throw(OSError("no screen")))
    failed = scenarios.part_beside_whole(width, height)
    assert "no screen" in failed["failed"] and failed["of_the_whole"] is False
    json.dumps(failed)


def test_the_key_test_scenario_runs_to_the_end(tmp_path):
    """There is no keyboard to listen to here, so every step reports why it could not, and none of them hangs."""
    result = run("key_test", tmp_path)
    assert result["input_monitoring"] == "unsupported" and result["blocked"] is None
    for backend in ("pynput", "quartz"):
        assert set(result[backend]) & {"result", "failed"} and set(result[f"{backend}_with_no_key"]) & {"result", "failed"}
        assert result[backend].get("result") is not True


@pytest.mark.parametrize("backend", ["pynput", "quartz"])
def test_the_app_scenario_runs_to_the_end(tmp_path, backend):
    """With no keyboard and no menu bar here, what is left is the app, its pause and its Skydive switch."""
    result = run(f"app_{backend}", tmp_path)
    assert result["backend"] == backend and result["hide_dock_icon"] is False
    assert "no menu bar" in result["menu"]["error"] and result["menu"]["visible"] is False
    assert result["menu"]["status"] == "Ready, calibration error 90 px"
    assert result["heard"] == []  # nothing was posted that anything could hear
    assert result["marker_after_tap"] is True and "marker_pixels" in result  # so the marker stays, and was looked for
    actions = result["menu_actions"]
    assert actions["paused"] == [True, "Resume tracking", "Paused", ["start", "stop"]]
    assert actions["resumed"] == [False, "Pause tracking", ["start", "stop", "start"]]
    assert actions["skydive"] == [True, 60.0, True]  # the switch in the menu: marked for Skydive, for a minute


SELECTION_STEPS = [
    "start", "warm_up", "hold", "reading", "marked", "tapped", "second_helper", "second_hold", "second_reading",
    "second_marked", "window_closed",
]  # fmt: skip


@pytest.fixture(scope="module")
def selection_run(tmp_path_factory):
    """The selection scenario, run once here: (what it reported, where it wrote)."""
    out_dir = tmp_path_factory.mktemp("app_selection")
    return run("app_selection", out_dir), out_dir


def test_the_selection_scenario_runs_to_the_end(scenarios, selection_run):
    """The whole app on two selections. Here the keys are put on its queue and the screenshot is made up, and
    there is nothing to read the screen with; the hold, the capture, the saved files and the marker are real."""
    result, tmp_path = selection_run
    assert "failed" not in result and "failed" not in result["second"], json.dumps(result, indent=1)
    assert [step[0] for step in result["steps"]] == SELECTION_STEPS
    assert result["heard"] == ["select_start", "select_end", "dismiss"]
    warm_up = result["warm_up"]
    assert warm_up["started"] is False and warm_up["finished"] is True and warm_up["s"] >= 0
    assert result["first_contact"]["result"] == []
    assert result["accessibility"] == "unsupported" and result["ocr_available"] is False
    assert result["box_wh"] == [scenarios.BOX_PX, scenarios.BOX_PX]
    # What start-up printed is kept: on a Mac it shows whether the app, starting cold, found what it reads with.
    said = result["start_text"]
    assert said.startswith("gazebox running.") and said.rstrip().endswith("Ctrl+C to quit.") and result["start_s"] >= 0
    assert "Each selection is kept in" in said and "Text recognition" not in said and "Accessibility" not in said
    # Nobody is in front here: the app notes nobody, and never asks for anybody to be given the front back.
    nobody = {"pid": None, "name": None}
    assert result["front"] == {
        "own_pid": result["front"]["own_pid"], "before": nobody, "noted": None, "started": nobody, "selected": nobody,
        "handed_back": None,
    }  # fmt: skip
    assert isinstance(result["front"]["own_pid"], int) and result["front"]["own_pid"] != result["helper_pid"]

    # The synthetic calibration puts the gaze where the scenario means it to be, to the pixel.
    button, gaze = result["widgets"]["button"], result["gaze"]
    assert gaze == [button[0] + button[2] / 2, button[1] + button[3] + scenarios.OFF_PX]
    saved = result["saved_at_release"]
    x, y, w, h = saved["rect"]
    assert saved["kind"] == "region" and saved["rect"] == result["box_while_held"]
    assert abs(x + w / 2 - gaze[0]) <= 1 and abs(y + h / 2 - gaze[1]) <= 1
    assert x <= button[0] and y <= button[1] and button[0] + button[2] <= x + w and button[1] + button[3] <= y + h

    # Nothing can be read here, and the record says so; the picture of the screen is kept all the same.
    record = result["record"]
    assert record["id"] == saved["id"] and record["kind"] == "region" and record["rect"] == saved["rect"]
    assert record["enrichment"]["status"] == "skipped" and "macOS" in record["enrichment"]["reason"]
    crops = result["crops"]
    assert crops["image"]["wh"] == [2 * w, 2 * h] and crops["image"]["spread"] > 2  # 2 px to the point, not blank
    assert crops["image"]["box_edge"] < 0.1  # and nothing of the box on its edge
    assert crops["region_image"] is None and max(crops["context_image"]["wh"]) <= 1568
    assert sorted(name.split("/", 1)[1] for name in result["home"] if name.startswith("selections/")) == sorted(
        [f"{record['id']}.json", f"{record['id']}.png", Path(record["context_image"]).name]
    )

    # The marker went up on the selection and the tap took it down. A made-up screenshot shows neither.
    assert result["marked"]["pin"] == saved["rect"] and result["marked"]["pin_label"] == ""
    assert result["cleared"]["pin"] is None
    # While the marker was up the app looked at what it framed, on its own thread, and the look came back.
    looked = {"watching": True, "has_reference": True, "look_failed": False}
    assert result["marked"]["watch"] == looked
    assert result["marked"]["scale"] == 2.0 and result["marked"]["marker_pixels"] == 0
    for name in ("selection_marked.png", "selection_cleared.png"):
        assert (tmp_path / name).read_bytes().startswith(b"\x89PNG\r\n")
    assert result["clipboard_wh"] == [2 * w, 2 * h] and "named_s" not in result  # the box's crop, as copied

    # The second selection, in a helper window opened in place of the first.
    second = result["second"]
    assert second["helper_pid"] != result["helper_pid"] and set(second["widgets"]) == set(result["widgets"])
    assert second["gaze"] == gaze and second["heard"] == ["select_start", "select_end"]
    again = second["record"]
    assert again["id"] != record["id"] and again["kind"] == "region" and again["rect"] == saved["rect"]
    assert again["enrichment"]["status"] == "skipped" and second["named"] is False and "named_s" not in second
    assert second["pin"] == again["rect"]
    # Its marker stayed for the two seconds it was left up. Then the window was closed, which a made-up
    # screenshot does not show: the marker is still there, and nothing was said about it going.
    assert second["watch"] == looked and second["pin_before_close"] == second["pin"]
    assert second["pin_after_close"] == second["pin"] and second["said_why"] is False
    assert second["watch_after_close"] == looked and second["waited_s"] >= 1.0
    assert (tmp_path / "selection_window_closed.png").read_bytes().startswith(b"\x89PNG\r\n")


def as_on_a_mac(linux: dict) -> dict:
    """The report of the selection scenario as a Mac would give it, made from the one it gave here.

    On a Mac the screen is read: the first selection becomes the button, its
    marker and the clipboard move onto it, and the second selection is made
    in a window that was never asked anything before.
    """
    import copy

    from gazebox.selection import Rect, marker_rect

    report = copy.deepcopy(linux)
    saved = report["saved_at_release"]
    saved["enrichment"] = {"status": "pending"}
    button = [int(value) for value in report["widgets"]["button"]]
    folder, selection = str(Path(saved["image"]).parent), saved["id"]
    element = {"label": "Export report (button)", "role": "AXButton", "title": "Export report", "frame": button}
    picture = Path(report["record"]["context_image"]).name
    read = {
        "app": {"name": "Python", "bundle_id": "org.python.python", "pid": report["helper_pid"]},
        "window_title": "Probe Window - invoice.txt",
        "url": None,
        "document": "/Users/runner/smoke-out/invoice.txt",
        "element": element,
        "element_path": ["Probe Window - invoice.txt (window)", "Export report (button)"],
        "candidates": [element],
        "text_lines": ["Export report", "refund amount 30.00"],
        "enrichment_ms": {"elements": 16, "ocr": 377},
        "enrichment": {"status": "done"},
    }
    record = report["record"] = {
        **report["record"],
        **read,
        "kind": "element",
        "rect": button,
        "label": "Export report (button)",
        "image": f"{folder}/{selection}.element.png",
        "region_rect": saved["rect"],
        "region_image": saved["image"],
    }
    scale = record["context_scale"]
    record["context_rect"] = [round(button[0] * scale), round(button[1] * scale), 10, 10]
    report.update(
        accessibility="granted", screen_recording="granted", ocr_available=True, named_s=0.1,
        listener={"active": "pynput", "problem": None},
        warm_up={"started": True, "finished": True, "s": 2.4},
        first_contact={"result": [], "ms": 123.4},
        start_text=report["start_text"].replace(
            ". --no-context keeps the crop alone.",
            ", and what gazebox reads at the spot (app, window title, page or file, the control, the text in the "
            "box). --no-context keeps the crop alone.\nWhen it is clear which control you looked at, the selection "
            "becomes that control (--no-snap-elements keeps the box).",
        ),
    )  # fmt: skip
    # Qt brought the scenario's process to the front as its event loop started, and the app gave the front back.
    helper = {"pid": report["helper_pid"], "name": "Python"}
    report["front"].update(
        before=dict(helper), noted=report["helper_pid"], started=dict(helper), selected=dict(helper), handed_back=True
    )
    pin = marker_rect(Rect(*button), *report["screen"]).as_list()
    report["marked"].update(pin=pin, pin_label="Export report", marker_pixels=6400)
    report["clipboard_wh"] = [2 * button[2], 2 * button[3]]
    report["crops"]["image"] = {
        "path": record["image"], "wh": [2 * button[2], 2 * button[3]], "spread": 40.0, "box_edge": 0.0
    }  # fmt: skip
    report["crops"]["region_image"] = {
        "path": saved["image"], "wh": [2 * saved["rect"][2], 2 * saved["rect"][3]], "spread": 60.0, "box_edge": 0.0
    }  # fmt: skip
    report["home"] = ["latest.json"] + [
        f"selections/{name}" for name in (f"{selection}.json", f"{selection}.png", f"{selection}.element.png", picture)
    ]
    # The second window had never been asked: here its button was not named in time, which is allowed.
    late = {"elements": "The app did not answer in time, so no single element is named. If it was busy, select again."}
    report["second"]["record"].update(read, element=None, element_path=None, candidates=[])
    report["second"]["record"]["enrichment"] = {"status": "done", "left_out": late}
    # On a real screen the window that was closed is gone from under the marker, and the marker with it.
    report["second"].update(pin_after_close=None, waited_s=1.35, said_why=True)
    return report


def test_the_selection_smoke_tests_hold_together_on_a_report_shaped_like_a_mac_s(selection_run, monkeypatch):
    """The smoke tests only run on a Mac, where a slip in them costs a round trip through CI. Their own code is
    run here on a made-up report: they pass on one a Mac could give, and each notices what it is there for."""
    import copy

    monkeypatch.syspath_prepend(str(ROOT / "tests" / "macos"))
    import test_selection_smoke as smoke

    good = as_on_a_mac(selection_run[0])
    tests = {name: fn for name, fn in vars(smoke).items() if name.startswith("test_")}
    assert len(tests) == 10

    def failing(report) -> set:
        monkeypatch.setitem(smoke._reports, "app_selection", report)
        failed = set()
        for name, fn in tests.items():
            try:
                fn()
            except AssertionError:
                failed.add(name)
        return failed

    assert failing(good) == set()
    # A second selection whose button was named in time passes as well: that part is reported, not asserted.
    named = copy.deepcopy(good)
    named["second"].update(named=True, named_s=0.1)
    named["second"]["record"].update(kind="element", label="Export report (button)", enrichment={"status": "done"})
    named["second"]["record"]["region_rect"] = named["second"]["record"]["rect"]
    assert failing(named) == set()

    def broken(change) -> set:
        report = copy.deepcopy(good)
        change(report)
        return failing(report)

    assert broken(lambda r: r["record"].update(kind="region", label=None)) == {
        "test_the_record_names_the_window_and_then_the_button"
    }
    # The marker and the screen under it: a look that failed, a marker that went by itself, one that never went.
    closed = "test_the_marker_stays_while_the_window_is_there_and_goes_when_it_is_closed"
    assert broken(lambda r: r["marked"]["watch"].update(look_failed=True)) == {
        "test_the_marker_is_on_the_button_and_a_tap_takes_it_away"
    }
    assert broken(lambda r: r["second"]["watch"].update(has_reference=False)) == {closed}
    assert broken(lambda r: r["second"].update(pin_before_close=None)) == {closed}
    assert broken(lambda r: r["second"].update(pin_after_close=r["second"]["pin"], said_why=False)) == {closed}
    assert broken(lambda r: r["second"]["watch_after_close"].update(look_failed=True)) == {closed}
    assert "test_the_marker_is_on_the_button_and_a_tap_takes_it_away" in broken(
        lambda r: r["cleared"].update(marker_pixels=5000)
    )
    assert broken(lambda r: r.update(clipboard_wh=r["crops"]["region_image"]["wh"])) == {
        "test_the_clipboard_holds_the_button_s_crop"
    }
    # The selection box still on the screen when the screenshot was taken: its line is all round the crop.
    assert broken(lambda r: r["crops"]["region_image"].update(box_edge=0.97)) == {
        "test_the_saved_crops_are_what_the_rects_and_the_screen_scale_imply_and_not_blank"
    }
    not_installed = "Text recognition is not installed, so the text in a selection is not read.\n"
    assert broken(lambda r: r.update(start_text=r["start_text"] + not_installed)) == {
        "test_starting_cold_the_app_finds_what_it_reads_the_screen_with"
    }
    # A runner has Screen Recording, so an app that says it is off has read the permission wrong.
    no_capture = "\nScreen Recording is off for Terminal, so a capture shows only the desktop picture.\n"
    assert broken(lambda r: r.update(start_text=r["start_text"] + no_capture)) == {
        "test_starting_cold_the_app_finds_what_it_reads_the_screen_with"
    }
    assert broken(lambda r: r["second"]["record"].update(enrichment={"status": "pending"})) == {
        "test_the_first_selection_in_an_app_nobody_has_asked_before_is_saved_and_settled"
    }
    # What went wrong with the second selection is said by the two tests that need it, and by no other.
    assert broken(lambda r: r["second"].update(failed={"in": "second_helper", "error": "the helper did not start"})) == {
        "test_the_first_selection_in_an_app_nobody_has_asked_before_is_saved_and_settled", closed
    }
    # So is a run that was stopped before the second selection began.
    assert broken(lambda r: r.update(second={})) == {
        "test_the_first_selection_in_an_app_nobody_has_asked_before_is_saved_and_settled", closed
    }
    assert "test_the_scenario_ran_to_its_end_on_a_mac_that_lets_it" in broken(
        lambda r: r.update(listener={"active": None, "problem": "gazebox cannot see the hold key"})
    )
    # Who has the keyboard: gazebox itself in front once it has started, or after a selection, is what the
    # test of the front is there for. So is an app that gazebox did not note, and a question that failed.
    front = "test_the_app_that_was_in_front_is_still_in_front_when_gazebox_has_started_and_after_a_selection"
    assert broken(lambda r: r["front"]["started"].update(pid=r["front"]["own_pid"], name="Python")) == {front}
    assert broken(lambda r: r["front"]["selected"].update(pid=r["front"]["own_pid"], name="Python")) == {front}
    assert broken(lambda r: r["front"].update(noted=None)) == {front}
    assert broken(lambda r: r["front"].update(before={"pid": 321, "name": "Finder"})) == {front}
    assert broken(lambda r: r["front"].update(started={"failed": "RuntimeError('could not ask who is in front')"})) == {front}
    assert broken(lambda r: r["front"].update(selected=None)) == {front}  # the scenario never got that far
    # What macOS answered is printed for whoever reads the run, and not asserted: a Qt that no longer
    # takes the front leaves nothing to give back.
    assert broken(lambda r: r["front"].update(handed_back=None)) == set()


def test_who_is_in_front_is_asked_in_a_process_of_its_own(scenarios, tmp_path, monkeypatch):
    """The question itself only runs on a Mac. Here it is put to a made-up AppKit, to see that the little
    program runs and that its answer is read right, a name with a space in it included."""
    assert scenarios.app_in_front() == {"pid": None, "name": None}  # not a Mac: nothing is asked
    (tmp_path / "AppKit.py").write_text(
        "class App:\n"
        "    def processIdentifier(self): return 4242\n"
        "    def localizedName(self): return 'Visual Studio Code'\n"
        "class NSWorkspace:\n"
        "    @staticmethod\n"
        "    def sharedWorkspace(): return NSWorkspace()\n"
        "    def frontmostApplication(self): return App()\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setattr(scenarios.sys, "platform", "darwin")
    assert scenarios.app_in_front() == {"pid": 4242, "name": "Visual Studio Code"}
    # No app in front, or no AppKit: the scenario is told, and reports it in place of an answer.
    (tmp_path / "AppKit.py").write_text("raise ImportError('no AppKit here')\n")
    with pytest.raises(RuntimeError, match="could not ask who is in front"):
        scenarios.app_in_front()
    assert "failed" in scenarios.guarded(scenarios.app_in_front)


def test_the_calibration_made_for_the_selection_scenario_is_exact(scenarios):
    import numpy as np

    from gazebox.selection import HoldEstimator
    from gazebox import config

    screen = (1512, 982)
    model = scenarios.synthetic_calibration(screen, scenarios.ERROR_PX, scenarios.BOX_PX)
    for point in ((410.5, 318.0), (0.0, 0.0), (1511.0, 981.0), (756.0, 491.0)):
        assert model.predict_point(scenarios.gaze_features(point, screen)) == pytest.approx(point, abs=1e-6)
    assert model.error_px == scenarios.ERROR_PX
    assert HoldEstimator(config.Settings(), screen, model.axis_rms()).box_wh == (scenarios.BOX_PX, scenarios.BOX_PX)
    assert np.allclose(model.head_reference(), scenarios.HEAD)  # the head it reports is where it "calibrated"


def test_the_stand_in_tracker_hands_over_frames_at_a_camera_s_pace(scenarios, monkeypatch):
    clock = {"t": 100.0}
    monkeypatch.setattr(scenarios.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(scenarios.SteadyGaze, "features", None)
    tracker = scenarios.SteadyGaze(0)
    assert tracker.drain() == [] and tracker.error is None  # no gaze to report yet
    monkeypatch.setattr(scenarios.SteadyGaze, "features", "the features")
    assert tracker.drain() == [(100.0, "the features")]
    clock["t"] += 0.016  # the app asks again one step later
    assert tracker.drain() == []
    clock["t"] += 0.02
    assert tracker.drain() == [(100.036, "the features")]


def test_box_on_the_edge_tells_a_crop_taken_with_the_box_up_from_a_clean_one(scenarios, monkeypatch, qt_app, model):
    """Measured on what the overlay really paints: a desktop, the box on it, and the crop the app would cut."""
    import cv2
    import numpy as np

    from gazebox.capture import crop
    from gazebox.overlay import OverlayState
    from gazebox.selection import Rect

    a = test_app.make_app(monkeypatch, qt_app, model)
    rect = Rect(a.screen_w // 2 - 150, a.screen_h // 2 - 120, 300, 240)
    for pixels_per_point in (2, 1):  # a laptop's own screen, and a runner's
        for seed in (1, 2):
            desktop = test_app.picture(a, seed)
            a.overlay.state = OverlayState(box=rect)
            with_the_box = test_app.screen_with_overlay(a, desktop)
            a.overlay.state = OverlayState()
            clean = test_app.screen_with_overlay(a, desktop)
            if pixels_per_point == 1:
                with_the_box, clean = with_the_box[::2, ::2], clean[::2, ::2]

            def saved(frame):
                return cv2.cvtColor(crop(np.ascontiguousarray(frame), rect, pixels_per_point), cv2.COLOR_RGB2BGR)

            assert scenarios.box_on_the_edge(saved(with_the_box)) > 0.8
            assert scenarios.box_on_the_edge(saved(clean)) < 0.02
    # A made-up screenshot, as the scenario has it anywhere but on a Mac, is clean as well.
    made_up = scenarios.made_up_screen(400, 300)
    assert scenarios.box_on_the_edge(cv2.cvtColor(crop(made_up, Rect(50, 40, 200, 150), 2.0), cv2.COLOR_RGB2BGR)) < 0.1


def test_marker_pixels_counts_the_marker_colour_around_a_rect(scenarios):
    import numpy as np

    from gazebox import config

    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    frame[100:110, 200:300] = config.MARKER_RGB  # 1000 px of marker, at 2 px to the point
    assert scenarios.marker_pixels(frame, [100, 50, 50, 5], 2.0) == 1000
    assert scenarios.marker_pixels(frame, [100, 50, 50, 5], 2.0, pad=0) == 1000
    assert scenarios.marker_pixels(frame, [200, 150, 20, 20], 2.0, pad=10) == 0
    frame[100:110, 200:300] = (250, 6, 160)  # a display's colour profile shifts it a little
    assert scenarios.marker_pixels(frame, [100, 50, 50, 5], 2.0) == 1000


def test_the_smoke_tests_of_first_run_ask_for_their_scenarios(scenarios):
    text = (ROOT / "tests" / "macos" / "test_first_run_smoke.py").read_text()
    asked = set(re.findall(r"""run_scenario\(\s*f?["']([\w{}]+)["']""", text))
    assert asked == {"display", "key_test", "app_{backend}"}
    assert {"display", "key_test", "app_pynput", "app_quartz"} <= set(scenarios.SCENARIOS)
