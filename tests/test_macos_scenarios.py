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

from gazebox import context  # noqa: E402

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
    assert {"gaze_context", "text_recognition", "listener"} <= asked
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
    assert actions["skydive"] == [True, 20.0, True]


def test_the_smoke_tests_of_first_run_ask_for_their_scenarios(scenarios):
    text = (ROOT / "tests" / "macos" / "test_first_run_smoke.py").read_text()
    asked = set(re.findall(r"""run_scenario\(\s*f?["']([\w{}]+)["']""", text))
    assert asked == {"display", "key_test", "app_{backend}"}
    assert {"display", "key_test", "app_pynput", "app_quartz"} <= set(scenarios.SCENARIOS)
