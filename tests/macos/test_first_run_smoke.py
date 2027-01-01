"""Smoke tests on a real Mac for what first run, the doctor and the app's menu and key listener ask of macOS.

Skipped everywhere else (see mac_gui.py). On GitHub's runners Screen
Recording, Input Monitoring and Accessibility are granted and the camera has
never been asked for, and there is nobody to answer a prompt. So nothing here
asks for the camera, and the other requests are only made where they are
granted already and so show nothing.
"""

import json
import os
import subprocess
import sys

import pytest
from mac_gui import cannot_run_here, requires_mac_gui, run_scenario, smoke_out

from gazebox import macos, permissions, setup

pytestmark = requires_mac_gui


def explain(result) -> str:
    return json.dumps(result, indent=1, default=str)


# ---- what the doctor reads ---------------------------------------------------------------


def run_gazebox(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, GAZEBOX_HOME=str(smoke_out() / "doctor-home"))
    return subprocess.run([sys.executable, "-m", "gazebox", *args], capture_output=True, text=True, env=env, timeout=120)


def test_doctor_json_reads_this_mac():
    done = run_gazebox("doctor", "--json", "--skip-camera")
    (smoke_out() / "doctor_json.txt").write_text(done.stdout + "\n--- stderr\n" + done.stderr)
    report = json.loads(done.stdout)  # nothing but the object on stdout
    for name in permissions.PANES:
        assert report[name] in ("granted", "denied", "not_asked"), explain(report)
    assert report["platform"] == "darwin" and report["supported"] is True, explain(report)
    assert report["macos"] and report["machine"] == "arm64", explain(report)
    # Read without Qt: a size means the Core Graphics call is spelled right.
    screen = report["calibration"]["current_screen"]
    assert isinstance(screen, list) and len(screen) == 2 and min(screen) > 0, explain(report)
    assert report["hotkey"]["problem"] is None, explain(report)  # pynput knows the default key
    assert report["hotkey"]["can_listen"] == (report["input_monitoring"] == "granted"), explain(report)
    assert isinstance(report["skydive"]["installed"], bool) and isinstance(report["secure_input"], bool)
    # No calibration and no face model in this data directory, so it is not ready, and says what is missing.
    assert done.returncode == 1 and {"face_model", "calibration"} <= set(report["missing"]), explain(report)


def test_doctor_prints_a_line_for_each_permission():
    done = run_gazebox("doctor", "--skip-camera")
    (smoke_out() / "doctor.txt").write_text(done.stdout + "\n--- stderr\n" + done.stderr)
    assert done.returncode == 1, done.stdout  # no calibration here
    for title in ("Camera", "Input Monitoring", "Screen Recording", "Accessibility"):
        assert sum(f" {title}: " in line for line in done.stdout.splitlines()) == 1, done.stdout
    assert "screen capture" not in done.stdout and "Traceback" not in done.stderr
    assert "needs: macOS 13 or later on Apple silicon" in done.stdout


def test_version():
    done = run_gazebox("--version")
    assert done.returncode == 0 and done.stdout.startswith("gazebox ")


# ---- the calls the walk-through makes ------------------------------------------------------


@pytest.mark.parametrize("name", ["input_monitoring", "screen_recording"])
def test_a_request_for_what_is_granted_already_goes_through_and_shows_nothing(name):
    probe = getattr(permissions, name)
    if probe() != "granted":
        cannot_run_here(f"{name} is not granted here, so the request would put a prompt on the screen")
    outcome = setup.request_permission(name)
    # None would mean the call is misspelled or missing: request_permission swallows the error.
    assert outcome is not None
    # The call answers with whether the permission is there, which is how the walk-through knows that
    # there is nothing for the user to switch on.
    assert outcome == setup.GRANTED
    assert probe() == "granted"


def test_the_camera_request_exists_under_the_name_gazebox_calls():
    """Looked up and not called: on a runner the prompt would stay on the screen for every test after this one."""
    import AVFoundation

    assert callable(AVFoundation.AVCaptureDevice.requestAccessForMediaType_completionHandler_)
    assert AVFoundation.AVMediaTypeVideo


def test_the_run_loop_can_be_given_a_turn():
    assert macos.pump_run_loop(0.05) is True


def test_installed_apps_are_found_by_bundle_id():
    assert macos.app_installed("com.apple.finder") is True
    assert macos.app_installed("com.example.gazebox.no-such-app") is False
    assert macos.skydive_installed() in (True, False)


def test_the_display_size_read_without_qt_is_the_one_qt_reports():
    """A calibration is saved with Qt's size, and first run compares it with this one."""
    result = run_scenario("display")
    assert result["quartz"] == result["qt"], explain(result)
    assert result["pump_run_loop"] is True, explain(result)


def test_a_part_of_the_screen_grabbed_by_itself_shows_what_a_grab_of_it_all_shows_there():
    """The app looks under a marker by grabbing that part of the screen alone, and compares the look with the
    selection's screenshot, which is a grab of the whole screen. Were the two not the same picture of the
    same place, every marker would go a moment after it went up."""
    part = run_scenario("display")["part"]
    assert "failed" not in part, explain(part)
    # The same place at the same size, and nothing in it that the comparison takes for something else.
    assert part["thumbnails"][0] == part["thumbnails"][1], explain(part)
    assert part["replaced"] is False, explain(part)
    assert part["windows"]["other"] <= part["windows"]["all"] // 50, explain(part)
    print("a grab of the whole screen:", part["whole_shape"], "in", part["whole_ms"], "ms")
    print("a grab of the part alone:", part["part_shape"], "in", part["part_ms"], "ms; cut from the whole:", part["cut_shape"])


def test_the_live_key_test_hears_a_key_with_either_listener():
    result = run_scenario("key_test")
    if result["input_monitoring"] != "granted":
        cannot_run_here("Input Monitoring is not granted here")
    assert result["blocked"] is None, explain(result)
    for backend in ("pynput", "quartz"):
        assert result["posts"].get(backend) == "posted", explain(result)
        assert result[backend].get("result") is True, explain(result)
        assert result[backend]["ms"] < 6000, explain(result)  # heard when it was pressed, not at the time limit
        # And it does not report a key that nobody pressed.
        assert result[f"{backend}_with_no_key"].get("result") is False, explain(result)


# ---- the app: its menu, its key listener, pause ----------------------------------------------


@pytest.mark.parametrize("backend", ["pynput", "quartz"])
def test_the_app_shows_its_menu_hears_the_key_and_pauses(backend):
    result = run_scenario(f"app_{backend}")
    assert result["hide_dock_icon"] is True and result["policy"] == 1, explain(result)
    assert result["menu"]["error"] is None and result["menu"]["visible"] is True, explain(result)
    assert result["menu"]["status"] == "Ready, calibration error 90 px", explain(result)
    assert result["listener"] == {"active": backend, "problem": None, "warning": None, "alive": True}, explain(result)
    # The overlay of an app that has no Dock icon is on screen: the frame of a marker is a few thousand pixels.
    assert isinstance(result["marker_pixels"], int) and result["marker_pixels"] >= 500, explain(result)
    # The tap that was posted reached the app as a tap, and cleared the marker.
    assert result["post"] == "posted" and result["heard"] == ["dismiss"], explain(result)
    assert result["marker_after_tap"] is False, explain(result)
    actions = result["menu_actions"]
    assert actions["paused"] == [True, "Resume tracking", "Paused", ["start", "stop"]], explain(result)
    assert actions["resumed"] == [False, "Pause tracking", ["start", "stop", "start"]], explain(result)
    assert actions["skydive"] == [True, 60.0, True], explain(result)
    assert result["visible_after_shutdown"] is False, explain(result)
