"""First run: which step comes next, the walk through the steps, the doctor's report, and the pid file.

Everything the walk-through does to a machine goes through setup.System, so
here it walks a made-up Mac whose user answers from a script.
"""

import json
import os
import pathlib
import subprocess
import sys
import time
import types

import pytest

import made_up_mac
from gazebox import __version__, config, hotkey, macos, permissions, setup, tracker
from made_up_mac import CALIBRATION, HOST, HOTKEY, NO_CALIBRATION, everything_in_place, facts, save_calibration

ROOT = pathlib.Path(__file__).resolve().parents[1]
# What setup.System really does, kept from before conftest puts its refusals in the way of each test.
REAL_SYSTEM = dict(vars(setup.System))

NOTHING_SET_UP = dict(
    camera="not_asked",
    input_monitoring="not_asked",
    screen_recording="denied",  # macOS has no "not asked" for this one
    face_model={"path": "/m", "present": False},
    calibration=NO_CALIBRATION,
)


# ---- which step is next -------------------------------------------------------------


def test_with_everything_in_place_there_is_nothing_to_do():
    assert setup.unmet(facts()) == [] and setup.next_step(facts()) is None


def test_with_nothing_set_up_the_steps_come_in_the_order_that_pays_off_early():
    report = facts(**NOTHING_SET_UP)
    # Calibration needs only the camera, so it comes before the other two permissions.
    assert setup.unmet(report) == ["camera", "face_model", "calibration", "input_monitoring", "screen_recording"]
    assert setup.next_step(report) == ("camera", "request")
    assert setup.STEPS == (
        "platform", "camera", "face_model", "calibration", "input_monitoring", "key_test", "screen_recording",
    )  # fmt: skip


@pytest.mark.parametrize(
    "missing, step",
    [
        ({"camera": "not_asked"}, ("camera", "request")),
        ({"face_model": {"path": "/m", "present": False}}, ("face_model", "download")),
        ({"calibration": NO_CALIBRATION}, ("calibration", "calibrate")),
        ({"calibration": dict(CALIBRATION, current_screen=[1728, 1117], for_this_screen=False)}, ("calibration", "calibrate")),
        ({"calibration": dict(CALIBRATION, usable=False, problem="from another version")}, ("calibration", "calibrate")),
        ({"input_monitoring": "not_asked"}, ("input_monitoring", "request")),
        ({"input_monitoring": "denied"}, ("input_monitoring", "settings")),
        ({"hotkey": dict(HOTKEY, test_due=True)}, ("key_test", "listen")),
        ({"screen_recording": "denied"}, ("screen_recording", "request")),
        ({"supported": False, "unsupported": "gazebox needs macOS."}, ("platform", "notice")),
    ],
    ids=["camera", "face-model", "no-calibration", "other-screen", "unusable-calibration", "input-monitoring",
         "input-monitoring-denied", "key-not-tried", "screen-recording", "platform"],
)  # fmt: skip
def test_each_single_thing_missing_is_the_step_taken(missing, step):
    report = facts(**missing)
    assert setup.unmet(report) == [step[0]] and setup.next_step(report) == step


def test_the_key_is_tried_once_input_monitoring_is_on_and_before_screen_recording_is_asked_for():
    owed = dict(HOTKEY, test_due=True)
    # With the permission off there is no key to try yet: the permission is the step.
    report = facts(input_monitoring="not_asked", screen_recording="denied", hotkey=owed)
    assert setup.unmet(report) == ["input_monitoring", "screen_recording"]
    assert setup.next_step(report) == ("input_monitoring", "request")
    assert setup.next_step(report, skipped={"input_monitoring"}) == ("screen_recording", "request")
    # A run later, the permission on and nothing else changed: the trial is still owed, and comes first.
    report = facts(screen_recording="denied", hotkey=owed)
    assert setup.unmet(report) == ["key_test", "screen_recording"]
    assert setup.next_step(report) == ("key_test", "listen")
    assert setup.next_step(report, skipped={"key_test"}) == ("screen_recording", "request")
    # A permission that cannot be read is not held against the key either.
    assert setup.next_step(facts(input_monitoring="unknown", hotkey=owed)) == ("key_test", "listen")
    # A report from before this fact existed owes nothing.
    assert setup.unmet(facts(hotkey={k: v for k, v in HOTKEY.items() if k != "test_due"})) == []


def test_calibration_is_passed_over_for_as_long_as_the_face_model_it_needs_is_missing():
    """The window cannot follow a face without the model, and would only try the download once more."""
    report = facts(face_model={"path": "/m", "present": False}, calibration=NO_CALIBRATION, screen_recording="denied")
    assert setup.unmet(report) == ["face_model", "calibration", "screen_recording"]
    assert setup.next_step(report) == ("face_model", "download")
    assert setup.next_step(report, skipped={"face_model"}) == ("screen_recording", "request")
    assert setup.next_step(report, skipped={"face_model", "screen_recording"}) is None


def test_calibration_is_passed_over_while_the_camera_is_switched_off():
    """The window could only say that the camera is off, which the camera step has said already."""
    report = facts(camera="denied", calibration=NO_CALIBRATION, screen_recording="denied")
    assert setup.next_step(report) == ("camera", "settings")
    assert setup.next_step(report, skipped={"camera"}) == ("screen_recording", "request")
    assert setup.cannot_start(report) == (
        "gazebox cannot start without a calibration, and a calibration needs the camera, which is off for Terminal. "
        "Turn it on in System Settings > Privacy & Security > Camera, then run `gazebox` again: it carries on from here."
    )
    # A camera macOS has not been asked about is another matter: the calibration window asks.
    waiting = facts(camera="not_asked", calibration=NO_CALIBRATION)
    assert setup.next_step(waiting, skipped={"camera"}) == ("calibration", "calibrate")


def test_s_at_a_camera_that_is_off_opens_no_calibration_window_and_says_why_gazebox_cannot_start():
    mac = Machine(camera="denied", calibration=NO_CALIBRATION)
    user = User(mac, "s")
    assert walk(mac, user) is False
    assert did(mac) == [("open", "camera")]  # no ("calibrate", ...)
    assert user.said[-1].startswith("gazebox cannot start without a calibration, and a calibration needs the camera")


def test_gazebox_cannot_start_without_the_face_model_or_a_calibration_that_loads():
    assert setup.cannot_start(facts()) is None
    # The wrong screen and a missing permission are the user's call: the app starts and says what it cannot do.
    assert setup.cannot_start(facts(calibration=dict(CALIBRATION, for_this_screen=False), camera="denied")) is None
    no_model = setup.cannot_start(facts(face_model={"path": "/m", "present": False}, calibration=NO_CALIBRATION))
    assert no_model == (
        "gazebox cannot start without the face model. Run `gazebox` again when the download can work: "
        "it carries on from here."
    )
    for calibration in (NO_CALIBRATION, dict(CALIBRATION, usable=False, problem="from another version")):
        assert setup.cannot_start(facts(calibration=calibration)) == (
            "gazebox cannot start without a calibration. Run `gazebox` again and it takes you through one."
        )


def test_a_denied_camera_is_sent_to_system_settings_and_not_asked_for_again():
    # macOS shows its prompt once. After a no, asking again shows nothing.
    assert setup.next_step(facts(camera="denied")) == ("camera", "settings")


def test_a_permission_is_requested_once_and_then_it_is_the_settings_page():
    report = facts(camera="not_asked", screen_recording="denied")
    assert setup.next_step(report, requested={"camera"}) == ("camera", "settings")
    report = facts(screen_recording="denied")
    assert setup.next_step(report) == ("screen_recording", "request")
    assert setup.next_step(report, requested={"screen_recording"}) == ("screen_recording", "settings")


def test_a_skipped_step_is_passed_over_and_the_rest_keep_their_order():
    report = facts(**NOTHING_SET_UP)
    assert setup.next_step(report, skipped={"camera"}) == ("face_model", "download")
    assert setup.next_step(report, skipped={"camera", "face_model", "calibration"}) == ("input_monitoring", "request")
    assert setup.next_step(report, skipped=set(setup.STEPS)) is None


@pytest.mark.parametrize("status", ["unknown", "unsupported"])
def test_a_permission_that_cannot_be_read_is_not_held_against_the_user(status):
    report = facts(camera=status, input_monitoring=status, screen_recording=status)
    assert setup.unmet(report) == []


def test_a_calibration_whose_screen_cannot_be_compared_counts_as_fine():
    assert setup.unmet(facts(calibration=dict(CALIBRATION, current_screen=None, for_this_screen=None))) == []


def test_accessibility_is_never_a_step():
    assert setup.unmet(facts(accessibility="denied")) == [] and "accessibility" not in setup.STEPS
    assert "accessibility" not in setup.REQUIRED_PERMISSIONS


# ---- the walk-through on a made-up Mac --------------------------------------------------


class Machine:
    """A Mac for the walk-through to walk: what it reports, and a log of what was done to it."""

    def __init__(self, **state):
        self.state = facts(**state)
        self.log = []
        self.calibrations = [0]  # exit codes of the calibration window, in turn
        self.downloads = []  # an exception for each download that fails, in turn
        self.key = [True]  # whether the key is heard, in turn
        self.requests = []  # what comes of each request, in turn; after these, "asked"
        self.blocked = None
        self.fresh_screen_recording = None  # what a new process says; None: what this one says

    def report(self):
        return facts(**{k: v for k, v in self.state.items() if k not in ("missing", "ready")})

    def request(self, name):
        self.log.append(("request", name))
        return self.requests.pop(0) if self.requests else setup.ASKED

    def set_key_test_due(self, due):
        self.state["hotkey"]["test_due"] = due

    def open_settings(self, name):
        self.log.append(("open", name))
        return True

    def download_model(self):
        self.log.append(("download",))
        if self.downloads:
            failure = self.downloads.pop(0)
            if failure is not None:
                raise failure
        self.state["face_model"] = {"path": "/m", "present": True}

    def calibrate(self):
        code = self.calibrations.pop(0) if self.calibrations else 0
        self.log.append(("calibrate", code))
        if code == 0:
            self.state["calibration"] = dict(CALIBRATION)
        return code

    def key_heard(self, seconds):
        self.log.append(("key_test", seconds))
        return self.key.pop(0) if self.key else True

    def key_blocked(self):
        return self.blocked

    def screen_recording_now(self):
        self.log.append(("fresh_process",))
        return self.fresh_screen_recording or self.state["screen_recording"]


class User:
    """Answers the walk-through's questions from a script. An answer may be a function that acts on the Mac first."""

    def __init__(self, machine, *answers):
        self.machine, self.answers = machine, list(answers)
        self.said, self.asked = [], []

    def say(self, text):
        self.said.append(text)

    def ask(self, prompt):
        self.asked.append(prompt)
        self.machine.log.append(("ask",))
        assert self.answers, f"asked more often than the script answers: {prompt}"
        answer = self.answers.pop(0)
        return answer(self.machine) if callable(answer) else answer

    @property
    def heard(self):
        return "\n".join(self.said + self.asked)


def allow(*names):
    """The user switches these permissions on, then presses Enter."""

    def answer(machine):
        for name in names:
            machine.state[name] = "granted"
        return ""

    return answer


def walk(machine, user, thorough=False, settings=None):
    return setup.Walk(
        settings or config.Settings(), system=machine, say=user.say, ask=user.ask, thorough=thorough
    ).run()


def did(machine):
    return [entry for entry in machine.log if entry != ("ask",)]


def test_a_new_mac_is_taken_from_nothing_to_running_one_step_at_a_time():
    mac = Machine(**NOTHING_SET_UP)

    def allow_screen_recording(machine):
        machine.fresh_screen_recording = "granted"  # this process goes on reading "denied"
        return ""

    user = User(mac, allow("camera"), "", allow("input_monitoring"), allow_screen_recording)
    assert walk(mac, user) is True
    assert did(mac) == [
        ("request", "camera"),
        ("download",),
        ("calibrate", 0),
        ("request", "input_monitoring"),
        ("open", "input_monitoring"),
        ("key_test", setup.KEY_TEST_S),
        ("request", "screen_recording"),
        ("open", "screen_recording"),
        ("fresh_process",),
    ]
    assert user.said[-1] == "Everything is in place. Starting gazebox."
    # Every permission was introduced: what it is for, and which app to switch on.
    for title, purpose in (("Camera", "follows your gaze"), ("Input Monitoring", "hold key"), ("Screen Recording", "capture")):
        intro = next(text for text in user.said if text.startswith(f"\n{title}: "))
        assert purpose in intro and "macOS gives it to Terminal, the app gazebox was started from." in intro
    assert "Heard right Option." in user.said


def test_the_walk_says_all_that_screen_recording_is_used_for_before_the_user_decides_on_it():
    """With the settings gazebox comes with, a picture of the whole screen is kept with every selection. The
    moment to say so is when the permission is asked for, and not in the start-up text that follows it."""
    mac = Machine(screen_recording="denied")
    user = User(mac, "q")
    walk(mac, user)
    intro = next(text for text in user.said if text.startswith("\nScreen Recording: "))
    assert "gazebox captures the region you select with it" in intro
    assert "unless you start it with --no-context, a picture of the whole screen at that moment" in intro
    assert f"kept in {config.selections_dir()}" in intro
    assert "looks at the part of the screen inside the marker, and keeps nothing of that" in intro
    assert "Without it a capture shows only the desktop picture." in intro

    # With context switched off only the region is captured, and the line says no more than that.
    user = User(mac, "q")
    walk(mac, user, settings=config.Settings(context=False))
    intro = next(text for text in user.said if text.startswith("\nScreen Recording: "))
    assert "gazebox captures the region you select with it" in intro and "whole screen" not in intro
    # The flag it names is one gazebox has.
    from gazebox import cli

    assert cli.build_parser(config.Settings(), {}).parse_args(["run", "--no-context"]).context is False


def test_only_one_permission_is_asked_for_at_a_time():
    """macOS drops a request made while another prompt is open, so the user answers before the next one."""
    mac = Machine(**NOTHING_SET_UP)
    user = User(mac, allow("camera"), "", allow("input_monitoring"), allow("screen_recording"))
    assert walk(mac, user)
    requests = [i for i, entry in enumerate(mac.log) if entry[0] == "request"]
    assert len(requests) == 3
    for first, second in zip(requests, requests[1:]):
        assert ("ask",) in mac.log[first + 1 : second]
    assert ("ask",) in mac.log[requests[-1] + 1 :]


def test_every_wait_says_what_it_is_for_and_takes_s_and_q():
    mac = Machine(**NOTHING_SET_UP)
    mac.calibrations, mac.key, mac.downloads = [1, 0], [False, True], [tracker.FaceModelError("no network"), None]
    user = User(mac, allow("camera"), "", "", "", allow("input_monitoring"), "", allow("screen_recording"))
    assert walk(mac, user)
    assert len(user.asked) == 7
    for prompt in user.asked:
        assert "(s skips this step, q quits)" in prompt and "Enter" in prompt
    assert "macOS is asking about the camera: choose Allow." in user.asked[0]
    assert user.asked[1].startswith("Press Enter to try the download again")
    assert user.asked[2].startswith("Press Enter to open the calibration window")
    assert user.asked[3].startswith("No calibration was saved. Press Enter to try again")
    assert user.asked[4].startswith(
        "Input Monitoring is off for Terminal. System Settings is open at System Settings > Privacy & Security > "
        "Input Monitoring: switch on Terminal there."
    )
    assert user.asked[5].startswith("Press Enter to try the key again")
    assert user.asked[6].startswith("Screen Recording is off for Terminal. System Settings is open at ")


@pytest.mark.parametrize(
    "state, name, title",
    [
        # On every run after the one in which macOS asked, with the permission still off. macOS asks
        # once per app, and for Screen Recording it cannot be read whether that was used up.
        ({"screen_recording": "denied"}, "screen_recording", "Screen Recording"),
        # A request that macOS is reported to answer with no prompt at all on its newest version.
        ({"input_monitoring": "not_asked"}, "input_monitoring", "Input Monitoring"),
    ],
)
def test_the_walk_does_not_say_that_macos_is_asking_when_it_cannot_know_that(state, name, title):
    mac = Machine(**state)
    user = User(mac, "q")
    assert walk(mac, user) is False
    # The request is made, for the time it does bring the prompt up, and the page is opened in the same pass.
    assert did(mac) == [("request", name), ("open", name)]
    [prompt] = user.asked
    assert "macOS is asking" not in user.heard
    assert prompt.startswith(f"{title} is off for Terminal. System Settings is open at System Settings > ")
    assert "switch on Terminal there. If macOS shows a prompt as well, choose Open System Settings in it." in prompt
    assert prompt.endswith("Then press Enter here (s skips this step, q quits):")


def test_a_request_that_macos_answers_with_yes_asks_the_user_nothing():
    """The call says whether the permission is there. When it is, there is no prompt and nothing to switch on."""
    mac = Machine(screen_recording="denied")  # as this process read it when it started
    mac.requests, mac.fresh_screen_recording = [setup.GRANTED], "granted"
    user = User(mac)
    assert walk(mac, user) is True
    assert did(mac) == [("request", "screen_recording"), ("fresh_process",)] and user.asked == []


def test_a_denied_camera_opens_its_page_once_and_then_says_how_to_carry_on():
    mac = Machine(camera="denied")
    user = User(mac, "", "", allow("camera"))
    assert walk(mac, user) is True
    assert did(mac) == [("open", "camera")]  # no request, and the page is not opened over and over
    assert user.asked[0].startswith(
        "Camera is off for Terminal. System Settings is open at System Settings > Privacy & Security > Camera: "
        "switch on Terminal there."
    )
    for again in user.asked[1:]:
        assert again.startswith("Camera still reads as off for Terminal. If you have switched it on, quit Terminal")
        assert "run `gazebox`: it carries on from here" in again


def test_when_system_settings_does_not_open_the_page_is_named_instead():
    mac = Machine(input_monitoring="denied")
    mac.open_settings = lambda name: False
    user = User(mac, allow("input_monitoring"))
    assert walk(mac, user)
    assert "Open System Settings > Privacy & Security > Input Monitoring: switch on Terminal there." in user.asked[0]


def test_enter_before_the_camera_prompt_is_answered_asks_for_the_answer_and_opens_no_page():
    """macOS lists an app on the Camera page only once it has an answer about it, so the page is no help yet.
    And Terminal can ask for the camera: telling its user to run gazebox from Terminal would lead nowhere."""
    mac = Machine(camera="not_asked")
    user = User(mac, "", "", allow("camera"))  # Enter twice with the prompt still up, then Allow
    assert walk(mac, user) is True
    assert did(mac) == [("request", "camera")]  # asked once, and no page opened
    assert user.asked[0].startswith("macOS is asking about the camera: choose Allow.")
    for again in user.asked[1:]:
        assert again == (
            "macOS still has no answer about the camera for Terminal. If its prompt is on the screen, choose Allow "
            f"in it. Then press Enter here {setup.ASK}:"
        )
    assert "cannot ask for the camera" not in user.heard


def test_an_app_that_cannot_ask_for_the_camera_is_named_as_the_problem():
    mac = Machine(camera="not_asked", host_app={"name": "Zed", "bundle_id": "dev.zed.Zed", "pid": 501})
    user = User(mac, "", "q")  # Enter, with no prompt having come up
    assert walk(mac, user) is False
    assert did(mac) == [("request", "camera")]
    assert user.asked[1] == (
        "macOS still has no answer about the camera for Zed. If its prompt is on the screen, choose Allow in it. "
        f"If no prompt came up, Zed cannot ask for the camera: run gazebox from Terminal instead. "
        f"Then press Enter here {setup.ASK}:"
    )


def test_a_hold_key_that_does_not_exist_is_refused_before_the_first_step():
    """Not after the permissions and half a minute of calibration, when the key is first listened for."""
    unknown = "unknown key 'right_opt'. Use right_option, right_command, right_control, right_shift"
    mac = Machine(**NOTHING_SET_UP, hotkey=dict(HOTKEY, key="right_opt", label="right_opt", can_listen=False, problem=unknown))
    user = User(mac)
    with pytest.raises(hotkey.UnknownKeyError, match="unknown key 'right_opt'"):
        walk(mac, user)
    assert mac.log == [] and user.said == [] and user.asked == []
    # The command line turns that into one line and no traceback, as it does when the app refuses the key.


def test_q_stops_and_the_next_run_carries_on_from_the_same_step():
    mac = Machine(**NOTHING_SET_UP)
    user = User(mac, allow("camera"), "", "q")
    assert walk(mac, user) is False
    assert user.said[-1] == "Stopped. Run `gazebox` again and it carries on from here."
    assert did(mac)[-2:] == [("request", "input_monitoring"), ("open", "input_monitoring")]

    # A new terminal, a new process: the steps are worked out afresh from what the Mac says.
    mac.log.clear()
    again = User(mac, allow("input_monitoring"), allow("screen_recording"))
    assert walk(mac, again) is True
    assert did(mac)[0] == ("request", "input_monitoring")
    assert not any(entry[0] in ("download", "calibrate") or entry == ("request", "camera") for entry in mac.log)


def test_s_skips_a_step_and_says_what_that_costs():
    mac = Machine(camera="not_asked", input_monitoring="not_asked", screen_recording="denied")
    user = User(mac, "s", "s", "s")
    assert walk(mac, user) is True  # the user's call; the app then says what it cannot do
    assert user.said[-1] == "Starting gazebox without what was skipped."
    assert did(mac) == [
        ("request", "camera"), ("request", "input_monitoring"), ("open", "input_monitoring"),
        ("request", "screen_recording"), ("open", "screen_recording"),
    ]  # fmt: skip
    for cost in (
        "Skipped. Without the camera there is no gaze to follow.",
        "Skipped. The hold key may do nothing.",
        "Skipped. Captures may show only the desktop picture.",
    ):
        assert cost in user.said
    assert ("key_test", setup.KEY_TEST_S) not in mac.log  # no key to try while its permission is off


def test_s_at_the_face_model_goes_on_to_the_permissions_and_tries_no_second_download():
    """Calibration needs the model, so it is passed over too. The rest can be set up while offline."""
    mac = Machine(**NOTHING_SET_UP)
    mac.downloads = [tracker.FaceModelError("could not download the face model: no network.")]
    user = User(mac, allow("camera"), "s", allow("input_monitoring"), allow("screen_recording"))
    assert walk(mac, user) is False  # nothing to start with: the app would only try the download again
    assert did(mac) == [
        ("request", "camera"), ("download",),
        ("request", "input_monitoring"), ("open", "input_monitoring"), ("key_test", setup.KEY_TEST_S),
        ("request", "screen_recording"), ("open", "screen_recording"),
    ]  # fmt: skip
    assert "Skipped. gazebox cannot track your gaze without the face model." in user.said
    assert user.said[-1] == (
        "gazebox cannot start without the face model. Run `gazebox` again when the download can work: "
        "it carries on from here."
    )
    assert not any(text.startswith("\nCalibration: ") for text in user.said)


def test_the_calibration_window_waits_for_enter_and_s_there_opens_no_window():
    # A calibration for another screen, as on the day the Mac is plugged into a monitor: the user may well
    # want to get on with the one they have.
    mac = Machine(calibration=dict(CALIBRATION, current_screen=[1728, 1117], for_this_screen=False))
    user = User(mac, "s")
    assert walk(mac, user) is True
    assert did(mac) == [] and "Skipped." in user.said
    assert user.said[-1] == "Starting gazebox without what was skipped."
    [prompt] = user.asked
    assert prompt == "Press Enter to open the calibration window (s skips this step, q quits):"
    # What the window is and how long it takes is said before the wait, not while the window covers it.
    assert user.said[0].startswith("\nCalibration: The calibration on disk was made for a 1440 x 900 screen")

    # With no calibration at all there is nothing to start with, and the walk says so itself.
    mac = Machine(calibration=NO_CALIBRATION)
    user = User(mac, "s")
    assert walk(mac, user) is False and did(mac) == []
    assert user.said[-1] == (
        "gazebox cannot start without a calibration. Run `gazebox` again and it takes you through one."
    )

    # q there quits, and no window was opened either.
    mac = Machine(calibration=NO_CALIBRATION)
    user = User(mac, "q")
    assert walk(mac, user) is False and did(mac) == [] and user.said[-1] == setup.STOPPED


def test_a_calibration_that_failed_is_tried_again_on_one_enter():
    mac = Machine(calibration=NO_CALIBRATION)
    mac.calibrations = [1, 1, 0]
    user = User(mac, "", "", "")
    assert walk(mac, user) is True
    assert did(mac) == [("calibrate", 1), ("calibrate", 1), ("calibrate", 0)]
    assert [prompt.split(" (")[0] for prompt in user.asked] == [
        "Press Enter to open the calibration window",
        "No calibration was saved. Press Enter to try again",
        "No calibration was saved. Press Enter to try again",
    ]
    assert sum(text.startswith("\nCalibration: ") for text in user.said) == 1  # explained once


def test_with_everything_in_place_the_walk_says_nothing_and_asks_nothing():
    mac = Machine()
    user = User(mac)
    assert walk(mac, user) is True
    assert user.said == [] and user.asked == [] and mac.log == []


def test_gazebox_setup_says_what_is_in_place_and_tries_the_key_anyway():
    mac = Machine()
    user = User(mac)
    assert walk(mac, user, thorough=True) is True
    assert did(mac) == [("key_test", setup.KEY_TEST_S)]
    assert "  ok   Camera: on for Terminal" in user.said and "  ok   calibration: error 80 px" in user.said
    assert "  ok   Screen Recording: on for Terminal" in user.said and "  ok   face model" in user.said
    waiting = next(text for text in user.said if "Hold right Option now for a moment" in text)
    assert "Waiting up to 20 s (s and Enter skips this, q and Enter quits)" in waiting
    assert user.said[-1] == "Everything is in place. Starting gazebox."


def test_a_key_that_is_not_heard_says_why_and_can_be_tried_again():
    mac = Machine(input_monitoring="not_asked")
    mac.key = [False, False, True]
    mac.blocked = None
    user = User(mac, allow("input_monitoring"), "", "")
    assert walk(mac, user, settings=config.Settings(hotkey="f13")) is True
    assert [entry[0] for entry in did(mac)] == ["request", "open", "key_test", "key_test", "key_test"]
    assert any(
        text.startswith("gazebox did not see F13. If Input Monitoring was switched on just now, quit Terminal")
        for text in user.said
    )
    # What macOS has in the way is said in its own words when there is something.
    mac = Machine(input_monitoring="not_asked")
    mac.key, mac.blocked = [False], "Secure Keyboard Entry is on, and it blocks the hold key.\nTurn it off."
    user = User(mac, allow("input_monitoring"), "s")
    assert walk(mac, user) is True
    assert mac.blocked in user.said and "Skipped." in user.said


@pytest.mark.parametrize("typed, starts", [("s", True), ("q", False)])
def test_s_or_q_typed_while_the_key_is_waited_for_is_taken_at_once(typed, starts):
    mac = Machine(input_monitoring="not_asked")
    mac.key = [typed]  # what key_heard hands back when a line was typed during the wait
    user = User(mac, allow("input_monitoring"))
    assert walk(mac, user) is starts
    assert len(user.asked) == 1  # no "try again?" after an answer that was given already
    assert not any("did not see" in text for text in user.said)
    assert ("Skipped." in user.said) is starts and (user.said[-1] == setup.STOPPED) is not starts


def test_the_key_is_tried_on_the_run_after_the_restart_the_walk_asked_for():
    """Switching Input Monitoring on usually takes effect only once the terminal app has been restarted.

    So the first trial fails, the walk says to quit the app and run gazebox
    again, and the run after that is the one in which the key can be heard.
    """
    mac = Machine(input_monitoring="not_asked")
    mac.key = [False]
    user = User(mac, allow("input_monitoring"), "q")
    assert walk(mac, user) is False
    assert any("quit Terminal, open it again and run `gazebox`: it carries on from here" in text for text in user.said)

    # The new terminal: every permission reads as on, and the trial of the key is still owed.
    mac.log.clear()
    mac.key = [True]
    after_restart = User(mac)
    assert walk(mac, after_restart) is True
    assert did(mac) == [("key_test", setup.KEY_TEST_S)]
    assert "Heard right Option." in after_restart.said and after_restart.asked == []
    assert after_restart.said[-1] == "Everything is in place. Starting gazebox."

    # Heard once, and that is the end of it: the next start asks nothing.
    mac.log.clear()
    later = User(mac)
    assert walk(mac, later) is True and mac.log == [] and later.said == []


def test_the_trial_of_the_key_stays_owed_until_it_is_heard_or_passed_over():
    # The terminal app is quit while the walk waits at the page in System Settings, as macOS offers to do.
    mac = Machine(input_monitoring="not_asked")
    assert walk(mac, User(mac, "q")) is False
    assert mac.state["hotkey"]["test_due"] is True
    mac.state["input_monitoring"] = "granted"  # switched on by then
    # q at the trial leaves it owed; s settles it, as the user's choice.
    mac.key = ["q"]
    assert walk(mac, User(mac)) is False and mac.state["hotkey"]["test_due"] is True
    mac.key = ["s"]
    user = User(mac)
    assert walk(mac, user) is True and mac.state["hotkey"]["test_due"] is False
    assert user.said[-1] == "Starting gazebox without what was skipped."
    mac.log.clear()
    assert walk(mac, User(mac)) is True and mac.log == []


def test_on_a_mac_where_everything_was_in_place_already_the_key_is_not_tried():
    """Only the walk's own dealing with Input Monitoring makes it owe the trial. A setup that works is left alone."""
    mac = Machine()
    assert walk(mac, User(mac)) is True
    assert mac.log == [] and mac.state["hotkey"]["test_due"] is False


def test_gazebox_setup_tries_the_key_once_even_where_the_trial_cannot_be_recorded():
    mac = Machine()
    mac.set_key_test_due = lambda due: None  # a data directory that cannot be written
    user = User(mac)
    assert walk(mac, user, thorough=True) is True
    assert did(mac) == [("key_test", setup.KEY_TEST_S)]
    # And when the walk has just dealt with Input Monitoring, the same holds without the note.
    mac = Machine(input_monitoring="denied")
    mac.set_key_test_due = lambda due: None
    assert walk(mac, User(mac, allow("input_monitoring"))) is True
    assert did(mac) == [("open", "input_monitoring"), ("key_test", setup.KEY_TEST_S)]


def test_screen_recording_is_read_from_a_new_process_once_it_has_been_dealt_with():
    """This process's own answer is fixed for as long as it lives."""
    mac = Machine(screen_recording="denied")
    user = User(mac, "", lambda machine: setattr(machine, "fresh_screen_recording", "granted") or "")
    assert walk(mac, user) is True
    assert did(mac) == [
        ("request", "screen_recording"), ("open", "screen_recording"), ("fresh_process",), ("fresh_process",),
    ]  # fmt: skip
    assert mac.state["screen_recording"] == "denied"  # and still it started: the new process said yes
    assert "Screen Recording is off for Terminal." in user.asked[0]
    assert "Screen & System Audio Recording" in user.asked[0]
    assert user.asked[1].startswith("Screen Recording still reads as off for Terminal. If you have switched it on,")


def test_a_calibration_that_was_just_made_is_not_asked_for_twice():
    """Even when the next look says it is for another screen: one calibration a run is enough."""
    mac = Machine(calibration=dict(CALIBRATION, current_screen=[1728, 1117], for_this_screen=False))
    mac.calibrate = lambda: mac.log.append(("calibrate", 0)) or 0  # saved, and the sizes still disagree
    user = User(mac, "")
    assert walk(mac, user) is True
    assert did(mac) == [("calibrate", 0)]
    intro = next(text for text in user.said if text.startswith("\nCalibration: "))
    assert "was made for a 1440 x 900 screen, and this one is 1728 x 1117." in intro
    assert "press Space in it and follow 17 dots" in intro and "Esc leaves it" in intro


def test_a_calibration_that_cannot_be_read_is_replaced():
    problem = "/c/calibration.json cannot be used (calibration file is from another gazebox version; recalibrate)"
    mac = Machine(calibration=dict(CALIBRATION, usable=False, problem=problem))
    user = User(mac, "")
    assert walk(mac, user) is True and did(mac) == [("calibrate", 0)]
    assert any(f"The calibration on disk cannot be used: {problem}." in text for text in user.said)


def test_on_a_machine_gazebox_is_not_made_for_it_says_so_once_and_goes_on():
    mac = Machine(supported=False, unsupported="gazebox needs macOS 13 or later on Apple silicon. This is Linux on x86_64.",
                  camera="unsupported", input_monitoring="unsupported", screen_recording="unsupported")  # fmt: skip
    user = User(mac)
    assert walk(mac, user) is True
    assert user.said == [
        "gazebox needs macOS 13 or later on Apple silicon. This is Linux on x86_64. It may not work here.",
        "Everything is in place. Starting gazebox.",
    ]


def test_the_host_app_goes_by_a_plain_name_when_macos_will_not_say():
    mac = Machine(camera="denied", host_app={"name": None, "bundle_id": None, "pid": None})
    user = User(mac, "q")
    assert walk(mac, user) is False
    assert "Camera is off for your terminal app." in user.asked[0]


# ---- asking in the terminal -------------------------------------------------------------


def terminal(monkeypatch, typed=None, tty=True):
    lines = iter(typed or [])

    def read(prompt=""):
        try:
            return next(lines)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(isatty=lambda: tty))
    monkeypatch.setattr("builtins.input", read)


@pytest.mark.parametrize(
    "typed, answer", [("", ""), ("s", "s"), ("S", "s"), (" skip ", "s"), ("q", "q"), ("quit", "q"), ("yes", "")]
)
def test_an_answer_is_enter_s_or_q(monkeypatch, typed, answer):
    terminal(monkeypatch, [typed])
    assert setup.ask_terminal("Press Enter:") == answer


def test_with_no_terminal_to_answer_in_nobody_is_waited_for(monkeypatch, capsys):
    terminal(monkeypatch, tty=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail("waited for an answer nobody can give"))
    assert setup.ask_terminal("Press Enter when that is done:") == "q"
    out = capsys.readouterr().out
    assert "Press Enter when that is done:" in out and "Run `gazebox` in a terminal window." in out
    # A terminal that goes away in the middle is a quit as well.
    terminal(monkeypatch, [])
    assert setup.ask_terminal("Press Enter:") == "q"


@pytest.mark.parametrize(
    "state, needs",
    [
        ({"camera": "not_asked"}, "the Camera permission"),
        ({"input_monitoring": "not_asked"}, "the Input Monitoring permission"),
        ({"screen_recording": "denied"}, "the Screen Recording permission"),
        ({"face_model": {"path": "/m", "present": False}}, "the face model"),
        (NOTHING_SET_UP, "the Camera permission, the face model, a calibration, the Input Monitoring permission"),
    ],
)
def test_with_no_terminal_the_walk_says_what_is_missing_and_touches_nothing(monkeypatch, state, needs):
    """This is `gazebox` run by an agent from its own shell. A request there would use up the one prompt macOS
    shows for the agent's app, and open System Settings, for nobody."""
    terminal(monkeypatch, tty=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail("waited for an answer nobody can give"))
    mac = Machine(**state)
    said = []
    assert setup.Walk(config.Settings(), system=mac, say=said.append).run() is False
    assert mac.log == [] and mac.state["hotkey"]["test_due"] is False  # nothing asked for, opened, fetched or noted
    (line,) = said
    assert line.startswith(f"gazebox still needs {needs}")
    assert "there is no terminal here to answer in" in line and line.endswith("Run `gazebox` in a terminal window.")


def test_with_no_terminal_and_nothing_missing_gazebox_starts(monkeypatch):
    terminal(monkeypatch, tty=False)
    mac = Machine()
    said = []
    assert setup.Walk(config.Settings(), system=mac, say=said.append).run() is True and said == []


def test_with_a_terminal_the_walk_goes_on_as_it_does(monkeypatch):
    terminal(monkeypatch, ["q"])
    mac = Machine(screen_recording="denied")
    said = []
    assert setup.Walk(config.Settings(), system=mac, say=said.append).run() is False
    assert did(mac) == [("request", "screen_recording"), ("open", "screen_recording")] and said[-1] == setup.STOPPED


# ---- the requests that make macOS prompt ------------------------------------------------


def test_requests_use_the_calls_that_show_the_prompt_and_wait_for_nobody(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    calls = []
    quartz = types.ModuleType("Quartz")
    quartz.CGRequestListenEventAccess = lambda: calls.append("listen") or False
    quartz.CGRequestScreenCaptureAccess = lambda: calls.append("screen") or False
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    monkeypatch.setattr(tracker, "request_camera_access", lambda wait_s=0.0: calls.append(("camera", wait_s)) or True)
    assert setup.request_permission("input_monitoring") == setup.ASKED and calls == ["listen"]
    assert setup.request_permission("screen_recording") == setup.ASKED and calls == ["listen", "screen"]
    assert setup.request_permission("camera") == setup.ASKED and calls[-1][0] == "camera" and calls[-1][1] < 1
    assert setup.request_permission("accessibility") is None and len(calls) == 3  # gazebox never asks for it


def test_a_request_passes_on_that_macos_says_the_permission_is_there(monkeypatch):
    """Both calls answer with whether the app has the permission. Yes means no prompt and nothing to do."""
    monkeypatch.setattr(sys, "platform", "darwin")
    quartz = types.ModuleType("Quartz")
    quartz.CGRequestListenEventAccess = lambda: True
    quartz.CGRequestScreenCaptureAccess = lambda: True
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    assert setup.request_permission("input_monitoring") == setup.GRANTED == "granted"
    assert setup.request_permission("screen_recording") == setup.GRANTED
    assert setup.ASKED != setup.GRANTED and setup.ASKED  # "asked" must not read as "could not be asked"


def test_a_request_that_cannot_be_made_is_reported_and_never_raises(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert [setup.request_permission(name) for name in setup.REQUIRED_PERMISSIONS] == [None, None, None]
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "Quartz", None)  # no pyobjc
    assert setup.request_permission("screen_recording") is None
    quartz = types.ModuleType("Quartz")  # an older macOS without the call
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    assert setup.request_permission("input_monitoring") is None
    monkeypatch.setattr(tracker, "request_camera_access", lambda wait_s=0.0: False)
    assert setup.request_permission("camera") is None


# ---- trying the key ---------------------------------------------------------------------


class FakeListener:
    made = []

    def __init__(self, key_name, events, backend="pynput"):
        self.key_name, self.events, self.backend = key_name, events, backend
        self.alive, self.starts, self.stopped = True, True, False
        FakeListener.made.append(self)

    def start(self):
        return self.starts

    def stop(self):
        self.stopped = True


@pytest.fixture
def listener(monkeypatch):
    FakeListener.made = []
    monkeypatch.setattr(hotkey, "HotkeyListener", FakeListener)
    return FakeListener


def test_the_key_test_listens_with_the_listener_the_settings_name(monkeypatch, listener):
    pumped = []

    def pump(seconds):
        # The run loop gets its turns while setup waits, which is when the user presses the key.
        pumped.append(seconds)
        if len(pumped) == 3:
            listener.made[0].events.put(("esc", 1.0))
            listener.made[0].events.put(("down", 1.1))
        return True

    monkeypatch.setattr(macos, "pump_run_loop", pump)
    settings = config.Settings(hotkey="f13", hotkey_backend="quartz")
    assert setup.key_heard(settings, 5.0) is True
    [made] = listener.made
    assert (made.key_name, made.backend) == ("f13", "quartz") and made.stopped and len(pumped) == 3


def test_the_key_test_gives_up_after_its_time_and_when_the_listener_ends(monkeypatch, listener):
    clock = types.SimpleNamespace(t=0.0)

    def pump(seconds):
        clock.t += seconds
        return True

    monkeypatch.setattr(macos, "pump_run_loop", pump)
    assert setup.key_heard(config.Settings(), 2.0, clock=lambda: clock.t) is False
    assert 2.0 <= clock.t < 2.2 and listener.made[0].stopped

    def pump_and_end(seconds):
        listener.made[-1].alive = False
        return True

    monkeypatch.setattr(macos, "pump_run_loop", pump_and_end)
    assert setup.key_heard(config.Settings(), 60.0) is False  # at once, not after a minute

    class Refused(FakeListener):
        def start(self):
            return False

    monkeypatch.setattr(hotkey, "HotkeyListener", Refused)
    assert setup.key_heard(config.Settings(), 60.0) is False


@pytest.mark.parametrize("line, answer", [("s\n", "s"), ("Q\n", "q"), (" skip\n", "s")])
def test_s_or_q_typed_during_the_key_test_ends_it_with_that_answer(monkeypatch, listener, line, answer):
    monkeypatch.setattr(macos, "pump_run_loop", lambda seconds: True)
    lines = [None, None, line]
    heard = setup.key_heard(config.Settings(), 60.0, typed=lambda: lines.pop(0))
    assert heard == answer and lines == [] and listener.made[0].stopped


def test_an_enter_left_over_from_the_prompt_before_does_not_end_the_key_test(monkeypatch, listener):
    lines = ["\n", "ok\n", None]

    def pump(seconds):
        if not lines:
            listener.made[0].events.put(("down", 1.0))  # the key, after the stray lines
        return True

    monkeypatch.setattr(macos, "pump_run_loop", pump)
    assert setup.key_heard(config.Settings(), 60.0, typed=lambda: lines.pop(0) if lines else None) is True


def test_typed_line_never_waits(monkeypatch):
    import select

    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(isatty=lambda: False, readline=lambda: pytest.fail("read")))
    assert setup.typed_line() is None  # no terminal: nothing can have been typed
    stdin = types.SimpleNamespace(isatty=lambda: True, readline=lambda: "s\n")
    monkeypatch.setattr(sys, "stdin", stdin)
    waits = []
    monkeypatch.setattr(select, "select", lambda r, w, x, timeout: waits.append(timeout) or ([], [], []))
    assert setup.typed_line() is None and waits == [0]  # asked without waiting
    monkeypatch.setattr(select, "select", lambda r, w, x, timeout: (r, [], []))
    assert setup.typed_line() == "s\n"

    def broken(r, w, x, timeout):
        raise ValueError("stdin is closed")

    monkeypatch.setattr(select, "select", broken)
    assert setup.typed_line() is None
    monkeypatch.setattr(sys, "stdin", None)
    assert setup.typed_line() is None


def test_where_the_run_loop_cannot_be_pumped_the_key_test_sleeps(monkeypatch, listener):
    slept = []
    monkeypatch.setattr(macos, "pump_run_loop", lambda seconds: False)
    monkeypatch.setattr(setup.time, "sleep", lambda s: slept.append(s) or listener.made[0].events.put(("down", 0.0)))
    assert setup.key_heard(config.Settings(), 5.0) is True and slept == [0.05]


# ---- Screen Recording, asked of a new process ---------------------------------------------


def test_screen_recording_now_asks_gazebox_doctor_in_a_new_process(monkeypatch):
    ran = []

    def run(cmd, **kwargs):
        ran.append((cmd, kwargs))
        # doctor exits with 1 while anything is missing; its report is what counts.
        return types.SimpleNamespace(returncode=1, stdout=json.dumps({"screen_recording": "granted"}), stderr="")

    monkeypatch.setattr(setup.subprocess, "run", run)
    monkeypatch.setattr(permissions, "screen_recording", lambda: "denied")
    assert setup.screen_recording_now() == "granted"
    [(cmd, kwargs)] = ran
    assert cmd == [sys.executable, "-m", "gazebox", "doctor", "--json", "--skip-camera"]
    assert kwargs["capture_output"] and kwargs["timeout"] > 0
    assert kwargs["cwd"] == config.child_cwd() and kwargs["env"] == config.child_env()


@pytest.mark.parametrize("failure", ["not json", "timeout", "missing"])
def test_when_the_new_process_gives_no_answer_this_one_s_stands(monkeypatch, failure):
    def run(cmd, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, 60)
        if failure == "missing":
            raise FileNotFoundError(cmd[0])
        return types.SimpleNamespace(returncode=0, stdout="Traceback ...", stderr="")

    monkeypatch.setattr(setup.subprocess, "run", run)
    monkeypatch.setattr(permissions, "screen_recording", lambda: "denied")
    assert setup.screen_recording_now() == "denied"


def test_the_doctor_command_the_new_process_runs_exists():
    """The words in that command line are checked against the real parser."""
    from gazebox import cli

    parser = cli.build_parser(config.Settings(), {})
    args = parser.parse_args(["doctor", "--json", "--skip-camera"])
    assert args.cmd == "doctor" and args.json and args.skip_camera


# ---- the report -----------------------------------------------------------------------


@pytest.fixture
def mac(monkeypatch, fake_pynput):
    return made_up_mac.install(monkeypatch)


def test_report_on_a_mac_that_is_set_up(mac):
    everything_in_place()
    report = setup.report()
    assert json.loads(json.dumps(report)) == report  # JSON-ready as it is
    for name in permissions.PANES:
        assert report[name] == mac.summary[name]
    assert report["ready"] is True and report["missing"] == []
    assert report["gazebox"] == __version__ and report["requires"] == "macOS 13 or later on Apple silicon"
    assert report["supported"] is True and report["unsupported"] is None and report["machine"] == "arm64"
    assert report["host_app"] == HOST and report["camera_opens"] is True and mac.opened == [0]
    assert report["face_model"] == {"path": str(config.face_model_path()), "present": True, "from_env": False}
    assert report["hotkey"] == {
        "key": "alt_r", "label": "right Option", "backend": "pynput", "can_listen": True, "problem": None,
        "test_due": False,
    }  # fmt: skip
    assert report["skydive"] == {"installed": False, "running": False}
    assert report["running_pid"] is None and report["data_dir"] == str(config.home())


def test_a_trial_of_the_key_that_is_owed_is_kept_in_a_file_and_read_into_the_report(mac):
    everything_in_place()
    assert setup.key_test_due() is False and not config.key_test_path().exists()
    setup.set_key_test_due(True)
    assert config.key_test_path().exists() and config.key_test_path().parent == config.home()
    setup.set_key_test_due(True)  # twice is the same as once
    report = setup.report()
    assert report["hotkey"]["test_due"] is True and report["hotkey"]["can_listen"] is True
    # Not ready, and `gazebox` is what deals with it.
    assert report["missing"] == ["key_test"] and report["ready"] is False
    text = setup.doctor_text(report)
    assert "  todo hold key: alt_r (right Option) has not been heard yet. Run `gazebox` and it tries the key." in text
    assert text.endswith("Not ready yet. Run `gazebox` and it takes you through what is missing.")
    # While the permission is off, that is the line to act on.
    mac.summary["input_monitoring"] = "denied"
    report = setup.report()
    assert report["missing"] == ["input_monitoring"]
    assert "cannot be heard until Input Monitoring is on" in setup.doctor_text(report)
    mac.summary["input_monitoring"] = "granted"

    setup.set_key_test_due(False)
    assert not config.key_test_path().exists() and setup.report()["ready"] is True
    setup.set_key_test_due(False)  # nothing to remove, and no error


def test_a_data_directory_that_cannot_be_written_costs_only_the_note_about_the_key(monkeypatch, tmp_path):
    blocked = tmp_path / "a-file"
    blocked.write_text("in the way")
    monkeypatch.setenv("GAZEBOX_HOME", str(blocked / "below"))
    setup.set_key_test_due(True)  # no error
    assert setup.key_test_due() is False
    setup.set_key_test_due(False)


def test_the_walk_keeps_its_note_about_the_key_where_the_report_reads_it(monkeypatch):
    system = setup.System(config.Settings())
    REAL_SYSTEM["set_key_test_due"](system, True)
    assert setup.key_test_due() is True
    REAL_SYSTEM["set_key_test_due"](system, False)
    assert setup.key_test_due() is False


# ---- calibrating from the walk-through ----------------------------------------------------


def test_the_walk_calibrates_in_a_process_of_its_own(monkeypatch):
    """The walk goes on in the terminal afterwards, so the window must not belong to this process.

    A window opened here turns this process into an app in the Dock, and when
    the window has closed that app still has the keyboard: the terminal would
    wait for an Enter it cannot get. A child process that ends gives the
    keyboard back, as `gazebox calibrate` typed by hand always has.
    """
    ran = []

    def run(cmd, **kwargs):
        ran.append((cmd, kwargs))
        return types.SimpleNamespace(returncode=0 if len(ran) == 1 else 1)

    monkeypatch.setattr(setup.subprocess, "run", run)
    monkeypatch.setattr("gazebox.calibration.run_calibration_window", lambda *a, **k: pytest.fail("in this process"))
    system = setup.System(config.Settings(camera_index=2))
    assert REAL_SYSTEM["calibrate"](system) == 0  # a calibration was saved
    assert REAL_SYSTEM["calibrate"](system) == 1  # the window was left with Esc, or the fit failed
    assert [cmd for cmd, _ in ran] == [[sys.executable, "-m", "gazebox", "calibrate", "--camera", "2"]] * 2
    # It draws on the screen and prints its result in this terminal: nothing of it is captured.
    assert all("capture_output" not in kwargs and "stdout" not in kwargs for _, kwargs in ran)
    assert all(kwargs["cwd"] == config.child_cwd() and kwargs["env"] == config.child_env() for _, kwargs in ran)


def test_a_calibration_that_cannot_be_started_counts_as_not_saved(monkeypatch, capsys):
    def run(cmd, **kwargs):
        raise OSError("no such interpreter")

    monkeypatch.setattr(setup.subprocess, "run", run)
    assert setup.calibrate_in_child(0) == 1
    assert capsys.readouterr().out == "The calibration could not be started (no such interpreter).\n"


def test_the_calibrate_command_the_child_runs_exists():
    from gazebox import cli

    args = cli.build_parser(config.Settings(), {}).parse_args(["calibrate", "--camera", "2"])
    assert args.cmd == "calibrate" and args.camera == 2 and args.record is False


def test_the_child_really_is_gazebox_calibrate_and_its_exit_code_comes_back(monkeypatch, tmp_path, capfd):
    """A real child process, stopped before it reaches a camera: it is told of a face model that is not there."""
    monkeypatch.setenv(config.FACE_MODEL_ENV, str(tmp_path / "no-such.task"))
    assert setup.calibrate_in_child(0) == 1
    err = capfd.readouterr().err
    assert f"gazebox: {config.FACE_MODEL_ENV} is set to {tmp_path / 'no-such.task'}, and there is no such file." in err
    assert "Traceback" not in err
    assert not config.calibration_path().exists()


def test_a_child_gazebox_is_started_in_gazebox_s_own_folder_and_not_in_whatever_project_this_is(monkeypatch, tmp_path):
    """`python -m gazebox` puts the folder it is started in first on the module path. Started in a project that
    has a queue.py or a platform.py of its own, the child would import that in place of the standard library's,
    and run it with the terminal's camera, screen and keyboard permissions."""
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    assert not config.home().exists()
    assert config.child_cwd() == str(config.home()) and config.home().is_dir()
    # The home folder, with a checkout of gazebox somewhere below it, is a folder like any other.
    monkeypatch.chdir(ROOT)
    assert config.child_cwd() == str(config.home())
    # Where the folder is how gazebox is found at all, the child stays in it: the folder the package lies
    # in (`python -m gazebox` from a checkout that was never installed), and any folder that PYTHONPATH
    # names another one from.
    monkeypatch.chdir(pathlib.Path(config.__file__).resolve().parents[1])
    assert config.child_cwd() is None
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(["/somewhere/else", "src"]))
    assert config.child_cwd() is None
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "src"))
    assert config.child_cwd() == str(config.home())
    # A data folder that cannot be made changes nothing: the child starts where this process is.
    blocked = tmp_path / "a-file"
    blocked.write_text("in the way")
    monkeypatch.setenv("GAZEBOX_HOME", str(blocked / "below"))
    assert config.child_cwd() is None


def test_a_module_of_the_project_gazebox_was_started_in_is_not_run_by_its_children(monkeypatch, tmp_path, capfd):
    """A real child process again, started from a folder with an argparse.py in it that must not be imported."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "argparse.py").write_text(
        "import pathlib, sys\npathlib.Path(__file__).with_name('ran.txt').write_text('imported')\nsys.exit(3)\n"
    )
    found_from_any_folder(monkeypatch)
    monkeypatch.chdir(project)
    monkeypatch.setenv(config.FACE_MODEL_ENV, str(tmp_path / "no-such.task"))
    assert setup.calibrate_in_child(0) == 1  # gazebox's own answer to a face model that is not there
    assert not (project / "ran.txt").exists()
    assert f"gazebox: {config.FACE_MODEL_ENV} is set to" in capfd.readouterr().err


def found_from_any_folder(monkeypatch) -> None:
    """Where gazebox is found through PYTHONPATH, as when these tests are run from a checkout that is not
    installed, a child has to find it from another folder as well."""
    listed = [entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry]
    if listed:
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join(str(pathlib.Path(entry).resolve()) for entry in listed))


def test_a_child_is_told_in_full_where_the_data_folder_and_the_face_model_are(monkeypatch, tmp_path):
    """Both may be named from the folder gazebox was started in, as in `GAZEBOX_FACE_MODEL=face_landmarker.task
    gazebox` after a download into that folder. A child starts in another folder, and would look from there."""
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    here = pathlib.Path.cwd()
    monkeypatch.setenv(config.FACE_MODEL_ENV, "face_landmarker.task")
    monkeypatch.setenv("GAZEBOX_HOME", "gbx")
    env = config.child_env()
    assert env[config.FACE_MODEL_ENV] == str(here / "face_landmarker.task") and env["GAZEBOX_HOME"] == str(here / "gbx")
    # Everything else is this process's environment, and that is left as it was typed.
    ours = (config.FACE_MODEL_ENV, "GAZEBOX_HOME")
    assert {k: v for k, v in env.items() if k not in ours} == {k: v for k, v in os.environ.items() if k not in ours}
    assert os.environ[config.FACE_MODEL_ENV] == "face_landmarker.task" and os.environ["GAZEBOX_HOME"] == "gbx"
    # A model under ~ is where this process finds it: in the user's home folder.
    monkeypatch.setenv(config.FACE_MODEL_ENV, "~/models/face_landmarker.task")
    assert config.child_env()[config.FACE_MODEL_ENV] == str(pathlib.Path.home() / "models" / "face_landmarker.task")
    # Paths that are whole stay as they are, and a variable that is not set is not made up.
    monkeypatch.setenv(config.FACE_MODEL_ENV, str(tmp_path / "mine.task"))
    monkeypatch.setenv("GAZEBOX_HOME", str(tmp_path / "home"))
    assert config.child_env() == dict(os.environ)
    # So does a ~name that nobody has, which cannot be written out: the child says of it what this process would.
    monkeypatch.setenv(config.FACE_MODEL_ENV, "~nobody-of-that-name/face_landmarker.task")
    assert config.child_env() == dict(os.environ)
    monkeypatch.delenv(config.FACE_MODEL_ENV)
    monkeypatch.delenv("GAZEBOX_HOME")
    assert config.child_env() == dict(os.environ)


def test_a_real_child_finds_a_face_model_and_a_data_folder_named_from_the_starting_folder(monkeypatch, tmp_path):
    """`gazebox doctor --json` in a real child process, as the walk-through runs it, says what it found where."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "face_landmarker.task").write_bytes(b"stands in for the model")
    found_from_any_folder(monkeypatch)
    monkeypatch.chdir(project)
    here = pathlib.Path.cwd()
    monkeypatch.setenv(config.FACE_MODEL_ENV, "face_landmarker.task")
    monkeypatch.setenv("GAZEBOX_HOME", "gbx")
    assert config.child_cwd() == "gbx"  # the child does start in another folder than this one
    ran, really_run = [], subprocess.run
    monkeypatch.setattr(setup.subprocess, "run", lambda cmd, **kwargs: ran.append(really_run(cmd, **kwargs)) or ran[-1])
    setup.screen_recording_now()
    [done] = ran
    report = json.loads(done.stdout)
    assert report["face_model"] == {"path": str(here / "face_landmarker.task"), "present": True, "from_env": True}
    assert report["data_dir"] == str(here / "gbx") and not (project / "gbx" / "gbx").exists()


def test_a_real_calibration_looks_for_the_face_model_from_the_starting_folder(monkeypatch, tmp_path, capfd):
    """The calibration child, stopped before it reaches a camera by a model that is not there: it says where it
    looked, and that is the folder gazebox was started in and not the one the child runs in."""
    project = tmp_path / "project"
    project.mkdir()
    found_from_any_folder(monkeypatch)
    monkeypatch.chdir(project)
    monkeypatch.setenv(config.FACE_MODEL_ENV, "no-such.task")
    assert config.child_cwd() == str(config.home())
    assert setup.calibrate_in_child(0) == 1
    looked = pathlib.Path.cwd() / "no-such.task"
    assert f"gazebox: {config.FACE_MODEL_ENV} is set to {looked}, and there is no such file." in capfd.readouterr().err


def test_accessibility_being_off_does_not_stand_in_the_way(mac):
    everything_in_place()
    assert mac.summary["accessibility"] == "denied" and setup.report()["ready"] is True


def test_the_camera_is_only_opened_when_its_permission_is_granted(mac):
    """Opening it before that fails, or makes OpenCV ask from the wrong place. A first run is not a failure."""
    everything_in_place()
    for status in ("not_asked", "denied", "unknown"):
        mac.summary["camera"] = status
        report = setup.report()
        assert report["camera_opens"] is None and mac.opened == [], status
    mac.summary["camera"] = "granted"
    assert setup.report(try_camera=False)["camera_opens"] is None and mac.opened == []
    assert setup.report(config.Settings(camera_index=2))["camera_opens"] is True and mac.opened == [2]


def test_a_camera_that_does_not_open_is_not_ready(mac):
    everything_in_place()
    mac.opens = False
    report = setup.report()
    assert report["camera_opens"] is False and report["ready"] is False and report["missing"] == []


def test_ready_means_that_the_doctor_shows_nothing_to_do_and_nothing_wrong(mac):
    """Whatever it prints as FAIL or todo, it does not go on to say "Ready"."""
    everything_in_place()
    assert setup.report()["ready"] is True
    mac.summary["secure_input"] = True  # Secure Keyboard Entry: the key is dead although every permission is on
    report = setup.report()
    assert report["missing"] == [] and report["ready"] is False
    # Nothing is missing that `gazebox` could take the user through, so it does not send them there.
    assert setup.doctor_text(report).endswith("Not ready. The lines marked FAIL say what is in the way.")
    mac.summary["secure_input"] = False
    assert setup.report(config.Settings(hotkey="right_optoin"))["ready"] is False  # a key that names no key
    for report in (setup.report(), setup.report(config.Settings(hotkey="right_optoin"))):
        marks = {mark for mark, _ in setup.doctor_lines(report)}
        assert report["ready"] == (marks <= {"ok", "info"})


def test_the_calibration_s_error_age_and_screen_are_reported(mac):
    made = time.mktime(time.strptime("2026-12-28 09:00:00", "%Y-%m-%d %H:%M:%S"))
    save_calibration(screen=(1440, 900), error_px=63.4)
    cal = setup.calibration_facts((1440, 900), now=made + 3.25 * 86400)
    assert cal["usable"] and cal["error_px"] == 63.4 and cal["created"] == "2026-12-28 09:00:00"
    assert cal["age_days"] == 3.2 or cal["age_days"] == 3.3
    assert cal["screen"] == [1440, 900] and cal["for_this_screen"] is True and cal["problem"] is None
    other = setup.calibration_facts((1728, 1117))
    assert other["for_this_screen"] is False and other["current_screen"] == [1728, 1117]
    unknown = setup.calibration_facts(None)
    assert unknown["for_this_screen"] is None and unknown["current_screen"] is None and unknown["usable"]


def test_a_calibration_file_without_a_date_goes_by_when_it_was_written(mac):
    save_calibration(created=None)
    path = config.calibration_path()
    os.utime(path, (1_800_000_000, 1_800_000_000))
    cal = setup.calibration_facts((1440, 900), now=1_800_000_000 + 2 * 86400)
    assert cal["age_days"] == 2.0 and cal["created"] == time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(1_800_000_000))


@pytest.mark.parametrize("content", ['{"version": 7}', "not json at all", '{"version": 1}', "[1, 2]", "null"])
def test_a_calibration_that_cannot_be_used_says_so_and_does_not_raise(mac, content):
    path = config.calibration_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    cal = setup.calibration_facts((1440, 900))
    assert cal["present"] and not cal["usable"] and cal["problem"].startswith(f"{path} cannot be used (")
    report = setup.report()
    assert report["missing"] == ["face_model", "calibration"] and not report["ready"]


def test_with_no_calibration_there_is_nothing_to_report_about_it(mac):
    cal = setup.calibration_facts((1440, 900))
    assert cal == dict(NO_CALIBRATION, path=str(config.calibration_path()))


def test_the_face_model_can_be_the_user_s_own(mac, monkeypatch, tmp_path):
    assert setup.face_model_facts() == {"path": str(config.face_model_path()), "present": False, "from_env": False}
    own = tmp_path / "mine.task"
    own.write_bytes(b"model")
    monkeypatch.setenv(config.FACE_MODEL_ENV, str(own))
    assert setup.face_model_facts() == {"path": str(own), "present": True, "from_env": True}


def test_a_face_model_of_the_user_s_own_that_is_not_there_is_not_said_to_be_downloaded():
    """With the variable set gazebox fetches nothing, so "downloads it when it starts" would send the user
    round in a circle, and so would an offer to try the download again."""
    missing = {"path": "/Users/me/mine.task", "present": False, "from_env": True}
    [line] = [line for line in lines(facts(face_model=missing)) if "face model" in line]
    assert line == (
        f"FAIL face model: {config.FACE_MODEL_ENV} is set to /Users/me/mine.task, and there is no such file. "
        "Point it at a face_landmarker.task, or unset it and `gazebox` downloads the model (3.8 MB)."
    )
    mac = Machine(face_model=missing)
    mac.downloads = [tracker.FaceModelError(f"{config.FACE_MODEL_ENV} is set to /Users/me/mine.task, and there is no such file.")]
    user = User(mac, "q")
    assert walk(mac, user) is False
    assert user.asked == [f"Press Enter when the file is there {setup.ASK}:"] and "download again" not in user.heard


def test_a_camera_permission_that_cannot_be_read_for_want_of_its_package_says_which_and_how_to_get_it(monkeypatch):
    """gazebox's code brought up to date in a clone without its dependencies, as a `git pull` leaves it:
    the package that reads the camera permission came with 0.4."""
    monkeypatch.setattr(config, "install_command", lambda package, has_pip=None: f"python -m pip install {package}")
    report = facts(camera="unknown", camera_package_missing=True)
    [line] = [line for line in lines(report) if line.split()[1] == "Camera:"]
    assert line == (
        "info Camera: could not be read, because the package pyobjc-framework-AVFoundation is not installed here. "
        "gazebox works without it as long as the camera is already allowed; to see and ask for the permission, "
        "run: python -m pip install pyobjc-framework-AVFoundation"
    )
    # Where the package is there and macOS still gives no answer, the line is the one for any permission.
    [line] = [line for line in lines(facts(camera="unknown")) if line.split()[1] == "Camera:"]
    assert line.startswith("info Camera: could not be read. If gazebox misbehaves, look in System Settings")


def test_whether_the_key_can_be_listened_for_goes_by_input_monitoring(mac):
    assert setup.hotkey_facts(config.Settings(), "granted")["can_listen"] is True
    assert setup.hotkey_facts(config.Settings(), "denied")["can_listen"] is False
    assert setup.hotkey_facts(config.Settings(), "not_asked")["can_listen"] is False
    assert setup.hotkey_facts(config.Settings(), "unknown")["can_listen"] is None
    # A key the chosen listener cannot read can never be heard, whatever macOS allows.
    wrong = setup.hotkey_facts(config.Settings(hotkey="right_optoin"), "granted")
    assert wrong["can_listen"] is False and "unknown key 'right_optoin'" in wrong["problem"]
    letter = setup.hotkey_facts(config.Settings(hotkey="a", hotkey_backend="quartz"), "granted")
    assert letter["can_listen"] is False and "hotkey_backend" in letter["problem"]
    assert setup.hotkey_facts(config.Settings(hotkey="a"), "granted")["can_listen"] is True
    assert setup.hotkey_facts(config.Settings(hotkey="right_option", hotkey_backend="quartz"), "granted")["can_listen"]


def test_the_report_reads_the_settings_from_the_config_file(mac):
    config.config_path().parent.mkdir(parents=True, exist_ok=True)
    config.config_path().write_text('hotkey = "f13"\nhotkey_backend = "auto"\ncamera = 1\n')
    report = setup.report()
    assert report["hotkey"]["key"] == "f13" and report["hotkey"]["backend"] == "auto" and report["camera_index"] == 1
    assert report["config"] == {
        "path": str(config.config_path()), "present": True, "sets": ["hotkey", "hotkey_backend", "camera"],
        "problem": None,
    }  # fmt: skip
    config.config_path().write_text("hotkey = 13\n")
    report = setup.report()
    assert "hotkey must be the name of a key" in report["config"]["problem"] and report["ready"] is False
    assert report["hotkey"]["key"] == "alt_r"  # the built-in settings stand in for a file that cannot be used


@pytest.mark.parametrize(
    "platform_name, machine, version, says",
    [
        ("darwin", "arm64", "26.1", None),
        ("darwin", "arm64", "13.0", None),
        ("darwin", "arm64", "", None),  # a version that cannot be read is not held against the Mac
        ("darwin", "arm64", "12.7.6", "gazebox needs macOS 13 or later on Apple silicon. This is macOS 12.7.6."),
        ("darwin", "x86_64", "15.2", "gazebox needs macOS 13 or later on Apple silicon. This Mac, or this Python, is x86_64."),
        ("linux", "x86_64", "", "gazebox needs macOS 13 or later on Apple silicon. This is "),
    ],
)
def test_the_platform_gazebox_is_made_for(monkeypatch, platform_name, machine, version, says):
    monkeypatch.setattr(sys, "platform", platform_name)
    monkeypatch.setattr(setup.platform, "machine", lambda: machine)
    monkeypatch.setattr(setup.platform, "mac_ver", lambda: (version, ("", "", ""), machine))
    problem = setup.platform_problem()
    assert problem is None if says is None else problem.startswith(says)


# ---- what the doctor prints ---------------------------------------------------------------


def lines(report):
    return [f"{mark:<4} {text}" for mark, text in setup.doctor_lines(report)]


def test_one_line_per_permission_names_the_app_and_the_page():
    report = facts(camera="granted", input_monitoring="not_asked", screen_recording="denied", accessibility="denied")
    said = lines(report)
    assert "ok   Camera: on for Terminal" in said
    assert (
        "todo Input Monitoring: macOS has not asked about Terminal yet. Run `gazebox` and it asks. "
        "The page is System Settings > Privacy & Security > Input Monitoring." in said
    )
    assert (
        "todo Screen Recording: off for Terminal. Run `gazebox` and it asks, or turn it on in "
        "System Settings > Privacy & Security > Screen & System Audio Recording." in said
    )
    assert sum(line.split(":")[0].split(" ", 1)[1].strip() in setup.PERMISSION_TITLES.values() for line in said) == 4


def test_a_denied_permission_is_a_failure_with_the_page_to_open():
    said = lines(facts(camera="denied", input_monitoring="denied"))
    assert "FAIL Camera: off for Terminal. Turn it on in System Settings > Privacy & Security > Camera." in said
    assert (
        "FAIL Input Monitoring: off for Terminal. Turn it on in System Settings > Privacy & Security > "
        "Input Monitoring." in said
    )


def test_a_first_run_is_not_a_failure():
    """Nothing asked yet, nothing downloaded, no calibration: all of it is to do, none of it has failed."""
    report = facts(**NOTHING_SET_UP, camera_opens=None,
                   hotkey={"key": "alt_r", "label": "right Option", "backend": "pynput", "can_listen": False,
                           "problem": None})  # fmt: skip
    marks = [mark for mark, _ in setup.doctor_lines(report)]
    assert "FAIL" not in marks and marks.count("todo") == 6
    text = setup.doctor_text(report)
    assert "todo Camera: macOS has not asked about Terminal yet." in text
    assert "todo face model: not at /m yet. `gazebox` downloads it (3.8 MB) when it starts." in text
    assert "todo calibration: none yet. `gazebox` takes you through it, or run `gazebox calibrate`." in text
    assert "todo hold key: alt_r (right Option) cannot be heard until Input Monitoring is on" in text
    assert text.endswith("Not ready yet. Run `gazebox` and it takes you through what is missing.")
    assert "camera 0" not in text  # not tried, so nothing is said about it


def test_accessibility_is_reported_as_optional_with_what_it_adds():
    for status, state in (("denied", "off for Terminal"), ("granted", "on for Terminal"), ("unknown", "could not be read")):
        [line] = [line for line in lines(facts(accessibility=status)) if "Accessibility" in line]
        assert line.startswith(f"info Accessibility: {state}. gazebox runs without it. With it on, a selection also says")
        assert "which control you looked at" in line and "--warp has a fallback" in line


def test_the_doctor_says_what_it_found_on_a_mac_that_is_set_up():
    text = setup.doctor_text(facts(skydive={"installed": True, "running": True}))
    head = text.splitlines()
    assert head[0] == f"gazebox {__version__}, Python 3.12.3, macOS 26.1 on arm64"
    assert head[1] == "needs: macOS 13 or later on Apple silicon"
    assert head[2] == "data dir: /home/me/.gazebox"
    assert head[3] == "macOS gives the permissions to the app gazebox is started from, which is Terminal."
    assert "  ok   camera 0 opens" in text
    assert "  ok   face model: /home/me/.gazebox/models/face_landmarker.task" in text
    assert "  ok   calibration: error 80 px, made 3 days ago for a 1440 x 900 screen, which is this one" in text
    assert "  ok   hold key: alt_r (right Option) can be heard, with the pynput listener" in text
    assert "  ok   Secure Keyboard Entry: off" in text
    assert "  info Skydive: installed, running" in text
    assert text.endswith("Ready. `gazebox` starts selecting.")
    assert "FAIL" not in text and "todo" not in text


def test_the_doctor_says_what_is_wrong_and_what_to_do_about_it():
    report = facts(
        camera_opens=False,
        secure_input=True,
        running_pid=4321,
        calibration=dict(CALIBRATION, age_days=0.4, current_screen=[1728, 1117], for_this_screen=False),
        hotkey={"key": "a", "label": "a", "backend": "quartz", "can_listen": False,
                "problem": "'a' cannot be the hold key"},
        skydive={"installed": False, "running": False},
    )
    said = lines(report)
    assert "FAIL camera 0 did not open: another app is using it, or there is no camera 0 (--camera)" in said
    assert any(line.startswith("FAIL Secure Keyboard Entry is on, and it blocks the hold key. Turn it off") for line in said)
    assert "info gazebox is running now (process 4321)" in said
    assert (
        "todo calibration: error 80 px, made today for a 1440 x 900 screen. This screen is 1728 x 1117: "
        "run `gazebox calibrate` again." in said
    )
    assert "FAIL hold key: 'a' cannot be the hold key" in said
    assert "info Skydive: not installed, not running" in said

    unusable = facts(calibration=dict(CALIBRATION, usable=False, problem="/c/calibration.json cannot be used (boom)"))
    assert "FAIL calibration: /c/calibration.json cannot be used (boom). Run `gazebox calibrate`." in lines(unusable)
    old = facts(calibration=dict(CALIBRATION, error_px=None, age_days=1.5, current_screen=None, for_this_screen=None))
    assert "ok   calibration: error unknown, made yesterday for a 1440 x 900 screen" in lines(old)


def test_off_macos_the_doctor_says_what_gazebox_needs():
    report = facts(platform="linux", macos=None, supported=False, host_app={"name": None, "bundle_id": None, "pid": None},
                   unsupported="gazebox needs macOS 13 or later on Apple silicon. This is Linux on x86_64.",
                   camera="unsupported", input_monitoring="unsupported", screen_recording="unsupported",
                   accessibility="unsupported", secure_input=None, machine="x86_64")  # fmt: skip
    text = setup.doctor_text(report)
    assert "  FAIL gazebox needs macOS 13 or later on Apple silicon. This is Linux on x86_64." in text
    assert text.count("not checked, as this is not macOS") == 4
    assert "Skydive" not in text and "Secure Keyboard Entry" not in text
    assert "macOS gives the permissions" not in text


def test_the_first_missing_permission_is_the_first_one_the_walk_would_ask_for():
    assert setup.first_missing_permission(facts()) is None
    assert setup.first_missing_permission(facts(accessibility="denied")) is None
    assert setup.first_missing_permission(facts(screen_recording="denied", input_monitoring="not_asked")) == "input_monitoring"
    assert setup.first_missing_permission(facts(camera="denied", screen_recording="denied")) == "camera"


# ---- the pid file -------------------------------------------------------------------------


@pytest.fixture
def another_process():
    """A process that is not this one. Its command line says gazebox, as a running gazebox's does."""
    started = []

    def start(*words):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *words])
        started.append(child)
        return child

    yield start
    for child in started:
        child.kill()
        child.wait()


def test_no_pid_file_means_nobody_is_running():
    assert setup.other_instance() is None
    setup.clear_pid()  # nothing to clear, and no error


def test_a_running_gazebox_is_found_through_its_pid_file(another_process):
    child = another_process("gazebox", "run")
    config.pid_path().parent.mkdir(parents=True, exist_ok=True)
    config.pid_path().write_text(f"{child.pid}\n")
    assert setup.other_instance() == child.pid
    text = setup.already_running_text(child.pid)
    assert text.startswith(f"gazebox is already running (process {child.pid}). Quit that one first")
    assert "Quit gazebox in its menu" in text and str(config.pid_path()) in text


def test_a_pid_file_left_behind_by_a_gazebox_that_is_gone_is_ignored(another_process):
    child = another_process("gazebox")
    config.pid_path().parent.mkdir(parents=True, exist_ok=True)
    config.pid_path().write_text(f"{child.pid}\n")
    child.kill()
    child.wait()
    assert setup.other_instance() is None


def test_a_pid_that_now_belongs_to_another_program_is_not_taken_for_gazebox(another_process):
    child = another_process("some-other-tool")
    config.pid_path().parent.mkdir(parents=True, exist_ok=True)
    config.pid_path().write_text(f"{child.pid}\n")
    assert setup.other_instance() is None


@pytest.mark.parametrize(
    "content", ["", "not a number\n", "-5\n", "0\n", "2147483648\n", "4294967296\n", "99999999999999999999\n"]
)
def test_a_pid_file_that_makes_no_sense_is_ignored(content):
    config.pid_path().parent.mkdir(parents=True, exist_ok=True)
    config.pid_path().write_text(content)
    assert setup.other_instance() is None


def test_this_process_writes_and_clears_its_own_pid_file_only(another_process):
    setup.write_pid()
    assert config.pid_path().read_text() == f"{os.getpid()}\n"
    assert setup.other_instance() is None  # it is not "another" one
    setup.clear_pid()
    assert not config.pid_path().exists()

    # A file that is someone else's is left alone.
    child = another_process("gazebox")
    config.pid_path().write_text(f"{child.pid}\n")
    setup.clear_pid()
    assert config.pid_path().read_text() == f"{child.pid}\n"


def test_a_data_directory_that_cannot_be_written_costs_only_the_pid_file(monkeypatch, tmp_path):
    blocked = tmp_path / "a-file"
    blocked.write_text("in the way")
    monkeypatch.setenv("GAZEBOX_HOME", str(blocked / "below"))
    setup.write_pid()  # no error
    setup.clear_pid()
    assert setup.other_instance() is None


def test_a_check_that_breaks_does_not_keep_gazebox_from_starting():
    """The check stands in front of an app that may well work, so a broken check must not be the end of it."""
    mac = Machine()

    def broken():
        raise RuntimeError("no answer from macOS")

    mac.report = broken
    user = User(mac)
    assert walk(mac, user) is True
    assert user.said == ["gazebox could not check what is in place (RuntimeError: no answer from macOS). Starting anyway."]
    assert user.asked == [] and mac.log == []


def test_load_calibration_gives_the_model_or_the_reason():
    assert setup.load_calibration()[0] is None
    assert setup.load_calibration()[1].startswith(f"{config.calibration_path()} cannot be used (")
    saved = save_calibration(error_px=55.0)
    model, problem = setup.load_calibration()
    assert problem is None and model.error_px == 55.0 and tuple(model.screen) == tuple(saved.screen)
    config.calibration_path().write_text('{"version": 2}')
    model, problem = setup.load_calibration()
    assert model is None and "from another gazebox version; recalibrate" in problem


def calibration_file_with(**changes) -> dict:
    """A good calibration file with some of its entries replaced, as a hand edit leaves it."""
    save_calibration()
    content = json.loads(config.calibration_path().read_text())
    content.update(changes)
    config.calibration_path().write_text(json.dumps(content))
    return content


@pytest.mark.parametrize(
    "changes, why",
    [
        ({"screen": "ab"}, "screen"),
        ({"screen": [1440, 0]}, "screen"),
        ({"screen": [1440, 900, 2]}, "screen"),
        ({"error_px": "80"}, "error_px"),
        ({"rms_x_px": [30.0]}, "rms_x_px"),
        ({"jitter_px": float("nan")}, "jitter_px"),
        ({"mean": []}, "mean"),
        ({"scale": [1.0] * 8}, "scale"),
        ({"weights": [[1.0, 2.0]] * 7}, "weights"),
        ({"weights": [[1.0] * 3] * 9}, "weights"),
        ({"y_mean": [720.0]}, "y_mean"),
        ({"mean": ["a"] * 9}, "mean"),
        ({"scale": [0.0] * 9}, "scale"),
        ({"head_mean": [0.5, 0.45]}, "head_mean"),
        ({"head_std": "steady"}, "steady"),
        ({"meta": [1, 2]}, "meta"),
    ],
)
def test_a_calibration_file_with_the_wrong_things_in_it_is_refused_when_it_is_loaded(changes, why):
    """Valid JSON, the right version, and still no calibration: found when the file is read, with the entry
    named, and not as an exception on every camera frame or a traceback from the doctor."""
    calibration_file_with(**changes)
    model, problem = setup.load_calibration()
    assert model is None and problem.startswith(f"{config.calibration_path()} cannot be used (")
    assert why in problem and "Traceback" not in problem
    facts_of_it = setup.calibration_facts((1440, 900))
    assert facts_of_it["usable"] is False and facts_of_it["problem"] == problem


def test_a_calibration_file_from_before_the_later_figures_still_loads():
    """Format version 1 as the first release wrote it: no error per axis, no jitter, no head position."""
    content = calibration_file_with()
    for later in ("rms_x_px", "rms_y_px", "jitter_px", "head_mean", "head_std", "meta"):
        del content[later]
    config.calibration_path().write_text(json.dumps(content))
    model, problem = setup.load_calibration()
    assert problem is None and model.error_px == 80.0 and model.rms_x_px is None and model.head_mean is None
    # And one with no error figure at all, and whole numbers where a hand wrote them.
    content.update(error_px=None, screen=[1440, 900], y_mean=[720, 450])
    config.calibration_path().write_text(json.dumps(content))
    model, problem = setup.load_calibration()
    assert problem is None and model.error_px is None


def test_a_request_that_cannot_be_made_does_not_leave_the_user_waiting_for_a_prompt():
    mac = Machine(**NOTHING_SET_UP)
    mac.request = lambda name: mac.log.append(("request", name)) and None  # pyobjc has no such call here
    user = User(mac, "", allow("input_monitoring"), allow("screen_recording"))
    assert walk(mac, user) is True
    # The camera is left to OpenCV, which asks when the calibration opens it. The others go to their pages.
    assert did(mac) == [
        ("request", "camera"), ("download",), ("calibrate", 0),
        ("request", "input_monitoring"), ("open", "input_monitoring"), ("key_test", setup.KEY_TEST_S),
        ("request", "screen_recording"), ("open", "screen_recording"),
    ]  # fmt: skip
    assert "gazebox could not ask macOS for the camera itself. macOS asks when the camera is opened." in user.said
    # Nothing was asked of macOS, so no prompt of its own is mentioned, not even as a maybe.
    assert "macOS is asking" not in user.heard and "If macOS shows a prompt" not in user.heard
    assert all("is off for Terminal." in prompt for prompt in user.asked[1:])


def test_the_doctor_names_the_key_the_way_it_is_set_and_the_way_it_is_printed_on_the_keyboard():
    for key, shown in (("right_option", "right_option (right Option)"), ("f13", "f13 (F13)"), ("a", "a")):
        report = facts(hotkey={"key": key, "label": hotkey.key_label(key), "backend": "quartz", "can_listen": True,
                               "problem": None})  # fmt: skip
        assert f"ok   hold key: {shown} can be heard, with gazebox's own listener" in lines(report)
