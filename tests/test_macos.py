"""macOS helpers, driven with stand-ins for AppKit, Quartz and `open`."""

import subprocess
import sys
import types

import pytest

from gazebox import macos


@pytest.fixture
def mac(monkeypatch):
    """Pretend to be on macOS with no frameworks installed; returns a function that adds one."""
    monkeypatch.setattr(sys, "platform", "darwin")
    for name in ("Quartz", "AppKit"):
        monkeypatch.setitem(sys.modules, name, None)

    def install(name, **attrs):
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    return install


def test_everything_is_false_off_macos(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(macos.subprocess, "run", lambda *a, **k: pytest.fail("must not run anything"))
    assert macos.app_running("com.apple.finder") is False
    assert macos.skydive_running() is False
    assert macos.warp_pointer(10, 10) is False
    assert macos.hide_dock_icon() is False
    assert macos.open_url("https://example.com") is False
    assert macos.app_installed("com.apple.finder") is False and macos.skydive_installed() is False
    assert macos.main_display_size() is None
    assert macos.pump_run_loop(0.01) is False
    assert macos.frontmost_app() is None and macos.app_pid("an app") is None
    assert macos.is_active() is False and macos.activate("an app") is False


def test_everything_is_false_without_the_frameworks(mac):
    assert macos.app_running("com.apple.finder") is False
    assert macos.skydive_running() is False
    assert macos.warp_pointer(10, 10) is False
    assert macos.hide_dock_icon() is False
    assert macos.app_installed("com.apple.finder") is False and macos.skydive_installed() is False
    assert macos.main_display_size() is None
    assert macos.pump_run_loop(0.01) is False
    assert macos.frontmost_app() is None and macos.is_active() is False


def running_apps(running):
    class NSRunningApplication:
        @staticmethod
        def runningApplicationsWithBundleIdentifier_(bundle_id):
            return [object()] if bundle_id in running else []

    return NSRunningApplication


def test_app_running(mac):
    mac("AppKit", NSRunningApplication=running_apps({"com.apple.finder"}))
    assert macos.app_running("com.apple.finder") is True
    assert macos.app_running("com.example.absent") is False
    assert macos.skydive_running() is False


def test_skydive_running_looks_for_its_bundle_id(mac):
    mac("AppKit", NSRunningApplication=running_apps({"com.openai.sky.dive"}))
    assert macos.skydive_running() is True


def test_warp_pointer_reports_what_core_graphics_said(mac):
    calls = []

    def warp(point):
        calls.append(point)
        return 0

    quartz = mac("Quartz", CGWarpMouseCursorPosition=warp)
    assert macos.warp_pointer(321, 234.5) is True
    assert calls == [(321.0, 234.5)]
    assert all(isinstance(v, float) for v in calls[0])
    quartz.CGWarpMouseCursorPosition = lambda point: 1001  # a CGError
    assert macos.warp_pointer(1, 1) is False


def test_hide_dock_icon_sets_the_accessory_policy(mac):
    policies = []

    class App:
        def setActivationPolicy_(self, policy):
            policies.append(policy)
            return True

    class NSApplication:
        @staticmethod
        def sharedApplication():
            return App()

    mac("AppKit", NSApplication=NSApplication, NSApplicationActivationPolicyAccessory=1)
    assert macos.hide_dock_icon() is True
    assert policies == [1]


def test_open_url_runs_open(mac, monkeypatch):
    ran = []

    def run(cmd, **kwargs):
        ran.append(cmd)
        return types.SimpleNamespace(returncode=0 if "good" in cmd[1] else 1)

    monkeypatch.setattr(macos.subprocess, "run", run)
    assert macos.open_url("https://example.com/good") is True
    assert macos.open_url("file:///tmp/missing") is False
    assert ran == [["/usr/bin/open", "https://example.com/good"], ["/usr/bin/open", "file:///tmp/missing"]]


@pytest.mark.parametrize("not_a_url", ["", "-a", "-a Calculator", "--help", "notes.txt", "/etc/hosts", "https:", ":x"])
def test_open_url_passes_on_urls_only(mac, monkeypatch, not_a_url):
    monkeypatch.setattr(macos.subprocess, "run", lambda *a, **k: pytest.fail("must not run anything"))
    assert macos.open_url(not_a_url) is False


def test_open_url_survives_a_missing_or_stuck_open(mac, monkeypatch):
    def missing(cmd, **kwargs):
        raise FileNotFoundError(cmd[0])

    def stuck(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 10)

    monkeypatch.setattr(macos.subprocess, "run", missing)
    assert macos.open_url("https://example.com") is False
    monkeypatch.setattr(macos.subprocess, "run", stuck)
    assert macos.open_url("https://example.com") is False


def workspace(installed):
    class Workspace:
        def URLForApplicationWithBundleIdentifier_(self, bundle_id):
            return f"file:///Applications/{bundle_id}.app/" if bundle_id in installed else None

    class NSWorkspace:
        @staticmethod
        def sharedWorkspace():
            return Workspace()

    return NSWorkspace


def test_app_installed_asks_the_workspace_where_the_app_is(mac):
    mac("AppKit", NSWorkspace=workspace({"com.apple.finder"}))
    assert macos.app_installed("com.apple.finder") is True
    assert macos.app_installed("com.example.absent") is False
    assert macos.skydive_installed() is False
    mac("AppKit", NSWorkspace=workspace({macos.SKYDIVE_BUNDLE_ID}))
    assert macos.skydive_installed() is True


def display(width, height, main_id=69):
    """Quartz as far as the size of the main display goes. Sizes come as floats, in points."""
    size = types.SimpleNamespace(width=float(width), height=float(height))
    asked = []

    def bounds(display_id):
        asked.append(display_id)
        return types.SimpleNamespace(origin=types.SimpleNamespace(x=0.0, y=0.0), size=size)

    return {"CGMainDisplayID": lambda: main_id, "CGDisplayBounds": bounds}, asked


def test_main_display_size_is_the_size_in_points_as_whole_numbers(mac):
    calls, asked = display(1512.0, 982.0)
    mac("Quartz", **calls)
    size = macos.main_display_size()
    assert size == (1512, 982) and all(isinstance(side, int) for side in size)
    assert asked == [69]  # the main display, by its id


def test_a_display_size_that_makes_no_sense_is_no_answer(mac):
    calls, _ = display(0.0, 0.0)
    mac("Quartz", **calls)
    assert macos.main_display_size() is None

    def broken(display_id):
        raise RuntimeError("no display")

    mac("Quartz", CGMainDisplayID=lambda: 1, CGDisplayBounds=broken)
    assert macos.main_display_size() is None


def test_pump_run_loop_runs_the_loop_in_its_default_mode_for_that_long(mac):
    ran = []
    quartz = mac(
        "Quartz",
        kCFRunLoopDefaultMode="default-mode",
        CFRunLoopRunInMode=lambda mode, seconds, return_after_source: ran.append((mode, seconds, return_after_source)),
    )
    assert macos.pump_run_loop(0.05) is True
    # Not returning after the first source: the whole time is the loop's.
    assert ran == [("default-mode", 0.05, False)]

    def broken(mode, seconds, return_after_source):
        raise RuntimeError("no run loop")

    quartz.CFRunLoopRunInMode = broken
    assert macos.pump_run_loop(0.05) is False


# ---- who is in front, and giving the front back ----------------------------------------------


class RunningApp:
    """Stands in for an NSRunningApplication."""

    def __init__(self, pid, comes=True):
        self.pid, self.comes, self.asked = pid, comes, []

    def processIdentifier(self):
        return self.pid

    def activateWithOptions_(self, options):
        self.asked.append(options)
        return self.comes


def appkit(mac, front=None, active=False, yields=True):
    """AppKit as far as the front goes: the app in front, whether this process is it, and what it was asked."""
    said = []

    class Workspace:
        def frontmostApplication(self):
            return front

    class NSWorkspace:
        @staticmethod
        def sharedWorkspace():
            return Workspace()

    class App:
        def isActive(self):
            return active

        if yields:  # macOS 14 and later

            def yieldActivationToApplication_(self, app):
                said.append(("yield", app))

    class NSApplication:
        @staticmethod
        def sharedApplication():
            return App()

    mac("AppKit", NSWorkspace=NSWorkspace, NSApplication=NSApplication)
    return said


def test_frontmost_app_is_the_app_in_front_unless_that_is_this_process(mac, monkeypatch):
    terminal = RunningApp(501)
    appkit(mac, front=terminal)
    assert macos.frontmost_app() is terminal and macos.app_pid(terminal) == 501
    monkeypatch.setattr(macos.os, "getpid", lambda: 501)
    assert macos.frontmost_app() is None  # nobody to give the front back to
    appkit(mac, front=None)  # no app is in front, as before anyone has logged in
    assert macos.frontmost_app() is None and macos.app_pid(None) is None


def test_app_pid_of_something_that_is_no_app_is_none(mac):
    assert macos.app_pid(object()) is None


def test_is_active_asks_the_application_object(mac):
    appkit(mac, active=True)
    assert macos.is_active() is True
    appkit(mac, active=False)
    assert macos.is_active() is False


def test_activate_lets_the_app_come_to_the_front_and_asks_it_to(mac):
    terminal = RunningApp(501)
    said = appkit(mac, active=True)
    assert macos.activate(terminal) is True
    # Its key window and no more: what was in front before. And first the leave macOS 14 wants for it.
    assert said == [("yield", terminal)] and terminal.asked == [0]
    assert macos.activate(None) is False


def test_activate_works_where_there_is_no_leave_to_give_and_says_when_the_app_did_not_come(mac):
    terminal = RunningApp(501)
    said = appkit(mac, active=True, yields=False)  # macOS 13
    assert macos.activate(terminal) is True and said == [] and terminal.asked == [0]
    gone = RunningApp(502, comes=False)  # it has quit since
    assert macos.activate(gone) is False and gone.asked == [0]

    class Broken:
        def activateWithOptions_(self, options):
            raise RuntimeError("no such app")

    assert macos.activate(Broken()) is False
