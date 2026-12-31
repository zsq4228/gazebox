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


def test_everything_is_false_without_the_frameworks(mac):
    assert macos.app_running("com.apple.finder") is False
    assert macos.skydive_running() is False
    assert macos.warp_pointer(10, 10) is False
    assert macos.hide_dock_icon() is False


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
