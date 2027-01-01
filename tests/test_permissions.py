"""Permission probes, driven with stand-ins for the macOS frameworks.

The real calls are exercised by tests/macos/ on a Mac. Here the point is the
mapping to gazebox's four answers and that nothing can raise or prompt.
"""

import json
import sys
import types

import pytest

from gazebox import macos
from gazebox import permissions as perms

PROBES = (perms.camera, perms.screen_recording, perms.input_monitoring, perms.accessibility)
FRAMEWORKS = ("AVFoundation", "Quartz", "ApplicationServices", "AppKit")


# The reads that go through ctypes, since pyobjc has no wrapper for them.
SYSTEM_LIBRARY_READS = ("_hid_listen_access", "_secure_event_input", "_responsible_pid")


def not_there():
    raise OSError("no such library on this machine")


@pytest.fixture
def mac(monkeypatch):
    """Pretend to be on macOS with nothing to ask: no framework imports and no system library answers.

    Hiding the pyobjc modules is not enough for the second part. On a real Mac
    IOKit, Carbon and libSystem are still there and would answer for the
    machine the tests run on.
    """
    monkeypatch.setattr(sys, "platform", "darwin")
    for name in FRAMEWORKS:
        monkeypatch.setitem(sys.modules, name, None)  # makes `import name` fail
    for name in SYSTEM_LIBRARY_READS:
        monkeypatch.setattr(perms, name, not_there)
    monkeypatch.delenv("TERM_PROGRAM", raising=False)

    def install(name, **attrs):
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    return install


def test_off_macos_everything_is_unsupported_and_nothing_raises(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert [p() for p in PROBES] == ["unsupported"] * 4
    assert perms.secure_input() is None
    assert perms.open_settings("camera") is False
    assert perms.host_app()["pid"] is None


def test_missing_frameworks_read_as_unknown(mac):
    assert [p() for p in PROBES] == ["unknown"] * 4
    assert perms.secure_input() is None
    assert perms.host_app() == {"name": None, "bundle_id": None, "pid": None}


@pytest.mark.parametrize(
    "status, expected",
    [(0, "not_asked"), (1, "denied"), (2, "denied"), (3, "granted"), (7, "unknown")],
)
def test_camera_status_mapping(mac, status, expected):
    asked = []

    class AVCaptureDevice:
        @staticmethod
        def authorizationStatusForMediaType_(media_type):
            asked.append(media_type)
            return status

    mac("AVFoundation", AVCaptureDevice=AVCaptureDevice, AVMediaTypeVideo="vide")
    assert perms.camera() == expected
    assert asked == ["vide"]


def test_screen_recording_is_yes_or_no(mac):
    quartz = mac("Quartz", CGPreflightScreenCaptureAccess=lambda: True)
    assert perms.screen_recording() == "granted"
    quartz.CGPreflightScreenCaptureAccess = lambda: False
    assert perms.screen_recording() == "denied"


@pytest.mark.parametrize("hid, expected", [(0, "granted"), (1, "denied"), (2, "not_asked")])
def test_input_monitoring_reads_the_hid_answer(mac, monkeypatch, hid, expected):
    monkeypatch.setattr(perms, "_hid_listen_access", lambda: hid)
    assert perms.input_monitoring() == expected


def test_input_monitoring_falls_back_to_core_graphics(mac, monkeypatch):
    def broken():
        raise OSError("no IOKit")

    quartz = mac("Quartz", CGPreflightListenEventAccess=lambda: True)
    monkeypatch.setattr(perms, "_hid_listen_access", broken)
    assert perms.input_monitoring() == "granted"
    quartz.CGPreflightListenEventAccess = lambda: False
    assert perms.input_monitoring() == "denied"
    # An answer outside the three known ones is not trusted either.
    monkeypatch.setattr(perms, "_hid_listen_access", lambda: 9)
    assert perms.input_monitoring() == "denied"


def test_input_monitoring_unknown_when_both_reads_fail(mac):
    assert perms.input_monitoring() == "unknown"


def test_accessibility_asks_without_a_prompt(mac):
    seen = []

    def with_options(options):
        seen.append(dict(options))
        return True

    module = mac(
        "ApplicationServices",
        kAXTrustedCheckOptionPrompt="AXTrustedCheckOptionPrompt",
        AXIsProcessTrustedWithOptions=with_options,
    )
    assert perms.accessibility() == "granted"
    assert seen == [{"AXTrustedCheckOptionPrompt": False}]
    module.AXIsProcessTrustedWithOptions = lambda options: False
    assert perms.accessibility() == "denied"


def test_accessibility_falls_back_to_the_plain_check(mac):
    mac("ApplicationServices", AXIsProcessTrusted=lambda: True)  # no ...WithOptions here
    assert perms.accessibility() == "granted"


def test_probes_only_use_read_only_calls(mac):
    """The stand-ins offer the preflight calls and nothing else; a request call would read as unknown."""
    mac(
        "Quartz",
        CGPreflightScreenCaptureAccess=lambda: False,
        CGPreflightListenEventAccess=lambda: False,
    )
    mac("ApplicationServices", AXIsProcessTrusted=lambda: False)

    class AVCaptureDevice:
        @staticmethod
        def authorizationStatusForMediaType_(media_type):
            return 0

    mac("AVFoundation", AVCaptureDevice=AVCaptureDevice, AVMediaTypeVideo="vide")
    assert [p() for p in PROBES] == ["not_asked", "denied", "denied", "denied"]


def test_secure_input(mac, monkeypatch):
    monkeypatch.setattr(perms, "_secure_event_input", lambda: True)
    assert perms.secure_input() is True
    monkeypatch.setattr(perms, "_secure_event_input", lambda: False)
    assert perms.secure_input() is False


class FakeRunningApp:
    def localizedName(self):
        return "iTerm2"

    def bundleIdentifier(self):
        return "com.googlecode.iterm2"


def fake_appkit(app):
    looked_up = []

    class NSRunningApplication:
        @staticmethod
        def runningApplicationWithProcessIdentifier_(pid):
            looked_up.append(pid)
            return app

    return NSRunningApplication, looked_up


def test_host_app_is_the_responsible_app(mac, monkeypatch):
    cls, looked_up = fake_appkit(FakeRunningApp())
    mac("AppKit", NSRunningApplication=cls)
    monkeypatch.setattr(perms, "_responsible_pid", lambda: 412)
    monkeypatch.setenv("TERM_PROGRAM", "Apple_Terminal")  # the system's answer wins
    assert perms.host_app() == {"name": "iTerm2", "bundle_id": "com.googlecode.iterm2", "pid": 412}
    assert looked_up == [412]


def test_host_app_falls_back_to_term_program(mac, monkeypatch):
    cls, _ = fake_appkit(None)  # the responsible process is not an app (ssh, a launch agent)
    mac("AppKit", NSRunningApplication=cls)
    monkeypatch.setattr(perms, "_responsible_pid", lambda: 1017)
    monkeypatch.setenv("TERM_PROGRAM", "Apple_Terminal")
    assert perms.host_app() == {"name": "Terminal", "bundle_id": None, "pid": 1017}


@pytest.mark.parametrize(
    "term, name",
    [
        ("iTerm.app", "iTerm"),
        ("vscode", "Visual Studio Code"),
        ("WezTerm", "WezTerm"),
        ("Some.app", "Some"),
        ("tmux", None),
        ("", None),
    ],
)
@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_terminal_names(monkeypatch, platform, term, name):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(perms, "_responsible_pid", not_there)  # macOS names no app, so TERM_PROGRAM is all there is
    monkeypatch.setenv("TERM_PROGRAM", term)
    assert perms.host_app()["name"] == name


def test_host_app_survives_a_failing_lookup(mac, monkeypatch):
    def broken():
        raise AttributeError("no such symbol")

    monkeypatch.setattr(perms, "_responsible_pid", broken)
    monkeypatch.setenv("TERM_PROGRAM", "ghostty")
    assert perms.host_app() == {"name": "Ghostty", "bundle_id": None, "pid": None}
    monkeypatch.setattr(perms, "_responsible_pid", lambda: -1)
    assert perms.host_app()["pid"] is None


def test_settings_urls():
    base = "x-apple.systempreferences:com.apple.preference.security?"
    assert perms.settings_url("camera") == base + "Privacy_Camera"
    assert perms.settings_url("screen_recording") == base + "Privacy_ScreenCapture"
    assert perms.settings_url("input_monitoring") == base + "Privacy_ListenEvent"
    assert perms.settings_url("accessibility") == base + "Privacy_Accessibility"


def test_a_misspelt_permission_name_is_an_error_on_every_platform():
    with pytest.raises(ValueError, match="screen_recording"):
        perms.settings_url("screen")
    with pytest.raises(ValueError):
        perms.open_settings("screen")


def test_open_settings_opens_the_page(mac, monkeypatch):
    ran = []

    def run(cmd, **kwargs):
        ran.append(cmd)
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(macos.subprocess, "run", run)
    assert perms.open_settings("input_monitoring") is True
    assert ran == [["/usr/bin/open", perms.settings_url("input_monitoring")]]


def test_summary_is_json_with_a_key_per_permission(mac, monkeypatch):
    monkeypatch.setattr(perms, "_hid_listen_access", lambda: 0)
    monkeypatch.setattr(perms, "_secure_event_input", lambda: False)
    data = json.loads(json.dumps(perms.summary()))
    assert data["platform"] == "darwin"
    assert data["input_monitoring"] == "granted"
    assert data["camera"] == data["screen_recording"] == data["accessibility"] == "unknown"
    assert data["secure_input"] is False
    assert set(data["host_app"]) == {"name", "bundle_id", "pid"}
    assert set(perms.PANES) <= set(data)


def test_a_camera_permission_that_cannot_be_read_for_want_of_its_package_is_told_apart(mac, monkeypatch):
    # The fixture's Mac has no frameworks at all, so the one that reads the camera permission is missing.
    assert perms.camera() == "unknown" and perms.camera_package_missing() is True
    assert perms.summary()["camera_package_missing"] is True
    mac("AVFoundation")  # installed, whatever it then answers
    assert perms.camera_package_missing() is False and perms.summary()["camera_package_missing"] is False
    monkeypatch.setattr(sys, "platform", "linux")  # no such package to miss
    monkeypatch.setitem(sys.modules, "AVFoundation", None)
    assert perms.camera_package_missing() is False


def test_summary_names_the_macos_version(mac, monkeypatch):
    import platform

    monkeypatch.setattr(platform, "mac_ver", lambda: ("26.7.3", ("", "", ""), "arm64"))
    assert perms.summary()["macos"] == "26.7.3"
    monkeypatch.setattr(platform, "mac_ver", lambda: ("", ("", "", ""), ""))
    assert perms.summary()["macos"] is None


def test_summary_off_macos(monkeypatch):
    import platform

    monkeypatch.setattr(sys, "platform", "linux")
    # Asked on a Mac, this still answers for the Mac, whatever sys.platform says.
    monkeypatch.setattr(platform, "mac_ver", lambda: ("26.7.3", ("", "", ""), "arm64"))
    data = json.loads(json.dumps(perms.summary()))
    assert data["platform"] == "linux"
    assert [data[name] for name in perms.PANES] == ["unsupported"] * 4
    assert data["secure_input"] is None
    assert data["macos"] is None


def test_host_name_is_the_app_s_name_or_a_plain_word_for_it(mac, monkeypatch):
    monkeypatch.setattr(perms, "host_app", lambda: {"name": "Ghostty", "bundle_id": None, "pid": 1})
    assert perms.host_name() == "Ghostty"
    monkeypatch.setattr(perms, "host_app", lambda: {"name": None, "bundle_id": None, "pid": None})
    assert perms.host_name() == "your terminal app"

    def broken():
        raise RuntimeError("no answer")

    monkeypatch.setattr(perms, "host_app", broken)
    assert perms.host_name() == "your terminal app"


def test_settings_path_is_where_a_person_finds_the_page():
    assert perms.settings_path("camera") == "System Settings > Privacy & Security > Camera"
    assert perms.settings_path("input_monitoring") == "System Settings > Privacy & Security > Input Monitoring"
    assert perms.settings_path("screen_recording").endswith("> Screen & System Audio Recording")
    assert set(map(perms.settings_path, perms.PANES)) and len(set(map(perms.settings_path, perms.PANES))) == 4
    with pytest.raises(ValueError, match="unknown permission 'microphone'"):
        perms.settings_path("microphone")
