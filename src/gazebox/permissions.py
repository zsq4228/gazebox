"""Read-only checks of the macOS privacy permissions gazebox depends on.

Nothing here asks for a permission or shows a system prompt: every probe only
reads the current state.

  camera()             tracking your gaze
  input_monitoring()   noticing the hold key while another app is in front
  screen_recording()   capturing the region you selected
  accessibility()      reading the name of the control under your gaze (optional)

Each probe returns "granted", "denied", "not_asked" or "unknown", and
"unsupported" anywhere but macOS. A missing framework or symbol gives
"unknown", never an exception.

macOS gives these permissions to the app gazebox was started from (Terminal,
iTerm, an editor), not to gazebox itself. `host_app()` says which app that is,
so messages can name it.
"""

from __future__ import annotations

import os
import sys

GRANTED = "granted"
DENIED = "denied"
NOT_ASKED = "not_asked"
UNKNOWN = "unknown"
UNSUPPORTED = "unsupported"

# name -> (anchor of its page in System Settings > Privacy & Security, the page's title).
# macOS 27 shows Accessibility under a different title; the anchor is unchanged.
PANES = {
    "camera": ("Privacy_Camera", "Camera"),
    "input_monitoring": ("Privacy_ListenEvent", "Input Monitoring"),
    "screen_recording": ("Privacy_ScreenCapture", "Screen & System Audio Recording"),
    "accessibility": ("Privacy_Accessibility", "Accessibility"),
}
_SETTINGS_URL = "x-apple.systempreferences:com.apple.preference.security?"
# The package whose framework reads and asks for the camera permission.
CAMERA_PACKAGE = "pyobjc-framework-AVFoundation"

_IOKIT = "/System/Library/Frameworks/IOKit.framework/IOKit"
_CARBON = "/System/Library/Frameworks/Carbon.framework/Carbon"

# AVAuthorizationStatus. 1 is "restricted": a device policy forbids it, which
# for the user comes to the same thing as denied.
_CAMERA_STATUS = {0: NOT_ASKED, 1: DENIED, 2: DENIED, 3: GRANTED}
# IOHIDAccessType: granted, denied, unknown (meaning the user was never asked).
_HID_ACCESS = {0: GRANTED, 1: DENIED, 2: NOT_ASKED}

# TERM_PROGRAM values of common terminals, as the app names users know them by.
_TERMINAL_NAMES = {
    "Apple_Terminal": "Terminal",
    "iTerm.app": "iTerm",
    "vscode": "Visual Studio Code",
    "WarpTerminal": "Warp",
    "ghostty": "Ghostty",
    "zed": "Zed",
}
# Set by programs that run inside a terminal app and are not the app itself.
_NOT_AN_APP = {"tmux", "screen"}


def _probe(read) -> str:
    """Run one check. Anything that goes wrong inside it reads as "unknown"."""
    if sys.platform != "darwin":
        return UNSUPPORTED
    try:
        status = read()
    except Exception:
        return UNKNOWN
    return status if status in (GRANTED, DENIED, NOT_ASKED) else UNKNOWN


# ---- raw reads: one system call each, free to raise ----------------------


def _camera_status() -> int:
    import AVFoundation

    return int(AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(AVFoundation.AVMediaTypeVideo))


def _screen_capture_access() -> bool:
    import Quartz

    return bool(Quartz.CGPreflightScreenCaptureAccess())


def _hid_listen_access() -> int:
    """IOHIDCheckAccess(kIOHIDRequestTypeListenEvent). pyobjc has no wrapper for it."""
    import ctypes

    iokit = ctypes.cdll.LoadLibrary(_IOKIT)
    iokit.IOHIDCheckAccess.argtypes = [ctypes.c_uint32]
    iokit.IOHIDCheckAccess.restype = ctypes.c_uint32
    return int(iokit.IOHIDCheckAccess(1))


def _cg_listen_access() -> bool:
    import Quartz

    return bool(Quartz.CGPreflightListenEventAccess())


def _ax_trusted_no_prompt() -> bool:
    """The form of the check that states outright that no prompt is wanted."""
    import ApplicationServices

    options = {ApplicationServices.kAXTrustedCheckOptionPrompt: False}
    return bool(ApplicationServices.AXIsProcessTrustedWithOptions(options))


def _ax_trusted() -> bool:
    import ApplicationServices

    return bool(ApplicationServices.AXIsProcessTrusted())


def _secure_event_input() -> bool:
    """IsSecureEventInputEnabled() from Carbon. pyobjc has no wrapper for it."""
    import ctypes

    carbon = ctypes.cdll.LoadLibrary(_CARBON)
    carbon.IsSecureEventInputEnabled.restype = ctypes.c_bool
    return bool(carbon.IsSecureEventInputEnabled())


def _responsible_pid() -> int:
    """The process macOS charges this one's privacy requests to.

    A private libSystem call, the same one `launchctl procinfo` reports from.
    """
    import ctypes

    fn = ctypes.CDLL(None).responsibility_get_pid_responsible_for_pid
    fn.argtypes = [ctypes.c_int]
    fn.restype = ctypes.c_int
    return int(fn(os.getpid()))


def _running_app(pid: int) -> tuple[str | None, str | None]:
    """(name, bundle id) of a running app, or (None, None) when the pid is not an app."""
    import AppKit

    app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
    if app is None:
        return None, None
    name, bundle_id = app.localizedName(), app.bundleIdentifier()
    return (str(name) if name else None, str(bundle_id) if bundle_id else None)


# ---- probes --------------------------------------------------------------


def camera() -> str:
    return _probe(lambda: _CAMERA_STATUS.get(_camera_status(), UNKNOWN))


def camera_package_missing() -> bool:
    """Whether camera() answers "unknown" for want of the package it reads the permission with.

    That is how gazebox's code stands when it was brought up to date without
    its dependencies: the package came later than the first releases.
    """
    if sys.platform != "darwin":
        return False
    try:
        import AVFoundation  # noqa: F401
    except ImportError:
        return True
    except Exception:
        return False
    return False


def screen_recording() -> str:
    """Screen Recording.

    macOS only answers yes or no here, so "denied" also covers "never asked".
    The answer is fixed when a process starts: after the user changes the
    setting, only a new process sees the change.
    """
    return _probe(lambda: GRANTED if _screen_capture_access() else DENIED)


def input_monitoring() -> str:
    """Input Monitoring, which a listen-only key tap needs."""

    def read() -> str:
        try:
            status = _HID_ACCESS.get(_hid_listen_access())
        except Exception:
            status = None
        if status is None:
            # Core Graphics answers the same question, but only with yes or no.
            status = GRANTED if _cg_listen_access() else DENIED
        return status

    return _probe(read)


def accessibility() -> str:
    """Accessibility. Like Screen Recording, "denied" also covers "never asked"."""

    def read() -> str:
        try:
            trusted = _ax_trusted_no_prompt()
        except Exception:
            trusted = _ax_trusted()
        return GRANTED if trusted else DENIED

    return _probe(read)


def secure_input() -> bool | None:
    """Whether Secure Input is on, or None when that cannot be read.

    A password field, or a terminal's Secure Keyboard Entry, switches it on.
    While it is on, key taps receive nothing, so the hold key may not respond.
    """
    if sys.platform != "darwin":
        return None
    try:
        return _secure_event_input()
    except Exception:
        return None


def _terminal_name() -> str | None:
    term = os.environ.get("TERM_PROGRAM", "").strip()
    if not term or term in _NOT_AN_APP:
        return None
    return _TERMINAL_NAMES.get(term, term.removesuffix(".app"))


def host_app() -> dict:
    """The app macOS holds responsible for this process: {"name", "bundle_id", "pid"}.

    That is the app to switch on in System Settings. When macOS will not say
    (or off macOS), the name comes from TERM_PROGRAM; any value may be None.
    """
    name = bundle_id = pid = None
    if sys.platform == "darwin":
        try:
            pid = _responsible_pid()
        except Exception:
            pid = None
        if pid is not None and pid <= 0:
            pid = None
        if pid is not None:
            try:
                name, bundle_id = _running_app(pid)
            except Exception:
                pass
    return {"name": name or _terminal_name(), "bundle_id": bundle_id, "pid": pid}


def host_name() -> str:
    """What to call that app in a message: its name, or "your terminal app" when macOS will not say."""
    try:
        name = host_app()["name"]
    except Exception:
        name = None
    return name or "your terminal app"


def settings_path(name: str) -> str:
    """Where a permission's page is, the way a person finds it: "System Settings > Privacy & Security > Camera"."""
    if name not in PANES:
        raise ValueError(f"unknown permission {name!r}; use one of: {', '.join(PANES)}")
    return f"System Settings > Privacy & Security > {PANES[name][1]}"


def settings_url(name: str) -> str:
    """The URL that opens a permission's page in System Settings. `name` is a key of PANES."""
    if name not in PANES:
        raise ValueError(f"unknown permission {name!r}; use one of: {', '.join(PANES)}")
    return _SETTINGS_URL + PANES[name][0]


def open_settings(name: str) -> bool:
    """Open a permission's page in System Settings. False off macOS or when it did not open."""
    url = settings_url(name)
    from gazebox import macos

    return macos.open_url(url)


def summary() -> dict:
    """Every probe in one JSON-ready dict, for `gazebox doctor --json`."""
    import platform

    macos_version = None
    if sys.platform == "darwin":  # the same test every probe makes, so the summary never contradicts itself
        try:
            macos_version = platform.mac_ver()[0] or None
        except Exception:
            pass
    return {
        "platform": sys.platform,
        "macos": macos_version,
        "host_app": host_app(),
        "camera": camera(),
        "camera_package_missing": camera_package_missing(),
        "input_monitoring": input_monitoring(),
        "screen_recording": screen_recording(),
        "accessibility": accessibility(),
        "secure_input": secure_input(),
    }
