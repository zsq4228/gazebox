"""Small macOS-only helpers.

Each one returns False (and does nothing) anywhere but macOS, and also when
the framework it needs is missing, so callers never have to guard them.
"""

from __future__ import annotations

import re
import subprocess
import sys

SKYDIVE_BUNDLE_ID = "com.openai.sky.dive"

# `open` takes file names and options as well as URLs. Only something that
# starts with a URL scheme is passed on, so a bare word or a leading "-" is not.
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*:.")


def app_running(bundle_id: str) -> bool:
    """Whether an app with this bundle id is running."""
    if sys.platform != "darwin":
        return False
    try:
        import AppKit

        return len(AppKit.NSRunningApplication.runningApplicationsWithBundleIdentifier_(bundle_id)) > 0
    except Exception:
        return False


def skydive_running() -> bool:
    """Whether OpenAI Skydive is running."""
    return app_running(SKYDIVE_BUNDLE_ID)


def app_installed(bundle_id: str) -> bool:
    """Whether macOS knows of an installed app with this bundle id."""
    if sys.platform != "darwin":
        return False
    try:
        import AppKit

        return AppKit.NSWorkspace.sharedWorkspace().URLForApplicationWithBundleIdentifier_(bundle_id) is not None
    except Exception:
        return False


def skydive_installed() -> bool:
    """Whether OpenAI Skydive is installed."""
    return app_installed(SKYDIVE_BUNDLE_ID)


def main_display_size() -> tuple[int, int] | None:
    """The size of the main display (the one with the menu bar) in logical points, or None.

    It is the size Qt reports for its primary screen, and so the size a
    calibration is saved with, read without starting Qt: an application
    object would put an icon in the Dock just to answer this.
    """
    if sys.platform != "darwin":
        return None
    try:
        import Quartz

        size = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID()).size
        width, height = round(size.width), round(size.height)
    except Exception:
        return None
    return (width, height) if width > 0 and height > 0 else None


def pump_run_loop(seconds: float) -> bool:
    """Let the main run loop work for `seconds`. False when it could not, and then no time has passed.

    An event tap on the main run loop, and the answer to a permission prompt,
    only arrive while that loop runs. Qt runs it once the app is up; code that
    waits in the terminal before then has to give it these turns itself.
    """
    if sys.platform != "darwin":
        return False
    try:
        import Quartz

        Quartz.CFRunLoopRunInMode(Quartz.kCFRunLoopDefaultMode, float(seconds), False)
    except Exception:
        return False
    return True


def warp_pointer(x: float, y: float) -> bool:
    """Move the pointer to a global point (logical points, origin at the main display's top left).

    The pointer jumps without a mouse event being posted, so apps that wait
    for mouse-moved events learn the new position when the mouse next moves.
    """
    if sys.platform != "darwin":
        return False
    try:
        import Quartz

        return int(Quartz.CGWarpMouseCursorPosition((float(x), float(y)))) == 0
    except Exception:
        return False


def hide_dock_icon() -> bool:
    """Run as a menu bar app: no Dock icon and no entry in the app switcher.

    Call it after the QApplication exists. Qt turns a plain Python process
    into a regular Dock app while it starts up, so an earlier call is undone.
    Windows still show, but the app no longer comes to the front by itself.
    """
    if sys.platform != "darwin":
        return False
    try:
        import AppKit

        app = AppKit.NSApplication.sharedApplication()
        return bool(app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory))
    except Exception:
        return False


def open_url(url: str) -> bool:
    """Open a URL the way a double click would: a web page, a file:// path, a System Settings page."""
    if sys.platform != "darwin" or not _URL.match(url):
        return False
    try:
        return subprocess.run(["/usr/bin/open", url], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
