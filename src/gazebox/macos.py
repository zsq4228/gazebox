"""Small macOS-only helpers.

Each one returns False (and does nothing) anywhere but macOS, and also when
the framework it needs is missing, so callers never have to guard them.
"""

from __future__ import annotations

import os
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
    Its windows still show. Qt brings it to the front all the same, once,
    as its event loop starts: see frontmost_app() and activate().
    """
    if sys.platform != "darwin":
        return False
    try:
        import AppKit

        app = AppKit.NSApplication.sharedApplication()
        return bool(app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory))
    except Exception:
        return False


def frontmost_app():
    """The app that is in front and has the keyboard, for activate() to bring back later; None when there is none.

    It is AppKit's NSRunningApplication for it. None as well when that app
    is this process, which has nobody to give the front back to.

    AppKit answers with what was in front when this process last let its
    main run loop turn. Asked once, before Qt starts, that is now.
    """
    if sys.platform != "darwin":
        return None
    try:
        import AppKit

        front = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is None or int(front.processIdentifier()) == os.getpid():
            return None
        return front
    except Exception:
        return None


def app_pid(app) -> int | None:
    """The process id of an app that frontmost_app() returned; None for anything else."""
    try:
        return int(app.processIdentifier())
    except Exception:
        return None


def is_active() -> bool:
    """Whether this process is the app in front. Call it from the main thread, once Qt has made the application."""
    if sys.platform != "darwin":
        return False
    try:
        import AppKit

        return bool(AppKit.NSApplication.sharedApplication().isActive())
    except Exception:
        return False


def activate(app) -> bool:
    """Bring `app`, as frontmost_app() returned it, to the front again. False when it could not be asked to come.

    For this process to call while it is in front itself. Only the app's
    main and key windows come forward, which is how it was in front before.
    """
    if sys.platform != "darwin" or app is None:
        return False
    try:
        import AppKit

        # From macOS 14 on an app comes to the front when the one in front
        # lets it. An older macOS does not know the call, and does not need it.
        AppKit.NSApplication.sharedApplication().yieldActivationToApplication_(app)
    except Exception:
        pass
    try:
        return bool(app.activateWithOptions_(0))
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
