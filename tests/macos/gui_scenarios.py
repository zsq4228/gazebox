"""GUI scenarios for the macOS smoke tests, one per process.

    python gui_scenarios.py <scenario> <out_dir>

A scenario drives the real thing for a few seconds and writes what it saw to
<out_dir>/<scenario>.json. It never asserts: the tests in this directory do,
so a failing run still shows everything the scenario observed. The system
calls used to post keys and take screenshots are the forms already seen
working on GitHub's macOS 15 and 26 runners.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

SAFETY_STOP_MS = 30000  # no scenario may outlive this, whatever goes wrong inside it


def guarded(fn):
    """Run one step; report a failure in place of its result so later steps still run."""
    try:
        return fn()
    except Exception as e:
        return {"failed": repr(e), "trace": traceback.format_exc()[-1500:]}


def screenshot(out_dir: Path, name: str) -> None:
    try:
        subprocess.run(["screencapture", "-x", str(out_dir / name)], capture_output=True, timeout=20)
    except Exception:
        pass


def listener(out_dir: Path) -> dict:
    """The Quartz key listener beside a running Qt loop, fed with posted keys."""
    import queue

    import Quartz
    from pynput.keyboard import Controller, Key
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from gazebox.hotkey_quartz import QuartzKeyListener

    app = QApplication([])
    events: queue.SimpleQueue = queue.SimpleQueue()
    key_listener = QuartzKeyListener("right_option", events)
    out: dict = {"started": key_listener.start(), "listener_error": key_listener.error, "phases": {}, "lag_s": [], "post": {}}
    keyboard = Controller()

    def tap(key, hold: float = 0.25) -> None:
        keyboard.press(key)
        time.sleep(hold)
        keyboard.release(key)

    def both_options() -> None:
        keyboard.press(Key.alt)
        time.sleep(0.15)
        keyboard.press(Key.alt_r)
        time.sleep(0.25)
        keyboard.release(Key.alt_r)
        time.sleep(0.15)
        keyboard.release(Key.alt)

    def right_option_with_side_bit() -> None:
        # What a real keyboard sends: a flags-changed event carrying the
        # right Option device bit (0x40) on the press.
        for down in (True, False):
            event = Quartz.CGEventCreateKeyboardEvent(None, 61, down)
            Quartz.CGEventSetType(event, Quartz.kCGEventFlagsChanged)
            Quartz.CGEventSetFlags(event, (Quartz.kCGEventFlagMaskAlternate | 0x40) if down else 0)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
            time.sleep(0.25)

    def stop_then_right_option() -> None:
        port = key_listener._tap
        out["interruptions"] = key_listener.interruptions
        key_listener.stop()
        # stop() swallows errors, so look at the tap itself.
        out["tap_valid_after_stop"] = guarded(lambda: bool(Quartz.CFMachPortIsValid(port)))
        tap(Key.alt_r)

    phases = [
        ("right_option", lambda: tap(Key.alt_r)),
        ("left_option", lambda: tap(Key.alt)),
        ("esc", lambda: tap(Key.esc, 0.05)),
        ("both_options", both_options),
        ("side_bit", right_option_with_side_bit),
        ("after_stop", stop_then_right_option),
    ]

    def collect(name: str) -> None:
        now = time.monotonic()
        kinds = []
        while not events.empty():
            kind, t = events.get()
            kinds.append(kind)
            out["lag_s"].append(round(now - t, 3))
        out["phases"][name] = kinds

    def step(index: int) -> None:
        if index > 0:
            collect(phases[index - 1][0])
        if index == len(phases):
            app.quit()
            return
        name, post = phases[index]
        out["post"][name] = guarded(post) or "posted"
        # The posted events reach the tap once the event loop runs again.
        QTimer.singleShot(700, lambda: step(index + 1))

    QTimer.singleShot(700, lambda: step(0))
    QTimer.singleShot(SAFETY_STOP_MS, app.quit)
    app.exec()
    key_listener.stop()
    return out


def menubar(out_dir: Path) -> dict:
    """The menu bar item: shown, still shown once the Dock icon is gone, and its actions wired."""
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from gazebox import macos
    from gazebox.menubar import MenuBar

    class Controller:
        status_text = "Ready"
        paused = False
        skydive = False

        def __init__(self):
            self.calls = []

        def toggle_pause(self):
            self.calls.append("toggle_pause")
            self.paused = not self.paused

        def set_skydive(self, on):
            self.calls.append(["set_skydive", on])
            self.skydive = on

    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    controller = Controller()
    bar = MenuBar(controller)
    out: dict = {"menubar_error": bar.error, "tray_created": bar.tray is not None}

    def item() -> dict:
        g = bar.tray.geometry()
        return {"visible": bar.visible, "geometry": [g.x(), g.y(), g.width(), g.height()]}

    def policy() -> int:
        import AppKit

        return int(AppKit.NSApplication.sharedApplication().activationPolicy())

    def shown() -> None:
        out["shown"] = guarded(item)
        out["policy_before"] = guarded(policy)
        screenshot(out_dir, "menubar.png")
        out["hide_dock_icon"] = macos.hide_dock_icon()
        QTimer.singleShot(1500, as_accessory)

    def as_accessory() -> None:
        out["policy_after"] = guarded(policy)
        out["as_accessory"] = guarded(item)
        screenshot(out_dir, "menubar_accessory.png")

        def use_menu():
            bar.actions["pause"].trigger()
            bar.actions["skydive"].trigger()
            return {"calls": controller.calls, "pause_text": bar.actions["pause"].text()}

        out["actions"] = guarded(use_menu)
        bar.close()
        out["visible_after_close"] = bar.visible
        app.quit()

    QTimer.singleShot(2500, shown)
    QTimer.singleShot(SAFETY_STOP_MS, app.quit)
    app.exec()
    return out


def overlay(out_dir: Path) -> dict:
    """The overlay's marker, looked for in a screen grab the way a screen agent would see it."""
    import numpy as np
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from gazebox import config
    from gazebox.capture import grab_primary
    from gazebox.overlay import Overlay, OverlayState
    from gazebox.selection import Rect

    app = QApplication([])
    screen = app.primaryScreen()
    geo = screen.geometry()
    out: dict = {"platform": app.platformName(), "screen": [geo.width(), geo.height()], "dpr": screen.devicePixelRatio()}
    window = Overlay(screen)
    window.show()
    rect = Rect(geo.width() // 2 - 200, geo.height() // 2 - 120, 400, 240)
    window.set_state(OverlayState(pin=rect))
    out["rect"] = rect.as_list()

    def grab() -> dict:
        frame = grab_primary()
        scale = frame.shape[1] / geo.width()
        import cv2

        cv2.imwrite(str(out_dir / "overlay.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        # The marker is drawn on and just outside the rect, so look a little around it.
        pad = 60
        x0, y0 = int(max(0, rect.x - pad) * scale), int(max(0, rect.y - pad) * scale)
        x1, y1 = int((rect.x + rect.w + pad) * scale), int((rect.y + rect.h + pad) * scale)
        near = frame[y0:y1, x0:x1].astype(int)
        distance = np.abs(near - np.array(config.MARKER_RGB)).sum(axis=2)
        return {
            "frame": list(frame.shape),
            "scale": scale,
            "marker_pixels": int((distance <= 24).sum()),
            "closest_distance": int(distance.min()),
        }

    def native_windows() -> list:
        import AppKit

        return [
            {
                "visible": bool(w.isVisible()),
                "ignores_mouse": bool(w.ignoresMouseEvents()),
                "sharing_type": int(w.sharingType()),
                "level": int(w.level()),
            }
            for w in AppKit.NSApp.windows()
        ]

    def shoot() -> None:
        out["grab"] = guarded(grab)
        out["windows"] = guarded(native_windows)
        app.quit()

    QTimer.singleShot(1500, shoot)
    QTimer.singleShot(SAFETY_STOP_MS, app.quit)
    app.exec()
    return out


SCENARIOS = {fn.__name__: fn for fn in (listener, menubar, overlay)}


def main(argv: list[str]) -> int:
    name, out_dir = argv[1], Path(argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = SCENARIOS[name](out_dir)
    except Exception as e:
        result = {"crashed": repr(e), "trace": traceback.format_exc()[-3000:]}
    text = json.dumps(result, indent=1, default=str)
    (out_dir / f"{name}.json").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
