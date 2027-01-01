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


# ---- gazebox.context --------------------------------------------------------

SECRET = "hunter2-not-for-reading"  # typed into the helper's password field; no report may contain it
OFF_PX = 40  # how far under the button the gaze point is put
# The calibration error the lookups are run with. candidates_near is given a ring of half of it;
# collect looks further, out to context.rival_reach() times it (141 px).
ERROR_PX = 120.0
BOX_PX = 440  # the side of the box grabbed around the gaze point
SETTLE_S = 2.0 if sys.platform == "darwin" else 0.0  # for a new window to reach the screen
OCR_LINES = ["def refund(order, amount):", "    raise RefundTooLarge(order.id, amount)", "退款金额 Refund total: 30.00"]

# The window gaze_context looks at. It runs in a process of its own, because
# the lookups have to cross a process boundary as they do for a real app.
# The button stands alone: above and below it is empty window for further
# than collect looks around a gaze point 40 px under it, so the button is the
# one control a lookup there can find, and the fields are still inside the
# box. Margins and spacing are set, not left to the style, so that this holds
# on every platform. The window prints where its widgets are (global points:
# x, y, width, height), then READY.
HELPER_WINDOW = r"""
import sys
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

app = QApplication([])
window = QWidget()
window.setWindowTitle("Probe Window - invoice.txt")
layout = QVBoxLayout(window)
layout.setContentsMargins(20, 12, 20, 12)
layout.setSpacing(6)
label = QLabel("Quarterly invoice total")
label.setFixedHeight(24)
button = QPushButton("Export report")
field = QLineEdit("refund amount 30.00")
secret = QLineEdit(sys.argv[2])
secret.setEchoMode(QLineEdit.EchoMode.Password)
layout.addWidget(label)
layout.addSpacing(90)
layout.addWidget(button)
layout.addSpacing(200)
layout.addWidget(field)
layout.addWidget(secret)
layout.addStretch(1)
window.setGeometry(200, 120, 420, 450)
window.show()
window.setWindowFilePath(sys.argv[1])
window.raise_()
window.activateWindow()
for name, widget in (("label", label), ("button", button), ("field", field), ("secret", secret)):
    corner = widget.mapToGlobal(widget.rect().topLeft())
    print(name, corner.x(), corner.y(), widget.width(), widget.height())
print("READY", flush=True)
app.exec()
"""


def timed(fn) -> dict:
    """Run one step and report {"result", "ms"}, or the failure in place of both."""
    start = time.perf_counter()
    try:
        result = fn()
    except Exception as e:
        return {"failed": repr(e), "trace": traceback.format_exc()[-1500:]}
    return {"result": result, "ms": round((time.perf_counter() - start) * 1000, 1)}


def start_helper_window(document: Path) -> tuple[subprocess.Popen, dict]:
    """Start the helper window. Returns its process and where its widgets are: {name: [x, y, w, h]}."""
    import threading

    helper = subprocess.Popen(
        [sys.executable, "-c", HELPER_WINDOW, str(document), SECRET], stdout=subprocess.PIPE, text=True
    )
    watchdog = threading.Timer(30, helper.kill)  # a helper that never reports must not hang the scenario
    watchdog.start()
    widgets: dict = {}
    try:
        for line in helper.stdout:
            words = line.split()
            if words == ["READY"]:
                return helper, widgets
            if len(words) == 5:
                widgets[words[0]] = [float(word) for word in words[1:]]
    finally:
        watchdog.cancel()
    helper.kill()
    raise RuntimeError(f"the helper window did not start (exit code {helper.wait(10)})")


def gaze_point(widgets: dict) -> tuple[float, float]:
    """Where gaze_context puts the gaze: on empty window, under the middle of the button."""
    x, y, w, h = widgets["button"]
    return x + w / 2, y + h + OFF_PX


def room_around_gaze(widgets: dict) -> dict:
    """How far the scenario's gaze point is from the widgets other than the button, in px.

    "above" is to the label and "below" to the first field. Both have to be
    more than collect looks around the gaze point for the button to be the
    only control it finds. "to_box_edge" is what is left between the field's
    lower edge and the edge of the box, which has to stay positive for the
    field's text to be in the crop.
    """
    _, gaze_y = gaze_point(widgets)
    label, field = widgets["label"], widgets["field"]
    return {
        "above": gaze_y - (label[1] + label[3]),
        "below": field[1] - gaze_y,
        "to_box_edge": BOX_PX / 2 - (field[1] + field[3] - gaze_y),
    }


def gaze_context(out_dir: Path) -> dict:
    """What gazebox.context says about the helper window: its name, its button, and the button from 40 px off."""
    from PySide6.QtGui import QGuiApplication

    from gazebox import context, permissions
    from gazebox.capture import crop, encode_png, grab_primary
    from gazebox.selection import box_around

    app = QGuiApplication.instance() or QGuiApplication([])
    screen = app.primaryScreen().geometry()
    out: dict = {
        "screen": [screen.width(), screen.height()],
        "accessibility": permissions.accessibility(),
        "screen_recording": permissions.screen_recording(),
        "ocr_available": context.ocr_available(),
    }
    document = (out_dir / "invoice.txt").resolve()
    document.write_text("Quarterly invoice total\n")  # the window is told it shows this file
    out["document"] = str(document)
    helper, widgets = start_helper_window(document)
    try:
        time.sleep(SETTLE_S)
        out["helper_pid"], out["widgets"] = helper.pid, widgets

        def centre(name: str) -> tuple[float, float]:
            x, y, w, h = widgets[name]
            return x + w / 2, y + h / 2

        def box(point):
            return box_around(point, (BOX_PX, BOX_PX), screen.width(), screen.height())

        gaze = gaze_point(widgets)
        out["gaze"], out["box"], out["room"] = list(gaze), box(gaze).as_list(), room_around_gaze(widgets)

        # The first message to an app sets up the connection, so it is the slow one. It gets
        # more time here than gazebox gives it; what it took is in the report.
        out["first_contact"] = timed(lambda: context.element_chain(helper.pid, *centre("button"), deadline_s=2.0))
        out["window"] = timed(lambda: context.window_at(*centre("button")))
        out["chains"] = {
            name: timed(lambda name=name: context.element_chain(helper.pid, *centre(name))) for name in widgets
        }
        found = timed(lambda: context.candidates_near(helper.pid, gaze, ERROR_PX / 2))
        out["candidates"] = found

        def choose() -> dict:
            ranked = context.rank_elements(found["result"], gaze, ERROR_PX, box(gaze))
            winner, shortlist = context.pick(ranked)
            return {"ranked": ranked, "winner": winner, "shortlist": shortlist}

        out["choice"] = guarded(choose)

        # Text recognition loads its model on first use. Loaded ahead, as the app would at start.
        start = time.perf_counter()
        warming = context.warm_up()
        if warming is not None:
            warming.join(60)
        out["warm_up"] = {
            "started": warming is not None,
            "finished": warming is not None and not warming.is_alive(),
            "ms": round((time.perf_counter() - start) * 1000),
        }

        def select(point, name: str, error_px: float) -> dict:
            """What the app does on key release: grab the box around the point, then describe it."""
            rect = box(point)
            frame = grab_primary()
            png = encode_png(crop(frame, rect, frame.shape[1] / screen.width()))
            (out_dir / name).write_bytes(png)
            return context.collect(point, rect, png, error_px=error_px)

        out["collect"] = timed(lambda: select(gaze, "context_crop.png", ERROR_PX))
        # With the gaze on the password field, and a calibration fine enough to be sure of it.
        out["collect_on_secret"] = timed(lambda: select(centre("secret"), "context_secret_crop.png", 8.0))

        # Not asserted on, for tuning: does Vision read interface text in an image as large as
        # the whole screen, where a line is under its default minimum text height, and what
        # does asking for smaller text cost?
        def small_text() -> dict:
            whole = encode_png(grab_primary())
            languages = list(context.OCR_LANGUAGES)

            def read(min_text_height):
                return [line["text"] for line in context._vision_lines(whole, languages, min_text_height)]

            return {"default": timed(lambda: read(None)), "min_height_1_64": timed(lambda: read(1 / 64))}

        out["small_text"] = guarded(small_text)
        screenshot(out_dir, "context.png")
    finally:
        # The window must be gone before the next scenario looks at the screen.
        helper.terminate()
        try:
            helper.wait(10)
        except subprocess.TimeoutExpired:
            helper.kill()
    return out


def text_recognition(out_dir: Path) -> dict:
    """Vision reading three rendered lines: two of code, one of Chinese beside English."""
    from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter

    from gazebox import context

    app = QGuiApplication.instance() or QGuiApplication([])  # noqa: F841  (fonts need an application object)
    width, height = 900, 260
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor(255, 255, 255))
    painter = QPainter(image)
    font = QFont("Menlo")
    font.setPointSize(20)
    painter.setFont(font)
    painter.setPen(QColor(20, 20, 20))
    for index, line in enumerate(OCR_LINES):
        painter.drawText(20, 60 + index * 60, line)
    painter.end()
    path = out_dir / "ocr_input.png"
    image.save(str(path))
    png = path.read_bytes()

    out: dict = {"available": context.ocr_available(), "drawn": OCR_LINES, "size": [width, height]}
    out["first"] = timed(lambda: context.ocr_lines(png))  # this call loads the model
    out["second"] = timed(lambda: context.ocr_lines(png))
    # For choosing the language order: what Vision returns before gazebox tidies the punctuation,
    # and whether the Chinese of the third line is in it. None when Vision could not be asked.
    out["raw_english_first"] = timed(lambda: context._vision_lines(png, ["en-US", "zh-Hans"]))
    out["raw_chinese_first"] = timed(lambda: context._vision_lines(png, ["zh-Hans", "en-US"]))

    def chinese_read(step: dict):
        if "result" not in step:
            return None
        return any(OCR_LINES[2].split()[0] in "".join(line["text"].split()) for line in step["result"])

    out["chinese_read"] = {
        "english_first": chinese_read(out["raw_english_first"]),
        "chinese_first": chinese_read(out["raw_chinese_first"]),
    }
    lines = out["second"].get("result") or []
    on_third_line = (200, 60 + 2 * 60 - 8)  # just above the baseline the third line was drawn on
    out["nearest_to_third_line"] = guarded(
        lambda: [line["text"] for line in context.nearest_lines(lines, on_third_line, size=(width, height))]
    )
    return out


# ---- first run, and the app with its menu and its key listener ------------------------------


def post_right_option(hold: float = 0.3) -> None:
    """A press and a release of right Option, as flags-changed events with the device bit a keyboard sets.

    Only Core Graphics calls, so it can be posted from a thread while the
    main thread is busy waiting for the key.
    """
    import Quartz

    for down in (True, False):
        event = Quartz.CGEventCreateKeyboardEvent(None, 61, down)
        Quartz.CGEventSetType(event, Quartz.kCGEventFlagsChanged)
        Quartz.CGEventSetFlags(event, (Quartz.kCGEventFlagMaskAlternate | 0x40) if down else 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        time.sleep(hold)


def part_beside_whole(width: int, height: int) -> dict:
    """A part of the screen grabbed by itself, beside the same part cut from a grab of all of it.

    The app looks under a marker the first way, and compares what it sees
    with the selection's screenshot, which is made the second way. So the
    two have to show the same thing, and the first has to be the cheaper.
    `width` and `height` are the screen's, in points.
    """
    from gazebox import capture, marker
    from gazebox.selection import Rect

    rect = Rect(width // 2 - 165, height // 2 - 165, 330, 330)  # the inside of a marker on an ordinary box
    whole = timed(capture.grab_primary)
    part = timed(lambda: capture.grab_part(rect))
    if "failed" in whole or "failed" in part:
        return {"failed": whole.get("failed") or part.get("failed"), "of_the_whole": "failed" in whole}
    frame, alone = whole["result"], part["result"]
    cut = capture.crop(frame, rect, frame.shape[1] / width)
    before, now = marker.thumbnail(cut, rect.w, rect.h), marker.thumbnail(alone, rect.w, rect.h)
    other, anything, windows = marker.compare(before, now) if before.shape == now.shape else (None, None, None)
    return {
        "rect": rect.as_list(),
        "whole_shape": list(frame.shape),
        "cut_shape": list(cut.shape),
        "part_shape": list(alone.shape),
        "thumbnails": [list(before.shape), list(now.shape)],
        "windows": {"other": other, "showing": anything, "all": windows},
        "replaced": bool(marker.replaced(before, now)) if before.shape == now.shape else None,
        "whole_ms": whole["ms"],
        "part_ms": part["ms"],
    }


def display(out_dir: Path) -> dict:
    """The size gazebox reads for the main display without Qt, beside the size Qt gives its primary screen.

    And, with the screen's size known, a part of the screen grabbed by itself beside a grab of all of it.
    """
    from PySide6.QtWidgets import QApplication

    from gazebox import macos

    # Before there is an application object, which is how the doctor reads it.
    quartz = macos.main_display_size()
    out: dict = {"quartz": list(quartz) if quartz else None, "pump_run_loop": macos.pump_run_loop(0.05)}
    app = QApplication([])
    geo = app.primaryScreen().geometry()
    out["qt"] = [geo.width(), geo.height()]
    out["part"] = guarded(lambda: part_beside_whole(geo.width(), geo.height()))
    return out


def key_test(out_dir: Path) -> dict:
    """The walk-through's "hold the key now": setup.key_heard with each listener, with and without a key."""
    import threading

    from gazebox import config, hotkey, permissions, setup

    out: dict = {
        "input_monitoring": permissions.input_monitoring(),
        "blocked": guarded(hotkey.listening_blocked),
        "posts": {},
    }
    for backend in ("pynput", "quartz"):
        settings = config.Settings(hotkey="right_option", hotkey_backend=backend)
        # Nothing runs the main run loop here but key_heard itself, as in the terminal.
        poster = threading.Timer(1.5, lambda backend=backend: out["posts"].update({backend: guarded(post_right_option) or "posted"}))
        poster.start()
        out[backend] = timed(lambda: setup.key_heard(settings, 8.0))
        poster.cancel()
        poster.join(5)
        out[f"{backend}_with_no_key"] = timed(lambda: setup.key_heard(settings, 1.0))
    return out


class NoCamera:
    """Stands in for the tracker: a runner has no camera, and asking macOS for one would leave its prompt on the screen."""

    calls: list = []

    def __init__(self, camera_index=0, *args, **kwargs):
        self.error = None

    def start(self):
        NoCamera.calls.append("start")

    def stop(self):
        NoCamera.calls.append("stop")

    def drain(self):
        return []


class NoKeyboard:
    """Stands in for the key listener where there is no keyboard to listen to (anywhere but a Mac)."""

    problem = None
    warning = None
    alive = True
    active = None

    def __init__(self, key_name, events, backend="pynput"):
        pass

    def start(self):
        return True

    def stop(self):
        pass


def app_shell(out_dir: Path, backend: str) -> dict:
    """The real app with its menu bar item and the key listener `backend` names; only the camera is not real.

    It hears a posted tap of right Option, and its menu pauses and resumes it.
    """
    import numpy as np
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    import gazebox.tracker
    from gazebox import app as app_mod
    from gazebox import config, macos
    from gazebox.capture import grab_primary
    from gazebox.model import GazeModel
    from gazebox.overlay import OverlayState
    from gazebox.selection import Rect

    NoCamera.calls = []
    gazebox.tracker.GazeTracker = NoCamera
    if sys.platform != "darwin":
        app_mod.HotkeyListener = NoKeyboard

    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    geo = app.primaryScreen().geometry()
    rng = np.random.default_rng(0)
    model = GazeModel.fit(rng.normal(size=(60, 8)), rng.uniform(0, 500, size=(60, 2)), (geo.width(), geo.height()))
    model.error_px = 90.0
    settings = config.Settings(hotkey="right_option", hotkey_backend=backend, recenter="off", menu_bar=True)
    out: dict = {"backend": backend, "hide_dock_icon": macos.hide_dock_icon()}  # as run_app does, in this order
    gazebox_app = app_mod.GazeboxApp(settings, model, app)
    heard: list = []
    handle = gazebox_app.handle

    def note(action, t):
        heard.append(action.value)
        return handle(action, t)

    gazebox_app.handle = note
    gazebox_app.start()
    menu = gazebox_app.menu

    def policy() -> int:
        import AppKit

        return int(AppKit.NSApplication.sharedApplication().activationPolicy())

    rect = Rect(geo.width() // 2 - 200, geo.height() // 2 - 120, 400, 240)

    def marker_pixels() -> int:
        """How much of the marker's colour a screen grab shows around `rect`, as in the overlay scenario."""
        frame = grab_primary()
        scale = frame.shape[1] / geo.width()
        pad = 60
        x0, y0 = int(max(0, rect.x - pad) * scale), int(max(0, rect.y - pad) * scale)
        x1, y1 = int((rect.x + rect.w + pad) * scale), int((rect.y + rect.h + pad) * scale)
        distance = np.abs(frame[y0:y1, x0:x1].astype(int) - np.array(config.MARKER_RGB)).sum(axis=2)
        return int((distance <= 24).sum())

    def started() -> None:
        out["menu"] = {
            "error": menu.error if menu is not None else "no menu was made",
            "visible": bool(menu is not None and menu.visible),
            "status": gazebox_app.status_text,
        }
        out["policy"] = guarded(policy)
        out["listener"] = {
            "active": gazebox_app.listener.active,
            "problem": gazebox_app.listener.problem,
            "warning": gazebox_app.listener.warning,
            "alive": gazebox_app.listener.alive,
        }
        # A marker, as a selection leaves one: the overlay of an app with no Dock icon has to show all the same.
        gazebox_app.state = OverlayState(pin=rect)
        gazebox_app.pin_until = gazebox_app.clock() + 60
        gazebox_app._dirty = True
        QTimer.singleShot(700, marked)

    def marked() -> None:
        out["marker_pixels"] = guarded(marker_pixels)
        screenshot(out_dir, f"app_{backend}.png")
        out["post"] = guarded(lambda: post_right_option(0.08)) or "posted"  # shorter than a hold: a tap
        QTimer.singleShot(900, tapped)

    def tapped() -> None:
        out["heard"] = list(heard)
        out["marker_after_tap"] = gazebox_app.state.pin is not None  # a tap clears the marker

        def use_menu() -> dict:
            seen: dict = {}
            menu.actions["pause"].trigger()
            seen["paused"] = [gazebox_app.paused, menu.actions["pause"].text(), gazebox_app.status_text, list(NoCamera.calls)]
            menu.actions["pause"].trigger()
            seen["resumed"] = [gazebox_app.paused, menu.actions["pause"].text(), list(NoCamera.calls)]
            menu.actions["skydive"].trigger()
            seen["skydive"] = [gazebox_app.skydive, gazebox_app.pin_s, menu.actions["skydive"].isChecked()]
            return seen

        out["menu_actions"] = guarded(use_menu)
        gazebox_app.shutdown()
        out["visible_after_shutdown"] = bool(menu is not None and menu.visible)
        app.quit()

    QTimer.singleShot(1500 if sys.platform == "darwin" else 50, started)
    QTimer.singleShot(SAFETY_STOP_MS, app.quit)
    app.exec()
    return out


def app_pynput(out_dir: Path) -> dict:
    return app_shell(out_dir, "pynput")


def app_quartz(out_dir: Path) -> dict:
    return app_shell(out_dir, "quartz")


# ---- one selection, end to end ---------------------------------------------------------------

HOLD_S = 1.2  # how long right Option is held: long enough for the box to settle on the gaze
# How long the second selection's marker is left up before the window under it is closed: longer than a marker
# has to be up before the screen may take it down, and long enough for the app to have looked at what it frames.
MARKED_S = 2.0
# How long the marker is then given to go. It needs a look that shows the window gone, and 0.6 s of that staying.
GONE_WITHIN_S = 6.0
HEAD = (0.5, 0.45, 0.0, 0.6)  # the head features of someone sitting still in front of the camera
# This scenario waits for text recognition to load and makes two selections, so it may take longer than the others.
SELECTION_STOP_MS = 90000


def gaze_features(point, screen):
    """The gaze features of eyes resting on `point`, as `synthetic_calibration` reads them."""
    import numpy as np

    h, v = point[0] / screen[0] - 0.5, point[1] / screen[1] - 0.5
    return np.array([h, v, h, v, *HEAD], dtype=float)


def synthetic_calibration(screen, error_px: float, box_px: int):
    """A calibration that maps `gaze_features(point, screen)` back to `point`, to the pixel.

    A fitted model is a few px off, and here the gaze has to sit exactly 40 px
    under the button. It claims a mean error of `error_px`, and an error on
    each axis that makes the box `box_px` on a side at the default coverage.
    """
    from statistics import NormalDist

    import numpy as np

    from gazebox import config
    from gazebox.model import GazeModel

    width, height = screen
    weights = np.zeros((9, 2))
    weights[0, 0], weights[1, 1] = width, height  # the first two columns are h and v
    model = GazeModel(
        mean=np.zeros(9), scale=np.ones(9), weights=weights, y_mean=np.array([width / 2, height / 2]), screen=(width, height)
    )
    half_box_in_rms = NormalDist().inv_cdf((1 + config.Settings().box_coverage ** 0.5) / 2)
    model.error_px = error_px
    model.rms_x_px = model.rms_y_px = box_px / (2 * half_box_in_rms)
    model.head_mean = np.array(HEAD)
    return model


class SteadyGaze:
    """Stands in for the tracker: no camera, and eyes that rest on one point.

    A runner has no camera, and asking macOS for one would leave its prompt
    on the screen. Each time the app asks, this hands over at most one frame,
    30 a second as a camera does, stamped with the time it is handed over.
    """

    features = None  # the gaze features to report; the scenario sets them

    def __init__(self, camera_index=0, *args, **kwargs):
        self.error = None
        self._next = 0.0

    def start(self):
        pass

    def stop(self):
        pass

    def drain(self):
        now = time.monotonic()
        if SteadyGaze.features is None or now < self._next:
            return []
        self._next = now + 1 / 30
        return [(now, SteadyGaze.features)]


def made_up_screen(width: int, height: int):
    """A screenshot for where there is no screen to grab: 2 px to the point, and not blank."""
    import numpy as np

    rows, columns = np.indices((height * 2, width * 2))
    frame = np.empty((height * 2, width * 2, 3), dtype=np.uint8)
    frame[..., 0], frame[..., 1], frame[..., 2] = columns % 256, rows % 256, (rows + columns) % 256
    return frame


# Prints the process id and the name of the app in front, as a process that has just started is told them.
FRONT_SCRIPT = """
import AppKit
app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
print(int(app.processIdentifier()), app.localizedName())
"""


def app_in_front() -> dict:
    """The app that is in front and has the keyboard now: {"pid", "name"}, both None anywhere but on a Mac.

    Asked in a process of its own. AppKit tells a process who is in front
    as of the last turn of that process's main run loop, and a process
    started for the question has nothing older to go by.
    """
    if sys.platform != "darwin":
        return {"pid": None, "name": None}
    done = subprocess.run([sys.executable, "-c", FRONT_SCRIPT], capture_output=True, text=True, timeout=30)
    pid, _, name = done.stdout.strip().partition(" ")
    if done.returncode != 0 or not pid.isdigit():
        raise RuntimeError(f"could not ask who is in front (exit code {done.returncode}): {done.stderr[-500:]}")
    return {"pid": int(pid), "name": name}


def marker_pixels(frame, rect, scale: float, pad: int = 60) -> int:
    """How many pixels of the marker's colour a screen grab shows on and around `rect` ([x, y, w, h] in points)."""
    import numpy as np

    from gazebox import config

    x, y, w, h = rect
    x0, y0 = int(max(0, x - pad) * scale), int(max(0, y - pad) * scale)
    x1, y1 = int((x + w + pad) * scale), int((y + h + pad) * scale)
    distance = np.abs(frame[y0:y1, x0:x1].astype(int) - np.array(config.MARKER_RGB)).sum(axis=2)
    return int((distance <= 24).sum())


def box_on_the_edge(image) -> float:
    """How much of the outermost row of pixels round `image` has the colour of the selection box, from 0 to 1.

    `image` is a saved crop as cv2 reads it (blue, green, red). The box is a
    line along the edge of what is captured, and it has to be off the screen
    before the screenshot is taken. A crop taken with the box still up has
    that line nearly all the way round it; the crops of earlier runs on
    macOS 15 and 26 had no pixel on their edge anywhere near its colour.
    """
    import numpy as np

    from gazebox.overlay import ACCENT

    colour = np.array([ACCENT.blue(), ACCENT.green(), ACCENT.red()])
    edge = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]]).astype(int)
    return float((np.abs(edge - colour).sum(axis=1) <= 60).mean())


def app_selection(out_dir: Path) -> dict:
    """Two selections through the whole app: hold right Option with the gaze 40 px under a button, and let go.

    The overlay, the key listener, the screen capture and the reading of the
    screen are the real ones. Only the camera is not: a tracker that reports
    a steady gaze stands in, with a calibration made to map it to the pixel.
    Anywhere but a Mac the keys are put on the app's queue and the screenshot
    is made up, so that the same steps run as far as they can.

    The app starts as `gazebox run` starts it, and in run_app's order: who
    is in front is noted, then Qt's application object is made, then the
    app. Nothing here imports a macOS framework before that, so what
    start-up prints and how long its warm-up takes are what a user gets.

    Who is in front is reported three times: before the app starts, when
    it has started, and after the first selection. On a Mac that should be
    the helper window's app each time. Qt brings this process to the front
    as its event loop starts, and the app gives the front back.

    The first selection is the one the smoke test asserts on. The helper
    window has been sent one accessibility message by then, with two seconds
    to answer, because the first message to an app is the slow one. The
    second selection is made in a new helper that nobody has asked anything,
    which is how the first selection in every app goes in real use. Whether
    its button is named in the tenth of a second gazebox gives a message is
    reported and not asserted.

    The second selection's marker is then left up for two seconds, and the
    window under it is closed. On a Mac the app sees that on the screen and
    takes the marker down. Where the screenshot is made up nothing changes
    under the marker, and it stays.
    """
    import contextlib
    import io
    import os
    import shutil
    import threading

    home = out_dir / "selection-home"  # what gazebox saves goes where the report goes, and is uploaded with it
    shutil.rmtree(home, ignore_errors=True)
    os.environ["GAZEBOX_HOME"] = str(home)

    import cv2
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    import gazebox.tracker
    from gazebox import app as app_mod
    from gazebox import config, context, macos, permissions, store

    on_a_mac = sys.platform == "darwin"
    SteadyGaze.features = None
    gazebox.tracker.GazeTracker = SteadyGaze
    out: dict = {"steps": []}
    document = (out_dir / "invoice.txt").resolve()
    document.write_text("Quarterly invoice total\n")
    # The helper's window is up and in front before there is an application object in this process, as
    # the app the user is in is up and in front before `gazebox` is started.
    helper, widgets = start_helper_window(document)
    helpers = [helper]
    done = {"finished": False}
    try:
        time.sleep(SETTLE_S)
        out["helper_pid"], out["widgets"] = helper.pid, widgets

        # As run_app does, and in its order: who is in front is noted before Qt starts, to be given the
        # front back. This process has asked macOS nothing before this.
        front = macos.frontmost_app()
        out["front"] = {
            "own_pid": os.getpid(),
            "before": guarded(app_in_front),
            "noted": macos.app_pid(front),
            "started": None,
            "selected": None,
            "handed_back": None,  # what macOS said when the app asked it to give the front back; None: never asked
        }
        app = QApplication([])
        app.setQuitOnLastWindowClosed(False)
        geo = app.primaryScreen().geometry()
        screen = (geo.width(), geo.height())
        if not on_a_mac:
            from gazebox.capture import crop

            app_mod.HotkeyListener = NoKeyboard
            app_mod.grab_primary = lambda: made_up_screen(*screen)
            # A look under a marker grabs that part of the screen by itself.
            app_mod.grab_part = lambda rect: crop(made_up_screen(*screen), rect, 2.0)
        out["screen"] = list(screen)
        out["hide_dock_icon"] = macos.hide_dock_icon()  # as run_app does for a menu bar app

        gaze = gaze_point(widgets)
        out["gaze"] = list(gaze)
        SteadyGaze.features = gaze_features(gaze, screen)
        model = synthetic_calibration(screen, ERROR_PX, BOX_PX)
        # A marker for a minute: longer than both selections take, so that none runs out while it is looked at.
        settings = config.Settings(hotkey="right_option", recenter="off", menu_bar=True, pin_s=60.0)
        gazebox_app = app_mod.GazeboxApp(settings, model, app)
        out["box_wh"] = list(gazebox_app.box_wh)

        heard: list = []
        saves: list = []
        handle, save = gazebox_app.handle, gazebox_app._save

        def note(action, t):
            heard.append(action.value)
            return handle(action, t)

        def note_save(png, meta):
            record = save(png, meta)
            saves.append(dict(record))  # as it is the moment the key comes up
            return record

        gazebox_app.handle, gazebox_app._save = note, note_save
        said = io.StringIO()
        started = time.monotonic()
        with contextlib.redirect_stdout(said):
            gazebox_app.start(front)
        out["start_s"], out["start_text"] = round(time.monotonic() - started, 2), said.getvalue()
        out["listener"] = {"active": gazebox_app.listener.active, "problem": gazebox_app.listener.problem}

        phase = {"name": "start", "since": time.monotonic(), "key_up_sent": False}
        second: dict = {}

        def go(name: str) -> None:
            out["steps"].append([phase["name"], round(time.monotonic() - phase["since"], 2)])
            phase.update(name=name, since=time.monotonic(), key_up_sent=False)

        def press() -> None:
            if on_a_mac:
                # From a thread: the event loop has to turn while the key is down.
                threading.Thread(target=lambda: post_right_option(HOLD_S), daemon=True).start()
            else:
                gazebox_app.keys.put(("down", time.monotonic()))

        def let_go_when_due(waited: float) -> None:
            """Anywhere but a Mac, where nothing posts the key-up: put it on the app's queue when the hold is over."""
            if not on_a_mac and not phase["key_up_sent"] and waited >= HOLD_S:
                phase["key_up_sent"] = True
                gazebox_app.keys.put(("up", time.monotonic()))

        def tap_the_key() -> None:
            if on_a_mac:
                post_right_option(0.08)  # shorter than a hold: a tap
            else:
                now = time.monotonic()
                gazebox_app.keys.put(("down", now - 0.08))
                gazebox_app.keys.put(("up", now))

        def pin() -> list | None:
            return gazebox_app.state.pin.as_list() if gazebox_app.state.pin is not None else None

        def on_the_clipboard() -> list:
            image = app.clipboard().image()
            return [image.width(), image.height()]

        def watch() -> dict:
            """How the app's looking at what the marker frames is going."""
            watching = gazebox_app.watch
            return {
                "watching": watching is not None,
                "has_reference": watching is not None and watching.reference is not None,
                "look_failed": gazebox_app._look_failed,
            }

        def grab(name: str, around) -> dict:
            frame = app_mod.grab_primary()
            scale = frame.shape[1] / screen[0]
            cv2.imwrite(str(out_dir / name), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            seen = {"scale": scale, "frame": list(frame.shape), "pin": pin(), "pin_label": gazebox_app.state.pin_label}
            seen["watch"] = watch()
            if around is not None:
                seen["marker_pixels"] = marker_pixels(frame, around, scale)
            return seen

        def crop_report(path) -> dict | None:
            if not isinstance(path, str):
                return None
            image = cv2.imread(path, cv2.IMREAD_COLOR)
            if image is None:
                return {"path": path, "wh": None, "spread": None, "box_edge": None}
            # The spread of the pixel values is 0 for a blank image.
            return {
                "path": path,
                "wh": [image.shape[1], image.shape[0]],
                "spread": round(float(image.std()), 2),
                "box_edge": round(box_on_the_edge(image), 3),
            }

        def settled(record) -> bool:
            """Whether the app has nothing more to add to its latest selection."""
            return record is not None and not app_mod.is_pending(record) and gazebox_app.capture is None

        def first_is_over() -> None:
            """Keep what the first selection left behind, before the second one adds to it."""
            out["heard"] = list(heard)
            record = out.get("record") or {}
            out["crops"] = guarded(
                lambda: {key: crop_report(record.get(key)) for key in ("image", "region_image", "context_image")}
            )
            out["home"] = sorted(str(path.relative_to(home)) for path in home.rglob("*") if path.is_file())

        def new_helper() -> None:
            """Close the helper and open another in its place: the same window, in an app nobody has asked anything."""
            helper.terminate()
            try:
                helper.wait(10)
            except subprocess.TimeoutExpired:
                helper.kill()
            other, other_widgets = start_helper_window(document)
            helpers.append(other)
            other_gaze = gaze_point(other_widgets)
            SteadyGaze.features = gaze_features(other_gaze, screen)
            second.update(helper_pid=other.pid, widgets=other_widgets, gaze=list(other_gaze))

        def finish() -> None:
            if done["finished"]:
                return
            done["finished"] = True
            ticker.stop()
            if "heard" not in out:
                first_is_over()
            out["second"] = second
            guarded(gazebox_app.shutdown)
            app.quit()

        def tick() -> None:
            name, waited = phase["name"], time.monotonic() - phase["since"]
            if name == "start" and waited >= (1.5 if on_a_mac else 0.05):
                go("warm_up")
            elif name == "warm_up":
                # Text recognition loads its model when the app starts. A selection made before
                # that is done would wait for it, so the key is not pressed until it is.
                warming = gazebox_app.warming
                if warming is None or not warming.is_alive() or waited >= 30:
                    out["warm_up"] = {
                        "started": warming is not None,
                        "finished": warming is None or not warming.is_alive(),
                        "s": round(time.monotonic() - started, 2),
                    }
                    # Asked only now, so that the app was the first to load what these need.
                    out["accessibility"] = permissions.accessibility()
                    out["screen_recording"] = permissions.screen_recording()
                    out["ocr_available"] = context.ocr_available()
                    # The first message to an app sets up the connection and is the slow one, as in gaze_context.
                    x, y, w, h = widgets["button"]
                    out["first_contact"] = timed(
                        lambda: context.element_chain(helper.pid, x + w / 2, y + h / 2, deadline_s=2.0)
                    )
                    # The event loop has been running for a second and a half and more: Qt has brought
                    # this process to the front by now, and the app has had its turn to give the front back.
                    out["front"]["started"] = guarded(app_in_front)
                    out["post"] = guarded(press) or "posted"
                    go("hold")
            elif name == "hold":
                if "box_while_held" not in out and waited >= HOLD_S * 0.75:
                    box = gazebox_app.state.box
                    out["box_while_held"] = box.as_list() if box is not None else None
                let_go_when_due(waited)
                if saves or waited >= HOLD_S + 6:
                    if saves:
                        out["saved_at_release"] = saves[0]
                    go("reading")
            elif name == "reading":
                # Until the app has nothing more to add: the picture of the screen, and what it read there.
                record = store.latest_selection()
                if "named_s" not in out and record is not None and record.get("kind") == "element":
                    out["named_s"] = round(waited, 2)  # how long after the release the selection became the button
                if settled(record) or waited >= 10:
                    out["record"], out["read_s"] = record, round(waited, 2)
                    go("marked")
            elif name == "marked" and waited >= 0.7:  # time for the marker to be painted where it now belongs
                around = pin() or (out.get("record") or {}).get("rect")
                phase["around"] = around
                out["marked"] = guarded(lambda: grab("selection_marked.png", around))
                out["clipboard_wh"] = guarded(on_the_clipboard)
                out["front"]["selected"] = guarded(app_in_front)
                out["front"]["handed_back"] = gazebox_app.handed_back
                out["tap"] = guarded(tap_the_key) or "posted"
                go("tapped")
            elif name == "tapped" and waited >= 0.9:
                out["cleared"] = guarded(lambda: grab("selection_cleared.png", phase.get("around")))
                first_is_over()
                go("second_helper")
                new_helper()
                phase["since"] = time.monotonic()  # the new window gets its time to reach the screen from here
            elif name == "second_helper" and waited >= SETTLE_S:
                second["post"] = guarded(press) or "posted"
                go("second_hold")
            elif name == "second_hold":
                let_go_when_due(waited)
                if len(saves) > 1 or waited >= HOLD_S + 6:
                    go("second_reading")
            elif name == "second_reading":
                record = store.latest_selection() if len(saves) > 1 else None
                if "named_s" not in second and record is not None and record.get("kind") == "element":
                    second["named_s"] = round(waited, 2)
                if settled(record) or waited >= 10:
                    second.update(
                        record=record,
                        read_s=round(waited, 2),
                        named=bool(record) and record.get("kind") == "element",
                        heard=heard[len(out["heard"]) :],
                        pin=pin(),
                        pin_label=gazebox_app.state.pin_label,
                    )
                    go("second_marked")
            elif name == "second_marked" and waited >= MARKED_S:
                # The window was there all this time, and so the marker should be.
                second["watch"], second["pin_before_close"] = watch(), pin()
                helpers[-1].terminate()  # the window under the marker closes
                go("window_closed")
            elif name == "window_closed":
                if pin() is None or waited >= (GONE_WITHIN_S if on_a_mac else 1.0):
                    second.update(
                        pin_after_close=pin(),
                        waited_s=round(waited, 2),
                        said_why=gazebox_app._said_content_gone,
                        watch_after_close=watch(),
                    )
                    guarded(lambda: grab("selection_window_closed.png", None))
                    finish()

        def safely() -> None:
            try:
                tick()
            except Exception as e:
                failure = {"in": phase["name"], "error": repr(e), "trace": traceback.format_exc()[-1500:]}
                # What the first selection showed still stands when only the second one went wrong.
                (second if phase["name"].startswith("second") else out)["failed"] = failure
                finish()

        ticker = QTimer()
        ticker.timeout.connect(safely)
        ticker.start(50)
        QTimer.singleShot(SELECTION_STOP_MS, finish)
        app.exec()
        out["steps"].append([phase["name"], round(time.monotonic() - phase["since"], 2)])
    finally:
        for process in helpers:
            process.terminate()
        for process in helpers:
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                process.kill()
    return out


SCENARIOS = {
    fn.__name__: fn
    for fn in (
        listener, menubar, overlay, gaze_context, text_recognition, display, key_test, app_pynput, app_quartz,
        app_selection,
    )  # fmt: skip
}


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
