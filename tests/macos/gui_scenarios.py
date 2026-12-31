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


def display(out_dir: Path) -> dict:
    """The size gazebox reads for the main display without Qt, beside the size Qt gives its primary screen."""
    from PySide6.QtWidgets import QApplication

    from gazebox import macos

    # Before there is an application object, which is how the doctor reads it.
    quartz = macos.main_display_size()
    out: dict = {"quartz": list(quartz) if quartz else None, "pump_run_loop": macos.pump_run_loop(0.05)}
    app = QApplication([])
    geo = app.primaryScreen().geometry()
    out["qt"] = [geo.width(), geo.height()]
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
            seen["skydive"] = [gazebox_app.skydive, gazebox_app.settings.pin_s, menu.actions["skydive"].isChecked()]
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


SCENARIOS = {
    fn.__name__: fn
    for fn in (listener, menubar, overlay, gaze_context, text_recognition, display, key_test, app_pynput, app_quartz)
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
