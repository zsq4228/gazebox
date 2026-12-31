"""The menu bar item, built under the offscreen platform (which has no system tray) with a stand-in controller."""

import os
import subprocess
import sys

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from gazebox import menubar  # noqa: E402
from gazebox.menubar import MenuBar  # noqa: E402


class FakeController:
    def __init__(self):
        self.status_text = "Ready"
        self.paused = False
        self.skydive = False
        self.calls = []

    def toggle_pause(self):
        self.calls.append("toggle_pause")
        self.paused = not self.paused
        self.status_text = "Paused" if self.paused else "Ready"

    def recentre(self):
        self.calls.append("recentre")

    def recalibrate(self):
        self.calls.append("recalibrate")

    def set_skydive(self, on):
        self.calls.append(("set_skydive", on))
        self.skydive = on

    def open_config(self):
        self.calls.append("open_config")

    def quit(self):
        self.calls.append("quit")


class FakeTray:
    """Stands in for QSystemTrayIcon where a real one cannot exist."""

    available = True
    made = []

    def __init__(self, icon):
        if icon is None:
            raise RuntimeError("no icon")
        self.icons = [icon]
        self.menu = None
        self.tooltip = None
        self.shown = False
        FakeTray.made.append(self)

    @staticmethod
    def isSystemTrayAvailable():
        return FakeTray.available

    def setContextMenu(self, menu):
        self.menu = menu

    def setToolTip(self, text):
        self.tooltip = text

    def setIcon(self, icon):
        self.icons.append(icon)

    def show(self):
        self.shown = True

    def hide(self):
        self.shown = False

    def isVisible(self):
        return self.shown


@pytest.fixture
def qt_app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def tray(monkeypatch):
    FakeTray.available = True
    FakeTray.made = []
    monkeypatch.setattr(QtWidgets, "QSystemTrayIcon", FakeTray)
    return FakeTray


def texts(bar):
    return ["-" if a.isSeparator() else a.text() for a in bar.menu.actions()]


def test_menu_is_built_and_the_missing_tray_is_reported(qt_app):
    controller = FakeController()
    bar = MenuBar(controller)  # must not raise although offscreen has no tray
    assert "no menu bar" in bar.error
    assert bar.visible is False
    assert bar.tray is None
    assert texts(bar) == [
        "gazebox: Ready",
        "-",
        "Pause tracking",
        "Re-centre",
        "Recalibrate…",
        "-",
        "Skydive mode",
        "Open config file",
        "-",
        "Quit gazebox",
    ]
    assert not bar.actions["status"].isEnabled()
    assert bar.actions["skydive"].isCheckable() and not bar.actions["skydive"].isChecked()
    assert controller.calls == []
    bar.close()


def test_every_action_reaches_the_controller(qt_app):
    controller = FakeController()
    bar = MenuBar(controller)
    for key in ("recentre", "recalibrate", "config", "quit"):
        bar.actions[key].trigger()
    assert controller.calls == ["recentre", "recalibrate", "open_config", "quit"]


def test_pause_and_resume(qt_app):
    controller = FakeController()
    bar = MenuBar(controller)
    bar.actions["pause"].trigger()
    assert controller.calls == ["toggle_pause"]
    assert bar.actions["pause"].text() == "Resume tracking"
    assert bar.actions["status"].text() == "gazebox: Paused"
    assert not bar.actions["recentre"].isEnabled()
    bar.actions["pause"].trigger()
    assert bar.actions["pause"].text() == "Pause tracking"
    assert bar.actions["status"].text() == "gazebox: Ready"
    assert bar.actions["recentre"].isEnabled()


def test_skydive_mode_passes_the_new_state(qt_app):
    controller = FakeController()
    bar = MenuBar(controller)
    bar.actions["skydive"].trigger()
    bar.actions["skydive"].trigger()
    assert controller.calls == [("set_skydive", True), ("set_skydive", False)]
    assert not bar.actions["skydive"].isChecked()


def test_the_check_mark_follows_the_controller_not_the_click(qt_app):
    controller = FakeController()
    controller.set_skydive = lambda on: controller.calls.append("refused")  # leaves .skydive False
    bar = MenuBar(controller)
    bar.actions["skydive"].trigger()
    assert controller.calls == ["refused"]
    assert not bar.actions["skydive"].isChecked()


def test_refresh_picks_up_changes_made_elsewhere(qt_app):
    controller = FakeController()
    bar = MenuBar(controller)
    controller.status_text = "Camera not found"
    controller.skydive = True
    controller.paused = True
    bar.refresh()
    assert texts(bar)[0] == "gazebox: Camera not found"
    assert bar.actions["skydive"].isChecked()
    assert bar.actions["pause"].text() == "Resume tracking"
    assert controller.calls == []  # showing state must not trigger anything
    # Opening the menu refreshes it too.
    controller.status_text = "Ready"
    bar.menu.aboutToShow.emit()
    assert texts(bar)[0] == "gazebox: Ready"


def test_a_failing_action_is_printed_and_the_menu_keeps_working(qt_app, capsys):
    controller = FakeController()

    def broken():
        raise RuntimeError("camera is busy")

    controller.recalibrate = broken
    bar = MenuBar(controller)
    bar.actions["recalibrate"].trigger()
    assert capsys.readouterr().out.strip() == 'gazebox: "Recalibrate" did not work (camera is busy).'
    bar.actions["pause"].trigger()
    assert controller.calls == ["toggle_pause"]


def test_a_controller_with_nothing_on_it_cannot_break_the_menu(qt_app, capsys):
    bar = MenuBar(object())
    assert texts(bar)[0] == "gazebox: Running"
    for key in ("pause", "recentre", "recalibrate", "skydive", "config", "quit"):
        bar.actions[key].trigger()
    assert capsys.readouterr().out.count("did not work") == 6
    bar.refresh()


def test_no_item_is_handed_to_the_application_menu(qt_app):
    """macOS moves items that read like Quit or Config out of a menu unless their role says otherwise."""
    from PySide6.QtGui import QAction

    bar = MenuBar(FakeController())
    assert {a.menuRole() for a in bar.actions.values()} == {QAction.MenuRole.NoRole}


def test_with_a_tray_the_item_is_shown(qt_app, tray):
    controller = FakeController()
    bar = MenuBar(controller)
    assert bar.error is None
    assert bar.visible is True
    (item,) = tray.made
    assert item.menu is bar.menu
    assert item.tooltip == "gazebox: Ready"
    assert item.icons[0].isMask()
    bar.actions["pause"].trigger()
    assert len(item.icons) == 2 and item.icons[1].isMask()  # the paused glyph
    assert item.tooltip == "gazebox: Paused"
    bar.refresh()
    assert len(item.icons) == 2  # unchanged state: the icon is not rebuilt
    bar.close()
    assert bar.visible is False


def test_a_tray_that_fails_to_appear_is_reported_and_the_menu_survives(qt_app, tray, monkeypatch):
    monkeypatch.setattr(menubar, "make_icon", lambda paused=False: None)  # FakeTray refuses it
    bar = MenuBar(FakeController())
    assert "could not be created (no icon)" in bar.error
    assert bar.visible is False
    bar.actions["pause"].trigger()
    assert bar.controller.calls == ["toggle_pause"]


def test_icon_is_a_template_drawn_in_code(qt_app):
    icon = menubar.make_icon()
    assert icon.isMask()
    assert sorted(s.width() for s in icon.availableSizes()) == list(menubar.ICON_SIZES)

    for size in menubar.ICON_SIZES:
        image = menubar.icon_pixmap(size).toImage()
        centre, corner = image.pixelColor(size // 2, size // 2), image.pixelColor(0, 0)
        assert corner.alpha() == 0
        assert centre.alpha() == 255 and centre.red() == centre.green() == centre.blue() == 0
        colours = {
            image.pixelColor(x, y).rgb() & 0xFFFFFF
            for x in range(size)
            for y in range(size)
            if image.pixelColor(x, y).alpha() > 0
        }
        assert colours == {0}  # shape only: black at varying opacity
        # the paused glyph is the box without the dot
        paused = menubar.icon_pixmap(size, paused=True).toImage()
        assert paused.pixelColor(size // 2, size // 2).alpha() == 0
        assert paused.pixelColor(size // 2, round(size * 5 / 22)).alpha() > 200  # the box's top edge


def test_before_the_qt_application_exists_it_reports_and_does_not_crash():
    """Qt aborts the process when a widget is made first; MenuBar has to notice before that."""
    code = (
        "from gazebox.menubar import MenuBar\n"
        "bar = MenuBar(object())\n"
        "print('error:', bar.error)\n"
        "print('visible:', bar.visible)\n"
        "bar.refresh(); bar.close()\n"
    )
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "Qt application has not been created" in done.stdout
    assert "visible: False" in done.stdout
