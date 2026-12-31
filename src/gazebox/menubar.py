"""A menu bar item for a running gazebox.

  gazebox: Ready          (status line, not clickable)
  Pause tracking          (Resume tracking while paused)
  Re-centre
  Recalibrate…
  Skydive mode            (checkable)
  Open config file
  Quit gazebox

The item is a convenience and nothing may depend on it: when it cannot be
made, `MenuBar.error` says why and the app carries on without it. On macOS Qt
cannot tell whether the icon really appeared, so everything the menu shows
should also be visible in the terminal or on the overlay.

`MenuBar` does not know the app. It talks to a controller (see `Controller`),
which makes the menu testable with a stand-in and leaves the wiring to the app.
"""

from __future__ import annotations

from typing import Protocol

ICON_SIZES = (22, 44)  # a menu bar is 22 to 24 points high: one pixmap for 1x, one for Retina


class Controller(Protocol):
    """What the menu needs from the app.

    The three attributes are read again on every `MenuBar.refresh()`. The
    methods are called from the Qt main thread when a menu item is chosen.
    """

    status_text: str  # one short line: "Ready", "Paused", "Camera not found"
    paused: bool
    skydive: bool

    def toggle_pause(self) -> None: ...

    def recentre(self) -> None: ...

    def recalibrate(self) -> None: ...

    def set_skydive(self, on: bool) -> None: ...

    def open_config(self) -> None: ...

    def quit(self) -> None: ...


def icon_pixmap(size: int, paused: bool = False):
    """The gazebox glyph, black on transparent: a box with a dot in it, the box alone while paused."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QPainter, QPen, QPixmap

    unit = size / 22.0
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(0, 0, 0, 0))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(0, 0, 0))
    pen.setWidthF(1.7 * unit)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(QRectF(3.5 * unit, 5.0 * unit, 15.0 * unit, 12.0 * unit), 3.2 * unit, 3.2 * unit)
    if not paused:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0))
        painter.drawEllipse(QPointF(11.0 * unit, 11.0 * unit), 2.4 * unit, 2.4 * unit)
    painter.end()
    return pixmap


def make_icon(paused: bool = False):
    """The menu bar icon, drawn here so no image file has to ship."""
    from PySide6.QtGui import QIcon

    icon = QIcon()
    for size in ICON_SIZES:
        icon.addPixmap(icon_pixmap(size, paused))
    # A template image: macOS uses only its shape and colours it to suit a
    # light or dark menu bar.
    icon.setIsMask(True)
    return icon


class MenuBar:
    """Build the menu and show the item. Creating one never raises; check `.error` and `.visible`."""

    def __init__(self, controller: Controller):
        self.controller = controller
        self.error: str | None = None
        self.menu = None
        self.tray = None
        self.actions: dict = {}
        self._icon_paused: bool | None = None
        try:
            self._build()
        except Exception as e:
            self._drop_tray()
            self.error = f"The menu bar item could not be created ({e}). gazebox runs without it."

    def _build(self) -> None:
        from PySide6.QtGui import QAction
        from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

        if QApplication.instance() is None:
            # Qt ends the process, with no exception to catch, when a widget is
            # made before the application object.
            raise RuntimeError("the Qt application has not been created yet")

        menu = QMenu()
        self.menu = menu

        def add(key: str, text: str, slot=None):
            action = menu.addAction(text)
            # Without this, macOS moves items whose text looks like "Quit" or
            # "Config" into the application menu.
            action.setMenuRole(QAction.MenuRole.NoRole)
            if slot is not None:
                action.triggered.connect(slot)
            self.actions[key] = action
            return action

        add("status", "gazebox").setEnabled(False)
        menu.addSeparator()
        add("pause", "Pause tracking", self._slot("Pause tracking", "toggle_pause"))
        add("recentre", "Re-centre", self._slot("Re-centre", "recentre"))
        add("recalibrate", "Recalibrate…", self._slot("Recalibrate", "recalibrate"))
        menu.addSeparator()
        add("skydive", "Skydive mode", self._slot("Skydive mode", "set_skydive", pass_checked=True)).setCheckable(True)
        add("config", "Open config file", self._slot("Open config file", "open_config"))
        menu.addSeparator()
        add("quit", "Quit gazebox", self._slot("Quit", "quit"))
        menu.aboutToShow.connect(self.refresh)
        self.refresh()

        if not QSystemTrayIcon.isSystemTrayAvailable():
            self.error = "There is no menu bar or system tray here. gazebox runs without its menu."
            return
        self.tray = QSystemTrayIcon(make_icon(bool(self._icon_paused)))
        self.tray.setContextMenu(menu)
        self.tray.show()
        self.refresh()

    # ---- state -----------------------------------------------------------

    @property
    def visible(self) -> bool:
        """Whether Qt believes the item is shown. On macOS it always believes so."""
        try:
            return self.tray is not None and bool(self.tray.isVisible())
        except Exception:
            return False

    def refresh(self) -> None:
        """Bring the menu in line with the controller.

        Call it whenever the app's state changes. It also runs each time the
        menu opens, so a missed call shows stale text only until then.
        """
        try:
            controller = self.controller
            status = str(getattr(controller, "status_text", "") or "Running")
            paused = bool(getattr(controller, "paused", False))
            skydive = bool(getattr(controller, "skydive", False))
            if not self.actions:
                return
            self.actions["status"].setText(f"gazebox: {status}")
            self.actions["pause"].setText("Resume tracking" if paused else "Pause tracking")
            self.actions["recentre"].setEnabled(not paused)  # there is no gaze to re-centre on while paused
            self.actions["skydive"].setChecked(skydive)
            if self.tray is not None:
                self.tray.setToolTip(f"gazebox: {status}")
                if paused != self._icon_paused:
                    self.tray.setIcon(make_icon(paused))
            self._icon_paused = paused
        except Exception:
            pass  # a stale menu is better than a crash in the event loop

    def close(self) -> None:
        """Take the item out of the menu bar."""
        try:
            if self.tray is not None:
                self.tray.hide()
        except Exception:
            pass

    # ---- internals -------------------------------------------------------

    def _slot(self, label: str, method: str, pass_checked: bool = False):
        """The function a menu item runs: one controller method, then a refresh.

        A failure in the controller is printed and goes no further, so one
        broken item cannot take the event loop or the other items with it.
        """

        def run(checked: bool = False) -> None:
            try:
                getattr(self.controller, method)(*([bool(checked)] if pass_checked else []))
            except Exception as e:
                print(f'gazebox: "{label}" did not work ({e}).')
            self.refresh()

        return run

    def _drop_tray(self) -> None:
        tray, self.tray = self.tray, None
        try:
            if tray is not None:
                tray.hide()
        except Exception:
            pass
