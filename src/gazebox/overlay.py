"""Transparent, click-through, always-on-top layer that draws the box and candidates."""

from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QWidget

from gazebox.selection import Rect

ACCENT = QColor(64, 156, 255)
CONFIRM = QColor(52, 199, 89)
TEXT = QColor(255, 255, 255)
PILL = QColor(20, 20, 24, 210)


@dataclass
class OverlayState:
    box: Rect | None = None  # live selection box
    region: Rect | None = None  # selected region while AI looks / reviewing
    candidates: list[tuple[Rect, str]] = field(default_factory=list)
    active: int = 0
    status: str = ""
    flash: Rect | None = None  # brief green confirmation
    gaze: tuple[float, float] | None = None  # debug dot (--show-gaze)


class Overlay(QWidget):
    def __init__(self, screen):
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        # Qt.Tool windows on macOS hide while the app is inactive; gazebox is never
        # the active app, so keep it visible.
        self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
        self._origin = screen.geometry().topLeft()
        self.setGeometry(screen.geometry())
        self.state = OverlayState()

    def set_state(self, state: OverlayState) -> None:
        self.state = state
        self.update()

    def clear_now(self) -> None:
        """Erase everything and paint immediately (before a screenshot)."""
        self.state = OverlayState()
        self.repaint()

    def _q(self, r: Rect) -> QRectF:
        return QRectF(r.x - self._origin.x(), r.y - self._origin.y(), r.w, r.h)

    def paintEvent(self, _):
        s = self.state
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        if s.box is not None:
            self._box(p, self._q(s.box), ACCENT, 3, 28)
        if s.region is not None:
            pen = QPen(QColor(255, 255, 255, 140), 1.5, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(self._q(s.region), 10, 10)
        for i, (rect, label) in enumerate(s.candidates):
            if i == s.active:
                continue
            region_offset = s.region or Rect(0, 0, 0, 0)
            r = self._q(Rect(region_offset.x + rect.x, region_offset.y + rect.y, rect.w, rect.h))
            p.setPen(QPen(QColor(ACCENT.red(), ACCENT.green(), ACCENT.blue(), 150), 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r, 6, 6)
        if s.candidates:
            rect, label = s.candidates[s.active]
            region_offset = s.region or Rect(0, 0, 0, 0)
            r = self._q(Rect(region_offset.x + rect.x, region_offset.y + rect.y, rect.w, rect.h))
            self._box(p, r, ACCENT, 3, 45)
            self._pill(p, r, f"{s.active + 1}/{len(s.candidates)}  {label}")
        if s.flash is not None:
            self._box(p, self._q(s.flash), CONFIRM, 3, 40)
        if s.status:
            anchor = s.region or s.box or s.flash
            if anchor is not None:
                q = self._q(anchor)
                self._pill(p, QRectF(q.left(), q.bottom() + 36, q.width(), 0), s.status)
        if s.gaze is not None:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 59, 48, 180))
            p.drawEllipse(QPointF(s.gaze[0] - self._origin.x(), s.gaze[1] - self._origin.y()), 5, 5)
        p.end()

    @staticmethod
    def _box(p: QPainter, r: QRectF, color: QColor, width: float, fill_alpha: int) -> None:
        p.setPen(QPen(color, width))
        fill = QColor(color)
        fill.setAlpha(fill_alpha)
        p.setBrush(fill)
        p.drawRoundedRect(r, 10, 10)

    def _pill(self, p: QPainter, anchor: QRectF, text: str) -> None:
        font = QFont()
        font.setPointSize(13)
        p.setFont(font)
        fm = QFontMetrics(font)
        text = fm.elidedText(text, Qt.TextElideMode.ElideRight, 520)
        w, h = fm.horizontalAdvance(text) + 20, fm.height() + 10
        x = anchor.left()
        y = anchor.top() - h - 6
        if y < 4:  # no room above: put it below
            y = anchor.bottom() + 6
        x = max(4.0, min(x, self.width() - w - 4.0))
        y = max(4.0, min(y, self.height() - h - 4.0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(PILL)
        p.drawRoundedRect(QRectF(x, y, w, h), h / 2, h / 2)
        p.setPen(TEXT)
        p.drawText(QRect(int(x), int(y), int(w), int(h)), Qt.AlignmentFlag.AlignCenter, text)
