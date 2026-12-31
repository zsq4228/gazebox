"""Transparent, click-through, always-on-top layer that draws the box and candidates."""

from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QWidget

from gazebox.config import MARKER_RGB, MARKER_TAG, marker_tag
from gazebox.selection import Rect

ACCENT = QColor(64, 156, 255)
MARK = QColor(*MARKER_RGB)
CONFIRM = QColor(52, 199, 89)
TEXT = QColor(255, 255, 255)
PILL = QColor(20, 20, 24, 210)
DOT_RADIUS = 7.0
DOT_RING = 30.0  # the ring starts this far out


@dataclass
class OverlayState:
    box: Rect | None = None  # live selection box
    region: Rect | None = None  # selected region while AI looks / reviewing
    candidates: list[tuple[Rect, str]] = field(default_factory=list)
    active: int = 0
    status: str = ""
    flash: Rect | None = None  # green box on what was just captured, or on the AI candidate taken
    pin: Rect | None = None  # marker left on the selection for screen agents (--pin / --skydive)
    pin_label: str = ""  # the name of the control the marker frames, for its tag; empty when it frames a box
    gaze: tuple[float, float] | None = None  # debug dot (--show-gaze)
    dot: tuple[float, float] | None = None  # the dot to look at during a re-centre
    dot_text: str = ""  # what to do with it, shown under the dot
    dot_progress: float = 0.0  # 0..1 through the re-centre; the ring around the dot closes with it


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
        marked_label = ""
        if s.candidates:
            rect, label = s.candidates[s.active]
            region_offset = s.region or Rect(0, 0, 0, 0)
            chosen = Rect(region_offset.x + rect.x, region_offset.y + rect.y, rect.w, rect.h)
            text = f"{s.active + 1}/{len(s.candidates)}  {label}"
            if chosen == s.pin:
                # The marker frames this candidate, and its tag sits where the
                # label would go. The label goes beside the tag instead.
                marked_label = text
            else:
                if chosen != s.flash:  # the green box below already frames it
                    self._box(p, self._q(chosen), ACCENT, 3, 45)
                self._pill(p, self._q(chosen), text)
        if s.flash is not None:
            self._box(p, self._q(s.flash), CONFIRM, 3, 40)
        if s.pin is not None:
            tag = self._marker(p, self._q(s.pin), marker_tag(s.pin_label))
            if marked_label:
                self._pill_beside(p, tag, marked_label)
        if s.status:
            anchor = s.region or s.box or s.flash or s.pin
            if anchor is not None:
                q = self._q(anchor)
                self._pill(p, QRectF(q.left(), q.bottom() + 36, q.width(), 0), s.status)
            else:
                # Nothing to hang the text on (no gaze, so no box): the middle of the screen.
                text, w, h = self._pill_size(s.status)
                self._draw_pill(p, (self.width() - w) / 2, (self.height() - h) / 2, w, h, text)
        if s.dot is not None:
            self._dot(p, QPointF(s.dot[0] - self._origin.x(), s.dot[1] - self._origin.y()), s.dot_text, s.dot_progress)
        if s.gaze is not None:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 59, 48, 180))
            p.drawEllipse(QPointF(s.gaze[0] - self._origin.x(), s.gaze[1] - self._origin.y()), 5, 5)
        p.end()

    def _dot(self, p: QPainter, centre: QPointF, text: str, progress: float) -> None:
        """The dot to look at during a re-centre, with a ring that closes in on it.

        It is drawn over whatever the user has on screen, so every part has a
        dark and a light edge and shows on any background.
        """
        p.setBrush(Qt.BrushStyle.NoBrush)
        ring = DOT_RING - (DOT_RING - DOT_RADIUS - 4) * max(0.0, min(1.0, progress))
        p.setPen(QPen(QColor(0, 0, 0, 150), 5))
        p.drawEllipse(centre, ring, ring)
        p.setPen(QPen(ACCENT, 2.5))
        p.drawEllipse(centre, ring, ring)
        p.setPen(QPen(QColor(0, 0, 0, 200), 2))
        p.setBrush(TEXT)
        p.drawEllipse(centre, DOT_RADIUS, DOT_RADIUS)
        if text:
            below = centre.y() + DOT_RING + 12
            text, w, h = self._pill_size(text)
            x = max(4.0, min(centre.x() - w / 2, self.width() - w - 4.0))
            self._draw_pill(p, x, min(below, self.height() - h - 4.0), w, h, text)

    @staticmethod
    def _box(p: QPainter, r: QRectF, color: QColor, width: float, fill_alpha: int) -> None:
        p.setPen(QPen(color, width))
        fill = QColor(color)
        fill.setAlpha(fill_alpha)
        p.setBrush(fill)
        p.drawRoundedRect(r, 10, 10)

    def _marker(self, p: QPainter, r: QRectF, text: str = MARKER_TAG) -> QRectF:
        """A frame and a tag that a model watching the screen can pick out.

        No fill, so what is inside stays readable. The white line under the
        coloured one keeps the frame visible on light and dark backgrounds, and
        the colour is one that app UIs rarely use. `text` is what the tag
        reads (config.marker_tag). Returns where the tag went.
        """
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 235), 8))
        p.drawRoundedRect(r, 10, 10)
        p.setPen(QPen(MARK, 4))
        p.drawRoundedRect(r, 10, 10)

        tag = self._tag_rect(r, text)
        p.setPen(QPen(QColor(255, 255, 255, 235), 2))
        p.setBrush(MARK)
        p.drawRoundedRect(tag, 6, 6)
        p.setPen(TEXT)
        p.setFont(self._tag_font())
        p.drawText(tag, Qt.AlignmentFlag.AlignCenter, text)
        return tag

    @staticmethod
    def _tag_font() -> QFont:
        font = QFont()
        font.setPointSize(13)
        font.setBold(True)
        return font

    def _tag_rect(self, r: QRectF, text: str = MARKER_TAG) -> QRectF:
        """Where the marker's tag goes for a frame at `r`, when the tag reads `text`."""
        fm = QFontMetrics(self._tag_font())
        w, h = fm.horizontalAdvance(text) + 18, fm.height() + 8
        # The tag goes outside the frame so it never covers what was selected:
        # above it, or below when the frame touches the top of the screen.
        x, y = r.left() - 2, r.top() - h - 5
        if y < 2:
            y = r.bottom() + 5
        if y + h > self.height() - 2:  # a frame as tall as the screen: inside is all that is left
            x, y = r.left() + 8, r.top() + 8
        x = max(2.0, min(x, self.width() - w - 2.0))
        return QRectF(x, y, w, h)

    def _pill(self, p: QPainter, anchor: QRectF, text: str) -> None:
        text, w, h = self._pill_size(text)
        x = anchor.left()
        y = anchor.top() - h - 6
        if y < 4:  # no room above: put it below
            y = anchor.bottom() + 6
        x = max(4.0, min(x, self.width() - w - 4.0))
        y = max(4.0, min(y, self.height() - h - 4.0))
        self._draw_pill(p, x, y, w, h, text)

    def _pill_beside(self, p: QPainter, tag: QRectF, text: str) -> None:
        """A pill on the same line as the marker's tag, never on top of it.

        A model watching the screen finds the selection by that tag, so it has
        to stay readable. The pill goes to the right of the tag, or to the left
        when there is more room there, and is cut short to fit.
        """
        gap, edge = 6.0, 4.0
        right = self.width() - edge - (tag.right() + gap)
        left = tag.left() - gap - edge
        text, w, h = self._pill_size(text)
        if w > right and left > right:
            text, w, h = self._pill_size(text, max_width=left)
            x = tag.left() - gap - w
        else:
            text, w, h = self._pill_size(text, max_width=right)
            x = tag.right() + gap
        if not text or w > max(left, right):
            return  # no room on either side: the tag matters more than the label
        self._draw_pill(p, x, tag.center().y() - h / 2, w, h, text)

    @staticmethod
    def _pill_font() -> QFont:
        font = QFont()
        font.setPointSize(13)
        return font

    def _pill_size(self, text: str, max_width: float = 540.0) -> tuple[str, float, float]:
        """The text cut to fit a pill at most `max_width` wide, and the pill's size."""
        fm = QFontMetrics(self._pill_font())
        text = fm.elidedText(text, Qt.TextElideMode.ElideRight, int(max(0.0, min(max_width, 540.0) - 20)))
        return text, fm.horizontalAdvance(text) + 20, fm.height() + 10

    def _draw_pill(self, p: QPainter, x: float, y: float, w: float, h: float, text: str) -> None:
        p.setFont(self._pill_font())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(PILL)
        p.drawRoundedRect(QRectF(x, y, w, h), h / 2, h / 2)
        p.setPen(TEXT)
        p.drawText(QRect(int(x), int(y), int(w), int(h)), Qt.AlignmentFlag.AlignCenter, text)
