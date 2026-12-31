"""Made-up screens with real text on them, drawn by Qt: what the look under a marker meets on a desktop.

Blots of random ink are not text. Two lines of real text on the same line
grid are far more alike than two rows of blots, and telling them apart is
what marker.replaced is for. So the tests of it draw pages, lists, sheets and
controls the way apps do, with whatever fonts this machine has.

Everything is drawn at PX pixels to the point, as a Retina screen is grabbed,
and comes back as an (H, W, 3) RGB array. Sizes and positions are in points.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

PX = 2  # pixels to the point
WORDS = (
    "invoice report summary draft notes budget final review meeting plan design data export archive photos "
    "music letter contract proposal schedule backup readme license config window button the of and to in is "
    "that for with as on at by this from or an be are was not have it"
).split()
HAN = "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经"
LIGHT, DARK = (255, 255, 255), (30, 31, 36)
INK = {LIGHT: (30, 30, 30), DARK: (220, 223, 228)}
WINDOW = (236, 236, 236)  # the background of a window with controls in it
ACCENT = (0, 122, 255)  # what a control of the key window is filled with
# Fonts by kind: the first that this machine has is used, and Qt's own choice when it has none of them.
SANS = ("DejaVu Sans", "Helvetica Neue", "Arial")
SERIF = ("DejaVu Serif", "Times New Roman", "Georgia")
MONO = ("DejaVu Sans Mono", "Menlo", "Courier New")
HAN_FONTS = ("Noto Sans CJK SC", "PingFang SC", "Hiragino Sans GB")


def _font(px: float, families=SANS, bold: bool = False):
    from PySide6.QtGui import QFont

    font = QFont()
    font.setFamilies(list(families))
    if families is MONO:
        font.setStyleHint(QFont.StyleHint.TypeWriter)
    font.setPixelSize(int(px))
    font.setBold(bold)
    return font


class Canvas:
    """A picture w x h points to draw on. Where things go is given in points."""

    def __init__(self, w: int, h: int, background=LIGHT):
        from PySide6.QtGui import QColor, QImage, QPainter
        from PySide6.QtWidgets import QApplication

        self._app = QApplication.instance() or QApplication([])  # text cannot be drawn without one
        self.w, self.h = w, h
        self.image = QImage(w * PX, h * PX, QImage.Format.Format_RGB888)
        self.image.fill(QColor(*background))
        self.p = QPainter(self.image)
        self.p.scale(PX, PX)
        self.p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.p.setRenderHint(QPainter.RenderHint.TextAntialiasing)

    def fill(self, x, y, w, h, colour, radius: float = 0.0) -> None:
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QColor

        self.p.setPen(Qt.PenStyle.NoPen)
        self.p.setBrush(QColor(*colour))
        self.p.drawRoundedRect(QRectF(x, y, w, h), radius, radius)

    def text(self, x, y, w, h, words: str, colour, px: float = 13, families=SANS, bold=False, align="left") -> None:
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QColor

        flags = {"left": Qt.AlignmentFlag.AlignLeft, "right": Qt.AlignmentFlag.AlignRight, "centre": Qt.AlignmentFlag.AlignHCenter}
        self.p.setPen(QColor(*colour))
        self.p.setFont(_font(px, families, bold))
        self.p.drawText(QRectF(x, y, w, h), flags[align] | Qt.AlignmentFlag.AlignVCenter, words)

    def line(self, x0, y0, x1, y1, colour, width: float = 1.0) -> None:
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QColor, QPen

        self.p.setPen(QPen(QColor(*colour), width))
        self.p.drawLine(QPointF(x0, y0), QPointF(x1, y1))

    def array(self) -> np.ndarray:
        self.p.end()
        h, w = self.image.height(), self.image.width()
        rows = np.frombuffer(self.image.constBits(), dtype=np.uint8).reshape(h, self.image.bytesPerLine())
        return np.array(rows[:, : w * 3].reshape(h, w, 3), copy=True)


def _sentence(rng, room: float, px: float, han: bool) -> str:
    """Words that fill about `room` points at text size `px`."""
    if han:
        return "".join(rng.choice(list(HAN), max(1, int(room / px) - int(rng.integers(0, 6)))))
    out, used = [], 0.0
    while True:
        word = str(rng.choice(WORDS))
        used += (len(word) + 1) * px * 0.58
        if used > room:
            return " ".join(out)
        out.append(word)


# What a page of text looks like, by name: how far its lines are apart, its text size, its colours and its font.
PAGES = {
    "prose": dict(pitch=20, px=13),
    "prose, dark": dict(pitch=20, px=13, background=DARK),
    "small print": dict(pitch=16, px=11),
    "large serif": dict(pitch=28, px=18, families=SERIF),
    "terminal": dict(pitch=17, px=12, background=DARK, families=MONO),
    "chinese": dict(pitch=24, px=15, families=HAN_FONTS, han=True),
}


@lru_cache(maxsize=None)
def draws_han() -> bool:
    """Whether this machine has a font with Chinese in it.

    Without one, every character comes out as the same empty box, and a page
    of them tells nothing about how Chinese text looks under a marker.
    """
    glyphs = []
    for character in HAN[:2]:
        c = Canvas(40, 40, LIGHT)
        c.text(4, 4, 32, 32, character, INK[LIGHT], 20, HAN_FONTS)
        glyphs.append(c.array())
    return bool(np.any(glyphs[0] != glyphs[1]))


@lru_cache(maxsize=None)
def page(kind: str = "prose", seed: int = 1, w: int = 268, lines: int = 60) -> np.ndarray:
    """A tall page of text of one of the PAGES kinds: full lines, one under the other, nothing else."""
    spec = PAGES[kind]
    pitch, px, background = spec["pitch"], spec["px"], spec.get("background", LIGHT)
    rng = np.random.default_rng(seed)
    c = Canvas(w, lines * pitch, background)
    for i in range(lines):
        words = _sentence(rng, w - 20, px, spec.get("han", False))
        c.text(10, i * pitch, w, pitch, words, INK[background], px, spec.get("families", SANS))
    return c.array()


FILE_PITCH, SHEET_PITCH, CHAT_PITCH = 24, 21, 64


@lru_cache(maxsize=None)
def file_list(seed: int = 1, w: int = 268, rows: int = 60, selected: int | None = None, key: bool = True) -> np.ndarray:
    """A list of files as Finder shows one: an icon, a name, a date, every other row tinted.

    Row `selected` is highlighted: in the accent colour with white text, or,
    with `key` off, in grey with dark text, which is how a window that is not
    the key window shows it.
    """
    rng = np.random.default_rng(seed)
    c = Canvas(w, rows * FILE_PITCH)
    for i in range(rows):
        y = i * FILE_PITCH
        name = " ".join(rng.choice(WORDS[:26], int(rng.integers(1, 4)))) + str(rng.choice([".pdf", ".txt", "", ".key"]))
        day = f"{int(rng.integers(1, 28))} Dec, {int(rng.integers(0, 24)):02d}:{int(rng.integers(0, 60)):02d}"
        icon = [int(v) for v in rng.integers(40, 230, 3)]
        if i % 2:
            c.fill(0, y, w, FILE_PITCH, (244, 245, 245))
        ink, faint = INK[LIGHT], (140, 140, 140)
        if selected == i and key:
            c.fill(0, y, w, FILE_PITCH, ACCENT)
            ink, faint = (255, 255, 255), (235, 235, 255)
        elif selected == i:
            c.fill(0, y, w, FILE_PITCH, (220, 220, 220))
        c.fill(10, y + 4, 16, 14, icon)
        c.text(34, y, w - 140, FILE_PITCH, name, ink)
        c.text(w - 100, y, 90, FILE_PITCH, day, faint)
    return c.array()


@lru_cache(maxsize=None)
def sheet(seed: int = 1, w: int = 268, rows: int = 60, column: int = 80) -> np.ndarray:
    """A spreadsheet: grid lines and a number in every cell."""
    rng = np.random.default_rng(seed)
    c = Canvas(w, rows * SHEET_PITCH)
    for i in range(rows):
        y = i * SHEET_PITCH
        c.line(0, y, w, y, (210, 210, 210))
        for k in range(w // column + 1):
            c.line(k * column, y, k * column, y + SHEET_PITCH, (210, 210, 210))
            number = f"{rng.integers(0, 99999) / 100:.2f}"
            c.text(k * column + 4, y, column - 8, SHEET_PITCH, number, INK[LIGHT], 12, align="right")
    return c.array()


@lru_cache(maxsize=None)
def chat(seed: int = 1, w: int = 268, rows: int = 20) -> np.ndarray:
    """A list of conversations: a round picture, a name in bold, the last message under it."""
    rng = np.random.default_rng(seed)
    c = Canvas(w, rows * CHAT_PITCH)
    for i in range(rows):
        y = i * CHAT_PITCH
        c.fill(10, y + 10, 44, 44, [int(v) for v in rng.integers(60, 220, 3)], radius=22)
        c.text(64, y + 8, w - 70, 22, " ".join(rng.choice(WORDS[:26], 2)).title(), (20, 20, 20), 14, bold=True)
        c.text(64, y + 32, w - 70, 22, " ".join(rng.choice(WORDS, int(rng.integers(3, 8)))), (120, 120, 120))
        c.line(64, y + CHAT_PITCH - 1, w, y + CHAT_PITCH - 1, (225, 225, 225))
    return c.array()


def with_sidebar(top: float, w: int = 268, h: int = 268, sidebar: int = 80, tint=(232, 232, 236)) -> np.ndarray:
    """A frame that is part sidebar, part page: the sidebar is always the same, the page is shown from `top` down."""
    c = Canvas(w, h)
    c.fill(0, 0, sidebar, h, tint)
    rng = np.random.default_rng(1)
    for i in range(h // 26):
        c.text(10, i * 26, sidebar - 12, 26, str(rng.choice(WORDS[:26])).title(), (60, 60, 60) if sum(tint) > 380 else (220, 220, 220))
    picture = c.array()
    picture[:, sidebar * PX :] = look(page("prose", 4, w - sidebar), top, w - sidebar, h)
    return picture


def look(picture: np.ndarray, top: float, w: int, h: int, left: float = 0) -> np.ndarray:
    """What a frame w x h points shows of `picture` when its top left corner is at (`left`, `top`) points."""
    y, x = round(top * PX), round(left * PX)
    return np.ascontiguousarray(picture[y : y + h * PX, x : x + w * PX])


def tiled(picture: np.ndarray, top: float, w: int, h: int) -> np.ndarray:
    """A whole screen w x h points showing `picture` from `top` points down, repeated across."""
    part = picture[round(top * PX) : round(top * PX) + h * PX]
    across = -(-w * PX // part.shape[1])
    return np.ascontiguousarray(np.tile(part, (1, across, 1))[:, : w * PX])


# ---- controls, as a window shows them while it is the key window and while it is not -------------
#
# A control of the key window is filled with the accent colour and written on
# in white. When the user clicks into another window the same control turns
# white or grey with dark writing: every pixel of it changes, light becomes
# dark, and it is the same control. Each entry: (how to draw it, its frame as
# x, y, w, h, the part of it that is one control by itself).


def _default_button(c: Canvas, key: bool, label: str = "Save") -> None:
    c.fill(100, 60, 90, 24, ACCENT if key else (255, 255, 255), radius=6)
    c.text(100, 60, 90, 24, label, (255, 255, 255) if key else (40, 40, 40), align="centre")


def _checkbox(c: Canvas, key: bool) -> None:
    c.fill(100, 60, 16, 16, ACCENT if key else (200, 200, 200), radius=4)
    ink = (255, 255, 255) if key else (60, 60, 60)
    c.line(104, 68, 107, 72, ink, 2)
    c.line(107, 72, 113, 64, ink, 2)
    c.text(122, 58, 200, 20, "Keep me signed in", (30, 30, 30))


def _segments(c: Canvas, key: bool) -> None:
    c.fill(100, 60, 180, 24, (255, 255, 255), radius=6)
    c.fill(100, 60, 60, 24, ACCENT if key else (205, 205, 205), radius=6)
    for i, name in enumerate(("Day", "Week", "Month")):
        c.text(100 + 60 * i, 60, 60, 24, name, (255, 255, 255) if (i == 0 and key) else (40, 40, 40), align="centre")


def _switch(c: Canvas, key: bool) -> None:
    c.fill(100, 60, 38, 22, (52, 199, 89) if key else (160, 160, 160), radius=11)
    c.fill(118, 62, 18, 18, (255, 255, 255), radius=9)
    c.text(146, 60, 200, 22, "Wi-Fi", (30, 30, 30))


CONTROLS = {
    "a default button": (_default_button, (100, 60, 90, 24)),
    "a ticked checkbox": (_checkbox, (100, 60, 16, 16)),
    "a ticked checkbox with its label": (_checkbox, (100, 58, 150, 20)),
    "the chosen segment": (_segments, (100, 60, 60, 24)),
    "a row of segments": (_segments, (100, 60, 180, 24)),
    "a switch that is on": (_switch, (100, 60, 38, 22)),
}


@lru_cache(maxsize=None)
def window_with(name: str, key: bool = True, **how) -> np.ndarray:
    """A window 400 x 200 points with the control `name` in it, drawn as the key window draws it or as another does."""
    c = Canvas(400, 200, WINDOW)
    CONTROLS[name][0](c, key, **how)
    return c.array()
