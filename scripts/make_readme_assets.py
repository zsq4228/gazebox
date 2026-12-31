#!/usr/bin/env python3
"""Write the README figures into docs/assets, from gazebox's own code.

    python scripts/make_readme_assets.py            # the four SVG figures
    python scripts/make_readme_assets.py --raster   # also marker.png and social-preview.png
    python scripts/make_readme_assets.py --check    # exit 1 if the SVGs in docs/assets are out of date

What the figures show of the product is asked of the product when this runs:
the marker's colour and tag text (gazebox.config), the size of the box
(gazebox.selection), where the calibration dots sit (gazebox.calibration), the
pixels-to-degrees conversion (gazebox.calibration), and how the overlay draws
the box and the marker (gazebox.overlay, by watching it paint). Change the
product, run this again, and the figures follow.

What is drawn by hand is the backdrop: a sketched screen with bars for text.
The few numbers that are assumptions about the reader, not facts about the
code, are named in the block below.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"

# Draw from the sources next to this script, whatever copy of gazebox is installed.
sys.path.insert(0, str(ROOT / "src"))

from gazebox import calibration, config, selection  # noqa: E402

# ---- assumptions about the reader, not facts about the code ---------------

SCREEN_W, SCREEN_H = 1440, 900  # logical pixels of a 13-inch Mac laptop
SCREEN_MM = 286.0  # width of that panel
EXAMPLE_ERROR_PX = 120.0  # the calibration result the example box is sized for
FOVEA_DEG = (1.0, 2.0)  # the README's figure for the fovea
WEBCAM_ERROR_DEG = (2.0, 5.0)  # the README's figure for webcam gaze tracking
SPOKEN = "click this"
AGENT = "Skydive"
KEYCAPS = {"alt_r": "right option", "alt_l": "left option", "alt": "option"}

# ---- look -----------------------------------------------------------------

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
CARD = "#111114"  # every figure sits on its own card, so one file serves light and dark pages
EDGE = "#2c2d35"
INK = "#e8e8ed"
MUTED = "#8e909c"
FAINT = "#3b3c46"
BEZEL = "#24252c"
KEY = "#202127"
DESK = "#1a1b20"
DESK_BAR = "#25262d"
SHEET = "#f5f6f8"
PANEL = "#e9ebef"
RULE = "#dfe2e7"
BAR = "#d3d7dd"
BAR_DARK = "#aeb4be"
BUTTON = "#8b92a0"
# The marker's colour is not named here: it is whatever the overlay paints. Its
# name is only needed for the descriptions that screen readers read out.
MARK_NAME = getattr(config, "MARKER_COLOR_NAME", "coloured")
ROUND = {"stroke_linecap": "round", "stroke_linejoin": "round"}


# ---- small SVG vocabulary -------------------------------------------------


def num(v: float) -> str:
    """A number as SVG text: two decimals at most, no trailing zeros, never '-0'."""
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def el(tag: str, content: str | None = None, **attrs) -> str:
    """One element. Underscores in attribute names become hyphens; None is left out."""
    parts = [tag]
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, float):
            value = num(value)
        parts.append(f'{key.rstrip("_").replace("_", "-")}="{escape(str(value), {chr(34): "&quot;"})}"')
    head = " ".join(parts)
    return f"<{head}/>" if content is None else f"<{head}>{content}</{tag}>"


def group(children: list[str], **attrs) -> str:
    return el("g", "\n" + "\n".join(children) + "\n", **attrs)


def rect(x, y, w, h, r=0.0, **attrs) -> str:
    return el("rect", x=float(x), y=float(y), width=float(w), height=float(h), rx=float(r) if r else None, **attrs)


def bar(x, y, w, h=12.0, fill=BAR) -> str:
    """A rounded bar standing in for a line of text."""
    return rect(x, y, w, h, r=h / 2, fill=fill)


def label(x, y, text: str, size: float, fill=INK, bold=False, anchor="start", **attrs) -> str:
    """Text whose vertical middle is at y. The baseline is placed by hand because
    not every SVG renderer knows dominant-baseline."""
    return el(
        "text",
        escape(text),
        x=float(x),
        y=float(y + 0.36 * size),
        font_size=float(size),
        font_weight="700" if bold else None,
        text_anchor=None if anchor == "start" else anchor,
        fill=fill,
        **attrs,
    )


def document(w: int, h: int, title: str, desc: str, body: list[str], css: str = "") -> str:
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-labelledby="title desc" font-family="{FONT}">'
    )
    parts = [head, el("title", escape(title), id="title"), el("desc", escape(desc), id="desc")]
    if css:
        parts.append(f"<style>\n{css}\n</style>")
    return "\n".join(parts + body + ["</svg>"]) + "\n"


# Advance widths of Helvetica in thousandths of an em. The system fonts the
# figures are shown in (San Francisco, Segoe UI, Arial) run close to it, and
# every pill sized from this table gets padding on top.
_WIDTHS = {
    222: "ijl",
    278: " !,./:;I[\\]ft·",
    333: "()-`r“”",
    400: "°",
    500: "Jcksvxyz",
    556: "#$0123456789?L_abdeghnopqu–",
    584: "+<=>~×",
    611: "FTZ",
    667: "&ABEKPSVXY",
    722: "CDHNRUw",
    778: "GOQ",
    833: "Mm",
    944: "W",
}
_ADVANCE = {ch: w / 1000 for w, chars in _WIDTHS.items() for ch in chars}


def text_width(text: str, size: float, bold: bool = False) -> float:
    return sum(_ADVANCE.get(ch, 0.56) for ch in text) * size * (1.08 if bold else 1.0)


# ---- what the product says ------------------------------------------------


def _changed(what: str, where: str, error: Exception) -> SystemExit:
    return SystemExit(
        f"make_readme_assets: {what} is not what this script expects ({type(error).__name__}: {error}).\n"
        f"Update {where} in scripts/make_readme_assets.py to ask the new code, then run it again."
    )


def box_at(centre: tuple[float, float], error_px: float | None = EXAMPLE_ERROR_PX) -> selection.Rect:
    """The box gazebox draws around a gaze point on the reference screen, for a
    calibration error. Width and height are read off the result, so a box that
    is not square needs no change here."""
    s = config.Settings()
    try:
        size = selection.box_size(error_px, s.box_scale, s.box_min, s.box_max, s.box_default)
        return selection.box_around(centre, size, SCREEN_W, SCREEN_H)
    except (AttributeError, TypeError) as e:
        raise _changed("the box sizing in gazebox.selection", "box_at", e) from e


def calibration_targets() -> list[tuple[str, float, float]]:
    """(kind, x, y) of every calibration dot on the reference screen, in the order shown."""
    try:
        session = calibration.CalibrationSession(SCREEN_W, SCREEN_H)
        return [(str(kind), float(x), float(y)) for kind, x, y in session.targets]
    except (AttributeError, TypeError, ValueError) as e:
        raise _changed("CalibrationSession.targets", "calibration_targets", e) from e


def px_per_deg(deg: float) -> float:
    """Pixels on the reference screen that span `deg` of visual angle, found by
    inverting the product's own conversion (it carries the viewing distance)."""
    mm_per_px = SCREEN_MM / SCREEN_W
    lo, hi = 0.0, 20000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if calibration.px_to_cm_and_deg(mid, mm_per_px)[1] < deg:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def keycap_text() -> str:
    key = config.Settings().hotkey
    return KEYCAPS.get(key, key.replace("_", " "))


def tagline() -> str:
    """The first sentence of the project description in pyproject.toml."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    found = re.search(r'^description\s*=\s*"(.*)"\s*$', text, re.M)
    if not found:
        raise SystemExit("make_readme_assets: no one-line description in pyproject.toml")
    return re.split(r"(?<=[.!?])\s", found.group(1).strip(), maxsplit=1)[0]


# ---- watching the overlay paint -------------------------------------------


@dataclass(frozen=True)
class Prim:
    """One thing the overlay painted, in logical pixels of the reference screen."""

    kind: str  # "rect", "ellipse" or "text"
    x: float
    y: float
    w: float
    h: float
    rx: float = 0.0
    ry: float = 0.0
    stroke: tuple[str, float, float, bool] | None = None  # colour, opacity, width, dashed
    fill: tuple[str, float] | None = None  # colour, opacity
    text: str = ""
    size: float = 0.0
    bold: bool = False
    align: str = "middle"


class SketchMetrics:
    """Stands in for QFontMetrics while the overlay is being recorded.

    The overlay sizes its tag and pills from the width of their text. Measured
    with whatever font this machine has, the figures would come out different
    on every machine and fitted to a font their readers do not see. Measured
    from the table above they are the same everywhere.
    """

    used = 0

    def __init__(self, font, *_):
        type(self).used += 1
        self._size = font_size(font)
        self._bold = font.bold()

    def horizontalAdvance(self, text, *_):
        return round(text_width(str(text), self._size, self._bold))

    def height(self):
        return round(self._size * 1.2)

    def ascent(self):
        return round(self._size * 0.95)

    def descent(self):
        return self.height() - self.ascent()

    def lineSpacing(self):
        return self.height()

    def elidedText(self, text, _mode, width, *_):
        text = str(text)
        if self.horizontalAdvance(text) <= width:
            return text
        while text and self.horizontalAdvance(text + "…") > width:
            text = text[:-1]
        return text + "…"


def font_size(font) -> float:
    """Text size in logical pixels on a Mac, where a point is a pixel."""
    return float(font.pixelSize()) if font.pixelSize() > 0 else font.pointSizeF()


def _qt_app():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        # No window is ever shown, so this runs on a machine without a display.
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        # On macOS one typographic point is one logical pixel. Other platforms use
        # 96 dpi and would paint the overlay's text a third larger than a Mac user
        # sees it. This only matters for marker.png; the SVGs never ask Qt for a size.
        os.environ.setdefault("QT_FONT_DPI", "72")
        app = QApplication([])
    return app


class _Screen:
    """The reference screen, handed to the Overlay in place of whatever screen
    this machine has. Anything else the Overlay asks is passed to the real one."""

    def __init__(self, real):
        self._real = real

    def geometry(self):
        from PySide6.QtCore import QRect

        return QRect(0, 0, SCREEN_W, SCREEN_H)

    availableGeometry = geometry

    def size(self):
        return self.geometry().size()

    def __getattr__(self, name):
        return getattr(self._real, name)


def _recorder(prims: list[Prim]):
    """A QPainter that notes every shape the overlay draws through it.

    The overlay's stroke widths, radii, paddings and font sizes are written
    inside its paint code. Copying them here would let the figures drift, so
    the overlay is run for real and its calls are read instead.
    """
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QPainter

    def rgb(c) -> str:
        return "#%02x%02x%02x" % (c.red(), c.green(), c.blue())

    def as_rect(args):
        if hasattr(args[0], "width"):
            return QRectF(args[0]), args[1:]
        return QRectF(*args[:4]), args[4:]

    class Recorder(QPainter):
        def _stroke(self):
            pen = self.pen()
            if pen.style() == Qt.PenStyle.NoPen:
                return None
            width = pen.widthF() or 1.0
            alpha = pen.color().alphaF() * self.opacity()
            return rgb(pen.color()), alpha, width, pen.style() != Qt.PenStyle.SolidLine

        def _fill(self):
            brush = self.brush()
            if brush.style() == Qt.BrushStyle.NoBrush:
                return None
            return rgb(brush.color()), brush.color().alphaF() * self.opacity()

        def _shape(self, kind, r, rx=0.0, ry=0.0):
            r = self.worldTransform().mapRect(r)
            prims.append(
                Prim(kind, r.x(), r.y(), r.width(), r.height(), float(rx), float(ry), self._stroke(), self._fill())
            )

        def drawRoundedRect(self, *args):
            r, rest = as_rect(args)
            self._shape("rect", r, rest[0], rest[1])
            super().drawRoundedRect(*args)

        def drawRect(self, *args):
            self._shape("rect", as_rect(args)[0])
            super().drawRect(*args)

        def drawEllipse(self, *args):
            if len(args) == 3:  # centre, rx, ry
                c, rx, ry = args
                r = QRectF(c.x() - rx, c.y() - ry, 2 * rx, 2 * ry)
            else:
                r = as_rect(args)[0]
            self._shape("ellipse", r)
            super().drawEllipse(*args)

        def drawText(self, *args):
            if len(args) != 3 or not hasattr(args[0], "width"):
                raise TypeError("drawText is only understood as (rect, alignment, text)")
            r = self.worldTransform().mapRect(QRectF(args[0]))
            flags = getattr(args[1], "value", args[1])
            align = "middle"
            if not flags & Qt.AlignmentFlag.AlignHCenter.value:
                align = "end" if flags & Qt.AlignmentFlag.AlignRight.value else "start"
            font, colour = self.font(), self.pen().color()
            prims.append(
                Prim(
                    "text", r.x(), r.y(), r.width(), r.height(),
                    fill=(rgb(colour), colour.alphaF() * self.opacity()),
                    text=str(args[2]), size=font_size(font), bold=font.bold(), align=align,
                )
            )  # fmt: skip
            super().drawText(*args)

        def fontMetrics(self):
            return SketchMetrics(self.font())

    def refuse(name):
        def method(self, *_args, **_kwargs):
            raise TypeError(f"QPainter.{name} cannot be turned into SVG yet")

        return method

    # A shape drawn some other way would silently go missing from the figures.
    for name in dir(QPainter):
        if name.startswith(("draw", "fill", "stroke", "erase")) and name not in vars(Recorder):
            setattr(Recorder, name, refuse(name))
    return Recorder


@contextmanager
def _watched(module, prims: list[Prim]):
    """Swap the painter and the font metrics the overlay module uses for the recording ones."""
    swaps = {"QPainter": _recorder(prims), "QFontMetrics": SketchMetrics, "QFontMetricsF": SketchMetrics}
    if not hasattr(module, "QPainter"):
        raise AttributeError("gazebox.overlay no longer imports QPainter by name")
    saved = {name: getattr(module, name) for name in swaps if hasattr(module, name)}
    for name in saved:
        setattr(module, name, swaps[name])
    try:
        yield
    finally:
        for name, original in saved.items():
            setattr(module, name, original)


def paint_overlay(**state) -> list[Prim]:
    """What the real Overlay paints on the reference screen for an OverlayState(**state)."""
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QColor, QImage, QRegion
    from PySide6.QtWidgets import QWidget

    app = _qt_app()
    prims: list[Prim] = []
    SketchMetrics.used = 0
    try:
        from gazebox import overlay as overlay_module

        widget = overlay_module.Overlay(_Screen(app.primaryScreen()))
        widget.state = overlay_module.OverlayState(**state)
        image = QImage(SCREEN_W, SCREEN_H, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(QColor(0, 0, 0, 0))
        with _watched(overlay_module, prims):
            widget.render(image, QPoint(), QRegion(), QWidget.RenderFlag.DrawChildren)
    except (AttributeError, TypeError) as e:
        raise _changed("how gazebox.overlay paints", "paint_overlay and _recorder", e) from e
    if not prims:
        nothing = RuntimeError(f"nothing was recorded for {sorted(state)}")
        raise _changed("how gazebox.overlay paints", "paint_overlay and _recorder", nothing)
    if any(p.kind == "text" for p in prims) and not SketchMetrics.used:
        print(
            "make_readme_assets: the overlay measured its text some other way than QFontMetrics; "
            "tag and pill sizes now depend on this machine's fonts.",
            file=sys.stderr,
        )
    return prims


def prims_svg(prims: list[Prim]) -> list[str]:
    out = []
    for p in prims:
        paint = {}
        if p.kind != "text":
            paint["fill"] = p.fill[0] if p.fill else "none"
            paint["fill_opacity"] = p.fill[1] if p.fill and p.fill[1] < 0.999 else None
            if p.stroke:
                colour, opacity, width, dashed = p.stroke
                paint.update(stroke=colour, stroke_width=float(width))
                paint["stroke_opacity"] = opacity if opacity < 0.999 else None
                paint["stroke_dasharray"] = f"{num(4 * width)} {num(2 * width)}" if dashed else None
        if p.kind == "rect":
            out.append(rect(p.x, p.y, p.w, p.h, r=p.rx, ry=float(p.ry) if p.ry != p.rx else None, **paint))
        elif p.kind == "ellipse":
            out.append(el("ellipse", cx=p.x + p.w / 2, cy=p.y + p.h / 2, rx=p.w / 2, ry=p.h / 2, **paint))
        else:
            x = {"start": p.x, "middle": p.x + p.w / 2, "end": p.x + p.w}[p.align]
            out.append(
                label(x, p.y + p.h / 2, p.text, p.size, fill=p.fill[0], bold=p.bold, anchor=p.align,
                      fill_opacity=p.fill[1] if p.fill[1] < 0.999 else None)
            )  # fmt: skip
    return out


def frame_only(prims: list[Prim]) -> list[Prim]:
    """The marker's frame without its tag: the unfilled shapes."""
    return [p for p in prims if p.kind == "rect" and p.fill is None]


def extent(prims: list[Prim]) -> tuple[float, float]:
    """Top and bottom of what was painted, so a backdrop can keep its text clear of it."""
    return min(p.y for p in prims), max(p.y + p.h for p in prims)


# ---- the thing being looked at --------------------------------------------

BLOCK_W, BLOCK_H = 280, 294
GAZE_OFF = (8, -4)  # the gaze rests near the middle of the block, not exactly on it


def target_block(x, y, soft=PANEL, line=BAR, button=BUTTON, on_button="#ffffff") -> list[str]:
    """What gets selected in every figure: a picture, two lines and a button."""
    return [
        rect(x, y, BLOCK_W, 150, r=14, fill=soft),
        bar(x, y + 176, BLOCK_W, 13, line),
        bar(x, y + 206, 208, 13, line),
        rect(x, y + 246, 136, 48, r=11, fill=button),
        bar(x + 34, y + 264, 68, 12, on_button),
    ]


def gaze_on_block(x: float, y: float) -> tuple[float, float]:
    """Where the eye rests when it looks at a block whose top left corner is x, y."""
    return x + BLOCK_W / 2 + GAZE_OFF[0], y + BLOCK_H / 2 + GAZE_OFF[1]


def block_under(pin) -> tuple[float, float]:
    """The reverse: the top left corner of the block a marked box was aimed at."""
    return pin.x + pin.w / 2 - GAZE_OFF[0] - BLOCK_W / 2, pin.y + pin.h / 2 - GAZE_OFF[1] - BLOCK_H / 2


# ---- logo -----------------------------------------------------------------


def logo_svg() -> str:
    """The marker as a mark: frame, tag, and a dot for the gaze.

    The geometry is the logo's own. The colour, and how much wider the white
    line under the frame is than the frame, are the marker's.
    """
    frame = frame_only(paint_overlay(pin=box_at((SCREEN_W / 2, SCREEN_H / 2))))
    colours = [p.stroke for p in frame if p.stroke]
    under = max(colours, key=lambda s: s[2])
    over = min(colours, key=lambda s: s[2])
    line = 14.0
    halo = line * under[2] / over[2]
    frame = dict(x=48.0, y=91.0, width=160.0, height=130.0, rx=24.0, fill="none")
    tag = dict(x=41.0, y=34.0, width=78.0, height=30.0, rx=9.0)
    body = [
        el("rect", **frame, stroke=under[0], stroke_width=halo, stroke_opacity=under[1]),
        el("rect", **tag, fill=under[0], fill_opacity=under[1], stroke=under[0], stroke_width=halo - line,
           stroke_opacity=under[1]),  # fmt: skip
        el("rect", **frame, stroke=over[0], stroke_width=line),
        el("rect", **tag, fill=over[0]),
        el("circle", cx=128.0, cy=156.0, r=14.0, fill=over[0]),
    ]
    return document(
        256, 256, "gazebox",
        f"The gazebox marker: a rounded {MARK_NAME} frame with a small tag above its top left corner and a dot inside.",
        body,
    )  # fmt: skip


# ---- hero -----------------------------------------------------------------

HERO_W, HERO_H = 1200, 780
HERO_SCALE = 0.72  # the sketched screen is the reference screen at this scale
HERO_X, HERO_Y = (HERO_W - SCREEN_W * HERO_SCALE) / 2, 44.0
LOOP_S = 9.0

# Where the gaze rests during the hold, in screen pixels: on the chart, on the
# way across, and on the block. The box is drawn around each in turn and the
# last one is what stays marked.
BLOCK_AT = (930, 400)
GAZE_PATH = [(596, 381), (850, 468), gaze_on_block(*BLOCK_AT)]

# The storyboard, in seconds from the start of the loop.
T_KEY_DOWN = 0.6
T_BOX = 0.9
T_STEP = (1.5, 2.1)
T_KEY_UP = 3.0
T_MARK = 3.25
T_SAY = 4.4
T_AGENT = 5.0
T_CLEAR = 8.4


def hero_tracks(steps: list[tuple[float, float]]) -> dict[str, dict]:
    """Every animated layer: its property, its resting value, and (time, value) keys.

    Values change in a straight line between keys and hold where two keys carry
    the same value. `steps` are the box's offsets from its final place.
    """

    def shown(start: float, fade_in: float, end: float, fade_out: float) -> list[tuple[float, float]]:
        return [(0.0, 0.0), (start, 0.0), (start + fade_in, 1.0), (end, 1.0), (end + fade_out, 0.0), (LOOP_S, 0.0)]

    first, second = steps
    still = (0.0, 0.0)
    return {
        "key-down": {"prop": "opacity", "rest": 0.0, "keys": shown(T_KEY_DOWN, 0.1, T_KEY_UP, 0.1)},
        "box": {"prop": "opacity", "rest": 0.0, "keys": shown(T_BOX, 0.15, T_KEY_UP, 0.1)},
        "box-move": {
            "prop": "transform",
            "rest": still,
            "keys": [
                (0.0, first), (T_STEP[0], first), (T_STEP[0] + 0.12, second),
                (T_STEP[1], second), (T_STEP[1] + 0.12, still), (LOOP_S, still),
            ],
        },  # fmt: skip
        "mark": {"prop": "opacity", "rest": 1.0, "keys": shown(T_MARK, 0.15, T_CLEAR, 0.4)},
        "say": {"prop": "opacity", "rest": 1.0, "keys": shown(T_SAY, 0.3, T_CLEAR, 0.4)},
        "agent": {"prop": "opacity", "rest": 1.0, "keys": shown(T_AGENT, 0.3, T_CLEAR, 0.4)},
    }


def track_value(track: dict, t: float | None):
    """The layer's value at time t, or its resting value when t is None."""
    if t is None:
        return track["rest"]
    keys = track["keys"]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t0 <= t <= t1:
            f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            if track["prop"] == "opacity":
                return v0 + (v1 - v0) * f
            return (v0[0] + (v1[0] - v0[0]) * f, v0[1] + (v1[1] - v0[1]) * f)
    return keys[-1][1]


def hero_css(tracks: dict[str, dict]) -> str:
    """The storyboard as CSS keyframes, played only where motion is welcome."""

    def value(track, v) -> str:
        if track["prop"] == "opacity":
            return f"opacity:{num(v)}"
        return f"transform:translate({num(v[0])}px,{num(v[1])}px)"

    rules, frames = [], []
    for name, track in tracks.items():
        rules.append(f"  .{name}{{animation:{name} {num(LOOP_S)}s linear infinite}}")
        stops = " ".join(f"{num(100 * t / LOOP_S)}%{{{value(track, v)}}}" for t, v in track["keys"])
        frames.append(f"  @keyframes {name}{{{stops}}}")
    return "@media (prefers-reduced-motion: no-preference){\n" + "\n".join(rules + frames) + "\n}"


def sketched_screen(marked: tuple[float, float]) -> list[str]:
    """What is on the screen: a sidebar, a column with a chart, and a column whose
    middle block is what gets looked at. Bars for text, no chrome, nothing real.
    `marked` is the top and bottom of the marker; the text around the block stays out of it."""
    out = [rect(299, 0, 2, SCREEN_H, fill=RULE)]
    out.append(bar(40, 48, 150, 18, BAR_DARK))
    for i, w in enumerate((172, 136, 196, 152, 180, 126)):
        y = 118 + i * 52
        current = i == 1
        if current:
            out.append(rect(24, y - 14, 252, 46, r=11, fill=PANEL))
        out.append(rect(40, y, 18, 18, r=5, fill=BAR_DARK if current else BAR))
        out.append(bar(72, y + 2, w, 14, BAR_DARK if current else BAR))

    out.append(bar(356, 46, 380, 24, BAR_DARK))
    for i, w in enumerate((980, 930, 520)):
        out.append(bar(356, 106 + i * 30, w, 13))

    out.append(rect(356, 226, 480, 310, r=16, fill=PANEL))
    for i, h in enumerate((84, 144, 110, 180, 132, 208)):
        out.append(rect(404 + i * 66, 496 - h, 38, h, r=7, fill=BAR))
    for i, w in enumerate((480, 446, 470, 408, 272)):
        out.append(bar(356, 580 + i * 30, w, 13))
    for i, w in enumerate((466, 360)):
        out.append(bar(356, 766 + i * 30, w, 13))

    for y, w, h, fill in ((228, 240, 18, BAR_DARK), (268, 500, 13, BAR), (298, 452, 13, BAR)):
        if y + h <= marked[0] - 20:
            out.append(bar(884, y, w, h, fill))
    out += target_block(*BLOCK_AT)
    for i, w in enumerate((500, 388)):
        y = max(766, marked[1] + 40) + i * 30
        if y <= SCREEN_H - 60:
            out.append(bar(884, y, w, 13))
    return out


def option_glyph(x: float, y: float, size: float, stroke: str) -> str:
    """The Option key's symbol, drawn so it does not depend on a font having it."""
    a, b, c = x + 0.34 * size, x + 0.62 * size, x + size
    d = f"M{num(x)} {num(y)}H{num(a)}L{num(b)} {num(y + size * 0.8)}H{num(c)}M{num(b)} {num(y)}H{num(c)}"
    return el("path", d=d, fill="none", stroke=stroke, stroke_width=2.0, **ROUND)


def keycap(x: float, y: float, text: str, pressed: bool) -> tuple[list[str], float]:
    size, h = 17.0, 44.0
    glyph = 15.0 if "option" in text else 0.0
    w = 22 + (glyph + 12 if glyph else 0) + text_width(text, size) + 22
    ink = CARD if pressed else INK
    fill, edge = (INK, INK) if pressed else (KEY, FAINT)
    out = [rect(x, y, w, h, r=10, fill=fill, stroke=edge, stroke_width=1.5)]
    tx = x + 22
    if glyph:
        out.append(option_glyph(tx, y + h / 2 - glyph * 0.4, glyph, ink))
        tx += glyph + 12
    out.append(label((tx + x + w - 22) / 2, y + h / 2, text, size, fill=ink, anchor="middle"))
    return out, w


def chip(x: float, y: float, text: str, filled: bool, voice: bool = False) -> tuple[list[str], float]:
    size, h = 18.0, 44.0
    wave = 34.0 if voice else 0.0
    w = 22 + wave + text_width(text, size) + 22
    out = [rect(x, y, w, h, r=h / 2, fill=KEY if filled else "none", stroke=FAINT, stroke_width=1.5)]
    if voice:  # a few bars of a sound wave: this is said, not typed
        for i, bar_h in enumerate((8, 18, 12, 6)):
            out.append(rect(x + 22 + i * 6, y + h / 2 - bar_h / 2, 2.5, bar_h, r=1.25, fill=MUTED))
    out.append(label(x + 22 + wave + (w - 44 - wave) / 2, y + h / 2, text, size, anchor="middle"))
    return out, w


def hero_svg(at: float | None = None) -> str:
    """The flow on a sketched screen. With `at` (seconds into the loop) it is one
    still frame of the animation instead, which is how the storyboard is checked."""
    boxes = [box_at(g) for g in GAZE_PATH]
    final = boxes[-1]
    steps = [(float(b.x - final.x), float(b.y - final.y)) for b in boxes[:-1]]
    tracks = hero_tracks(steps)

    def layer(name: str, children: list[str]) -> str:
        """A layer carrying its resting state as an attribute, or its state at `at`."""
        track = tracks[name]
        v = track_value(track, at)
        attrs = {"class_": name if at is None else None}
        if track["prop"] == "opacity":
            attrs["opacity"] = None if v == 1.0 else float(v)
        elif v != (0.0, 0.0):
            attrs["transform"] = f"translate({num(v[0])} {num(v[1])})"
        return group(children, **attrs)

    screen_w, screen_h = SCREEN_W * HERO_SCALE, SCREEN_H * HERO_SCALE
    marker = paint_overlay(pin=final)
    on_screen = sketched_screen(extent(marker)) + [
        layer("box", [layer("box-move", prims_svg(paint_overlay(box=final)))]),
        layer("mark", prims_svg(marker)),
    ]
    body = [
        rect(0.5, 0.5, HERO_W - 1, HERO_H - 1, r=22, fill=CARD, stroke=EDGE),
        rect(HERO_X - 7, HERO_Y - 7, screen_w + 14, screen_h + 14, r=19, fill=BEZEL),
        rect(HERO_X, HERO_Y, screen_w, screen_h, r=12, fill=SHEET),
        group(on_screen, transform=f"translate({num(HERO_X)} {num(HERO_Y)}) scale({num(HERO_SCALE)})"),
    ]

    strip_y = HERO_Y + screen_h + (HERO_H - HERO_Y - screen_h) / 2 - 22
    up, _ = keycap(HERO_X, strip_y, keycap_text(), pressed=False)
    down, _ = keycap(HERO_X, strip_y, keycap_text(), pressed=True)
    body += up + [layer("key-down", down)]

    right = HERO_X + screen_w
    agent, agent_w = chip(0, strip_y, AGENT, filled=True)
    say, say_w = chip(0, strip_y, f"“{SPOKEN}”", filled=False, voice=True)
    arrow_w, gap = 34.0, 14.0
    say_x = right - agent_w - gap - arrow_w - gap - say_w
    arrow_x, mid = say_x + say_w + gap, strip_y + 22
    arrow = el(
        "path",
        d=f"M{num(arrow_x)} {num(mid)}H{num(arrow_x + arrow_w)}M{num(arrow_x + arrow_w - 8)} {num(mid - 6)}"
        f"L{num(arrow_x + arrow_w)} {num(mid)}L{num(arrow_x + arrow_w - 8)} {num(mid + 6)}",
        fill="none", stroke=MUTED, stroke_width=2.0, **ROUND,
    )  # fmt: skip
    body.append(layer("say", [group(say, transform=f"translate({num(say_x)} 0)")]))
    body.append(layer("agent", [arrow, group(agent, transform=f"translate({num(right - agent_w)} 0)")]))

    return document(
        HERO_W, HERO_H,
        "How gazebox is used",
        f"Illustration. On a sketched screen, a blue box follows the gaze while the {keycap_text()} key is held "
        f"and settles on a block of content. When the key is released the region stays marked with a {MARK_NAME} frame "
        f"tagged “{config.MARKER_TAG}”. The words “{SPOKEN}” are then spoken to {AGENT}.",
        body,
        css="" if at is not None else hero_css(tracks),
    )  # fmt: skip


# ---- why a box ------------------------------------------------------------

SCALE_W, SCALE_H = 1200, 480
TILE_W, TILE_H, TILE_GAP, TILE_TOP = 368.0, 340.0, 24.0, 72.0
ESTIMATE_BEARING = math.radians(-40)  # where the example estimate lands, seen from the true gaze point


def span(lo: float, hi: float, unit: str) -> str:
    return f"{num(lo)}–{num(hi)}{unit}"


def box_scale_svg() -> str:
    """Three views of the same patch of screen at one scale: what the eye sees
    sharply (A), how far off a webcam estimate is (B), and the box gazebox draws
    around one such estimate (C)."""
    deg = px_per_deg(1.0)
    ring_lo, ring_hi = (px_per_deg(d) for d in WEBCAM_ERROR_DEG)
    estimate = (EXAMPLE_ERROR_PX * math.cos(ESTIMATE_BEARING), EXAMPLE_ERROR_PX * math.sin(ESTIMATE_BEARING))
    box = box_at((SCREEN_W / 2 + estimate[0], SCREEN_H / 2 + estimate[1]))
    # One scale for all three tiles, small enough that the widest ring and the box fit with room to spare.
    reach_x = max(ring_hi, abs(estimate[0]) + box.w / 2)
    reach_y = max(ring_hi, abs(estimate[1]) + box.h / 2)
    scale = min(TILE_W / (2 * reach_x + 90), TILE_H / (2 * reach_y + 90))
    # The overlay painted the frame at screen coordinates; the tiles put the true gaze point at 0,0.
    marker = group(
        prims_svg(frame_only(paint_overlay(pin=box))),
        transform=f"translate({num(-SCREEN_W / 2)} {num(-SCREEN_H / 2)})",
    )

    half_w, half_h = TILE_W / 2 / scale, TILE_H / 2 / scale
    lines = []
    y, i = -half_h + 30, 0
    widths = (0.92, 0.84, 0.95, 0.6, 0, 0.88, 0.97, 0.8, 0.9, 0.45, 0)
    while y < half_h - 36:
        w = widths[i % len(widths)]
        if w:
            lines.append(bar(-half_w + 26, y, w * (2 * half_w - 52), 11, DESK_BAR))
        y, i = y + 26, i + 1

    def fovea(strength: float) -> list[str]:
        return [
            el("circle", cx=0.0, cy=0.0, r=FOVEA_DEG[1] * deg / 2, fill="#ffffff", fill_opacity=0.6 * strength),
            el("circle", cx=0.0, cy=0.0, r=FOVEA_DEG[0] * deg / 2, fill="#ffffff", fill_opacity=strength),
        ]

    hair = 1.5 / scale
    band = [
        el(
            "path",
            d=f"M{num(-ring_hi)} 0a{num(ring_hi)} {num(ring_hi)} 0 1 0 {num(2 * ring_hi)} 0"
            f"a{num(ring_hi)} {num(ring_hi)} 0 1 0 {num(-2 * ring_hi)} 0Z"
            f"M{num(-ring_lo)} 0a{num(ring_lo)} {num(ring_lo)} 0 1 0 {num(2 * ring_lo)} 0"
            f"a{num(ring_lo)} {num(ring_lo)} 0 1 0 {num(-2 * ring_lo)} 0Z",
            fill="#ffffff", fill_opacity=0.07, fill_rule="evenodd",
        ),  # fmt: skip
        *(
            el("circle", cx=0.0, cy=0.0, r=r, fill="none", stroke=MUTED, stroke_width=hair,
               stroke_dasharray=f"{num(6 / scale)} {num(6 / scale)}")
            for r in (ring_lo, ring_hi)
        ),  # fmt: skip
    ]
    # The estimate, and how far it is from where the eye really rests.
    dot = group([
        el("path", d=f"M0 0L{num(estimate[0])} {num(estimate[1])}", stroke=INK, stroke_width=hair),
        el("circle", cx=estimate[0], cy=estimate[1], r=5 / scale, fill=INK),
    ])  # fmt: skip

    size = f"{box.w} px" if box.w == box.h else f"{box.w} × {box.h} px"
    tiles = [
        ("A", span(*FOVEA_DEG, "°"), fovea(0.3)),
        ("B", span(*WEBCAM_ERROR_DEG, "°"), fovea(0.12) + band + [dot]),
        ("C", size, fovea(0.3) + [dot, marker]),
    ]

    body = [rect(0.5, 0.5, SCALE_W - 1, SCALE_H - 1, r=22, fill=CARD, stroke=EDGE)]
    left = (SCALE_W - 3 * TILE_W - 2 * TILE_GAP) / 2
    for i, (key, numbers, drawing) in enumerate(tiles):
        x = left + i * (TILE_W + TILE_GAP)
        cx, cy = x + TILE_W / 2, TILE_TOP + TILE_H / 2
        body.append(label(x + 4, 42, key, 26, bold=True))
        body.append(label(x + 4 + text_width(key, 26, True) + 14, 42, numbers, 22, fill=MUTED))
        body.append(rect(x, TILE_TOP, TILE_W, TILE_H, r=14, fill=DESK, stroke=FAINT, stroke_width=1.5))
        body.append(
            group(lines + drawing, transform=f"translate({num(cx)} {num(cy)}) scale({scale:.4f})")
        )
        # One ruler per tile, in degrees from the gaze point, so the three can be compared.
        base = TILE_TOP + TILE_H + 16
        ticks = []
        for d in range(-5, 6):
            tx = cx + math.copysign(px_per_deg(abs(d)), d) * scale
            ticks.append(f"M{num(tx)} {num(base)}v{8 if d % 2 == 0 else 5}")
            if d % 2 == 0:
                body.append(label(tx, base + 26, f"{abs(d)}°", 17, fill=MUTED, anchor="middle"))
        body.append(el("path", d="".join(ticks), stroke=MUTED, stroke_width=1.5, fill="none"))

    return document(
        SCALE_W, SCALE_H,
        "Why gazebox selects a box and not a point",
        f"Three views of the same patch of screen, to scale, with a ruler in degrees of visual angle. "
        f"A: the fovea, the part of the eye that sees sharply, covers {span(*FOVEA_DEG, '')} degrees. "
        f"B: a webcam's estimate of where you look is typically off by {span(*WEBCAM_ERROR_DEG, '')} degrees. "
        f"C: the box gazebox draws around one such estimate, {size} on a {SCREEN_W} by {SCREEN_H} screen, "
        f"still contains what you looked at.",
        body,
    )  # fmt: skip


# ---- calibration ----------------------------------------------------------

CAL_W, CAL_H = 960, 600


def calibration_svg() -> str:
    """The calibration screen with every dot at its place, numbered in the order
    it appears. Dots used to measure the error on unseen points are hollow."""
    targets = calibration_targets()
    k = CAL_W / SCREEN_W
    body = [rect(0.5, 0.5, CAL_W - 1, CAL_H - 1, r=22, fill=CARD, stroke=EDGE)]
    for i, (kind, x, y) in enumerate(targets, start=1):
        held_out = kind != "fit"
        body.append(
            el("circle", cx=x * k, cy=y * k, r=20.0, fill="none" if held_out else INK,
               stroke=INK if held_out else None, stroke_width=2.0 if held_out else None)
        )  # fmt: skip
        body.append(label(x * k, y * k, str(i), 20, fill=INK if held_out else CARD, bold=True, anchor="middle"))
    kinds = [kind for kind, _, _ in targets]
    fit, held = kinds.count("fit"), len(kinds) - kinds.count("fit")
    desc = (
        f"The calibration screen with its {len(targets)} dots at their real positions, "
        "numbered in the order they appear."
    )
    if held:
        desc += f" The {fit} filled dots fit the gaze model; the {held} hollow dots measure its error."
    return document(CAL_W, CAL_H, "The gazebox calibration dots", desc, body)


# ---- raster figures -------------------------------------------------------


def _render_svg(body: list[str], w: float, h: float, image, clip=None, family: str | None = None) -> None:
    """Paint SVG elements onto a QImage, optionally only inside `clip` (x, y, w, h)."""
    from PySide6.QtCore import QByteArray, QRectF
    from PySide6.QtGui import QPainter
    from PySide6.QtSvg import QSvgRenderer

    font = f' font-family="{escape(family)}"' if family else ""
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {num(w)} {num(h)}"{font}>' + "".join(body) + "</svg>"
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    if clip:
        painter.setClipRect(QRectF(*clip))
    QSvgRenderer(QByteArray(svg.encode("utf-8"))).render(painter, QRectF(0, 0, w, h))
    painter.end()


def marker_png(path: Path) -> None:
    """The real overlay's marker, at twice its size on screen, over a sketched
    page that is light on the left half and dark on the right."""
    from PySide6.QtCore import QPoint, QRect
    from PySide6.QtGui import QImage, QRegion
    from PySide6.QtWidgets import QWidget

    from gazebox.overlay import Overlay, OverlayState

    app = _qt_app()
    pin = box_at((SCREEN_W / 2, SCREEN_H / 2))
    w, bottom = 720, 40
    top = round(pin.y - extent(paint_overlay(pin=pin))[0]) + 56  # the tag, and a heading above it
    h = top + pin.h + bottom
    # The picture is this part of the reference screen; ox, oy move screen points into it.
    view = QRect(round(pin.x + pin.w / 2 - w / 2), pin.y - top, w, h)
    ox, oy = -view.x(), -view.y()
    bx, by = block_under(pin)

    def page(sheet: str, strong: str, line: str, soft: str, button: str, on_button: str) -> list[str]:
        out = [rect(0, 0, w, h, fill=sheet), bar(36, 24, 200, 16, strong)]
        left, right = pin.x + ox - 36, pin.x + pin.w + ox + 36
        for i, bw in enumerate((0.9, 0.62, 1.0, 0.74, 0.84, 0.5, 0.92, 0.68)):
            y = top + 22 + i * 40
            out.append(rect(36, y, 14, 14, r=4, fill=line))
            out.append(bar(60, y + 1, bw * (left - 60), 12, line))
        for i, bw in enumerate((1.0, 0.86, 0.94, 0.58, 0, 0.9, 1.0, 0.8, 0.66, 0, 0.96, 0.72)):
            if bw:
                out.append(bar(right, top + 22 + i * 27, bw * (w - 36 - right), 12, line))
        return out + target_block(bx + ox, by + oy, soft, line, button, on_button)

    image = QImage(w * 2, h * 2, QImage.Format.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(2.0)
    light = page("#ffffff", "#b3b8c2", "#d9dce2", "#eef0f3", "#8b92a0", "#ffffff")
    dark = page("#16171b", "#5d6070", "#33353f", "#24262d", "#6f7584", "#e8e8ed")
    _render_svg(light, w, h, image, clip=(0, 0, w / 2, h))
    _render_svg(dark, w, h, image, clip=(w / 2, 0, w / 2, h))
    overlay = Overlay(_Screen(app.primaryScreen()))
    overlay.state = OverlayState(pin=pin)
    overlay.render(image, QPoint(0, 0), QRegion(view), QWidget.RenderFlag.DrawChildren)
    image.convertToFormat(QImage.Format.Format_RGB888).save(str(path), "PNG")


def wrap_evenly(text: str, width_of, limit: float) -> list[str]:
    """Break text into the fewest lines no wider than `limit`, then narrow the
    limit while the count holds, so the last line is not left with one word."""

    def greedy(room: float) -> list[str]:
        lines = [""]
        for word in text.split():
            trial = (lines[-1] + " " + word).strip()
            if lines[-1] and width_of(trial) > room:
                lines.append(word)
            else:
                lines[-1] = trial
        return lines

    best = greedy(limit)
    room = limit
    while room > 40:
        room -= 10
        tighter = greedy(room)
        if len(tighter) > len(best):
            break
        best = tighter
    return best


def social_preview_png(path: Path) -> None:
    """The card GitHub shows when the repository is shared: name, tagline, a marked region."""
    from PySide6.QtGui import QFont, QFontInfo, QFontMetricsF, QImage

    _qt_app()
    family = QFontInfo(QFont()).family()  # the SVG renderer wants one real family, not a stack
    w, h, margin, k = 1280, 640, 96, 1.1
    font = QFont(family)
    font.setPixelSize(30)
    lines = wrap_evenly(tagline(), QFontMetricsF(font).horizontalAdvance, 500)

    pin = box_at((SCREEN_W / 2, SCREEN_H / 2))
    marker = paint_overlay(pin=pin)
    above = pin.y - extent(marker)[0] + 46  # room for the tag above the frame
    sheet = (pin.x - 56, pin.y - above, pin.w + 112, pin.h + above + 56)
    k = min(k, (h - 2 * 40) / sheet[3])
    panel = [rect(*sheet, r=18, fill=SHEET), *target_block(*block_under(pin)), *prims_svg(marker)]
    px, py = w - margin - sheet[2] * k, (h - sheet[3] * k) / 2
    top = h / 2 - (96 + 30 + 42 * len(lines)) / 2
    body = [
        rect(0, 0, w, h, fill=CARD),
        group(panel, transform=f"translate({num(px - sheet[0] * k)} {num(py - sheet[1] * k)}) scale({num(k)})"),
        label(margin, top + 48, "gazebox", 96, bold=True),
        *(label(margin + 2, top + 96 + 30 + 21 + i * 42, line, 30, fill="#b4b6c2") for i, line in enumerate(lines)),
    ]
    image = QImage(w, h, QImage.Format.Format_RGB888)
    _render_svg(body, w, h, image, family=family)
    image.save(str(path), "PNG")


# ---- command line ---------------------------------------------------------

SVGS = {
    "logo.svg": logo_svg,
    "hero.svg": hero_svg,
    "box-scale.svg": box_scale_svg,
    "calibration.svg": calibration_svg,
}
RASTERS = {"marker.png": marker_png, "social-preview.png": social_preview_png}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the README figures from gazebox's own code.")
    parser.add_argument("--out", type=Path, default=OUT, help="directory to write into (default docs/assets)")
    parser.add_argument("--raster", action="store_true", help="also render marker.png and social-preview.png")
    parser.add_argument(
        "--check", action="store_true", help="write nothing; exit 1 if the SVGs in --out are out of date"
    )
    args = parser.parse_args(argv)

    if args.check:
        stale = [
            name
            for name, make in SVGS.items()
            if not (args.out / name).exists() or (args.out / name).read_text(encoding="utf-8") != make()
        ]
        for name in stale:
            print(f"{args.out / name} is out of date")
        if stale:
            print("Run: python scripts/make_readme_assets.py --raster")
        return 1 if stale else 0

    args.out.mkdir(parents=True, exist_ok=True)
    for name, make in SVGS.items():
        (args.out / name).write_text(make(), encoding="utf-8")
        print(f"wrote {args.out / name}")
    if args.raster:
        for name, make in RASTERS.items():
            make(args.out / name)
            print(f"wrote {args.out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
