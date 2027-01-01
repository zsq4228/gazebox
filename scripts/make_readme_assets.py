#!/usr/bin/env python3
"""Write the README figures into docs/assets, from gazebox's own code.

    python scripts/make_readme_assets.py            # the four SVG figures
    python scripts/make_readme_assets.py --raster   # also marker.png and social-preview.png
    python scripts/make_readme_assets.py --check    # exit 1 if a figure in docs/assets is out of date

What the figures show of the product is asked of the product when this runs:
the marker's colour and tag text (gazebox.config), the size of the box for a
calibration error and how often it contains what is looked at
(gazebox.selection), where the marker goes around a control
(gazebox.selection), where the calibration dots sit (gazebox.calibration), the
pixels-to-degrees conversion (gazebox.calibration), and how the overlay draws
the box and the marker (gazebox.overlay, by watching it paint). Change the
product, run this again, and the figures follow.

What is drawn by hand is the backdrop: a sketched screen with bars for text,
and a disc for where the eye rests, which gazebox itself never draws. The few
numbers that are assumptions about the reader, not facts about the code, are
named in the block below.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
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
# The calibration result the example box is sized for: the error on each axis,
# root mean square, in pixels across and up and down. The larger one is the
# vertical one, as selection.box_dims says it usually is.
EXAMPLE_RMS_PX = (85.0, 110.0)
ESTIMATE_BEARING = math.radians(-40)  # which way the example estimate is off, seen from where the eye rests
LOOKS = 40  # how many places box-scale.svg shows the point looked at could be, for one estimate
# No mark's centre comes nearer than this to the box's edge, in screen pixels: its own radius and half of the
# frame's widest line. A mark under the line cannot be told for one the box holds or one it misses.
LOOK_CLEAR_PX = 13.0
FOVEA_DEG = (1.0, 2.0)  # the README's figure for the fovea
WEBCAM_ERROR_DEG = (2.0, 5.0)  # the README's figure for webcam gaze tracking
SPOKEN = "click this"
AGENT = "Skydive"
CONTROL_NAME = "Export"  # the control the marker closes onto in marker.png, as gazebox would have read its name
KEYCAPS = {"alt_r": "right option", "alt_l": "left option", "alt": "option"}
HERO_SHOWN_AT = 840  # the width the README gives hero.svg, in CSS pixels
READABLE_PX = 9.5  # text smaller than this on the page can be guessed at but not read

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
GAZE_ON_SHEET = 0.2  # how dark the disc for the eye is on a light page
GAZE_ON_CARD = 0.3  # and how light it is on a dark one


@dataclass(frozen=True)
class Paper:
    """The colours of a sketched page."""

    sheet: str
    strong: str  # headings
    line: str  # running text
    soft: str  # pictures and panels
    button: str
    on_button: str


LIGHT = Paper(SHEET, BAR_DARK, BAR, PANEL, BUTTON, "#ffffff")
# marker.png sets the marker on the two extremes it has to survive: pure white and near black.
WHITE = Paper("#ffffff", "#b3b8c2", "#d9dce2", "#eef0f3", "#8b92a0", "#ffffff")
DARK = Paper("#16171b", "#5d6070", "#33353f", "#24262d", "#6f7584", "#e8e8ed")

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


def corners(x, y, w, h, r, fill) -> str:
    """The four pieces by which a rectangle is larger than the same rectangle
    with rounded corners, filled. Laid over a drawing that was cut off at the
    rectangle, they round its corners: not every SVG renderer clips to a shape."""
    x, y, w, h, r = (float(v) for v in (x, y, w, h, r))
    turn = f"a{num(r)} {num(r)} 0 0 1"
    d = (
        f"M{num(x)} {num(y)}h{num(w)}v{num(h)}h{num(-w)}Z"
        f"M{num(x + r)} {num(y)}h{num(w - 2 * r)}{turn} {num(r)} {num(r)}v{num(h - 2 * r)}{turn} {num(-r)} {num(r)}"
        f"h{num(2 * r - w)}{turn} {num(-r)} {num(-r)}v{num(2 * r - h)}{turn} {num(r)} {num(-r)}Z"
    )
    return el("path", d=d, fill=fill, fill_rule="evenodd")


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
    # fsum, because sum() adds floats differently from Python 3.12 on, and the figures must not depend on that.
    return math.fsum(_ADVANCE.get(ch, 0.56) for ch in text) * size * (1.08 if bold else 1.0)


# ---- what the product says ------------------------------------------------


def _changed(what: str, where: str, error: Exception) -> SystemExit:
    return SystemExit(
        f"make_readme_assets: {what} is not what this script expects ({type(error).__name__}: {error}).\n"
        f"Update {where} in scripts/make_readme_assets.py to ask the new code, then run it again."
    )


@lru_cache(maxsize=None)
def example_estimator():
    """What gazebox decides about the box for the example calibration on the
    reference screen: its width and height, and how often it contains what is
    looked at. It is the object the running app asks, with the built-in settings."""
    try:
        return selection.HoldEstimator(config.Settings(), (SCREEN_W, SCREEN_H), EXAMPLE_RMS_PX)
    except (AttributeError, TypeError, ValueError) as e:
        raise _changed("the box sizing in gazebox.selection", "example_estimator", e) from e


def box_at(centre: tuple[float, float]) -> selection.Rect:
    """The box gazebox draws around a gaze estimate on the reference screen, for
    the example calibration. Width and height are read off the result, so the
    figures follow whatever shape the product gives it."""
    try:
        return example_estimator().rect(centre)
    except (AttributeError, TypeError) as e:
        raise _changed("the box sizing in gazebox.selection", "box_at", e) from e


def box_holds(box: selection.Rect, point: tuple[float, float]) -> bool:
    """Whether `point` is inside `box`, its edges included."""
    return box.x <= point[0] <= box.x + box.w and box.y <= point[1] <= box.y + box.h


def coverage_text() -> str:
    """How often the example box contains what is looked at, as gazebox works it out: "95%"."""
    try:
        return f"{example_estimator().coverage:.0%}"
    except (AttributeError, TypeError) as e:
        raise _changed("HoldEstimator.coverage", "coverage_text", e) from e


def mean_miss(rms_x: float, rms_y: float) -> float:
    """The mean distance between the eye and its estimate, for an error that is
    Gaussian with these root mean squares on the two axes. It is the one figure
    a calibration reports as its accuracy. (The longer axis times sqrt(2 / pi)
    times the complete elliptic integral of the second kind, summed here.)"""
    long, short = max(rms_x, rms_y), min(rms_x, rms_y)
    m = 1.0 - (short / long) ** 2
    steps = 2000
    integral = math.fsum(math.sqrt(1.0 - m * math.sin((i + 0.5) * math.pi / 2 / steps) ** 2) for i in range(steps))
    return long * math.sqrt(2.0 / math.pi) * integral * (math.pi / 2 / steps)


# What that calibration reports as its accuracy: about 2.3 degrees on the reference screen.
EXAMPLE_ERROR_PX = mean_miss(*EXAMPLE_RMS_PX)


def calibration_targets() -> list[tuple[float, float]]:
    """(x, y) of every calibration dot on the reference screen, in the order shown."""
    try:
        session = calibration.CalibrationSession(SCREEN_W, SCREEN_H)
        return [(float(x), float(y)) for x, y in session.points]
    except (AttributeError, TypeError, ValueError) as e:
        raise _changed("CalibrationSession.points", "calibration_targets", e) from e


@lru_cache(maxsize=None)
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


def estimate_offset() -> tuple[float, float]:
    """From where the eye rests to where the example estimate of it lands: the
    example calibration's mean miss along one bearing. Every figure that shows a
    box shows this same miss, because the box is drawn around the estimate and
    not the eye."""
    return EXAMPLE_ERROR_PX * math.cos(ESTIMATE_BEARING), EXAMPLE_ERROR_PX * math.sin(ESTIMATE_BEARING)


def example_looks() -> list[tuple[float, float]]:
    """LOOKS places the point looked at could be for one estimate, as offsets from the estimate.

    They are not drawn at random. They are spread the way the example
    calibration's error spreads the distance between estimate and eye: the
    i-th lies as far out as that share of them does, each one a golden angle
    on from the last, so the cloud is even and comes out the same on every
    run. How many of them the real box holds is then counted, not assumed.

    The first mark's bearing is the smallest whole number of degrees that
    leaves every mark LOOK_CLEAR_PX clear of the box's edge, so that each one
    is drawn plainly inside the frame or plainly outside it.
    """
    golden = math.pi * (3.0 - math.sqrt(5.0))
    half_w, half_h = (side / 2 for side in example_estimator().box_wh)

    def placed(turn: float) -> list[tuple[float, float]]:
        out = []
        for i in range(LOOKS):
            r = math.sqrt(-2.0 * math.log(1.0 - (i + 0.5) / LOOKS))
            bearing = turn + i * golden
            out.append((EXAMPLE_RMS_PX[0] * r * math.cos(bearing), EXAMPLE_RMS_PX[1] * r * math.sin(bearing)))
        return out

    def from_edge(x: float, y: float) -> float:
        over_x, over_y = abs(x) - half_w, abs(y) - half_h
        if over_x <= 0 and over_y <= 0:
            return min(-over_x, -over_y)
        return math.hypot(max(over_x, 0.0), max(over_y, 0.0))

    for degrees in range(360):
        looks = placed(math.radians(degrees))
        if all(from_edge(x, y) >= LOOK_CLEAR_PX for x, y in looks):
            return looks
    raise SystemExit(
        f"make_readme_assets: no bearing leaves all {LOOKS} marks {LOOK_CLEAR_PX:g} px clear of the example box's "
        "edge.\nChange LOOKS or LOOK_CLEAR_PX in scripts/make_readme_assets.py, then run it again."
    )


def gaze_disc(cx: float, cy: float, colour: str, strength: float) -> list[str]:
    """Where the eye rests, as the fovea to scale: the degree it sees sharpest
    inside the two it sees well. gazebox does not draw this; the figures do, so
    that what the box is following can be seen."""
    deg = px_per_deg(1.0)
    return [
        el("circle", cx=float(cx), cy=float(cy), r=FOVEA_DEG[1] * deg / 2, fill=colour, fill_opacity=0.6 * strength),
        el("circle", cx=float(cx), cy=float(cy), r=FOVEA_DEG[0] * deg / 2, fill=colour, fill_opacity=strength),
    ]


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
    """Top and bottom of what was painted."""
    return min(p.y for p in prims), max(p.y + p.h for p in prims)


# ---- the thing being looked at --------------------------------------------

BLOCK_W, BLOCK_H = 184, 196
BUTTON_IN_BLOCK = (0, 162, 104, 34)  # the block's button: x, y, width, height from the block's top left corner
BLOCK_CLEAR = 20  # the least room the box leaves around the block
COLUMN_W = 500
BLOCK_IN_COLUMN = (126, 122)  # set in from the margin, as a figure in running text is


def target_block(x, y, paper: Paper = LIGHT) -> list[str]:
    """What is looked at in every figure: a picture, two lines and a button."""
    return [
        rect(x, y, BLOCK_W, 96, r=12, fill=paper.soft),
        bar(x, y + 114, BLOCK_W, 12, paper.line),
        bar(x, y + 136, 112, 12, paper.line),
        rect(x + BUTTON_IN_BLOCK[0], y + BUTTON_IN_BLOCK[1], *BUTTON_IN_BLOCK[2:], r=9, fill=paper.button),
        bar(x + 28, y + 174, 48, 10, paper.on_button),
    ]


def column(x, y, paper: Paper = LIGHT) -> list[str]:
    """A column of text with the block in it, from its top left corner: a
    heading, two lines, the block, four more lines. The box that lands on the
    block takes in some of this text and cuts through the rest, which is the
    point: it marks a rough area and is not fitted to anything on the page."""
    below = y + BLOCK_IN_COLUMN[1] + BLOCK_H + 64
    return [
        bar(x, y, 240, 18, paper.strong),
        *(bar(x, y + 40 + i * 30, w, 13, paper.line) for i, w in enumerate((COLUMN_W, 440))),
        group(target_block(x + BLOCK_IN_COLUMN[0], y + BLOCK_IN_COLUMN[1], paper), id="target"),
        *(bar(x, below + i * 30, w, 13, paper.line) for i, w in enumerate((COLUMN_W, 470, 488, 260))),
    ]


def gaze_in_block(box: selection.Rect) -> tuple[float, float]:
    """Where on the block the eye rests, from the block's top left corner.

    The box is centred on the estimate, which is off to one side of the eye, so
    it reaches less far on the other side. The eye is put at the middle of the
    block, or as near the middle as leaves the whole block inside the box with
    BLOCK_CLEAR to spare: the figures show a selection that worked.
    """

    def along(size: float, half: float, off: float) -> float:
        # The box reaches half - off back from the eye and half + off on from it,
        # which bounds how far into the block the eye can be.
        least, most = size - (half + off - BLOCK_CLEAR), half - off - BLOCK_CLEAR
        if least > most:
            print(
                "make_readme_assets: the example block no longer fits inside the box; "
                "make BLOCK_W and BLOCK_H smaller.",
                file=sys.stderr,
            )
            return size / 2
        return min(max(size / 2, least), most)

    ex, ey = estimate_offset()
    return along(BLOCK_W, box.w / 2, ex), along(BLOCK_H, box.h / 2, ey)


def gaze_under(pin: selection.Rect) -> tuple[float, float]:
    """Where the eye rested for a box to have been drawn here."""
    ex, ey = estimate_offset()
    return pin.x + pin.w / 2 - ex, pin.y + pin.h / 2 - ey


def block_under(pin: selection.Rect) -> tuple[float, float]:
    """The top left corner of the block that was being looked at."""
    (gx, gy), (dx, dy) = gaze_under(pin), gaze_in_block(pin)
    return gx - dx, gy - dy


def column_under(pin: selection.Rect) -> tuple[float, float]:
    """The top left corner of the column that block is in."""
    bx, by = block_under(pin)
    return bx - BLOCK_IN_COLUMN[0], by - BLOCK_IN_COLUMN[1]


# ---- logo -----------------------------------------------------------------


def logo_svg() -> str:
    """The marker as a mark: a square frame, its tag, and a dot for the gaze.

    The geometry is the logo's own. The colour, and how much wider the white
    line under the frame is than the frame, are the marker's. The dot sits
    where the eye rests in the example box: off its middle, towards the lower
    left, because the box is drawn around an estimate that missed up and to
    the right. A dot in the middle of a wide frame reads as a camera.
    """
    box = box_at((SCREEN_W / 2, SCREEN_H / 2))
    frame = frame_only(paint_overlay(pin=box))
    colours = [p.stroke for p in frame if p.stroke]
    under = max(colours, key=lambda s: s[2])
    over = min(colours, key=lambda s: s[2])
    line = 14.0
    halo = line * under[2] / over[2]
    side, left, top = 150.0, 53.0, 75.0
    ex, ey = estimate_offset()
    dot = (left + side * (0.5 - ex / box.w), top + side * (0.5 - ey / box.h))
    frame = dict(x=left, y=top, width=side, height=side, rx=24.0, fill="none")
    # The tag starts at the frame's outer edge, as the overlay's does.
    tag = dict(x=left - line / 2, y=20.0, width=84.0, height=30.0, rx=9.0)
    body = [
        el("rect", **frame, stroke=under[0], stroke_width=halo, stroke_opacity=under[1]),
        el("rect", **tag, fill=under[0], fill_opacity=under[1], stroke=under[0], stroke_width=halo - line,
           stroke_opacity=under[1]),  # fmt: skip
        el("rect", **frame, stroke=over[0], stroke_width=line),
        el("rect", **tag, fill=over[0]),
        el("circle", cx=dot[0], cy=dot[1], r=14.0, fill=over[0]),
    ]
    return document(
        256, 256, "gazebox",
        f"The gazebox marker: a square {MARK_NAME} frame with rounded corners, a small tag above its top left "
        "corner, and a dot inside it, off its middle.",
        body,
    )  # fmt: skip


# ---- hero -----------------------------------------------------------------

HERO_W, HERO_H = 1200, 780
HERO_SCALE = 0.72  # the sketched screen is the reference screen at this scale
HERO_X, HERO_Y = (HERO_W - SCREEN_W * HERO_SCALE) / 2, 44.0
LOOP_S = 9.0

# The sketched screen, in screen pixels: where its right-hand column starts, and
# where the eye rests before it comes to the block in that column. First the
# chart, then the top of the column.
COLUMN_AT = (884, 190)
BLOCK_AT = (COLUMN_AT[0] + BLOCK_IN_COLUMN[0], COLUMN_AT[1] + BLOCK_IN_COLUMN[1])
GAZE_PATH = [(596, 381), (COLUMN_AT[0] + 156, COLUMN_AT[1] + 56)]

# The storyboard, in seconds from the start of the loop.
T_GAZE = 0.2
T_KEY_DOWN = 0.6
T_BOX = 0.9
T_LOOK = (1.4, 2.1)  # the eye sets off for the next place
LOOK_S = 0.12  # and is there this much later
BOX_LAG_S = 0.25  # the box sets off this long after the eye did, so the eye is seen to lead
BOX_MOVE_S = 0.12
T_KEY_UP = 3.0
T_MARK = 3.25
T_CALLOUT = 3.7
T_SAY = 4.4
T_AGENT = 5.0
T_CLEAR = 8.4


def hero_tracks(look: list[tuple[float, float]], box: list[tuple[float, float]]) -> dict[str, dict]:
    """Every animated layer: its property, its resting value, and (time, value) keys.

    Values change in a straight line between keys and hold where two keys carry
    the same value. `look` and `box` are where the eye and the box are before
    each of the eye's two moves, as offsets from where each ends up.
    """

    def shown(start: float, fade_in: float, end: float, fade_out: float) -> list[tuple[float, float]]:
        return [(0.0, 0.0), (start, 0.0), (start + fade_in, 1.0), (end, 1.0), (end + fade_out, 0.0), (LOOP_S, 0.0)]

    def moved(places: list[tuple[float, float]], lag: float, took: float) -> list[tuple[float, tuple[float, float]]]:
        first, second = places
        still = (0.0, 0.0)
        return [
            (0.0, first), (T_LOOK[0] + lag, first), (T_LOOK[0] + lag + took, second),
            (T_LOOK[1] + lag, second), (T_LOOK[1] + lag + took, still), (LOOP_S, still),
        ]  # fmt: skip

    return {
        "gaze": {"prop": "opacity", "rest": 1.0, "keys": shown(T_GAZE, 0.2, T_CLEAR, 0.4)},
        "gaze-move": {"prop": "transform", "rest": (0.0, 0.0), "keys": moved(look, 0.0, LOOK_S)},
        "key-down": {"prop": "opacity", "rest": 0.0, "keys": shown(T_KEY_DOWN, 0.1, T_KEY_UP, 0.1)},
        "box": {"prop": "opacity", "rest": 0.0, "keys": shown(T_BOX, 0.15, T_KEY_UP, 0.1)},
        "box-move": {"prop": "transform", "rest": (0.0, 0.0), "keys": moved(box, BOX_LAG_S, BOX_MOVE_S)},
        "mark": {"prop": "opacity", "rest": 1.0, "keys": shown(T_MARK, 0.15, T_CLEAR, 0.4)},
        "callout": {"prop": "opacity", "rest": 1.0, "keys": shown(T_CALLOUT, 0.2, T_CLEAR, 0.4)},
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


def sketched_screen() -> list[str]:
    """What is on the screen: a sidebar, a column with a chart, and a column of
    text with the block in it. Bars for text, no chrome, nothing real. It is
    drawn without regard to where the box will land."""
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
    for i, w in enumerate((520, 488, 300)):
        out.append(bar(356, 106 + i * 30, w, 13))

    out.append(rect(356, 226, 480, 310, r=16, fill=PANEL))
    for i, h in enumerate((84, 144, 110, 180, 132, 208)):
        out.append(rect(404 + i * 66, 496 - h, 38, h, r=7, fill=BAR))
    for i, w in enumerate((480, 446, 470, 408, 272)):
        out.append(bar(356, 580 + i * 30, w, 13))
    for i, w in enumerate((466, 360)):
        out.append(bar(356, 766 + i * 30, w, 13))

    out += column(*COLUMN_AT)
    for i, w in enumerate((COLUMN_W, 388)):
        out.append(bar(COLUMN_AT[0], 766 + i * 30, w, 13))
    return out


def corner_of(frame: Prim, window: tuple[float, float, float, float]) -> list[str]:
    """The part of a frame that shows through `window` (x0, y0, x1, y1), when
    that part is one corner and the two sides leaving it. Drawn as far as the
    window's border and no further, so that nothing has to be clipped: not
    every SVG renderer clips."""
    x0, y0, x1, y1 = window
    colour, opacity, width, _ = frame.stroke
    out = []
    for cx, sx in ((frame.x, 1), (frame.x + frame.w, -1)):
        for cy, sy in ((frame.y, 1), (frame.y + frame.h, -1)):
            if not (x0 < cx < x1 and x0 < cx + sx * frame.rx < x1 and y0 < cy < y1 and y0 < cy + sy * frame.ry < y1):
                continue
            d = (
                f"M{num(cx)} {num(y1 if sy > 0 else y0)}V{num(cy + sy * frame.ry)}"
                f"A{num(frame.rx)} {num(frame.ry)} 0 0 {1 if sx * sy > 0 else 0} {num(cx + sx * frame.rx)} {num(cy)}"
                f"H{num(x1 if sx > 0 else x0)}"
            )
            out.append(
                el("path", d=d, fill="none", stroke=colour, stroke_width=float(width), stroke_linecap="butt",
                   stroke_opacity=opacity if opacity < 0.999 else None)
            )  # fmt: skip
    return out


def tag_callout(marker: list[Prim]) -> list[str]:
    """The marker's tag and the corner of the frame under it, shown a second
    time large enough to read, the way a drawing shows a detail: the small area
    outlined, and two lines from it to the enlargement. In figure coordinates,
    to be laid over the sketched screen.

    The screen is drawn small so that the box keeps its true proportion to it,
    and at that scale the tag's words cannot be read at the width the README
    shows the figure. Nothing is drawn once the overlay's own tag is readable
    there, so a larger tag in the product makes this go away by itself.
    """
    words = [p for p in marker if p.kind == "text"]
    if not words or words[0].size * HERO_SCALE * HERO_SHOWN_AT / HERO_W >= READABLE_PX:
        return []
    text = words[0]
    tag = [
        p
        for p in marker
        if p.kind == "rect" and p.fill and p.x <= text.x + text.w / 2 <= p.x + p.w and p.y <= text.y <= p.y + p.h
    ] + [text]
    # The area that is enlarged, in screen pixels: the tag and a little around it.
    x0, y0 = min(p.x for p in tag) - 12, min(p.y for p in tag) - 9
    x1, y1 = max(p.x + p.w for p in tag) + 14, max(p.y + p.h for p in tag) + 24
    # The words come out 12 px tall on the page. Rounded to what num() writes, so
    # that the sizes worked out here and the scale in the file are the same number.
    k = round(12.0 * HERO_W / HERO_SHOWN_AT / text.size, 2)
    w, h = (x1 - x0) * k, (y1 - y0) * k
    # Where that area is in the figure, and the enlargement above it, kept on the sketched screen.
    ax0, ay0 = HERO_X + HERO_SCALE * x0, HERO_Y + HERO_SCALE * y0
    ax1, ay1 = HERO_X + HERO_SCALE * x1, HERO_Y + HERO_SCALE * y1
    x = max(HERO_X + 12, min((ax0 + ax1) / 2 - w / 2, HERO_X + SCREEN_W * HERO_SCALE - w - 12))
    y = max(HERO_Y + 12, ay0 - 22 - h)
    thin = dict(fill="none", stroke=MUTED, stroke_width=1.2)
    enlarged = [p for frame in frame_only(marker) for p in corner_of(frame, (x0, y0, x1, y1))] + prims_svg(tag)
    lines = f"M{num(ax0)} {num(ay0)}L{num(x)} {num(y + h)}M{num(ax1)} {num(ay0)}L{num(x + w)} {num(y + h)}"
    return [
        el("path", d=lines, **thin),
        rect(ax0, ay0, ax1 - ax0, ay1 - ay0, r=3, **thin),
        rect(x, y, w, h, r=7, fill=SHEET),
        group(enlarged, transform=f"translate({num(x - x0 * k)} {num(y - y0 * k)}) scale({num(k)})"),
        rect(x, y, w, h, r=7, **thin),
    ]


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


def look_chip(x: float, y: float) -> tuple[list[str], float]:
    """The key to the disc on the screen: an eye, and the disc beside it. Drawn,
    not written, so that the one figure serves a README in any language."""
    h, eye, disc = 44.0, 26.0, 12.0
    w = 20 + eye + 14 + 2 * disc + 20
    mid, ex, dx = y + h / 2, x + 20, x + 20 + eye + 14 + disc
    lids = (
        f"M{num(ex)} {num(mid)}Q{num(ex + eye / 2)} {num(mid - 11)} {num(ex + eye)} {num(mid)}"
        f"Q{num(ex + eye / 2)} {num(mid + 11)} {num(ex)} {num(mid)}Z"
    )
    # The same disc, small: here it is a sign for the one on the screen, not a measure.
    small = disc / (FOVEA_DEG[1] * px_per_deg(1.0) / 2)
    return [
        rect(x, y, w, h, r=h / 2, fill="none", stroke=FAINT, stroke_width=1.5),
        el("path", d=lids, fill="none", stroke=MUTED, stroke_width=1.8, **ROUND),
        el("circle", cx=ex + eye / 2, cy=mid, r=3.6, fill=MUTED),
        group(
            gaze_disc(0, 0, "#ffffff", GAZE_ON_CARD),
            transform=f"translate({num(dx)} {num(mid)}) scale({small:.4f})",
        ),
    ], w


def hero_svg(at: float | None = None) -> str:
    """The flow on a sketched screen. With `at` (seconds into the loop) it is one
    still frame of the animation instead, which is how the storyboard is checked."""
    ex, ey = estimate_offset()
    on_block = gaze_in_block(box_at((SCREEN_W / 2, SCREEN_H / 2)))  # any box will do: only its size is asked
    looks = GAZE_PATH + [(BLOCK_AT[0] + on_block[0], BLOCK_AT[1] + on_block[1])]
    boxes = [box_at((x + ex, y + ey)) for x, y in looks]
    rest, final = looks[-1], boxes[-1]
    tracks = hero_tracks(
        [(x - rest[0], y - rest[1]) for x, y in looks[:-1]],
        [(float(b.x - final.x), float(b.y - final.y)) for b in boxes[:-1]],
    )
    marker = paint_overlay(pin=final)
    callout = tag_callout(marker)
    if not callout:
        del tracks["callout"]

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
    on_screen = sketched_screen() + [
        layer("gaze", [layer("gaze-move", gaze_disc(*rest, CARD, GAZE_ON_SHEET))]),
        layer("box", [layer("box-move", prims_svg(paint_overlay(box=final)))]),
        layer("mark", prims_svg(marker)),
    ]
    body = [
        rect(0.5, 0.5, HERO_W - 1, HERO_H - 1, r=22, fill=CARD, stroke=EDGE),
        rect(HERO_X - 7, HERO_Y - 7, screen_w + 14, screen_h + 14, r=19, fill=BEZEL),
        rect(HERO_X, HERO_Y, screen_w, screen_h, r=12, fill=SHEET),
        group(on_screen, id="screen", transform=f"translate({num(HERO_X)} {num(HERO_Y)}) scale({num(HERO_SCALE)})"),
    ]
    if callout:
        body.append(layer("callout", callout))

    strip_y = HERO_Y + screen_h + (HERO_H - HERO_Y - screen_h) / 2 - 22
    look, look_w = look_chip(HERO_X, strip_y)
    up, _ = keycap(HERO_X + look_w + 12, strip_y, keycap_text(), pressed=False)
    down, _ = keycap(HERO_X + look_w + 12, strip_y, keycap_text(), pressed=True)
    body += look + up + [layer("key-down", down)]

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

    enlarged = " The tag is shown a second time, enlarged, so that it can be read." if callout else ""
    return document(
        HERO_W, HERO_H,
        "How gazebox is used",
        f"Illustration. On a sketched screen, a grey disc shows where the eye rests; it is part of the "
        f"illustration, and gazebox does not draw it. While the {keycap_text()} key is held, a blue box follows "
        f"the disc in steps, a little to one side of it, because a webcam's estimate of the gaze is that far off. "
        f"The eye comes to rest on a block of content. When the key is released, the region stays marked with a "
        f"{MARK_NAME} frame tagged “{config.MARKER_TAG}”: the block is inside the frame, away from its middle, "
        f"and the frame cuts through the text around it.{enlarged} "
        f"The words “{SPOKEN}” are then spoken to {AGENT}.",
        body,
        css="" if at is not None else hero_css(tracks),
    )  # fmt: skip


# ---- why a box ------------------------------------------------------------

SCALE_W, SCALE_H = 1200, 480
TILE_W, TILE_H, TILE_GAP, TILE_TOP = 368.0, 340.0, 24.0, 72.0


def span(lo: float, hi: float, unit: str) -> str:
    return f"{num(lo)}–{num(hi)}{unit}"


def box_scale_svg() -> str:
    """Three views of the same patch of screen at one scale: what the eye sees
    sharply (A), how far off a webcam estimate is (B), and the box gazebox
    draws around one such estimate (C).

    gazebox knows the estimate and not the eye. C therefore also shows where,
    for that estimate, the place really looked at can be: the example error
    spread around the estimate (example_looks). The box is as large as it is
    so that it holds that place as often as the coverage setting says, and the
    dots that fall outside it are the selections that would have missed."""
    ring_lo, ring_hi = (px_per_deg(d) for d in WEBCAM_ERROR_DEG)
    gaze = (SCREEN_W / 2, SCREEN_H / 2)
    estimate = estimate_offset()
    box = box_at((gaze[0] + estimate[0], gaze[1] + estimate[1]))
    looks = [
        (estimate[0] + dx, estimate[1] + dy, box_holds(box, (gaze[0] + estimate[0] + dx, gaze[1] + estimate[1] + dy)))
        for dx, dy in example_looks()
    ]
    held = sum(1 for _, _, inside in looks if inside)
    # One scale for all three tiles, small enough that the widest ring, the box and every dot fit with room.
    reach_x = max(ring_hi, abs(estimate[0]) + box.w / 2, *(abs(x) for x, _, _ in looks))
    reach_y = max(ring_hi, abs(estimate[1]) + box.h / 2, *(abs(y) for _, y, _ in looks))
    scale = min(TILE_W / (2 * reach_x + 90), TILE_H / (2 * reach_y + 90))
    # The overlay painted the frame at screen coordinates; the tiles put the true gaze point at 0,0.
    marker = group(
        prims_svg(frame_only(paint_overlay(pin=box))),
        transform=f"translate({num(-gaze[0])} {num(-gaze[1])})",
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
        return gaze_disc(0, 0, "#ffffff", strength)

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
    # Where the place looked at can be for this estimate: a dot where the box holds it, a ring where it does not.
    small = 3.0 / scale
    widest = max(p.stroke[2] for p in frame_only(paint_overlay(pin=box)) if p.stroke)
    if small + widest / 2 > LOOK_CLEAR_PX:
        raise SystemExit(
            f"make_readme_assets: a mark in box-scale.svg is {small:.1f} px in radius and the frame's line reaches "
            f"{widest / 2:g} px from the box's edge. LOOK_CLEAR_PX ({LOOK_CLEAR_PX:g}) keeps less than that clear.\n"
            "Raise LOOK_CLEAR_PX in scripts/make_readme_assets.py, then run it again."
        )
    cloud = group([
        el("circle", cx=x, cy=y, r=small, fill=MUTED) if inside
        else el("circle", cx=x, cy=y, r=small, fill="none", stroke=INK, stroke_width=hair)
        for x, y, inside in looks
    ], id="looks")  # fmt: skip

    size = f"{box.w} px" if box.w == box.h else f"{box.w} × {box.h} px"
    tiles = [
        ("A", span(*FOVEA_DEG, "°"), fovea(GAZE_ON_CARD)),
        ("B", span(*WEBCAM_ERROR_DEG, "°"), fovea(0.12) + band + [dot]),
        ("C", coverage_text(), fovea(GAZE_ON_CARD) + [cloud, dot, marker]),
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
        f"B: a webcam's estimate of where you look is typically off by {span(*WEBCAM_ERROR_DEG, '')} degrees; "
        f"the dot is one such estimate. "
        f"C: gazebox knows only the estimate. The box it draws around it, {size} on a {SCREEN_W} by {SCREEN_H} "
        f"screen, still contains what you looked at. Its width and height come from the error that calibration "
        f"measured on each axis, so that this holds about {coverage_text()} of the time: the small marks are "
        f"{len(looks)} places the point looked at could be for this estimate, {held} of them dots inside the "
        f"box and {len(looks) - held} of them rings outside it.",
        body,
    )  # fmt: skip


# ---- calibration ----------------------------------------------------------

CAL_W, CAL_H = 960, 600


def calibration_svg() -> str:
    """The calibration screen with every dot at its place, numbered in the order
    it appears. On the real screen one dot shows at a time, and smaller; the
    numbers are the figure's."""
    targets = calibration_targets()
    k = CAL_W / SCREEN_W
    body = [rect(0.5, 0.5, CAL_W - 1, CAL_H - 1, r=22, fill=CARD, stroke=EDGE)]
    for i, (x, y) in enumerate(targets, start=1):
        body.append(el("circle", cx=x * k, cy=y * k, r=20.0, fill=INK))
        body.append(label(x * k, y * k, str(i), 20, fill=CARD, bold=True, anchor="middle"))
    desc = (
        f"The calibration screen with all {len(targets)} dots at their real positions, numbered in the order "
        "they appear, one at a time. Every dot is used to fit the gaze model, and every dot also tests it: its "
        "error is measured with a model fitted on the other dots."
    )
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


MARKER_SHOWN_AT = 720  # the width the README gives marker.png, in CSS pixels
MARKER_SCALE = 0.8  # marker.png draws the screen at this scale: two panels of it fit side by side in that width
MARKER_EDGE, MARKER_GAP = 20, 12  # the card around the two panels, and the space between them
MARKER_PANEL_W = (MARKER_SHOWN_AT - 2 * MARKER_EDGE - MARKER_GAP) / 2


def marker_png_scale(pin: selection.Rect) -> float:
    """The scale marker.png draws the screen at: MARKER_SCALE, or less if the
    product's box has grown too wide for a panel at that scale."""
    return min(MARKER_SCALE, MARKER_PANEL_W / (pin.w + 2 * 16))


def control_frame(pin: selection.Rect) -> selection.Rect:
    """Where the marker goes once the selection has become the button in the
    example block, as the app works it out for a control at that place."""
    bx, by = block_under(pin)
    x, y, w, h = BUTTON_IN_BLOCK
    button = selection.Rect(round(bx + x), round(by + y), w, h)
    try:
        return selection.marker_rect(button, SCREEN_W, SCREEN_H)
    except (AttributeError, TypeError) as e:
        raise _changed("selection.marker_rect", "control_frame", e) from e


def marker_states() -> list[dict]:
    """The two markers marker.png shows, as what the overlay is given for each:
    on the box as a release leaves it, and on a control gazebox could name."""
    pin = box_at((SCREEN_W / 2, SCREEN_H / 2))
    return [{"pin": pin}, {"pin": control_frame(pin), "pin_label": CONTROL_NAME}]


def marker_png(path: Path) -> None:
    """The real overlay's marker, twice over the same piece of a sketched page:
    on the box as a release leaves it, over a white page, and closed onto the
    one control gazebox could name, over a near black page. Both sit on the
    card the other figures sit on. The file has two pixels to the page's one,
    so it is sharp on a dense display when the README shows it 720 wide."""
    from PySide6.QtCore import QPoint, QPointF, QRect
    from PySide6.QtGui import QColor, QImage, QPainter, QRegion
    from PySide6.QtWidgets import QWidget

    from gazebox.overlay import Overlay, OverlayState

    app = _qt_app()
    box, control = marker_states()
    pin = box["pin"]
    w, edge, gap, panel_w, bezel, dense = MARKER_SHOWN_AT, MARKER_EDGE, MARKER_GAP, MARKER_PANEL_W, 5, 2
    # Both panels show the same piece of the reference screen: the box, its tag above it, and a margin.
    k = marker_png_scale(pin)
    margin = (panel_w / k - pin.w) / 2
    above = pin.y - extent(paint_overlay(**box))[0] + margin
    view = QRect(round(pin.x - margin), round(pin.y - above), round(panel_w / k), round(above + pin.h + margin))
    panel_h = view.height() * k
    h = round(panel_h + 2 * edge)

    image = QImage(w * dense, h * dense, QImage.Format.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(dense)
    image.fill(QColor(0, 0, 0, 0))  # outside the card's rounded corners the page behind shows through
    _render_svg([rect(0.5, 0.5, w - 1, h - 1, r=15, fill=CARD, stroke=EDGE)], w, h, image)
    overlay = Overlay(_Screen(app.primaryScreen()))
    for i, (state, paper) in enumerate(zip((box, control), (WHITE, DARK))):
        x = edge + i * (panel_w + gap)
        to_panel = f"translate({num(x - view.x() * k)} {num(edge - view.y() * k)}) scale({num(k)})"
        page = [
            rect(x - bezel, edge - bezel, panel_w + 2 * bezel, panel_h + 2 * bezel, r=10 + bezel, fill=BEZEL),
            rect(x, edge, panel_w, panel_h, r=10, fill=paper.sheet),
        ]
        _render_svg(page, w, h, image)
        # The column runs on past the piece of page that is shown, so it is cut at the panel's edge.
        text = group(column(*column_under(pin), paper), transform=to_panel)
        cut = [text, corners(x, edge, panel_w, panel_h, 10, BEZEL)]
        _render_svg(cut, w, h, image, clip=(x, edge, panel_w, panel_h))
        # The overlay paints this piece of the screen at the panel's scale, so its lines and letters stay sharp.
        layer = QImage(
            round(panel_w * dense), round(panel_h * dense), QImage.Format.Format_ARGB32_Premultiplied
        )
        layer.setDevicePixelRatio(k * dense)
        layer.fill(QColor(0, 0, 0, 0))
        overlay.state = OverlayState(**state)
        overlay.render(layer, QPoint(0, 0), QRegion(view), QWidget.RenderFlag.DrawChildren)
        layer.setDevicePixelRatio(dense)
        painter = QPainter(image)
        painter.drawImage(QPointF(x, edge), layer)
        painter.end()
    image.save(str(path), "PNG")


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
    """The card GitHub shows when the repository is shared: the name, the
    tagline, and a marked region as the hero leaves it."""
    from PySide6.QtGui import QFont, QFontInfo, QFontMetricsF, QImage

    _qt_app()
    family = QFontInfo(QFont()).family()  # the SVG renderer wants one real family, not a stack
    w, h, margin, words_w = 1280, 640, 96, 500
    font = QFont(family)
    font.setPixelSize(30)
    lines = wrap_evenly(tagline(), QFontMetricsF(font).horizontalAdvance, words_w)

    pin = box_at((SCREEN_W / 2, SCREEN_H / 2))
    marker = paint_overlay(pin=pin)
    # A piece of the sketched page around the marker: room for the tag above the
    # frame, and the frame's sides running through the column's lines.
    above = pin.y - extent(marker)[0] + 40
    sheet = (pin.x - 56, pin.y - above, pin.w + 112, pin.h + above + 40)
    # As large as fits beside the words and between the card's top and bottom, and
    # no larger than 1.1. Rounded to what num() writes, so the placing below agrees with the file.
    k = round(min(1.1, (h - 2 * 40) / sheet[3], (w - 2 * margin - words_w - 48) / sheet[2]), 2)
    px, py = w - margin - sheet[2] * k, (h - sheet[3] * k) / 2
    to_card = f"translate({num(px - sheet[0] * k)} {num(py - sheet[1] * k)}) scale({num(k)})"
    scene = column(*column_under(pin)) + gaze_disc(*gaze_under(pin), CARD, GAZE_ON_SHEET) + prims_svg(marker)
    top = h / 2 - (96 + 30 + 42 * len(lines)) / 2
    body = [
        rect(0, 0, w, h, fill=CARD),
        group([rect(*sheet, r=18, fill=SHEET)], transform=to_card),
        label(margin, top + 48, "gazebox", 96, bold=True),
        *(label(margin + 2, top + 96 + 30 + 21 + i * 42, line, 30, fill="#b4b6c2") for i, line in enumerate(lines)),
    ]
    image = QImage(w, h, QImage.Format.Format_RGB888)
    _render_svg(body, w, h, image, family=family)
    # The column runs on past the piece of page that is shown, so it is cut at the piece's edge.
    on_sheet = (px, py, sheet[2] * k, sheet[3] * k)
    cut = [group(scene, transform=to_card), corners(*on_sheet, 18 * k, CARD)]
    _render_svg(cut, w, h, image, clip=on_sheet, family=family)
    image.save(str(path), "PNG")


def raster_inputs() -> dict[str, dict]:
    """What each PNG is drawn from, other than this script: the marker as the
    overlay paints it, the size of the box, and for the social preview the
    tagline. The PNGs come out different from machine to machine with the fonts,
    so they cannot be compared the way the SVGs are. This note is written next
    to them instead, and --check compares it with what the code says now."""

    def digest(**state) -> str:
        painted = "\n".join(prims_svg(paint_overlay(**state)))
        return hashlib.sha256(painted.encode("utf-8")).hexdigest()[:16]

    box, control = marker_states()
    pin = box["pin"]
    marker = {"box": [pin.w, pin.h], "overlay": digest(**box)}
    return {
        "marker.png": {**marker, "control": digest(**control)},
        "social-preview.png": {**marker, "tagline": tagline()},
    }


# ---- command line ---------------------------------------------------------

SVGS = {
    "logo.svg": logo_svg,
    "hero.svg": hero_svg,
    "box-scale.svg": box_scale_svg,
    "calibration.svg": calibration_svg,
}
RASTERS = {"marker.png": marker_png, "social-preview.png": social_preview_png}
INPUTS = "raster-inputs.json"


def stale_figures(out: Path) -> list[str]:
    """The figures in `out` that no longer match the code."""
    stale = [
        name
        for name, make in SVGS.items()
        if not (out / name).exists() or (out / name).read_text(encoding="utf-8") != make()
    ]
    try:
        noted = json.loads((out / INPUTS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        noted = None
    if not isinstance(noted, dict):  # no note, or not one this script wrote: nothing is known of the PNGs
        noted = {}
    now = raster_inputs()
    return stale + [name for name in RASTERS if not (out / name).exists() or noted.get(name) != now[name]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the README figures from gazebox's own code.")
    parser.add_argument("--out", type=Path, default=OUT, help="directory to write into (default docs/assets)")
    parser.add_argument("--raster", action="store_true", help="also render marker.png and social-preview.png")
    parser.add_argument(
        "--check", action="store_true", help="write nothing; exit 1 if a figure in --out is out of date"
    )
    args = parser.parse_args(argv)

    if args.check:
        stale = stale_figures(args.out)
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
        note = json.dumps(raster_inputs(), indent=2, sort_keys=True, ensure_ascii=False)
        (args.out / INPUTS).write_text(note + "\n", encoding="utf-8")
        print(f"wrote {args.out / INPUTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
