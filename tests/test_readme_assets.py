"""The README figures: well-formed, self-contained, and true to the code they are drawn from.

The checks on the files in docs/assets need nothing but the standard library.
The checks that run scripts/make_readme_assets.py need Qt, because the script
learns how the marker looks by watching the real overlay paint.
"""

from __future__ import annotations

import dataclasses
import html
import importlib.util
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from gazebox import calibration, config, selection

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
SCRIPT = ROOT / "scripts" / "make_readme_assets.py"
SVG = "{http://www.w3.org/2000/svg}"

# Bytes. hero.svg, marker.png and social-preview.png carry the limits the README
# plan sets (GitHub's own limit for a social preview is 1 MB); the rest are kept small.
BUDGET = {
    "logo.svg": 4_000,
    "hero.svg": 80_000,
    "box-scale.svg": 40_000,
    "calibration.svg": 20_000,
    "marker.png": 150_000,
    "social-preview.png": 1_000_000,
}
SVGS = [name for name in BUDGET if name.endswith(".svg")]
RASTERS = [name for name in BUDGET if name.endswith(".png")]
INPUTS = "raster-inputs.json"  # what the two PNGs were drawn from
MARK = "#%02x%02x%02x" % tuple(config.MARKER_RGB)
SCREEN = (1440, 900)  # the reference screen the figures are drawn for
HERO_SHOWN_AT = 840  # the width the README gives the hero, in CSS pixels
MARKER_SHOWN_AT = 720  # and marker.png
READABLE_PX = 9.5  # text smaller than this on the page can be guessed at but not read
LAYERS = {"gaze", "gaze-move", "key-down", "box", "box-move", "mark", "callout", "say", "agent"}
MOVES = {"gaze-move", "box-move"}  # layers that change place, not opacity


def read(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8")


def tree(name: str) -> ET.Element:
    return ET.fromstring(read(name))


def png_size(path: Path) -> tuple[int, int]:
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n", f"{path.name} is not a PNG"
    return struct.unpack(">II", head[16:24])


def run_script(*args: str, script: Path = SCRIPT) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, timeout=120)


def first_sentence_of_description(pyproject: Path = ROOT / "pyproject.toml") -> str:
    found = re.search(r'(?m)^description\s*=\s*"(.*)"\s*$', pyproject.read_text(encoding="utf-8"))
    return re.split(r"(?<=[.!?])\s", found.group(1).strip(), maxsplit=1)[0]


# ---- reading hero.svg ------------------------------------------------------


def hero_layers(root: ET.Element) -> dict[str, ET.Element]:
    """The animated layers, by the class the CSS finds them with."""
    return {g.get("class"): g for g in root.iter(SVG + "g") if g.get("class")}


def by_id(root: ET.Element, name: str) -> ET.Element:
    return next(node for node in root.iter() if node.get("id") == name)


def box_of(node: ET.Element) -> tuple[float, float, float, float]:
    return tuple(float(node.get(k)) for k in ("x", "y", "width", "height"))


def hero_frame(root: ET.Element) -> tuple[float, float, float, float]:
    """The marker's frame, in pixels of the sketched screen."""
    frames = [r for r in root.iter(SVG + "rect") if r.get("stroke") == MARK and r.get("fill") == "none"]
    assert len(frames) == 1
    return box_of(frames[0])


def hero_gaze(root: ET.Element) -> tuple[float, float]:
    """Where the eye rests in the still picture, in pixels of the sketched screen."""
    centres = {(float(c.get("cx")), float(c.get("cy"))) for c in hero_layers(root)["gaze"].iter(SVG + "circle")}
    assert len(centres) == 1
    return centres.pop()


def scale_on(root: ET.Element, node: ET.Element) -> float:
    """How much larger than the figure's own units the node is drawn: every scale() above it."""
    parent = {child: above for above in root.iter() for child in above}
    k = 1.0
    while node in parent:
        node = parent[node]
        for factor in re.findall(r"scale\(([\d.]+)\)", node.get("transform") or ""):
            k *= float(factor)
    return k


def sketch_rects(node: ET.Element) -> list[tuple[float, float, float, float]]:
    """The bars and panels of the sketched screen: every rect outside the animated layers."""
    out = []
    for child in node:
        if child.get("class"):
            continue
        if child.tag == SVG + "rect":
            out.append(box_of(child))
        out += sketch_rects(child)
    return out


# ---- the files in docs/assets ---------------------------------------------


@pytest.mark.parametrize("name", SVGS)
def test_svg_parses_and_describes_itself(name):
    root = tree(name)
    assert root.tag == SVG + "svg" and root.get("viewBox")
    assert root.get("role") == "img"
    for tag in ("title", "desc"):
        node = root.find(SVG + tag)
        assert node is not None and (node.text or "").strip(), f"{name} needs a <{tag}>"


@pytest.mark.parametrize("name", SVGS)
def test_svg_is_self_contained(name):
    """GitHub shows these through an <img>, where anything outside the file is blocked."""
    text = read(name)
    for banned in ("<script", "@import", "@font-face", "<image", "<foreignObject", "javascript:", "<!ENTITY"):
        assert banned not in text, f"{name} contains {banned}"
    assert not re.search(r"""href\s*=\s*["'](?!#)""", text), f"{name} links outside itself"
    assert not re.search(r"""url\(\s*["']?(?!#)""", text), f"{name} loads something by url()"
    assert not re.search(r"\son[a-z]+\s*=", text), f"{name} has an event handler"


@pytest.mark.parametrize("name", BUDGET)
def test_file_is_within_its_size_budget(name):
    assert (ASSETS / name).stat().st_size <= BUDGET[name]


def test_raster_figures_have_the_expected_shape():
    assert png_size(ASSETS / "social-preview.png") == (1280, 640)  # the size GitHub asks for
    width, height = png_size(ASSETS / "marker.png")
    assert width == 2 * MARKER_SHOWN_AT and height % 2 == 0  # two file pixels to the page's one


def test_assets_readme_describes_marker_png_as_it_is():
    script = load_script()
    row = next(line for line in read("README.md").splitlines() if line.startswith("| `marker.png`"))
    assert f"| {MARKER_SHOWN_AT} px |" in row and script.MARKER_SHOWN_AT == MARKER_SHOWN_AT
    assert f"{png_size(ASSETS / 'marker.png')[0]} px wide" in row
    # The marker is drawn smaller than it is on screen, and the row says by how much.
    scale = script.marker_png_scale(script.box_at((SCREEN[0] / 2, SCREEN[1] / 2)))
    assert scale == script.MARKER_SCALE, "the box no longer fits a panel at the scale the texts give"
    assert f"{scale:g} of the size" in row


def test_assets_readme_states_the_example_and_the_rule_as_the_script_and_the_code_have_them():
    """docs/assets/README.md explains the figures with numbers. Each is worked out here from where it comes from."""
    from statistics import NormalDist

    from gazebox import marker

    script = load_script()
    text = " ".join(read("README.md").split())
    s = config.Settings()
    box = script.example_estimator()
    w, h = box.box_wh
    rms_x, rms_y = script.EXAMPLE_RMS_PX
    mm_per_px = script.SCREEN_MM / script.SCREEN_W
    degrees = calibration.px_to_cm_and_deg(script.EXAMPLE_ERROR_PX, mm_per_px)[1]
    looks = script.example_looks()
    held = sum(1 for dx, dy in looks if abs(dx) <= w / 2 and abs(dy) <= h / 2)
    reach = NormalDist().inv_cdf((1 + math.sqrt(s.box_coverage)) / 2)  # selection.box_dims, in units of the error
    assert selection.box_dims(100, 100, s.box_coverage, 1, 10**6, 10**6) == (round(200 * reach),) * 2
    tag_on_page = marker.tag_pt(*SCREEN) * script.HERO_SCALE * HERO_SHOWN_AT / script.HERO_W
    assert tag_on_page >= READABLE_PX  # which is why no tag is enlarged today
    for said in (
        f"{script.SCREEN_W} x {script.SCREEN_H} logical pixels and {script.SCREEN_MM:g} mm wide",
        f"an error of {rms_x:g} px across and {rms_y:g} px up and down",
        f"a box of {w} x {h} px",
        f"a mean error of about {script.EXAMPLE_ERROR_PX:.0f} px, which is {degrees:.1f} degrees",
        f"The {len(looks)} small marks",
        f"keeps every mark {script.LOOK_CLEAR_PX:g} px clear of the box's edge",
        f"{held} of the {len(looks)} fall inside it",
        f"and {len(looks) - held} fall outside",
        f"reaches {reach:.2f} times the root-mean-square error",
        f"holds the point {s.box_coverage:.0%} of the time",
        f"between {s.box_min} px and {s.box_max_frac:g} of the screen's height",
        f"The figure over the tile, {s.box_coverage:.0%}",
        f"all {len(calibration.CALIBRATION_POINTS)} dots",
        f"The tag's words are {marker.tag_pt(*SCREEN):g} pt on the reference screen",
        f"about {tag_on_page:.0f} px tall when the hero is shown {HERO_SHOWN_AT} px wide",
        f"fall under {READABLE_PX:g} px",
        f'is named "{script.CONTROL_NAME}"',
        f"covers {script.FOVEA_DEG[0]:g} to {script.FOVEA_DEG[1]:g} degrees",
        f"off by {script.WEBCAM_ERROR_DEG[0]:g} to {script.WEBCAM_ERROR_DEG[1]:g} degrees",
    ):
        assert said in text, said
    for name in ("HoldEstimator", "marker_rect", "box_dims"):
        assert f"`gazebox.selection.{name}`" in text and hasattr(selection, name)
    assert "`gazebox.calibration.CalibrationSession.points`" in text


def test_marker_colour_and_tag_come_from_config():
    for name in ("logo.svg", "hero.svg", "box-scale.svg"):
        assert MARK in read(name), f"{name} does not use the marker colour"
    texts = [node.text for node in tree("hero.svg").iter(SVG + "text")]
    assert config.MARKER_TAG in texts
    # The tag is the only thing in the drawing that carries the name, so a stale copy would show here.
    assert {t for t in texts if t and "gazebox" in t} == {config.MARKER_TAG}


def test_hero_shows_the_marker_at_its_true_size_on_the_screen():
    script = load_script()
    root = tree("hero.svg")
    _, _, w, h = hero_frame(root)
    # The box the product sizes for the example calibration: each side from the error on its own
    # axis, within the limits. Not a tight box around one button.
    s = config.Settings()
    cap = round(s.box_max_frac * SCREEN[1])
    assert (w, h) == selection.box_dims(*script.EXAMPLE_RMS_PX, s.box_coverage, s.box_min, cap, cap)
    assert s.box_min < w < cap and s.box_min < h < cap and w != h  # an example that neither limit shapes
    # The overlay layers sit inside the one group that scales the whole reference screen, sketch included.
    screen = by_id(root, "screen")
    assert re.fullmatch(r"translate\([\d. ]+\) scale\([\d.]+\)", screen.get("transform"))
    marker = hero_layers(root)["mark"]
    assert marker in list(screen.iter()) and scale_on(root, marker) == scale_on(root, by_id(root, "target"))


def test_hero_shows_where_the_eye_rests():
    """Without a gaze point the picture is a box that moves by itself. The disc
    is there in the still picture too, inside the region it chose."""
    root = tree("hero.svg")
    gaze = hero_layers(root)["gaze"]
    assert gaze.get("opacity") is None and gaze in list(by_id(root, "screen").iter())
    gx, gy = hero_gaze(root)
    x, y, w, h = hero_frame(root)
    assert x < gx < x + w and y < gy < y + h
    # The overlay does not draw it, and the description says so.
    assert "does not draw" in root.find(SVG + "desc").text


def test_hero_box_is_as_far_off_as_the_example_error():
    """The box is drawn around a webcam's estimate, not around the eye. A frame
    that sat square on what was looked at would promise more than gazebox does."""
    script = load_script()
    root = tree("hero.svg")
    x, y, w, h = hero_frame(root)
    gx, gy = hero_gaze(root)
    # box_around places the box on whole pixels, hence the tolerance.
    assert math.hypot(x + w / 2 - gx, y + h / 2 - gy) == pytest.approx(script.EXAMPLE_ERROR_PX, abs=1.5)

    block = [box_of(r) for r in by_id(root, "target").iter(SVG + "rect")]
    left, top = min(b[0] for b in block), min(b[1] for b in block)
    right, bottom = max(b[0] + b[2] for b in block), max(b[1] + b[3] for b in block)
    assert left < gx < right and top < gy < bottom  # the eye is on the block
    clear = min(left - x, x + w - right, top - y, y + h - bottom)
    assert clear >= 12, "what was looked at must be whole inside the frame"
    assert math.hypot((left + right) / 2 - (x + w / 2), (top + bottom) / 2 - (y + h / 2)) >= 40

    # The frame is not fitted to anything: it cuts through lines of the text around the block,
    # leaving part of each inside and part outside.
    def touches(r):
        return r[0] < x + w and r[0] + r[2] > x and r[1] < y + h and r[1] + r[3] > y

    def inside(r):
        return x <= r[0] and r[0] + r[2] <= x + w and y <= r[1] and r[1] + r[3] <= y + h

    cut = [r for r in sketch_rects(by_id(root, "screen")) if r not in block and touches(r) and not inside(r)]
    assert len(cut) >= 2, "the frame should run through the text around the block"


@pytest.mark.parametrize("w, h", [(360, 360), (300, 400), (450, 288), (640, 640), (240, 280)])
def test_block_stays_inside_a_box_of_any_shape(w, h):
    """The box is as wide and as tall as the calibration error makes it.
    Whatever its shape, the figures put the eye on the block and the whole
    block inside the box, off to the side the estimate missed on."""
    script = load_script()
    box = script.selection.Rect(500, 300, w, h)
    (gx, gy), (bx, by) = script.gaze_under(box), script.block_under(box)
    assert math.hypot(box.x + w / 2 - gx, box.y + h / 2 - gy) == pytest.approx(script.EXAMPLE_ERROR_PX)
    assert bx <= gx <= bx + script.BLOCK_W and by <= gy <= by + script.BLOCK_H
    clear = min(bx - box.x, box.x + w - (bx + script.BLOCK_W), by - box.y, box.y + h - (by + script.BLOCK_H))
    assert clear >= script.BLOCK_CLEAR - 1e-6


def test_hero_tag_can_be_read_at_the_width_the_readme_shows_it():
    root = tree("hero.svg")
    shown = HERO_SHOWN_AT / float(root.get("viewBox").split()[2])
    sizes = [
        float(t.get("font-size")) * scale_on(root, t) * shown
        for t in root.iter(SVG + "text")
        if t.text == config.MARKER_TAG
    ]
    assert max(sizes) >= READABLE_PX, f"the tag's text is {max(sizes):.1f} px on the page"


def test_hero_rests_on_the_marked_state():
    """Without animation (reduced motion, or a renderer that ignores CSS) the
    picture must be the finished selection: marker and spoken phrase visible,
    live box and pressed key hidden."""
    by_class = hero_layers(tree("hero.svg"))
    # The enlarged tag is only drawn while the tag itself is too small to read.
    assert LAYERS - {"callout"} <= set(by_class) <= LAYERS
    for hidden in ("key-down", "box"):
        assert by_class[hidden].get("opacity") == "0"
    for shown in set(by_class) - {"key-down", "box"}:
        assert by_class[shown].get("opacity") is None
    for moved in MOVES:  # the box rests where the marker is, the eye on what it chose
        assert by_class[moved].get("transform") is None


def test_hero_animation_is_css_only_and_respects_reduced_motion():
    root = tree("hero.svg")
    assert not list(root.iter(SVG + "animate")) and not list(root.iter(SVG + "animateTransform"))
    css = root.find(SVG + "style").text
    opening = "@media (prefers-reduced-motion: no-preference){"
    assert css.strip().startswith(opening) and css.count("@media") == 1
    assert css.strip().endswith("}")

    animated = dict(re.findall(r"\.([\w-]+)\{animation:([\w-]+) 9s linear infinite\}", css))
    assert set(animated) == set(hero_layers(root))
    frames = dict(re.findall(r"@keyframes ([\w-]+)\{((?:[^{}]*\{[^{}]*\})+)\}", css))
    assert set(frames) == set(animated.values())
    for name, body in frames.items():
        stops = [float(p) for p in re.findall(r"([\d.]+)%\{", body)]
        assert stops[0] == 0 and stops[-1] == 100 and stops == sorted(stops), name
        if name not in MOVES:  # every layer is invisible where the loop wraps, so the wrap cannot be seen
            values = re.findall(r"opacity:([\d.]+)", body)
            assert values[0] == "0" and values[-1] == "0", name


def test_calibration_figure_has_every_dot_where_the_code_puts_it():
    root = tree("calibration.svg")
    scale = float(root.get("viewBox").split()[2]) / SCREEN[0]
    targets = calibration.CalibrationSession(*SCREEN).points
    dots = list(root.iter(SVG + "circle"))
    drawn = [(float(c.get("cx")), float(c.get("cy"))) for c in dots]
    assert len(drawn) == len(targets) == len(calibration.CALIBRATION_POINTS) > 0
    for (cx, cy), (x, y) in zip(drawn, targets):
        assert cx == pytest.approx(x * scale, abs=0.01) and cy == pytest.approx(y * scale, abs=0.01)
    numbers = [node.text for node in root.iter(SVG + "text")]
    assert numbers == [str(i) for i in range(1, len(targets) + 1)]
    # Every dot is fitted and every dot is a test, so none is drawn as another kind.
    assert len({(c.get("fill"), c.get("stroke"), c.get("r")) for c in dots}) == 1
    assert str(len(targets)) in root.find(SVG + "desc").text


def test_logo_is_a_square_frame_with_the_gaze_off_its_middle():
    """A dot in the middle of a wide frame reads as a camera. The frame is
    square, and the dot sits where the eye rests in a box drawn around an
    estimate that missed: inside the frame, away from its middle."""
    root = tree("logo.svg")
    (frame,) = [r for r in root.iter(SVG + "rect") if r.get("stroke") == MARK and r.get("fill") == "none"]
    x, y, w, h = box_of(frame)
    assert w == h
    (dot,) = list(root.iter(SVG + "circle"))
    cx, cy, r = (float(dot.get(k)) for k in ("cx", "cy", "r"))
    line = float(frame.get("stroke-width"))
    assert x + line / 2 + r < cx < x + w - line / 2 - r and y + line / 2 + r < cy < y + h - line / 2 - r
    assert math.hypot(cx - (x + w / 2), cy - (y + h / 2)) >= 0.15 * w


def test_box_scale_figure_shows_the_rule_the_box_is_sized_by():
    """The box is sized to hold the point looked at a set share of the time.
    The figure names that share and shows it: marks for where the point could
    be, dots where the box holds it and rings where it does not."""
    script = load_script()
    root = tree("box-scale.svg")
    coverage = config.Settings().box_coverage
    assert f"{coverage:.0%}" in [node.text for node in root.iter(SVG + "text")]
    assert f"{coverage:.0%}" in root.find(SVG + "desc").text

    marks = list(by_id(root, "looks").iter(SVG + "circle"))
    assert len(marks) == script.LOOKS
    # The frame is painted in screen pixels and moved so that the eye is at 0, 0, where the marks are drawn.
    (frame,) = [r for r in root.iter(SVG + "rect") if r.get("stroke") == MARK and r.get("fill") == "none"]
    fx, fy, fw, fh = box_of(frame)
    fx, fy = fx - SCREEN[0] / 2, fy - SCREEN[1] / 2
    assert (fw, fh) == script.example_estimator().box_wh
    widest = max(float(r.get("stroke-width")) for r in root.iter(SVG + "rect") if box_of(r) == box_of(frame))
    assert widest > float(frame.get("stroke-width"))  # the white line under the frame, which covers more
    held = 0
    for mark in marks:
        cx, cy = float(mark.get("cx")), float(mark.get("cy"))
        inside = fx <= cx <= fx + fw and fy <= cy <= fy + fh
        assert (mark.get("fill") != "none") == inside, "a dot is inside the box and a ring is outside it"
        held += inside
        # No mark lies under the frame's line or the white line beneath it: a reader who counts can tell every one.
        gap = min(abs(cx - fx), abs(cx - fx - fw)) if fy <= cy <= fy + fh else math.inf
        gap = min(gap, min(abs(cy - fy), abs(cy - fy - fh)) if fx <= cx <= fx + fw else math.inf)
        assert gap >= float(mark.get("r")) + widest / 2, f"the mark at {cx:g}, {cy:g} touches the frame's line"
    # As many inside as the setting promises, to the nearest mark, and the figure does show a miss.
    assert abs(held / len(marks) - coverage) <= 0.5 / len(marks) + 1e-9
    assert 0 < held < len(marks)
    assert f"{held} of them dots" in root.find(SVG + "desc").text
    # The eye itself, at 0, 0, is inside the box drawn around the estimate that missed it.
    assert fx < 0 < fx + fw and fy < 0 < fy + fh


# ---- the script that writes them ------------------------------------------


def load_script():
    spec = importlib.util.spec_from_file_location("make_readme_assets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclass looks the module up by name
    spec.loader.exec_module(module)
    return module


def test_hero_storyboard_state_by_state():
    """The animation, read off the same keys the CSS is written from: the eye
    is somewhere, key down, the box appears and follows the eye, key up, marker,
    enlarged tag, phrase, agent."""
    script = load_script()
    look = [(-480.0, -90.0), (-40.0, -180.0)]  # where the eye is before each of its two moves
    box = [(-482.0, -92.0), (-38.0, -183.0)]  # and the box
    tracks = script.hero_tracks(look, box)
    still = (0.0, 0.0)
    fades = set(tracks) - MOVES

    def at(t):
        return {name: script.track_value(track, t) for name, track in tracks.items()}

    def visible(state):
        return {name for name in fades if state[name] == 1.0}

    def hidden(state):
        return {name for name in fades if state[name] == 0.0}

    assert set(tracks) == LAYERS
    assert hidden(at(0.0)) == fades and hidden(at(script.T_GAZE)) == fades  # a clean screen to begin with
    assert visible(at(0.5)) == {"gaze"}  # the eye is on the screen before anything is pressed
    assert visible(at(0.8)) == {"gaze", "key-down"}  # the key goes down before any box shows
    held = at(1.2)
    assert visible(held) == {"gaze", "key-down", "box"}
    assert (held["gaze-move"], held["box-move"]) == (look[0], box[0])

    # Each time, the eye has landed while the box is still where it was: the eye leads.
    assert script.LOOK_S < script.BOX_LAG_S
    for i, t in enumerate(script.T_LOOK):
        landed = at(t + script.LOOK_S)
        assert landed["gaze-move"] == (look + [still])[i + 1] and landed["box-move"] == box[i]
        caught_up = at(t + script.BOX_LAG_S + script.BOX_MOVE_S)
        assert caught_up["box-move"] == (box + [still])[i + 1]

    settled = at(2.8)
    assert visible(settled) == {"gaze", "key-down", "box"}
    assert (settled["gaze-move"], settled["box-move"]) == (still, still)
    assert visible(at(3.15)) == {"gaze"}  # key up: the box is gone while the region is captured
    assert visible(at(3.5)) == {"gaze", "mark"}  # the marker, where the box was
    assert visible(at(4.2)) == {"gaze", "mark", "callout"}  # then its tag, enlarged
    assert visible(at(4.8)) == {"gaze", "mark", "callout", "say"}  # the phrase only once the marker is up
    spoken = at(6.0)
    assert visible(spoken) == fades - {"key-down", "box"}
    assert (spoken["gaze-move"], spoken["box-move"]) == (still, still)
    assert hidden(at(8.9)) == hidden(at(script.LOOP_S)) == fades  # clean again where the loop wraps

    # The still picture is the marked state.
    assert {name: script.track_value(track, None) for name, track in tracks.items()} == spoken
    for track in tracks.values():
        times = [t for t, _ in track["keys"]]
        assert times[0] == 0.0 and times[-1] == script.LOOP_S and times == sorted(times)


def test_enlarged_tag_is_drawn_only_while_the_tag_is_too_small_to_read():
    """The overlay's tag can be read at the README's width as it is, so the
    hero shows it once. Were the tag made smaller, it would be shown a second
    time, enlarged."""
    pytest.importorskip("PySide6.QtSvg")
    script = load_script()
    marker = script.paint_overlay(pin=script.box_at((SCREEN[0] / 2, SCREEN[1] / 2)))
    tag = next(p for p in marker if p.kind == "text")
    on_page = script.HERO_SCALE * HERO_SHOWN_AT / script.HERO_W
    assert script.HERO_SHOWN_AT == HERO_SHOWN_AT and script.READABLE_PX == READABLE_PX
    assert (tag.size * on_page < READABLE_PX) == bool(script.tag_callout(marker))

    def with_text_of(size: float):
        return [dataclasses.replace(p, size=size) if p.kind == "text" else p for p in marker]

    assert script.tag_callout(with_text_of(0.9 * READABLE_PX / on_page))
    assert script.tag_callout(with_text_of(1.1 * READABLE_PX / on_page)) == []


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """Two full runs of the script into fresh directories."""
    pytest.importorskip("PySide6.QtSvg")
    runs = []
    for _ in range(2):
        out = tmp_path_factory.mktemp("assets")
        result = run_script("--raster", "--out", str(out))
        assert result.returncode == 0, result.stderr
        runs.append(out)
    return runs


def test_script_output_is_reproducible(generated):
    first, second = generated
    for name in SVGS:
        assert (first / name).read_bytes() == (second / name).read_bytes(), f"{name} differs between two runs"


def test_committed_figures_are_up_to_date(generated):
    """If this fails the code changed and the figures did not follow."""
    stale = [name for name in SVGS if (generated[0] / name).read_bytes() != (ASSETS / name).read_bytes()]
    assert not stale, f"{stale} out of date: run `python scripts/make_readme_assets.py --raster` and commit docs/assets"
    # The PNGs differ from machine to machine with the fonts, so what is compared is what they were drawn from.
    assert json.loads((generated[0] / INPUTS).read_text(encoding="utf-8")) == json.loads(read(INPUTS))
    assert run_script("--check").returncode == 0


def test_check_mode_notices_a_stale_figure(generated, tmp_path):
    out = tmp_path / "assets"
    shutil.copytree(generated[0], out)
    (out / "logo.svg").write_text(read("logo.svg").replace(MARK, "#000000"), encoding="utf-8")
    result = run_script("--check", "--out", str(out))
    assert result.returncode == 1 and "logo.svg" in result.stdout
    assert not [name for name in BUDGET if name != "logo.svg" and name in result.stdout]


def test_social_preview_says_what_the_project_says_of_itself():
    assert json.loads(read(INPUTS))["social-preview.png"]["tagline"] == first_sentence_of_description()


def test_readme_tagline_is_the_one_on_the_social_preview():
    """The README's header sentence and the card GitHub shows for a shared link
    are the same sentence. It lives in pyproject.toml; the card is drawn from there."""
    header = re.search(r"<p><b>(.+?)</b></p>", (ROOT / "README.md").read_text(encoding="utf-8"))
    if not header:
        pytest.skip("README.md has no header sentence yet")
    assert html.unescape(header.group(1)) == first_sentence_of_description(), (
        "set `description` in pyproject.toml to the README's sentence, then run "
        "`python scripts/make_readme_assets.py --raster`"
    )


def test_check_mode_notices_a_new_tagline(tmp_path):
    """The social preview is the one figure that shows text from outside the
    code. Change that text and the PNG is stale, though no SVG is."""
    pytest.importorskip("PySide6.QtSvg")
    for part in ("src", "scripts", "docs/assets"):
        shutil.copytree(ROOT / part, tmp_path / part, ignore=shutil.ignore_patterns("__pycache__"))
    script = tmp_path / "scripts" / "make_readme_assets.py"
    shutil.copy(ROOT / "pyproject.toml", tmp_path)
    assert run_script("--check", script=script).returncode == 0

    text = (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    text, n = re.subn(r'(?m)^description = ".*"$', 'description = "Select with your eyes. And more."', text)
    assert n == 1
    (tmp_path / "pyproject.toml").write_text(text, encoding="utf-8")
    result = run_script("--check", script=script)
    assert result.returncode == 1 and "social-preview.png" in result.stdout
    assert not [name for name in BUDGET if name != "social-preview.png" and name in result.stdout]

    assert run_script("--raster", script=script).returncode == 0
    assert json.loads((tmp_path / "docs" / "assets" / INPUTS).read_text(encoding="utf-8"))["social-preview.png"] == {
        **json.loads(read(INPUTS))["social-preview.png"],
        "tagline": "Select with your eyes.",
    }
    assert run_script("--check", script=script).returncode == 0


def test_generated_rasters_fit_their_budgets(generated):
    out = generated[0]
    assert png_size(out / "social-preview.png") == (1280, 640)
    assert png_size(out / "marker.png")[0] == 1440
    for name in RASTERS:
        assert (out / name).stat().st_size <= BUDGET[name]


def marker_image(generated):
    from PySide6.QtGui import QImage

    image = QImage(str(generated[0] / "marker.png"))

    def rgb(x: int, y: int) -> tuple[int, int, int]:
        c = image.pixelColor(x, y)
        return c.red(), c.green(), c.blue()

    return image, rgb


def marked_area(image, x0: int, x1: int) -> tuple[int, int, int, int] | None:
    """The bounds (left, top, right, bottom) of the pixels in columns x0 to x1 that are the exact marker colour."""
    import numpy as np
    from PySide6.QtGui import QImage

    rgba = image.convertToFormat(QImage.Format.Format_RGBA8888)
    h, w = rgba.height(), rgba.width()
    pixels = np.frombuffer(rgba.constBits(), np.uint8).reshape(h, rgba.bytesPerLine())[:, : w * 4].reshape(h, w, 4)
    ys, xs = np.nonzero((pixels[:, x0:x1, :3] == np.array(config.MARKER_RGB, dtype=np.uint8)).all(axis=2))
    if not len(xs):
        return None
    return x0 + int(xs.min()), int(ys.min()), x0 + int(xs.max()) + 1, int(ys.max()) + 1


def test_marker_png_is_the_real_overlay_on_both_backgrounds(generated):
    """Two panels: the marker on the box over a white page, and closed onto a
    control over a near black one. Both are the overlay's own pixels."""
    script = load_script()
    image, _ = marker_image(generated)
    w = image.width()
    # The top right corner of each panel is clear of the sketch and of the marker.
    light, dark = image.pixelColor(w // 2 - 40, 64), image.pixelColor(w - 64, 64)
    assert light.lightness() > 200 and dark.lightness() < 60

    on_box, on_control = marked_area(image, 0, w // 2), marked_area(image, w // 2, w)
    assert on_box and on_control, "the marker colour is in both panels, exactly"
    box = script.box_at((SCREEN[0] / 2, SCREEN[1] / 2))
    per_px = w / MARKER_SHOWN_AT * script.marker_png_scale(box)  # file pixels to a pixel of the screen
    line = 6  # about the width of the frame's line on the reference screen
    # On the left, the frame is the box at the figure's scale, with the tag above it.
    assert on_box[2] - on_box[0] == pytest.approx((box.w + line) * per_px, abs=6 * per_px)
    assert on_box[3] - on_box[1] >= (box.h + line) * per_px
    # On the right it has closed onto one control, which is far smaller than the box.
    assert on_control[3] - on_control[1] < 0.4 * (on_box[3] - on_box[1])


def test_marker_png_shows_the_marker_as_the_app_puts_it_on_a_box_and_on_a_control():
    pytest.importorskip("PySide6.QtSvg")
    script = load_script()
    on_box, on_control = script.marker_states()
    assert set(on_box) == {"pin"} and on_box["pin"] == script.box_at((SCREEN[0] / 2, SCREEN[1] / 2))
    # The control is the block's button, and the marker stands just outside it, as selection.marker_rect says.
    bx, by = script.block_under(on_box["pin"])
    x, y, w, h = script.BUTTON_IN_BLOCK
    button = selection.Rect(round(bx + x), round(by + y), w, h)
    assert on_control["pin"] == selection.marker_rect(button, *SCREEN)
    assert on_control["pin"].w > button.w and on_control["pin"].h > button.h

    def tag(state) -> list[str]:
        return [p.text for p in script.paint_overlay(**state) if p.kind == "text"]

    assert tag(on_box) == [config.MARKER_TAG]
    assert tag(on_control) == [config.marker_tag(script.CONTROL_NAME)] != [config.MARKER_TAG]


def test_marker_png_sits_on_the_card_the_other_figures_use(generated):
    """A page that ran to the edge of the picture would melt into GitHub's own
    page: the light panel on the light theme, the dark one on the dark theme."""
    script = load_script()
    image, rgb = marker_image(generated)
    w, h = image.width(), image.height()
    card = tuple(int(script.CARD[i : i + 2], 16) for i in (1, 3, 5))
    for x, y in ((8, h // 2), (w - 9, h // 2), (w // 4, 8), (3 * w // 4, 8), (w // 4, h - 9), (3 * w // 4, h - 9)):
        assert rgb(x, y) == card, f"({x}, {y}) is not the card"
    for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):  # rounded like the others
        assert image.pixelColor(x, y).alpha() == 0
    # Cropped to the marker: from the top of its tag to the bottom of its frame, plus the page's margin and the card's.
    box = script.box_at((SCREEN[0] / 2, SCREEN[1] / 2))
    marker_h = box.y + box.h - script.extent(script.paint_overlay(pin=box))[0]
    assert h / 2 <= (marker_h + 60) * script.marker_png_scale(box) + 48


def test_figures_follow_the_code(tmp_path):
    """Change the product in a copy of the repository and draw again: the tag
    text, the marker colour and the shape of the box must all follow."""
    pytest.importorskip("PySide6.QtSvg")
    for part in ("src", "scripts"):
        shutil.copytree(ROOT / part, tmp_path / part, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "pyproject.toml", tmp_path)

    cfg = tmp_path / "src" / "gazebox" / "config.py"
    text = cfg.read_text(encoding="utf-8")
    text, n_tag = re.subn(r"(?m)^MARKER_TAG = .*$", 'MARKER_TAG = "gazebox: that"', text)
    text, n_rgb = re.subn(r"(?m)^MARKER_RGB = .*$", "MARKER_RGB = (0, 170, 255)", text)
    assert n_tag == n_rgb == 1
    cfg.write_text(text, encoding="utf-8")
    # A box a third taller than it is wide, whatever size the product would have picked.
    with (tmp_path / "src" / "gazebox" / "selection.py").open("a", encoding="utf-8") as f:
        f.write(
            "\n\n_square_box_around = box_around\n\n\n"
            "def box_around(center, size, screen_w, screen_h):\n"
            "    r = _square_box_around(center, size, screen_w, screen_h)\n"
            "    return Rect(r.x, r.y, 300, 400)\n"
        )

    out = tmp_path / "out"
    result = run_script("--out", str(out), script=tmp_path / "scripts" / "make_readme_assets.py")
    assert result.returncode == 0, result.stderr

    hero = ET.fromstring((out / "hero.svg").read_text(encoding="utf-8"))
    assert "gazebox: that" in [node.text for node in hero.iter(SVG + "text")]
    frames = [r for r in hero.iter(SVG + "rect") if r.get("stroke") == "#00aaff" and r.get("fill") == "none"]
    assert [(r.get("width"), r.get("height")) for r in frames] == [("300", "400")]
    for name in SVGS:
        assert MARK not in (out / name).read_text(encoding="utf-8"), f"{name} kept the old colour"
    assert "300 × 400 px" in (out / "box-scale.svg").read_text(encoding="utf-8")
