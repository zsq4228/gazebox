"""The README figures: well-formed, self-contained, and true to the code they are drawn from.

The checks on the files in docs/assets need nothing but the standard library.
The checks that run scripts/make_readme_assets.py need Qt, because the script
learns how the marker looks by watching the real overlay paint.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from gazebox import calibration, config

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
MARK = "#%02x%02x%02x" % tuple(config.MARKER_RGB)
SCREEN = (1440, 900)  # the reference screen the figures are drawn for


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
    assert width == 1440 and height % 2 == 0  # 720 logical pixels at 2x


def test_marker_colour_and_tag_come_from_config():
    for name in ("logo.svg", "hero.svg", "box-scale.svg"):
        assert MARK in read(name), f"{name} does not use the marker colour"
    texts = [node.text for node in tree("hero.svg").iter(SVG + "text")]
    assert config.MARKER_TAG in texts
    # The tag is the only place the name appears in the drawing, so a stale copy would show here.
    assert [t for t in texts if t and "gazebox" in t] == [config.MARKER_TAG]


def test_hero_shows_the_marker_at_its_true_size_on_the_screen():
    root = tree("hero.svg")
    frames = [r for r in root.iter(SVG + "rect") if r.get("stroke") == MARK and r.get("fill") == "none"]
    assert len(frames) == 1
    w, h = float(frames[0].get("width")), float(frames[0].get("height"))
    # No bigger than the box can be, no smaller than it can be: not a tight box around one button.
    s = config.Settings()
    assert s.box_min <= w <= SCREEN[0] and s.box_min <= h <= SCREEN[1]
    # The overlay layers sit inside one group that scales the whole reference screen, sketch included.
    scaled = [g for g in root.iter(SVG + "g") if "scale(" in (g.get("transform") or "")]
    assert len(scaled) == 1 and frames[0] in list(scaled[0].iter())


def test_hero_rests_on_the_marked_state():
    """Without animation (reduced motion, or a renderer that ignores CSS) the
    picture must be the finished selection: marker and spoken phrase visible,
    live box and pressed key hidden."""
    root = tree("hero.svg")
    by_class = {g.get("class"): g for g in root.iter(SVG + "g") if g.get("class")}
    assert set(by_class) == {"key-down", "box", "box-move", "mark", "say", "agent"}
    for hidden in ("key-down", "box"):
        assert by_class[hidden].get("opacity") == "0"
    for shown in ("mark", "say", "agent"):
        assert by_class[shown].get("opacity") is None
    assert by_class["box-move"].get("transform") is None  # the box rests where the marker is


def test_hero_animation_is_css_only_and_respects_reduced_motion():
    root = tree("hero.svg")
    assert not list(root.iter(SVG + "animate")) and not list(root.iter(SVG + "animateTransform"))
    css = root.find(SVG + "style").text
    opening = "@media (prefers-reduced-motion: no-preference){"
    assert css.strip().startswith(opening) and css.count("@media") == 1
    assert css.strip().endswith("}")

    animated = dict(re.findall(r"\.([\w-]+)\{animation:([\w-]+) 9s linear infinite\}", css))
    assert set(animated) == {"key-down", "box", "box-move", "mark", "say", "agent"}
    frames = dict(re.findall(r"@keyframes ([\w-]+)\{((?:[^{}]*\{[^{}]*\})+)\}", css))
    assert set(frames) == set(animated.values())
    for name, body in frames.items():
        stops = [float(p) for p in re.findall(r"([\d.]+)%\{", body)]
        assert stops[0] == 0 and stops[-1] == 100 and stops == sorted(stops), name
        if name != "box-move":  # every layer is invisible where the loop wraps, so the wrap cannot be seen
            values = re.findall(r"opacity:([\d.]+)", body)
            assert values[0] == "0" and values[-1] == "0", name


def test_calibration_figure_has_every_dot_where_the_code_puts_it():
    root = tree("calibration.svg")
    scale = float(root.get("viewBox").split()[2]) / SCREEN[0]
    targets = calibration.CalibrationSession(*SCREEN).targets
    drawn = [(float(c.get("cx")), float(c.get("cy"))) for c in root.iter(SVG + "circle")]
    assert len(drawn) == len(targets) > 0
    for (cx, cy), (_, x, y) in zip(drawn, targets):
        assert cx == pytest.approx(x * scale, abs=0.01) and cy == pytest.approx(y * scale, abs=0.01)
    numbers = [node.text for node in root.iter(SVG + "text")]
    assert numbers == [str(i) for i in range(1, len(targets) + 1)]


# ---- the script that writes them ------------------------------------------


def load_script():
    spec = importlib.util.spec_from_file_location("make_readme_assets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclass looks the module up by name
    spec.loader.exec_module(module)
    return module


def test_hero_storyboard_state_by_state():
    """The animation, read off the same keys the CSS is written from: clean
    screen, key down, box appears and settles, key up, marker, phrase, agent."""
    script = load_script()
    start, midway = (-480.0, -160.0), (-230.0, -75.0)
    tracks = script.hero_tracks([start, midway])

    def at(t):
        return {name: script.track_value(track, t) for name, track in tracks.items()}

    def visible(state):
        return {name for name, v in state.items() if name != "box-move" and v == 1.0}

    def hidden(state):
        return {name for name, v in state.items() if name != "box-move" and v == 0.0}

    everything = set(tracks) - {"box-move"}
    assert hidden(at(0.0)) == hidden(at(0.5)) == everything  # a clean screen to begin with
    assert visible(at(0.8)) == {"key-down"}  # the key goes down before any box shows
    assert visible(at(1.2)) == {"key-down", "box"} and at(1.2)["box-move"] == start
    assert at(1.9)["box-move"] == midway  # one step on
    settled = at(2.6)
    assert visible(settled) == {"key-down", "box"} and settled["box-move"] == (0.0, 0.0)
    assert hidden(at(3.15)) == everything  # key up: the box is gone while the region is captured
    assert visible(at(3.6)) == {"mark"}  # the marker, where the box was
    assert visible(at(4.8)) == {"mark", "say"}  # the phrase only once the marker is up
    spoken = at(6.0)
    assert visible(spoken) == {"mark", "say", "agent"} and spoken["box-move"] == (0.0, 0.0)
    assert hidden(at(8.9)) == hidden(at(script.LOOP_S)) == everything  # clean again where the loop wraps

    # The still picture is the marked state.
    assert {name: script.track_value(track, None) for name, track in tracks.items()} == spoken
    for track in tracks.values():
        times = [t for t, _ in track["keys"]]
        assert times[0] == 0.0 and times[-1] == script.LOOP_S and times == sorted(times)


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
    assert run_script("--check").returncode == 0


def test_check_mode_notices_a_stale_figure(generated, tmp_path):
    out = tmp_path / "assets"
    shutil.copytree(generated[0], out)
    (out / "logo.svg").write_text(read("logo.svg").replace(MARK, "#000000"), encoding="utf-8")
    result = run_script("--check", "--out", str(out))
    assert result.returncode == 1 and "logo.svg" in result.stdout and "hero.svg" not in result.stdout


def test_generated_rasters_fit_their_budgets(generated):
    out = generated[0]
    assert png_size(out / "social-preview.png") == (1280, 640)
    assert png_size(out / "marker.png")[0] == 1440
    for name in ("marker.png", "social-preview.png"):
        assert (out / name).stat().st_size <= BUDGET[name]


def test_marker_png_is_the_real_overlay_on_both_backgrounds(generated):
    from PySide6.QtGui import QImage

    image = QImage(str(generated[0] / "marker.png"))
    w, h = image.width(), image.height()
    rgb = tuple(config.MARKER_RGB)

    def marked(x: int) -> int:
        """Rows in column x painted in the exact marker colour."""
        return sum(
            (image.pixelColor(x, y).red(), image.pixelColor(x, y).green(), image.pixelColor(x, y).blue()) == rgb
            for y in range(h)
        )

    light, dark = image.pixelColor(4, h // 2), image.pixelColor(w - 5, h // 2)
    assert light.lightness() > 200 and dark.lightness() < 60
    # The frame's top and bottom edges cross both halves.
    assert marked(w // 2 - 100) >= 8 and marked(w // 2 + 100) >= 8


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
