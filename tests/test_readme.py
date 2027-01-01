"""The two READMEs: the same page in two languages, and true to the code.

README.md is English and README.zh-CN.md is Chinese. They have the same
sections, code blocks and figures. Every number, flag, setting and command
they name is compared here with the code it comes from, so that neither file
can drift from the program or from the other.
"""

from __future__ import annotations

import asyncio
import html
import importlib.util
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

from gazebox import calibration, cli, config, context, features, marker, selection, setup, skydive, trace

ROOT = Path(__file__).resolve().parents[1]
FILES = {"en": ROOT / "README.md", "zh": ROOT / "README.zh-CN.md"}
ASSETS = ROOT / "docs" / "assets"
PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
CI = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

# The sections, in order: the English heading and the Chinese one.
SECTIONS = [
    ("Quick start", "快速开始"),
    ("Use it with Skydive", "配合 Skydive"),
    ("Use it with Codex, ChatGPT and Claude Code", "配合 Codex、ChatGPT 和 Claude Code"),
    ("What a selection carries", "一次选择里有什么"),
    ("Why a box and not a cursor", "为什么是框，不是光标"),
    ("First run", "第一次运行"),
    ("How it works", "原理"),
    ("Options", "选项"),
    ("Privacy", "隐私"),
    ("Status and known limits", "现状和已知限制"),
    ("Troubleshooting", "常见问题"),
    ("Related projects", "相关项目"),
    ("Roadmap", "路线图"),
    ("Development", "开发"),
    ("Acknowledgements", "致谢"),
    ("License", "许可"),
]
QUICK_START_BY_LINE = 30
# The page has grown with what it has to say. These keep it from growing unnoticed: the English file's
# words as `words_only` leaves them, and the lines of either file.
MAX_WORDS = 2450
MAX_LINES = 266
# Years of the papers in the acknowledgements, and the day the claims about other products were checked.
CITED = {"1999", "2005", "2012"}
CHECKED_ON = "2026-12-31"


def read(lang: str) -> str:
    return FILES[lang].read_text(encoding="utf-8")


def fenced(text: str) -> list[tuple[str, str]]:
    """Every fenced code block, as (what follows the opening fence, its lines)."""
    return re.findall(r"(?ms)^```([^\n]*)\n(.*?)^```$", text)


def prose(text: str) -> str:
    """The text a reader sees as text: no code blocks, no HTML comments."""
    text = re.sub(r"(?ms)^```[^\n]*\n.*?^```$", "", text)
    return re.sub(r"(?s)<!--.*?-->", "", text)


def words_only(text: str) -> str:
    """`prose` without what is not read as running text: tags, link targets and code spans."""
    text = prose(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    return re.sub(r"`[^`\n]*`", " ", text)


def h2(text: str) -> list[str]:
    return re.findall(r"(?m)^## (.+)$", prose(text))


def sentences(text: str) -> list[str]:
    """Running text cut into sentences, table cells and list items."""
    flat = re.sub(r"<[^>]+>", " ", prose(text))
    # Chinese sentences follow one another without a space.
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|(?<=[。！？])|\n+|\s\|\s", flat) if part.strip()]


def images(text: str) -> list[dict]:
    """Every <img>, as its attributes."""
    return [dict(re.findall(r'([a-z]+)="([^"]*)"', tag)) for tag in re.findall(r"<img\b[^>]*>", text)]


def load_script():
    spec = importlib.util.spec_from_file_location("make_readme_assets", ROOT / "scripts" / "make_readme_assets.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclass looks the module up by name
    spec.loader.exec_module(module)
    return module


def options(parser) -> dict[str, set[str]]:
    """Command -> the flags it takes."""
    found = {}
    for action in parser._actions:
        for name, sub in (getattr(action, "choices", None) or {}).items():
            found[name] = {option for a in sub._actions for option in a.option_strings}
    return found


PARSER = cli.build_parser(config.Settings(), {})
COMMANDS = options(PARSER)
FLAGS = set().union(*COMMANDS.values())


# ---- the same page twice ---------------------------------------------------------


def test_both_files_have_the_same_sections_in_the_same_order():
    assert h2(read("en")) == [en for en, _ in SECTIONS]
    assert h2(read("zh")) == [zh for _, zh in SECTIONS]
    for lang in FILES:  # no other headings: the page is one level deep, and its title is the <h1> in the header
        assert re.findall(r"(?m)^#{1,6} ", prose(read(lang))) == ["## "] * len(SECTIONS)
        assert read(lang).count("<h1>gazebox</h1>") == 1


def test_both_files_have_identical_code_blocks():
    blocks = fenced(read("en"))
    assert blocks == fenced(read("zh"))
    assert len(blocks) >= 5 and [info for info, _ in blocks].count("mermaid") == 1
    for info, body in blocks:
        assert info in ("bash", "mermaid"), f"a code block is marked {info!r}"
        assert "#" not in body or info == "mermaid", "a comment in a code block would have to be in one language"


def test_both_files_show_the_same_figures_at_the_same_width():
    def figures(lang):
        return [(i.get("src"), i.get("width")) for i in images(read(lang)) if not i["src"].startswith("http")]

    assert figures("en") == figures("zh")
    drawn = [(src, width) for src, width in figures("en") if src.startswith("docs/assets/")]
    assert [src for src, _ in drawn] == [
        f"docs/assets/{name}" for name in ("logo.svg", "hero.svg", "marker.png", "box-scale.svg", "calibration.svg")
    ]
    # Each is shown at the width docs/assets/README.md says it is drawn for.
    described = dict(re.findall(r"(?m)^\| `([\w.-]+)` \| (\d+) px \|", (ASSETS / "README.md").read_text("utf-8")))
    for src, width in drawn:
        assert described[Path(src).name] == width, src
    # Besides the drawn figures there is one photograph of the real thing: a
    # screenshot the macOS CI run took, kept apart from the generated files.
    assert [src for src, _ in figures("en") if src not in dict(drawn)] == ["docs/screenshots/ci-macos26-marker.png"]


def test_both_files_link_to_the_same_places_outside():
    def outside(lang):
        return sorted(set(re.findall(r'https?://[^\s)"<>]+', read(lang))))

    assert outside("en") == outside("zh")


def test_each_file_offers_the_other_language_and_names_its_own_as_plain_text():
    assert '<p>English · <a href="README.zh-CN.md">简体中文</a></p>' in read("en")
    assert '<p><a href="README.md">English</a> · 简体中文</p>' in read("zh")


def test_both_files_quote_the_same_numbers():
    """A figure changed in one language and not in the other shows here."""
    assert Counter(numbers("en")) == Counter(numbers("zh"))


# ---- the page as a visitor meets it ----------------------------------------------


@pytest.mark.parametrize("lang", FILES)
def test_what_it_is_what_it_looks_like_and_how_to_run_it_come_first(lang):
    lines = read(lang).splitlines()
    first_heading = next(i for i, line in enumerate(lines, start=1) if line.startswith("## "))
    assert lines[first_heading - 1] == f"## {SECTIONS[0][lang == 'zh']}"
    assert first_heading <= QUICK_START_BY_LINE
    above = "\n".join(lines[: first_heading - 1])
    assert re.search(r"<p><b>.+</b></p>", above) and 'src="docs/assets/hero.svg"' in above
    # The first code block is how to install it, and the command that starts it follows at once.
    blocks = [body for _, body in fenced(read(lang))]
    assert "uv tool install" in blocks[1] and blocks[1].strip().splitlines()[-1] == "gazebox"


@pytest.mark.parametrize("lang", FILES)
def test_the_page_does_not_grow_unnoticed(lang):
    assert len(read(lang).splitlines()) <= MAX_LINES
    if lang == "en":
        words = [w for w in words_only(read(lang)).split() if re.search(r"[A-Za-z0-9]", w)]
        assert len(words) <= MAX_WORDS, f"{len(words)} words: cut something, or raise MAX_WORDS on purpose"


def test_header_sentence_is_the_project_description():
    description = re.search(r'(?m)^description\s*=\s*"(.*)"\s*$', PYPROJECT).group(1)
    header = re.search(r"<p><b>(.+?)</b></p>", read("en")).group(1)
    assert html.unescape(header) == description
    assert re.search(r"<p><b>(.+?)</b></p>", read("zh")).group(1).strip()


@pytest.mark.parametrize("lang", FILES)
def test_every_relative_link_and_image_exists(lang):
    text = read(lang)
    targets = re.findall(r"\]\(([^)\s]+)\)", prose(text)) + re.findall(r'(?:href|src)="([^"]+)"', text)
    assert len(targets) > 15
    headings = h2(text)
    anchors = {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}
    for target in targets:
        if re.match(r"https?://", target):
            continue
        if target.startswith("#"):
            assert target[1:] in anchors, f"{FILES[lang].name} links to {target}, and no heading has that anchor"
            continue
        path = ROOT / target.split("#", 1)[0]
        assert path.is_file(), f"{FILES[lang].name} points at {target}, which does not exist"
    # The tests badge is for the workflow that is in the repository.
    workflow = re.search(r"actions/workflows/([\w.-]+)", text).group(1)
    assert (ROOT / ".github" / "workflows" / workflow).is_file() and f"workflow/status/zsq4228/gazebox/{workflow}" in text


@pytest.mark.parametrize("lang", FILES)
def test_markup_is_what_github_keeps(lang):
    text = read(lang)
    assert "style=" not in text and "class=" not in text and "<script" not in text
    found = images(text)
    assert len(found) >= 8
    for image in found:
        assert image.get("alt", "").strip(), f"an image has no alt text: {image.get('src')}"
        assert "width" in image or image["src"].startswith("https://img.shields.io/"), image["src"]
    assert not re.search(r"!\[", text), "pictures are <img> tags here, so that each has a width and alt text"
    for tag in ("div", "p", "details", "summary", "sub", "kbd", "b", "a", "h1"):
        assert len(re.findall(rf"<{tag}\b", text)) == len(re.findall(rf"</{tag}>", text)), f"<{tag}> is not closed"
    # Markdown inside <details> only renders after a blank line.
    assert len(re.findall(r"</summary>\n\n", text)) == text.count("<summary>") > 0
    assert len(re.findall(r"(?m)^> \[!", text)) == 1, "one alert block, as GitHub advises"
    assert not re.search("[\U0001f000-\U0001faff\u2600-\u27bf\ufe0f]", text), "no emoji"


@pytest.mark.parametrize("lang", FILES)
def test_the_file_ends_at_the_licence_line(lang):
    last = read(lang).rstrip("\n").split("\n## ")[-1].splitlines()
    assert last[0] == SECTIONS[-1][lang == "zh"] and [line for line in last[1:] if line.strip()] == [last[-1]]
    licence = re.search(r'(?m)^license = "([^"]+)"$', PYPROJECT).group(1)
    assert licence in last[-1] and "(LICENSE)" in last[-1]
    assert f"badge/license-{licence}-" in read(lang)


@pytest.mark.parametrize("lang", FILES)
def test_figures_that_are_drawn_say_so(lang):
    text = read(lang)
    hero = next(i for i in images(text) if i["src"].endswith("hero.svg"))
    said = {"en": ("Illustration", "An illustration, not a screen recording"), "zh": ("示意图", "这是示意图，不是录屏")}[lang]
    assert hero["alt"].startswith(said[0]) and said[1] in text
    assert "<!-- demo:" in text and "docs/assets/demo.gif" in text  # where a real recording goes once there is one


# ---- numbers ---------------------------------------------------------------------


def numbers(lang: str) -> list[str]:
    """Every figure in the running text, as written. Percentages keep their sign."""
    return re.findall(r"(?<![\w.-])\d+(?:\.\d+)?%?(?![\w-]|\.\d)", words_only(read(lang)))


def ci_macos_versions() -> list[str]:
    return re.findall(r"macos-(\d+)", re.search(r"(?m)^\s+os: \[(.+)\]$", CI).group(1))


def box_figure_counts() -> tuple[int, int]:
    """How many marks box-scale.svg shows, and how many of them are dots inside the box."""
    svg = (ASSETS / "box-scale.svg").read_text(encoding="utf-8")
    marks = re.search(r'(?s)<g id="looks">(.*?)</g>', svg).group(1)
    total = marks.count("<circle")
    return total, total - marks.count('fill="none"')


def known_numbers() -> dict[str, object]:
    """Every figure the READMEs may quote, with where it comes from."""
    s = config.Settings()
    dots = len(calibration.CALIBRATION_POINTS)
    looks, held = box_figure_counts()
    script = load_script()
    python_needed = re.search(r'(?m)^requires-python = ">=([\d.]+)"$', PYPROJECT).group(1)
    known = {
        str(dots): "calibration.CALIBRATION_POINTS",
        str(dots - 1): "the dots a dot is tested against",
        f"{round(dots * (calibration.SETTLE_S + calibration.COLLECT_S), -1):.0f}": "seconds a calibration takes",
        f"{config.FACE_MODEL_BYTES / 1e6:.1f}": "config.FACE_MODEL_BYTES, in MB",
        f"{config.SKYDIVE_PIN_S:.0f}": "config.SKYDIVE_PIN_S",
        f"{context.OCR_DEADLINE_S:g}": "context.OCR_DEADLINE_S",
        f"{context.DEADLINE_S:g}": "context.DEADLINE_S",
        f"{s.box_coverage:.0%}": "Settings.box_coverage",
        f"{s.box_coverage:g}": "Settings.box_coverage",
        str(s.box_min): "Settings.box_min",
        f"{s.box_max_frac:g}": "Settings.box_max_frac",
        f"{s.settle_skip_s * 1000:.0f}": "Settings.settle_skip_s, in ms",
        f"{s.posture_widen:g}": "Settings.posture_widen",
        f"{marker.STROKE_PX:g}": "marker.STROKE_PX",
        f"{marker.TAG_PT:g}": "marker.TAG_PT",
        f"{s.marker_scale:g}": "Settings.marker_scale",
        "0": "--pin 0, which is no marker",
        str(selection.KEEP_SELECTIONS): "selection.KEEP_SELECTIONS",
        str(trace.KEEP_TRACES): "trace.KEEP_TRACES",
        str(looks): "the marks in box-scale.svg",
        str(held): "the marks inside the box in box-scale.svg",
        str(looks - held): "the marks outside it",
        str(setup.MIN_MACOS[0]): "setup.MIN_MACOS",
        python_needed: "requires-python",
        **{f"{d:g}": "the fovea, in degrees" for d in script.FOVEA_DEG},
        **{f"{d:g}": "webcam error, in degrees" for d in script.WEBCAM_ERROR_DEG},
        **{version: "the macOS runners in ci.yml" for version in ci_macos_versions()},
        **{year: "a paper in the acknowledgements" for year in CITED},
    }
    # The snap module needs nothing installed to be read for this.
    from gazebox import snap

    known[str(snap.MAX_CANDIDATES)] = "snap.MAX_CANDIDATES"
    return known


@pytest.mark.parametrize("lang", FILES)
def test_every_number_in_the_text_comes_from_the_code(lang):
    known = known_numbers()
    text = words_only(read(lang)).replace(CHECKED_ON, " ")
    quoted = re.findall(r"(?<![\w.-])\d+(?:\.\d+)?%?(?![\w-]|\.\d)", text)
    assert len(quoted) > 30
    unknown = sorted({n for n in quoted if n not in known})
    assert not unknown, f"{FILES[lang].name} quotes {unknown}: say in known_numbers() where each comes from"
    assert read(lang).count(CHECKED_ON) == 2  # what is said of Skydive, and of the related projects


def test_numbers_are_said_of_the_things_they_measure():
    """Each figure in its sentence, in both languages, built from the code's own value."""
    s = config.Settings()
    script = load_script()
    dots = len(calibration.CALIBRATION_POINTS)
    looks, held = box_figure_counts()
    assert looks == script.LOOKS
    box = script.example_estimator()
    assert (held, looks - held) == (
        sum(1 for dx, dy in script.example_looks() if abs(dx) <= box.box_wh[0] / 2 and abs(dy) <= box.box_wh[1] / 2),
        sum(1 for dx, dy in script.example_looks() if abs(dx) > box.box_wh[0] / 2 or abs(dy) > box.box_wh[1] / 2),
    )
    megabytes = f"{config.FACE_MODEL_BYTES / 1e6:.1f}"
    seconds = f"{round(dots * (calibration.SETTLE_S + calibration.COLLECT_S), -1):.0f}"
    pin = f"{config.SKYDIVE_PIN_S:.0f}"
    skip_ms = f"{s.settle_skip_s * 1000:.0f}"
    fovea = [f"{d:g}" for d in script.FOVEA_DEG]
    webcam = [f"{d:g}" for d in script.WEBCAM_ERROR_DEG]
    mac_a, mac_b = ci_macos_versions()
    from gazebox import app, mcp_server, snap

    assert round(1 / app.LOOK_S) == 2 and s.double_tap_s > 0 and s.recenter == "start"
    assert len(setup.REQUIRED_PERMISSIONS) == 3 and "accessibility" not in setup.REQUIRED_PERMISSIONS
    assert mcp_server.MAX_LIST == selection.KEEP_SELECTIONS
    said = [
        (f"a {megabytes} MB face model", f"一个 {megabytes} MB 的人脸模型"),
        (f"a calibration of about {seconds} seconds", f"大约 {seconds} 秒的校准"),
        ("three macOS permissions", "三项 macOS 权限"),
        (f"or {pin} seconds", f"满 {pin} 秒"),
        (f"{pin} while marking for Skydive", f"为 Skydive 做标记时是 {pin}"),
        ("four MCP tools", "四个 MCP 工具"),
        (f"up to {snap.MAX_CANDIDATES} candidates", f"最多 {snap.MAX_CANDIDATES} 个候选"),
        (f"runs beside it and gets {context.OCR_DEADLINE_S:g} seconds", f"同时进行，时限是 {context.OCR_DEADLINE_S:g} 秒"),
        (f"covers {fovea[0]} to {fovea[1]} degrees", f"只有 {fovea[0]} 到 {fovea[1]} 度"),
        (f"typically {webcam[0]} to {webcam[1]} degrees off", f"通常偏 {webcam[0]} 到 {webcam[1]} 度"),
        (
            f"{looks} places the real point could be for this estimate: {held} are inside the box and "
            f"{looks - held} are not",
            f"{looks} 个位置：{held} 个在框内，{looks - held} 个在框外",
        ),
        (f"the box holds what you look at about {s.box_coverage:.0%} of the time", f"让框有大约 {s.box_coverage:.0%} 的机会"),
        (
            f"Each side stays between {s.box_min} px and {s.box_max_frac:g} of the screen's height",
            f"每条边最短 {s.box_min} px，最长是屏幕高度的 {s.box_max_frac:g} 倍",
        ),
        (f"on screen {skip_ms} ms earlier", f"{skip_ms} 毫秒前屏幕上的那个框"),
        (f"{s.posture_widen:g} times larger", f"放大到 {s.posture_widen:g} 倍"),
        (f"The {dots} calibration dots", f"{dots} 个校准点"),
        (f"fitted on the other {dots - 1}", f"另外 {dots - 1} 个点"),
        (f"gets {context.DEADLINE_S:g} seconds", f"有 {context.DEADLINE_S:g} 秒的时限"),
        (f"a {marker.STROKE_PX:g} px line and a {marker.TAG_PT:g} pt tag", f"{marker.STROKE_PX:g} px 的线和 {marker.TAG_PT:g} pt 的标签"),
        (f"the last {selection.KEEP_SELECTIONS}", f"最近 {selection.KEEP_SELECTIONS} 条"),
        (f"the newest {trace.KEEP_TRACES}", f"最新 {trace.KEEP_TRACES} 条"),
        ("about twice a second", "大约每秒看两次"),
        (f"macOS {setup.MIN_MACOS[0]} or later", f"macOS {setup.MIN_MACOS[0]} 或更高版本"),
        (f"real macOS {mac_a} and macOS {mac_b}", f"真实的 macOS {mac_a} 和 macOS {mac_b}"),
    ]
    english, chinese = read("en"), read("zh")
    for en, zh in said:
        assert en in english, en
        assert zh in chinese, zh
    assert "Apple silicon" in english and "Apple silicon" in setup.REQUIRES and "Apple 芯片" in chinese
    # The flowchart is one block for both files. It runs from top to bottom: GitHub scales a chart to the width
    # of the page, and a chain this long laid out from left to right comes out too small to read.
    (chart,) = [body for info, body in fenced(english) if info == "mermaid"]
    assert chart.startswith("flowchart TD\n")
    for drawn in (
        f"{features.N_LANDMARKS} points",
        f"median of {s.settle_window_s:g} s",
        f"shown {skip_ms} ms earlier",
    ):
        assert drawn in chart, drawn


# ---- names -----------------------------------------------------------------------


@pytest.mark.parametrize("lang", FILES)
def test_every_flag_and_command_named_is_one_gazebox_has(lang):
    text = prose(read(lang))
    named = set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", text))
    assert len(named) >= 12
    assert named <= FLAGS, f"{FILES[lang].name} names {sorted(named - FLAGS)}, which gazebox does not have"
    for spans in re.findall(r"`gazebox ([a-z]+)((?: --[a-z-]+)*)", text):
        command, flags = spans[0], spans[1].split()
        assert command in COMMANDS, f"`gazebox {command}` is not a command"
        assert set(flags) <= COMMANDS[command], f"`gazebox {command}` does not take {flags}"
    # Flags given to `gazebox` alone are those of `gazebox run`.
    for flag in re.findall(r"`gazebox (--[a-z-]+)", text):
        assert flag in COMMANDS["run"], flag
    assert f"--marker-scale {config.MARKER_SCALES[0]:g}" not in text
    for value in re.findall(r"--marker-scale (\d+(?:\.\d+)?)", text):
        assert config.marker_scale_ok(float(value))
    for value in re.findall(r"--mode ([a-z]+)", text):
        assert value in config.MODES
    assert f"`{config.Settings().model}`" in text and "--model" in text
    assert "ANTHROPIC_API_KEY" in text and "ANTHROPIC_API_KEY" in (ROOT / "src/gazebox/setup.py").read_text("utf-8")


@pytest.mark.parametrize("lang", FILES)
def test_options_table_is_what_the_config_file_and_the_flags_are(lang):
    section = read(lang).split(f"## {SECTIONS[7][lang == 'zh']}\n", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"(?m)^\| `([a-z_]+)` \| `(--[a-z-]+)` \| (.+?) \| (.+?) \|$", section)
    assert len(rows) >= 8
    defaults = {name: value for name, value, _ in config.effective({})}
    on, off = ("on", "off") if lang == "en" else ("开", "关")
    for key, flag, _, built_in in rows:
        assert key in defaults, f"{key} is not a key of the config file"
        offered = cli.FLAGS[key].replace(" ", "").split("/")
        assert flag in offered, f"{flag} is not the flag for {key} ({cli.FLAGS[key]})"
        default = defaults[key]
        if isinstance(default, bool):
            assert built_in == (on if default else off), key
            # The flag shown is the one that changes the built-in value.
            assert flag.startswith("--no-") == default, f"{flag} would change nothing for {key}"
        else:
            assert f"{default:g}" in built_in if isinstance(default, float) else str(default) in built_in, key
    assert "`gazebox config --edit`" in section and "`gazebox run --help`" in section
    assert f"`~/.gazebox/{config.config_path().name}`" in section
    for value in config.MODES:
        assert f"`{value}`" in section


@pytest.mark.parametrize("lang", FILES)
def test_the_tools_named_are_the_ones_the_server_has(lang):
    pytest.importorskip("mcp")
    from gazebox.mcp_server import build_server

    tools = [tool.name for tool in asyncio.run(build_server().list_tools())]
    text = read(lang)
    assert re.findall(r"(?m)^\| `(\w+_gaze_\w+)` \|", text) == tools
    assert set(re.findall(r"`(\w+_gaze_\w+)`", text)) == set(tools)


@pytest.mark.parametrize("lang", FILES)
def test_names_and_paths_are_the_ones_in_the_code(lang):
    text = read(lang)
    script = load_script()
    assert f"`{config.MARKER_TAG}`" in text
    assert f"`{config.marker_tag(script.CONTROL_NAME)}`" in text and config.marker_tag(script.CONTROL_NAME) != config.MARKER_TAG
    assert config.MARKER_COLOR_NAME in read("en") and "洋红色" in read("zh")
    for folder in (config.selections_dir(), config.traces_dir(), config.recordings_dir()):
        assert f"`~/.gazebox/{folder.name}`" in text
    # Where Skydive's instructions go, as `gazebox skydive` prints it.
    where = "Settings > Integrations > Skydive > Custom instructions"
    assert where in text and where in skydive.WHERE
    # The permissions, under the names gazebox itself calls them by.
    assert set(setup.PERMISSION_TITLES.values()) == {"Camera", "Input Monitoring", "Screen Recording", "Accessibility"}
    for permission in setup.PERMISSION_TITLES.values():
        assert f"| {permission} |" in read("en"), permission
    # Where the one to switch on by hand is, as the doctor gives the path.
    assert setup.permissions.settings_path("screen_recording") in read("en")
    for permission in ("摄像头", "输入监控", "屏幕录制", "辅助功能"):
        assert permission in read("zh")
    if lang == "en":
        assert text.count(skydive.SPOKEN_FALLBACK) == 1  # in the section about Skydive
    # Accessibility is optional, so the page has to say where it is switched on: the first run never asks.
    assert setup.permissions.settings_path("accessibility") in read("en")
    assert "系统设置 > 隐私与安全性 > 辅助功能" in read("zh")
    # Screen Recording has another name on its page of System Settings, and in Chinese another one again.
    assert "系统设置 > 隐私与安全性 > 录屏与系统录音" in read("zh")


@pytest.mark.parametrize("lang", FILES)
def test_the_install_line_is_one_that_works_for_this_project(lang):
    text = read(lang)
    (line,) = [l for _, body in fenced(text) for l in body.splitlines() if l.startswith("uv tool install")]
    python, extra, url = re.fullmatch(r'uv tool install --python ([\d.]+) "gazebox\[(\w+)\] @ (\S+)"', line).groups()
    homepage = re.search(r'(?m)^Homepage = "([^"]+)"$', PYPROJECT).group(1)
    assert url == f"{homepage}/archive/refs/heads/main.zip"
    assert re.search(rf"(?m)^{extra} = \[", PYPROJECT), f"pyproject.toml has no extra called {extra}"
    needed = re.search(r'(?m)^requires-python = ">=([\d.]+)"$', PYPROJECT).group(1)
    assert tuple(map(int, python.split("."))) >= tuple(map(int, needed.split(".")))
    assert f'python-version: "{python}"' in CI and f"uv tool install --python {python}" in CI  # the install CI makes
    assert f"badge/python-{needed}%2B-" in text
    # The plugin's setup skill gives an agent the same line.
    skill = (ROOT / "plugins/gazebox/skills/gazebox-setup/SKILL.md").read_text(encoding="utf-8")
    assert line in skill
    # Working on gazebox itself is a clone and an editable install, as CONTRIBUTING.md has it.
    assert 'pip install -e ".[dev]"' in fenced(text)[-1][1]


# ---- what is said about Skydive and about the Mac ---------------------------------

# A sentence that has Skydive in it together with one of these is about what
# Skydive can load or call. Every such sentence has to be a denial or a
# condition.
MACHINERY = {"en": r"plugin|\bMCP\b|\btools\b|\b(?:the|this|its) tool\b|_gaze_", "zh": r"插件|MCP|工具|_gaze_"}
DENIAL = {"en": r"\b(no|not|never|nothing|cannot|if)\b", "zh": r"不|没有|如果"}
# Ways of saying that Skydive has the plugin, whatever else the sentence says.
CLAIMS = {
    "en": [
        r"plugin for Skydive",
        r"Skydive(?:'s)? plugin",
        r"MCP (?:server )?for Skydive",
        r"Skydive (?:can |will |then |also )*(?:calls?|fetch(?:es)?|loads?|uses?|runs?|reads?) (?:the|this|a|its|your) (?:plugin|tool|MCP|selection)",
        r"(?:install|add)\w* [^.]*(?:plugin|MCP)[^.]* (?:in|into|to) Skydive\b",
        r"through (?:the plugin|MCP)[^.]* to Skydive",
    ],
    "zh": [
        r"Skydive\s*的?插件",
        r"(?:给|为)\s*Skydive\s*(?:用的|做的|写的)?\s*(?:插件|MCP)",
        r"Skydive\s*(?:会|可以|能|就)\s*(?:调用|加载|读取)",
        r"(?:装进|装到|安装到)\s*Skydive\b(?!\s*所在)",
    ],
}


@pytest.mark.parametrize("lang", FILES)
def test_nothing_says_or_implies_that_skydive_loads_or_calls_the_plugin(lang):
    text = read(lang)
    about = [s for s in sentences(text) if "Skydive" in s and re.search(MACHINERY[lang], s)]
    assert len(about) >= 2
    for sentence in about:
        assert re.search(DENIAL[lang], sentence), f"{FILES[lang].name}: {sentence!r}"
    flat = " ".join(re.sub(r"<[^>]+>", " ", prose(text)).split())
    for claim in CLAIMS[lang]:
        found = re.search(claim, flat)
        assert not found, f"{FILES[lang].name} says {found.group(0)!r}"
    # And the checks above do catch the sentences they are there for.
    wrong = {
        "en": [
            "Install the gazebox plugin into Skydive.",
            "gazebox is an MCP server for Skydive.",
            "Skydive calls the plugin and gets your selection.",
            "With the plugin, Skydive fetches the region through MCP tools.",
        ],
        "zh": ["gazebox 是 Skydive 的插件。", "装好以后 Skydive 会调用这些 MCP 工具。", "这是给 Skydive 用的 MCP 服务器。"],
    }[lang]
    for sentence in wrong:
        claimed = any(re.search(claim, sentence) for claim in CLAIMS[lang])
        undenied = "Skydive" in sentence and re.search(MACHINERY[lang], sentence) and not re.search(DENIAL[lang], sentence)
        assert claimed or undenied, sentence


def test_both_files_say_plainly_what_skydive_does_not_do_and_when_that_was_checked():
    said = {
        "en": ("Skydive loads no plugins and no MCP servers", "Skydive never calls it", f"on {CHECKED_ON}"),
        "zh": ("Skydive 不加载插件，也不接 MCP 服务器", "Skydive 从不调用它", f"在 {CHECKED_ON}"),
    }
    for lang, phrases in said.items():
        flat = " ".join(read(lang).split())
        for phrase in phrases:
            assert phrase in flat, phrase
    # The statement is the page's one alert, under the heading about Skydive.
    for lang, index in (("en", 0), ("zh", 1)):
        section = read(lang).split(f"## {SECTIONS[1][index]}\n", 1)[1].split("\n## ", 1)[0]
        assert re.search(r"(?m)^> \[!NOTE\]\n> .*Skydive", section)


def test_what_is_tested_on_a_mac_is_said_once_and_no_more_is_claimed():
    english, chinese = read("en"), read("zh")
    assert english.count("in CI") == 1 and chinese.count("CI 里") == 1
    # What has not been tried is said where the feature is described, and what is tested by hand says by whom.
    for text, heading, untried, by_hand in (
        (english, SECTIONS[1][0], "has not been tried with Skydive yet", "has not yet done so for this version"),
        (chinese, SECTIONS[1][1], "还没有和 Skydive 一起试过", "这个版本还没有测过"),
    ):
        assert untried in text.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
        assert text.count(untried) == 1 and text.count(by_hand) == 1
    for claim in (r"tested with Skydive", r"works with Skydive\b", r"verified (?:with|on) Skydive", r"Skydive (?:reads|follows) the marker"):
        assert not re.search(claim, english), claim
    # What CI is said to cover is what its macOS smoke tests are.
    smoke = {path.name for path in (ROOT / "tests" / "macos").glob("test_*_smoke.py")}
    assert smoke == {"test_context_smoke.py", "test_first_run_smoke.py", "test_platform_smoke.py", "test_selection_smoke.py"}
    assert "GAZEBOX_MAC_GUI" in CI and "tests/macos" in CI
