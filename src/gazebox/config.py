"""Paths, runtime settings and the config file."""

from __future__ import annotations

import difflib
import json
import math
import os
import shlex
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
# The file at that URL. The "/1/" in the URL is its version, and it has not
# changed since May 2023, so a download of any other size or content is a
# broken one.
FACE_MODEL_BYTES = 3_758_596
FACE_MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
# Set this to a face_landmarker.task that is already on disk and nothing is downloaded.
FACE_MODEL_ENV = "GAZEBOX_FACE_MODEL"


# The marker left on a selection. Skydive's custom instructions (skydive.py)
# describe it with these same words, so change them together.
MARKER_TAG = "gazebox: this"
MARKER_RGB = (255, 0, 170)
MARKER_COLOR_NAME = "magenta"
# How long a marker stays for Skydive when nothing takes it away sooner: the
# next selection, a tap of the key, or the screen changing under it. Skydive
# often starts on a request while it is still being spoken, and a marker that
# was only up for a moment has been seen not to be picked up at all.
SKYDIVE_PIN_S = 60.0
# A control's name goes on the tag only when it is this short. A tag has to be
# read at a glance, and by a model that sees the screen scaled down.
TAG_NAME_CHARS = 32


def marker_tag(name: str | None = None) -> str:
    """What the marker's tag reads: MARKER_TAG, and the name of the control it frames when that is known and short.

    The first words are always the same, because Skydive's custom
    instructions tell it to look for them. A name that is too long is left
    out and not cut short: half a name can be another control's name.
    """
    name = " ".join(str(name).split()) if name else ""
    if not name or len(name) > TAG_NAME_CHARS or not name.isprintable():
        return MARKER_TAG
    return f"{MARKER_TAG} = {name}"


def home() -> Path:
    """Data directory. Override with GAZEBOX_HOME (the tests do)."""
    return Path(os.environ.get("GAZEBOX_HOME", Path.home() / ".gazebox"))


def calibration_path() -> Path:
    return home() / "calibration.json"


def selections_dir() -> Path:
    return home() / "selections"


def latest_path() -> Path:
    return home() / "latest.json"


def face_model_path() -> Path:
    return home() / "models" / "face_landmarker.task"


def config_path() -> Path:
    return home() / "config.toml"


def traces_dir() -> Path:
    return home() / "traces"


def recordings_dir() -> Path:
    return home() / "recordings"


def python_path_file() -> Path:
    """Where gazebox records which Python it runs under (see record_python)."""
    return home() / "python"


def pid_path() -> Path:
    """Where a running gazebox writes its process id, so that a second one can tell (see setup.py)."""
    return home() / "gazebox.pid"


def key_test_path() -> Path:
    """A file that is there while the first-run walk-through still has to try the hold key (see setup.py)."""
    return home() / "key-test-due"


def make_home() -> Path:
    """The data directory, made if it is not there yet.

    It is made for the user alone: it holds pictures of the screen, and the
    plugin's launcher runs the Python that a file in it names. A directory
    that is there already keeps the mode it has.
    """
    folder = home()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return folder


def child_cwd() -> str | None:
    """The folder to start a child `python -m gazebox` in: the data directory. None leaves it where this process is.

    `python -m` puts the folder it is started in first on the module path.
    A child started in someone's project would import that project's
    queue.py or platform.py in place of the standard library's, and run it
    with the permissions of the terminal. The data directory holds no Python.

    The child stays where this process is when that folder is how gazebox
    is found at all: it is the folder the gazebox package lies in, or
    PYTHONPATH names a folder relative to it. Nor is the child moved when
    the data directory cannot be made.
    """
    try:
        here = Path.cwd().resolve()
        if Path(__file__).resolve().parents[1] == here:
            return None
        listed = os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if any(entry and not os.path.isabs(entry) for entry in listed):
            return None
        return str(make_home())
    except OSError:
        return None


def child_env() -> dict[str, str]:
    """The environment for a child started in child_cwd(): this process's, with gazebox's own paths in full.

    GAZEBOX_HOME and GAZEBOX_FACE_MODEL may name a place from the folder
    gazebox was started in, as in `GAZEBOX_FACE_MODEL=face_landmarker.task
    gazebox` after a download into that folder. A child that starts in
    another folder would look from there, and find neither the model nor
    the calibration it is to replace. Each is written out the way this
    process reads it: home() for the one, tracker.ensure_face_model, which
    takes a leading ~ for the user's home, for the other.
    """
    env = dict(os.environ)
    try:
        if "GAZEBOX_HOME" in env:
            env["GAZEBOX_HOME"] = str(home().absolute())
        if env.get(FACE_MODEL_ENV):
            env[FACE_MODEL_ENV] = str(Path(env[FACE_MODEL_ENV]).expanduser().absolute())
    except (OSError, RuntimeError):
        pass  # no folder to count from, or a ~name nobody has: the child gets what was typed
    return env


def record_python() -> None:
    """Remember this interpreter so the Codex plugin's launcher can find gazebox.

    Apps started from the Dock don't see your shell's PATH or virtualenv, so the
    plugin can't just run `gazebox`. It reads this file instead.
    """
    try:
        make_home()
        path = python_path_file()
        if not path.exists() or path.read_text().strip() != sys.executable:
            path.write_text(sys.executable + "\n")
            path.chmod(0o600)  # the launcher runs what this names, so nobody else writes it
    except OSError:
        pass


@dataclass
class Settings:
    camera_index: int = 0
    # The key to hold: a pynput key name (alt_r is right Option on a Mac
    # keyboard), a plainer name such as right_option, or a single character.
    # hotkey.resolve_key lists them.
    hotkey: str = "alt_r"
    # What listens for that key.
    #   "pynput"  The pynput listener, on a thread of its own.
    #   "quartz"  gazebox's own event tap on the main run loop (hotkey_quartz.py).
    #             It tells right Option from left on release as well, and says
    #             so when macOS refuses it. It reads the right-side modifiers
    #             and f1 to f20 only.
    #   "auto"    pynput, and the event tap when pynput does not start.
    hotkey_backend: str = "pynput"
    # A press shorter than this is a tap, not a selection.
    min_hold_s: float = 0.18
    # A hold longer than this is dropped. If a key-up gets lost, the box must not
    # follow the eyes for ever. 0 means no limit (--max-hold 0).
    max_hold_s: float = 15.0
    # Another key pressed during a hold drops the hold: right Option plus a letter
    # types an accented character, and that is typing, not a selection.
    chord_cancel: bool = True
    # With --snap the first candidate is taken at once. The others stay on screen,
    # one tap away, until this long after the last tap.
    review_timeout_s: float = 2.0
    # The box is sized to contain the point being looked at this often, from the
    # error that calibration measured on each axis (2.24 x the RMS error either
    # side of the centre for 0.95). A smaller figure gives a tighter box that
    # misses more often.
    box_coverage: float = 0.95
    # Each side is at least box_min px and at most box_max_frac of the screen
    # height (--box-max-frac). A box at that cap covers less than box_coverage,
    # and `gazebox run` says so when it starts.
    box_min: int = 160
    box_max_frac: float = 0.6
    # Side of the (square) box when the calibration file holds no error at all.
    box_default: int = 360
    # The box only moves once gaze leaves a dead zone of this fraction of its
    # shorter side. This keeps the eyes from chasing the box.
    sticky_ratio: float = 0.25
    # For a steady box the dead zone is also at least this many times the jitter
    # that calibration measured (and at most 0.4 of that side). With less, a
    # jittery gaze makes the box hop while the eyes are still. 0 turns it off.
    sticky_jitter: float = 2.0
    # How the box moves once gaze has left the dead zone, and what a release captures.
    #   "steady"  The box jumps to where the gaze has settled, about 0.2 s after
    #             the eyes land. A release captures the box that was on screen.
    #   "drag"    The box is pulled along by its edge at once and trails the
    #             gaze. A release captures the median gaze inside the hold,
    #             which is a little ahead of that box.
    box_follow: str = "steady"
    # A steady box sits on the median gaze over this window. A release captures
    # the box that was on screen settle_skip_s earlier, because the eyes often
    # move away just as the key comes up. For a dragged box the same window,
    # ending settle_skip_s before the release, gives the capture.
    settle_window_s: float = 0.35
    settle_skip_s: float = 0.08
    # Gaze from the first moments of a hold is not used: people press before
    # their eyes have landed (about 80 ms), and the camera is about two frames behind.
    settle_lead_s: float = 0.14
    # Re-centre: one look at a dot in the middle of the screen measures how far
    # the gaze estimate is off today (people sit differently every time), and
    # that offset is added to every prediction until gazebox quits.
    #   "start"  Show the dot when `gazebox run` starts. It waits for a tap of
    #            the key, which says the user is looking at it, and goes away
    #            by itself when none comes.
    #   "off"    Do not. A double tap of the key still re-centres.
    recenter: str = "start"
    # Two taps of the key this close together (key-down to key-down), with
    # nothing on screen, ask for a re-centre. 0 turns the double tap off
    # (--double-tap 0); the dot at start-up does not depend on it.
    double_tap_s: float = 0.45
    # The user has moved when their head stays further than this from where it
    # was at calibration (or at the last re-centre) for a few seconds. The unit
    # is the model's head scale; see posture.py. The box is then made
    # posture_widen times larger, within its cap, and the next hold says so.
    # 1.0 is where the simulated error has grown by about 100 px, which takes
    # about 3 cm sideways or a turn of 3 to 4 degrees. It is provisional: the
    # simulated head sways far less than a person does, and the right figure
    # has to come from traces recorded with a real camera. 0 turns it off.
    # The same measure, at half this distance, decides whether one look at the
    # re-centre dot is enough for a large correction (the head has moved, so
    # there is a reason for one) or the dot asks for a second look. Turned
    # off, any steady look within reach is taken.
    posture_threshold: float = 1.0
    posture_widen: float = 1.5
    # Ask Claude to pick the most likely target inside the box.
    snap: bool = False
    model: str = "claude-opus-5-5"
    effort: str = "low"
    show_gaze: bool = False
    # Move the system pointer to each finished selection (MAGIC pointing), so any
    # tool that treats the pointer as "here" gets it. Never while selections
    # are being marked for Skydive, which takes a moving pointer for the user
    # taking over.
    warp: bool = False
    # Whether selections are marked for Skydive, OpenAI's agent that watches
    # the screen: a marker stays on each one, so that "this" has something to
    # mean, and the pointer is left alone.
    #   "auto"     While the Skydive app is running.
    #   "skydive"  Always.
    #   "plain"    Never.
    mode: str = "auto"
    # Keep a marker on each finished selection for this many seconds, for any
    # agent that watches the screen. 0 is no marker. None leaves it to the
    # mode: SKYDIVE_PIN_S while selections are marked for Skydive, and no
    # marker otherwise.
    pin_s: float | None = None
    # The marker's line and tag are this many times the size marker.py works
    # out for the screen. Below 1 they are less in the way, and less sure to
    # be read by a model that sees the screen scaled down.
    marker_scale: float = 1.0
    # Take the marker away when what it frames has been replaced (a scroll, a
    # page change, a dialog that closed), so that it never points at the
    # wrong thing. Off, it stays until its time is up.
    marker_follows_content: bool = True
    # Write a small file about every selection to traces_dir(): gaze points,
    # head position and turn, key timing and the box, no pixels (see trace.py).
    trace: bool = False
    # Show an item in the menu bar (pause, re-centre, recalibrate, Skydive
    # mode, quit) and run without a Dock icon, as menu bar apps do. Off, there
    # is neither: gazebox is a program in a terminal with an icon in the Dock.
    menu_bar: bool = True
    # Keep more than the crop with each selection: a picture of the whole
    # screen at that moment, and what can be read at the spot in words (the
    # app and window, the page or file, the control, the text in the box; see
    # context.py). Both hold more of the screen than the crop does, so one
    # switch turns both off.
    context: bool = True
    # When it is clear which control the user looked at, the selection becomes
    # that control: its frame, its name, a crop of it. Off, the selection
    # stays the box and the control is only named in the record.
    snap_elements: bool = True


# ---- the config file --------------------------------------------------------------
#
# config.toml holds the settings a user wants on every run, so that `gazebox`
# alone starts the way they set it up. The order is: the defaults above, then
# the file, then flags on the command line (cli.py builds its flag defaults
# from what is loaded here).

MODES = ("auto", "skydive", "plain")
HOTKEY_BACKENDS = ("pynput", "quartz", "auto")
EFFORTS = ("low", "medium", "high")
RECENTER_MODES = ("start", "off")
BOX_FOLLOW_MODES = ("steady", "drag")


def install_command(package: str, has_pip: bool | None = None) -> str:
    """The line to paste into a terminal to install `package` into the Python gazebox is running in.

    It names that Python: the `pip` a shell finds may belong to another
    one. And it names the package, not an extra of gazebox, which pip only
    knows where gazebox was installed after the extra existed. An
    environment made by uv has no pip, and `has_pip` says whether this one
    has (left out: it is looked for).
    """
    python = shlex.quote(sys.executable or "python3")
    if has_pip is None:
        try:
            import importlib.util

            has_pip = importlib.util.find_spec("pip") is not None
        except Exception:
            has_pip = True
    if has_pip:
        return f"{python} -m pip install {package}"
    return f"uv pip install --python {python} {package}"


class ConfigError(ValueError):
    """The config file cannot be used. The message names the file and every key that is wrong."""


def default_pin_s(skydive: bool) -> float:
    """How long the marker stays when nobody said: Skydive needs one to see, plain use has none."""
    return SKYDIVE_PIN_S if skydive else 0.0


def pin_seconds(settings: Settings, skydive: bool) -> float:
    """How long a marker stays on a selection, given whether selections are being marked for Skydive now. 0: none."""
    return default_pin_s(skydive) if settings.pin_s is None else settings.pin_s


def _is_number(value) -> bool:
    # TOML's true and false arrive as bool, which Python counts as an int, and
    # TOML also has inf and nan.
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _flag(value):
    if isinstance(value, bool):
        return value
    raise ValueError("true or false")


def _text(what: str) -> Callable:
    def check(value):
        if isinstance(value, str) and value.strip():
            return value
        raise ValueError(what)

    return check


def _choice(choices: tuple[str, ...]) -> Callable:
    def check(value):
        if isinstance(value, str) and value in choices:
            return value
        raise ValueError(" or ".join(f'"{c}"' for c in choices))

    return check


def _camera(value):
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    raise ValueError("a camera number (0 is the first camera)")


def _seconds(value):
    if _is_number(value) and value >= 0:
        return float(value)
    raise ValueError("a number of seconds, 0 or more")


def _amount(value):
    if _is_number(value) and value >= 0:
        return float(value)
    raise ValueError("a number, 0 or more")


# A hold begins after Settings.min_hold_s, so a limit below this would drop every hold as it began.
MIN_MAX_HOLD_S = 1.0


def max_hold_ok(value) -> bool:
    return _is_number(value) and (value == 0 or value >= MIN_MAX_HOLD_S)


def _max_hold(value):
    if max_hold_ok(value):
        return float(value)
    raise ValueError(f"0, for no limit, or a number of seconds, {MIN_MAX_HOLD_S:g} or more")


def _share(value):
    if _is_number(value) and 0.0 < value < 1.0:
        return float(value)
    raise ValueError("a share between 0 and 1, such as 0.95")


MARKER_SCALES = (0.25, 4.0)


def marker_scale_ok(value) -> bool:
    return _is_number(value) and MARKER_SCALES[0] <= value <= MARKER_SCALES[1]


def _marker_scale(value):
    if marker_scale_ok(value):
        return float(value)
    raise ValueError(f"a number from {MARKER_SCALES[0]:g} to {MARKER_SCALES[1]:g}, such as 1.5")


@dataclass(frozen=True)
class ConfigKey:
    name: str  # as it is written in config.toml
    field: str  # the Settings field it sets
    check: Callable  # returns the value to use, or raises ValueError("what it must be")
    doc: str  # the comment above it in the template
    example: object = None  # shown in the template when the built-in value would mislead


CONFIG_KEYS = (
    ConfigKey(
        "hotkey",
        "hotkey",
        _text('the name of a key in quotes, such as "right_option"'),
        "The key to hold while you look. alt_r is right Option, and right_option\n"
        "means the same. Others: right_command, right_control, right_shift, f13 to\n"
        "f19, or one character.",
    ),
    ConfigKey(
        "hotkey_backend",
        "hotkey_backend",
        _choice(HOTKEY_BACKENDS),
        'What listens for that key. "pynput" is the pynput library\'s listener,\n'
        'which reads any key. "quartz" is gazebox\'s own: it tells right Option\n'
        "from left when both are held, and reads the right-side modifier keys and\n"
        'f1 to f20 only. "auto" uses pynput, and gazebox\'s own when pynput does\n'
        "not start.",
    ),
    ConfigKey("camera", "camera_index", _camera, "Which camera to use, as a number. 0 is the first one."),
    ConfigKey(
        "mode",
        "mode",
        _choice(MODES),
        "Whether selections are marked for OpenAI Skydive, which watches the\n"
        "screen: each one keeps a marker that Skydive can see, and the pointer is\n"
        'left where it is. "auto" does that while the Skydive app is running,\n'
        '"skydive" always, "plain" never.',
    ),
    ConfigKey(
        "pin_seconds",
        "pin_s",
        _seconds,
        "How long the marker stays on a selection at most, in seconds, for any\n"
        "agent that watches the screen. 0 means no marker. Leave this out to get\n"
        f"{SKYDIVE_PIN_S:.0f} while selections are marked for Skydive, and no marker otherwise.",
        example=SKYDIVE_PIN_S,
    ),
    ConfigKey(
        "marker_scale",
        "marker_scale",
        _marker_scale,
        "The size of the marker's frame line and tag: 1 is a 6 px line and a\n"
        "20 pt tag on a laptop screen, about the smallest a screen agent has been\n"
        "seen to read. A lower figure is less in the way and less sure to be read.",
    ),
    ConfigKey(
        "marker_follows_content",
        "marker_follows_content",
        _flag,
        "Take the marker away when what it frames has been replaced: after a\n"
        "scroll, a page change, a dialog that closed. false keeps it until its\n"
        "time is up, whatever is under it by then.",
    ),
    ConfigKey(
        "snap",
        "snap",
        _flag,
        "Ask Claude to pick the most likely target inside the box. This needs\n"
        "Claude credentials, for example ANTHROPIC_API_KEY.",
    ),
    ConfigKey("model", "model", _text("a model name in quotes"), "The Claude model that snap asks."),
    ConfigKey("effort", "effort", _choice(EFFORTS), 'How hard that model thinks: "low", "medium" or "high".'),
    ConfigKey(
        "warp",
        "warp",
        _flag,
        "Move the mouse pointer to each selection, for tools that take the pointer\n"
        "for what you mean. It is never moved while selections are marked for\n"
        "Skydive, which takes a moving pointer for you taking over.",
    ),
    ConfigKey(
        "recenter",
        "recenter",
        _choice(RECENTER_MODES),
        '"start" shows a dot when gazebox starts: look at it and tap the key, and\n'
        'gazebox lines itself up with how you sit today. "off" skips the dot; a\n'
        "double tap of the key still re-centres.",
    ),
    ConfigKey(
        "double_tap_seconds",
        "double_tap_s",
        _seconds,
        "Two taps of the key this close together, with nothing on screen, bring\n"
        "the re-centre dot back. 0 turns the double tap off.",
    ),
    ConfigKey(
        "posture_threshold",
        "posture_threshold",
        _amount,
        "How far your head may settle from where it was at calibration before the\n"
        "box widens and the next hold says so. 1 is roughly 3 cm sideways or a\n"
        "turn of 3 degrees. 0 turns the check off.",
    ),
    ConfigKey(
        "chord_cancel",
        "chord_cancel",
        _flag,
        "Drop a hold when another key is pressed during it: right Option plus a\n"
        "letter is typing, not a selection. false keeps such a hold.",
    ),
    ConfigKey(
        "max_hold_seconds",
        "max_hold_s",
        _max_hold,
        "A hold longer than this many seconds is dropped, in case macOS lost the\n"
        "key coming up and the box would follow your eyes for ever. 0 means no limit.",
    ),
    ConfigKey(
        "box_follow",
        "box_follow",
        _choice(BOX_FOLLOW_MODES),
        '"steady": the box waits for your gaze to settle and then jumps there, and\n'
        'you get the box you saw. "drag": the box follows at once and trails behind.',
    ),
    ConfigKey(
        "box_coverage",
        "box_coverage",
        _share,
        "How often the box should contain what you look at, between 0 and 1. A\n"
        "lower figure gives a tighter box that misses more often.",
    ),
    ConfigKey(
        "trace",
        "trace",
        _flag,
        "Write a small file about every selection to the traces folder next to\n"
        "this file: gaze points, head position and turn, key timing and the box.\n"
        "No pixels and no key names. It is for working out why a selection missed.",
    ),
    ConfigKey(
        "menu_bar",
        "menu_bar",
        _flag,
        "Show a gazebox item in the menu bar, with pause, re-centre, recalibrate\n"
        "and quit, and keep gazebox out of the Dock. false gives neither: gazebox\n"
        "is then a program in the terminal with an icon in the Dock.",
    ),
    ConfigKey(
        "context",
        "context",
        _flag,
        "Keep more than the crop with each selection: a picture of the whole\n"
        "screen at that moment, and what gazebox reads at the spot (the app and\n"
        "window, the page or file, the control, the text in the box). An agent\n"
        "that asks for your selection gets these too. false keeps the crop alone.",
    ),
    ConfigKey(
        "snap_elements",
        "snap_elements",
        _flag,
        "When it is clear which control you looked at, the selection becomes that\n"
        "control: the marker frames it and names it. false keeps the box as the\n"
        "selection; the control is then only named for the agent.",
    ),
)
_KEYS = {key.name: key for key in CONFIG_KEYS}


def toml_value(value) -> str:
    """`value` as it is written in a TOML file."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and math.isfinite(value) and value == int(value):
        return str(int(value))
    if isinstance(value, (int, float)):
        return repr(value)
    return json.dumps(value, ensure_ascii=False, default=str)


def _tomllib():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10, where the same parser is the tomli package
        import tomli as tomllib
    return tomllib


def _unknown_key(name: str, value) -> str:
    if isinstance(value, dict):
        return f"[{name}]: gazebox uses no sections; write the keys at the top of the file"
    close = difflib.get_close_matches(name, _KEYS, n=1)
    if close:
        return f'unknown key "{name}" (did you mean "{close[0]}"?)'
    return f'unknown key "{name}"; the keys are {", ".join(_KEYS)}'


def read_config(path: Path | None = None) -> dict:
    """What the config file sets, as {key: value} with every value checked.

    Empty when there is no file. A file that cannot be read, is not TOML, or
    has a key gazebox does not know or a value of the wrong kind raises
    ConfigError with one message that names the file and every such key, so
    that a typing mistake is not silently ignored.
    """
    path = path or config_path()
    fix = "Correct the file (`gazebox config --edit` opens it) and run gazebox again."
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"cannot read {path}: {e}") from None
    try:
        toml = _tomllib()
    except ModuleNotFoundError:
        # Python 3.10 has no tomllib, and tomli is missing when gazebox's code
        # was brought up to date without its dependencies.
        raise ConfigError(
            f"cannot read {path}: on this Python that needs the tomli package.\n"
            f"Install it: {install_command('tomli')}\nThen run gazebox again."
        ) from None
    try:
        raw = toml.loads(text)
    except toml.TOMLDecodeError as e:
        raise ConfigError(f"{path} is not valid TOML: {e}.\n{fix}") from None

    values, problems = {}, []
    for name, value in raw.items():
        key = _KEYS.get(name)
        if key is None:
            problems.append(_unknown_key(name, value))
            continue
        try:
            values[name] = key.check(value)
        except ValueError as e:
            problems.append(f"{name} must be {e}, not {toml_value(value)}")
    if len(problems) == 1:
        raise ConfigError(f"{path}: {problems[0]}.\n{fix}")
    if problems:
        listed = "\n".join(f"  {p}" for p in problems)
        raise ConfigError(f"{path} has {len(problems)} mistakes:\n{listed}\n{fix}")
    return values


def settings_from(values: dict) -> Settings:
    """The built-in defaults with `values` (what read_config returned) on top."""
    return replace(Settings(), **{_KEYS[name].field: value for name, value in values.items()})


def load_settings(path: Path | None = None) -> Settings:
    """The settings to run with before any command-line flag: the defaults, then the config file."""
    return settings_from(read_config(path))


def effective(values: dict) -> list[tuple[str, object, str]]:
    """Every config key as (name, value in effect, where it came from), for `gazebox config`."""
    settings = settings_from(values)
    rows = []
    for key in CONFIG_KEYS:
        value = getattr(settings, key.field)
        source = "file" if key.name in values else "default"
        if key.name == "pin_seconds" and value is None:
            # No figure of its own: it goes by the mode, so the row says what that comes to.
            value = default_pin_s(settings.mode != "plain")
            source = {"skydive": "default in skydive mode", "auto": "default while Skydive runs"}.get(settings.mode, source)
        rows.append((key.name, value, source))
    return rows


def config_template() -> str:
    """A config file that sets nothing: every key is there as a comment, with what it does."""
    defaults = {name: value for name, value, _ in effective({})}
    lines = [
        "# gazebox settings.",
        "#",
        "# Every setting below is commented out, so gazebox uses its built-in value:",
        "# the one shown, unless the comment above it says otherwise. To change a",
        '# setting, remove the "# " in front of it and edit the value. A flag on the',
        "# command line overrides this file for one run. `gazebox config` lists what",
        "# is in effect.",
    ]
    for key in CONFIG_KEYS:
        shown = defaults[key.name] if key.example is None else key.example
        lines += ["", *(f"# {line}" for line in key.doc.split("\n")), f"# {key.name} = {toml_value(shown)}"]
    return "\n".join(lines) + "\n"
