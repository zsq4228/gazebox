"""What gazebox needs before it can select, and the walk through whatever is missing.

  report()      every fact `gazebox doctor` prints, as one JSON-ready dict
  doctor_text() that dict as the lines `gazebox doctor` prints
  next_step()   what the walk-through does next, worked out from the report alone
  walk()        the walk-through, in the terminal
  other_instance(), write_pid(), clear_pid()
                the pid file that keeps a second gazebox from starting

Every time, the walk-through reads the system afresh and takes the first step
that is not met, so it carries on where it was after the user quits the
terminal to let a permission take effect. One thing macOS cannot tell it is
kept in a file between runs: that the hold key is still to be tried (see
key_test_due()).

Reading never asks macOS for anything. The requests that can show a system
prompt are request_permission() and tracker.request_camera_access(), and only
the walk-through and the tracker make them.
"""

from __future__ import annotations

import json
import math
import os
import platform
import queue
import subprocess
import sys
import time
from collections.abc import Callable, Collection
from pathlib import Path

from gazebox import __version__, config, macos, permissions
from gazebox.permissions import DENIED, GRANTED, NOT_ASKED, UNSUPPORTED

MIN_MACOS = (13, 0)  # the oldest macOS that current Qt and MediaPipe wheels install on
REQUIRES = f"macOS {MIN_MACOS[0]} or later on Apple silicon"

# The walk-through's steps, in the order it takes them. Calibration needs only
# the camera, so it comes before the other two permissions: the user sees
# their own accuracy before being asked for anything more. The key is tried
# as soon as Input Monitoring, which it needs, is on.
STEPS = ("platform", "camera", "face_model", "calibration", "input_monitoring", "key_test", "screen_recording")
# The permissions gazebox cannot work without, in the order they are asked for.
REQUIRED_PERMISSIONS = ("camera", "input_monitoring", "screen_recording")
PERMISSION_TITLES = {name: pane[1] for name, pane in permissions.PANES.items()}
PERMISSION_TITLES["screen_recording"] = "Screen Recording"  # the page's own title is longer; see settings_path()
# One or two lines each: what the permission is for. Screen Recording's goes by the settings: see
# permission_purpose().
PERMISSION_PURPOSE = {
    "camera": "gazebox follows your gaze with the camera. The pictures are worked on in memory on this Mac "
    "and are never stored or sent anywhere.",
    "input_monitoring": "gazebox notices the hold key with it while another app is in front. It looks for that "
    "key and Esc, and keeps no record of any key.",
}
# What the walk-through calls each step that can be missing, where it lists them.
STEP_NAMES = {
    "camera": "the Camera permission",
    "face_model": "the face model",
    "calibration": "a calibration",
    "input_monitoring": "the Input Monitoring permission",
    "key_test": "a test of the hold key",
    "screen_recording": "the Screen Recording permission",
}
SKIPPED = {
    "camera": "Skipped. Without the camera there is no gaze to follow.",
    "face_model": "Skipped. gazebox cannot track your gaze without the face model.",
    "calibration": "Skipped.",
    "input_monitoring": "Skipped. The hold key may do nothing.",
    "key_test": "Skipped.",
    "screen_recording": "Skipped. Captures may show only the desktop picture.",
}
KEY_TEST_S = 20.0
ASK = "(s skips this step, q quits)"
STOPPED = "Stopped. Run `gazebox` again and it carries on from here."
# What request_permission() says came of a request, besides GRANTED and None.
ASKED = "asked"


def permission_purpose(name: str, settings: config.Settings) -> str:
    """What a permission is for, in the lines the walk-through says before the user decides on it.

    For Screen Recording that is all gazebox does with it under these
    settings. With context on, as it is unless switched off, a picture of
    the whole screen is kept with every selection, and this is the moment
    to say so: the start-up text that says it comes after the permission.
    """
    if name != "screen_recording":
        return PERMISSION_PURPOSE[name]
    captured = "the region you select with it"
    if settings.context:
        captured += " and, unless you start it with --no-context, a picture of the whole screen at that moment"
    return (
        f"gazebox captures {captured}. What it captures is kept in {config.selections_dir()}. While a selection "
        "is marked it also looks at the part of the screen inside the marker, and keeps nothing of that. "
        "Without it a capture shows only the desktop picture."
    )


# ---- the pid file -----------------------------------------------------------------


def _is_gazebox(pid: int) -> bool:
    """Whether a live process with this id is a gazebox."""
    try:
        os.kill(pid, 0)
    except PermissionError:
        pass  # there is one, and it belongs to someone else
    except (OSError, OverflowError):  # no such process, or a number no process can have
        return False
    # The number may have gone to another program since the file was written.
    # A gazebox has the word in its command line as a name of its own: the
    # `gazebox` script, or the module after `python -m`. A folder called
    # gazebox on the way to some other program does not count.
    try:
        # -ww: the whole command line, however narrow ps believes the terminal to be.
        cmd = ["ps", "-ww", "-p", str(pid), "-o", "command="]
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return True
    return done.returncode == 0 and any(os.path.basename(word) == "gazebox" for word in done.stdout.split())


def other_instance() -> int | None:
    """The process id of a gazebox that is already running, read from the pid file; None when there is none."""
    try:
        pid = int(config.pid_path().read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None
    if pid <= 0 or pid == os.getpid():
        return None
    return pid if _is_gazebox(pid) else None


def already_running_text(pid: int) -> str:
    return (
        f"gazebox is already running (process {pid}). Quit that one first: Ctrl+C in its terminal, or "
        f"Quit gazebox in its menu. If it is not running after all, delete {config.pid_path()}."
    )


def write_pid() -> None:
    """Record this process as the running gazebox."""
    try:
        path = config.pid_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{os.getpid()}\n")
    except OSError:
        pass  # without the file a second gazebox is not stopped, and nothing else is lost


def clear_pid() -> None:
    """Remove the pid file, if it is this process's."""
    try:
        path = config.pid_path()
        if int(path.read_text().split()[0]) == os.getpid():
            path.unlink()
    except (OSError, ValueError, IndexError):
        pass


# ---- the trial of the key that is still owed ------------------------------------------


def key_test_due() -> bool:
    """Whether the walk-through still has to try the hold key.

    It has to from the moment it deals with Input Monitoring until the key is
    heard or the user passes the trial over. In between, the user is often
    told to quit the terminal app so that the permission takes effect, and
    the run after that finds the permission on and nothing to do. macOS has
    no record of whether the key ever came through, so a file is the record.
    """
    try:
        return config.key_test_path().exists()
    except OSError:
        return False


def set_key_test_due(due: bool) -> None:
    """Make a note that the hold key is still to be tried, or take the note away."""
    try:
        path = config.key_test_path()
        if due:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        else:
            path.unlink(missing_ok=True)
    except OSError:
        pass  # without the note the key is tried in this run and not in the next


# ---- facts ------------------------------------------------------------------------


def platform_problem() -> str | None:
    """Why gazebox is not at home on this machine; None on macOS on Apple silicon."""
    machine = platform.machine()
    if sys.platform != "darwin":
        return f"gazebox needs {REQUIRES}. This is {platform.system()} on {machine}."
    if machine != "arm64":
        return f"gazebox needs {REQUIRES}. This Mac, or this Python, is {machine}."
    try:
        version = tuple(int(part) for part in platform.mac_ver()[0].split(".")[:2])
    except ValueError:
        return None
    if version and version < MIN_MACOS:
        return f"gazebox needs {REQUIRES}. This is macOS {platform.mac_ver()[0]}."
    return None


def face_model_facts() -> dict:
    own = os.environ.get(config.FACE_MODEL_ENV)
    path = Path(own).expanduser() if own else config.face_model_path()
    # `from_env`: the file is the user's own, and gazebox downloads none in its place.
    return {"path": str(path), "present": path.is_file(), "from_env": bool(own)}


def _created(model, path: Path) -> float:
    """When a calibration was made, as seconds since the epoch: what the file says, or when it was written."""
    try:
        return time.mktime(time.strptime(str(model.meta.get("created")), "%Y-%m-%d %H:%M:%S"))
    except (ValueError, OverflowError, AttributeError):
        pass
    try:
        return path.stat().st_mtime
    except OSError:
        return time.time()


def _is_measure(value) -> bool:
    """Whether a value from a calibration file is a number that can be a size or an error in px."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_calibration(model) -> None:
    """Raise ValueError, naming the entry, when a calibration that parsed is not one gazebox can work from.

    The file is the user's to edit, and JSON of the right version can still
    hold an entry of the wrong size or kind. Left alone it would load, and
    fail on every camera frame or in the middle of the doctor's report.
    Every file gazebox itself has written passes.
    """
    import numpy as np

    from gazebox.features import FEATURE_NAMES
    from gazebox.model import EYE_COLS, HEAD_COLS

    def numbers(name: str, shape: tuple[int, ...], optional: bool = False) -> np.ndarray | None:
        value = getattr(model, name)
        if value is None and optional:
            return None
        try:
            array = np.asarray(value, dtype=float)
        except (TypeError, ValueError):
            array = None
        if array is None or array.shape != shape or not np.all(np.isfinite(array)):
            raise ValueError(f"its `{name}` is not {' x '.join(str(side) for side in shape)} numbers")
        return array

    columns = EYE_COLS + HEAD_COLS
    numbers("mean", (columns,))
    if np.any(numbers("scale", (columns,)) == 0):
        raise ValueError("its `scale` has a zero in it")
    numbers("weights", (columns, 2))
    numbers("y_mean", (2,))
    numbers("head_mean", (HEAD_COLS,), optional=True)
    numbers("head_std", (HEAD_COLS,), optional=True)
    if len(model.screen) != 2 or not all(_is_measure(side) and side > 0 for side in model.screen):
        raise ValueError("its `screen` is not the width and height of the screen it was made for")
    for name in ("error_px", "jitter_px", "rms_x_px", "rms_y_px"):
        value = getattr(model, name)
        if value is not None and not (_is_measure(value) and value >= 0):
            raise ValueError(f"its `{name}` is not a number")
    if not isinstance(model.meta, dict):
        raise ValueError("its `meta` is not a table")
    if not np.all(np.isfinite(model.predict(np.zeros(len(FEATURE_NAMES))))):
        raise ValueError("it predicts no point on the screen")


def load_calibration(path: Path | None = None):
    """(model, None) for the calibration file, or (None, why it cannot be used).

    The file is the user's, and may be from another version of gazebox, cut
    short, edited, or not a calibration at all. Whatever is wrong with it,
    the remedy is the same: `gazebox calibrate`.
    """
    from gazebox.model import GazeModel

    path = path or config.calibration_path()
    try:
        model = GazeModel.load(path)
        check_calibration(model)
        return model, None
    except Exception as e:
        reason = str(e) if isinstance(e, (OSError, ValueError)) else f"{type(e).__name__}: {e}"
        return None, f"{path} cannot be used ({reason})"


def calibration_facts(screen: tuple[int, int] | None, now: float | None = None) -> dict:
    """The calibration on disk: whether it can be used, its error, its age and the screen it was made for.

    `screen` is the size of the screen in front of the user, or None when
    that is not known; `for_this_screen` is then None as well.
    """
    path = config.calibration_path()
    facts = {
        "path": str(path),
        "present": path.exists(),
        "usable": False,
        "error_px": None,
        "created": None,
        "age_days": None,
        "screen": None,
        "current_screen": list(screen) if screen else None,
        "for_this_screen": None,
        "problem": None,
    }
    if not facts["present"]:
        return facts
    model, facts["problem"] = load_calibration(path)
    if model is None:
        return facts
    made = _created(model, path)
    made_for = [int(side) for side in model.screen]
    now = time.time() if now is None else now
    facts.update(
        usable=True,
        error_px=model.error_px,
        created=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(made)),
        age_days=round(max(0.0, now - made) / 86400, 1),
        screen=made_for,
        for_this_screen=None if screen is None else made_for == list(screen),
    )
    return facts


def hotkey_facts(settings: config.Settings, input_monitoring: str) -> dict:
    """The hold key and whether it can be listened for, going by the settings and the Input Monitoring answer.

    `can_listen` is what macOS allows; whether the key in fact comes through
    only a trial shows, and `test_due` says that the walk-through owes one.
    """
    from gazebox import hotkey, hotkey_quartz

    problem = None
    try:
        if settings.hotkey_backend == "quartz":
            hotkey_quartz.resolve_key(hotkey.pynput_name(settings.hotkey))
        else:
            hotkey.resolve_key(settings.hotkey)
    except ValueError as e:  # UnknownKeyError is one
        problem = str(e)
    except Exception:
        pass  # pynput's table of keys only loads where there is a keyboard to listen to
    if problem is not None:
        can_listen = False
    else:
        can_listen = {GRANTED: True, DENIED: False, NOT_ASKED: False}.get(input_monitoring)
    return {
        "key": settings.hotkey,
        "label": hotkey.key_label(settings.hotkey),
        "backend": settings.hotkey_backend,
        "can_listen": can_listen,
        "problem": problem,
        "test_due": key_test_due(),
    }


def config_facts() -> dict:
    path = config.config_path()
    facts = {"path": str(path), "present": path.exists(), "sets": [], "problem": None}
    try:
        facts["sets"] = list(config.read_config())
    except config.ConfigError as e:
        facts["problem"] = str(e)
    return facts


def camera_opens(camera_index: int, wait_s: float = 2.0) -> bool:
    """Whether the camera opens. It is switched on for a moment to find out."""
    from gazebox import tracker

    try:
        cap = tracker.open_camera(camera_index, wait_s)
    except Exception:
        return False
    if cap is None:
        return False
    cap.release()
    return True


def report(settings: config.Settings | None = None, try_camera: bool = True) -> dict:
    """Everything `gazebox doctor` reports, JSON-ready. Nothing here asks macOS for a permission.

    With `try_camera` the camera is opened for a moment, but only when its
    permission is granted (or, off macOS, when there is none to grant): an
    attempt before that would fail, or make OpenCV ask on its own.
    """
    if settings is None:
        try:
            settings = config.load_settings()
        except config.ConfigError:
            settings = config.Settings()
    out = permissions.summary()
    problem = platform_problem()
    out.update(
        gazebox=__version__,
        python=sys.version.split()[0],
        machine=platform.machine(),
        requires=REQUIRES,
        supported=problem is None,
        unsupported=problem,
        data_dir=str(config.home()),
        running_pid=other_instance(),
        camera_index=settings.camera_index,
        camera_opens=None,
    )
    if try_camera and out["camera"] in (GRANTED, UNSUPPORTED):
        out["camera_opens"] = camera_opens(settings.camera_index)
    out["face_model"] = face_model_facts()
    out["calibration"] = calibration_facts(macos.main_display_size())
    out["hotkey"] = hotkey_facts(settings, out["input_monitoring"])
    out["skydive"] = {"installed": macos.skydive_installed(), "running": macos.skydive_running()}
    out["config"] = config_facts()
    out["claude_credentials"] = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    out["missing"] = unmet(out)
    # Ready when the doctor has nothing left to do and nothing wrong to show.
    out["ready"] = not out["missing"] and all(mark in ("ok", "info") for mark, _ in doctor_lines(out))
    return out


# ---- which step is next (pure) ------------------------------------------------------


def _off(status: str) -> bool:
    """Whether a permission is known to be missing. One that cannot be read is not held against the user."""
    return status in (DENIED, NOT_ASKED)


def unmet(report: dict) -> list[str]:
    """The steps of STEPS that are not met in `report`, in order."""
    calibration = report["calibration"]
    input_monitoring_off = _off(report["input_monitoring"])
    missing = {
        "platform": not report.get("supported", True),
        "camera": _off(report["camera"]),
        "face_model": not report["face_model"]["present"],
        "calibration": not calibration["usable"] or calibration["for_this_screen"] is False,
        "input_monitoring": input_monitoring_off,
        # There is no key to try before its permission is on: until then the permission is the step.
        "key_test": bool(report["hotkey"].get("test_due")) and not input_monitoring_off,
        "screen_recording": _off(report["screen_recording"]),
    }
    return [step for step in STEPS if missing[step]]


def next_step(report: dict, skipped: Collection[str] = (), requested: Collection[str] = ()) -> tuple[str, str] | None:
    """What the walk-through does next: (step, action), or None when it has nothing left to do.

    `skipped` are the steps to pass over (the user's choice, or dealt with
    in this run) and `requested` the permissions macOS has been asked for in
    this run. The actions:

      "notice"     say that this machine is not what gazebox is made for, and go on
      "request"    ask macOS for the permission; it shows its prompt if it
                   never has for this app
      "settings"   send the user to the permission's page in System Settings;
                   macOS prompts once only, so after that the page is the way
      "download"   fetch the face model
      "calibrate"  open the calibration window
      "listen"     ask the user to hold the key, and see that it is heard
    """
    for step in unmet(report):
        if step in skipped:
            continue
        if step == "platform":
            return step, "notice"
        if step == "face_model":
            return step, "download"
        if step == "calibration":
            if not report["face_model"]["present"]:
                # The window cannot follow a face without the model, which was
                # passed over: it would only try the same download once more.
                continue
            if report["camera"] == DENIED:
                # Nor without the camera. Its step was passed over, and the
                # window could only say what that step has said. A camera
                # macOS was never asked about is another matter: the window asks.
                continue
            return step, "calibrate"
        if step == "key_test":
            return step, "listen"
        status = report[step]
        # macOS says "not asked" for the camera and for Input Monitoring. For
        # Screen Recording it only says no, so every no might be the first.
        never_asked = status == NOT_ASKED or (step == "screen_recording" and status == DENIED)
        return step, "request" if never_asked and step not in requested else "settings"
    return None


def cannot_start(report: dict) -> str | None:
    """What gazebox cannot start without, as a line for the user; None when it can start.

    The walk-through comes to its end with one of these missing only when
    the user passed the step over. Whatever else was passed over, the app
    starts without and says itself what it cannot do.
    """
    if not report["face_model"]["present"]:
        return (
            "gazebox cannot start without the face model. Run `gazebox` again when the download can work: "
            "it carries on from here."
        )
    if not report["calibration"]["usable"]:
        if report["camera"] == DENIED:
            host = (report.get("host_app") or {}).get("name") or "your terminal app"
            return (
                "gazebox cannot start without a calibration, and a calibration needs the camera, which is off for "
                f"{host}. Turn it on in {permissions.settings_path('camera')}, then run `gazebox` again: it "
                "carries on from here."
            )
        return "gazebox cannot start without a calibration. Run `gazebox` again and it takes you through one."
    return None


# ---- what `gazebox doctor` prints ---------------------------------------------------


def permission_line(name: str, report: dict) -> tuple[str, str]:
    """(mark, text) for one permission: its state, the app macOS means, and the page to open."""
    status, title = report[name], PERMISSION_TITLES[name]
    host = (report.get("host_app") or {}).get("name") or "your terminal app"
    page = permissions.settings_path(name)
    if status == UNSUPPORTED:
        return "info", f"{title}: not checked, as this is not macOS"
    if name == "accessibility":
        state = {GRANTED: f"on for {host}", DENIED: f"off for {host}"}.get(status, "could not be read")
        return "info", (
            f"{title}: {state}. gazebox runs without it. With it on, a selection also says which control you "
            f"looked at and can become that control, and --warp has a fallback for moving the pointer ({page})."
        )
    if status == GRANTED:
        return "ok", f"{title}: on for {host}"
    if status == NOT_ASKED:
        return "todo", f"{title}: macOS has not asked about {host} yet. Run `gazebox` and it asks. The page is {page}."
    if status == DENIED:
        if name == "screen_recording":  # macOS does not say whether it ever asked
            return "todo", f"{title}: off for {host}. Run `gazebox` and it asks, or turn it on in {page}."
        return "FAIL", f"{title}: off for {host}. Turn it on in {page}."
    if name == "camera" and report.get("camera_package_missing"):
        return "info", (
            f"{title}: could not be read, because the package {permissions.CAMERA_PACKAGE} is not installed here. "
            "gazebox works without it as long as the camera is already allowed; to see and ask for the "
            f"permission, run: {config.install_command(permissions.CAMERA_PACKAGE)}"
        )
    return "info", f"{title}: could not be read. If gazebox misbehaves, look in {page}."


def _age(days: float) -> str:
    if days < 1:
        return "today"
    if days < 2:
        return "yesterday"
    return f"{days:.0f} days ago"


def doctor_lines(report: dict) -> list[tuple[str, str]]:
    """Every line of `gazebox doctor` below the heading, as (mark, text). mark is "ok", "todo", "FAIL" or "info"."""
    lines = []
    if report["unsupported"]:
        lines.append(("FAIL", report["unsupported"]))
    if report["running_pid"]:
        lines.append(("info", f"gazebox is running now (process {report['running_pid']})"))
    lines += [permission_line(name, report) for name in permissions.PANES]

    index = report["camera_index"]
    if report["camera_opens"] is True:
        lines.append(("ok", f"camera {index} opens"))
    elif report["camera_opens"] is False:
        lines.append(
            ("FAIL", f"camera {index} did not open: another app is using it, or there is no camera {index} (--camera)")
        )

    model = report["face_model"]
    if model["present"]:
        lines.append(("ok", f"face model: {model['path']}"))
    elif model.get("from_env"):
        lines.append(
            (
                "FAIL",
                f"face model: {config.FACE_MODEL_ENV} is set to {model['path']}, and there is no such file. "
                "Point it at a face_landmarker.task, or unset it and `gazebox` downloads the model (3.8 MB).",
            )
        )
    else:
        lines.append(
            ("todo", f"face model: not at {model['path']} yet. `gazebox` downloads it (3.8 MB) when it starts.")
        )

    cal = report["calibration"]
    if not cal["present"]:
        lines.append(("todo", "calibration: none yet. `gazebox` takes you through it, or run `gazebox calibrate`."))
    elif not cal["usable"]:
        lines.append(("FAIL", f"calibration: {cal['problem']}. Run `gazebox calibrate`."))
    else:
        error = f"{cal['error_px']:.0f} px" if cal["error_px"] else "unknown"
        made_for = f"{cal['screen'][0]} x {cal['screen'][1]}"
        text = f"calibration: error {error}, made {_age(cal['age_days'])} for a {made_for} screen"
        if cal["for_this_screen"] is False:
            now = f"{cal['current_screen'][0]} x {cal['current_screen'][1]}"
            lines.append(("todo", f"{text}. This screen is {now}: run `gazebox calibrate` again."))
        else:
            lines.append(("ok", text + (", which is this one" if cal["for_this_screen"] else "")))

    key = report["hotkey"]
    listener = "gazebox's own listener" if key["backend"] == "quartz" else f"the {key['backend']} listener"
    name = key["key"] if key["label"] == key["key"] else f"{key['key']} ({key['label']})"
    if key["problem"]:
        lines.append(("FAIL", f"hold key: {key['problem']}"))
    elif key["can_listen"] is False:
        lines.append(("todo", f"hold key: {name} cannot be heard until Input Monitoring is on"))
    elif key.get("test_due"):
        lines.append(("todo", f"hold key: {name} has not been heard yet. Run `gazebox` and it tries the key."))
    elif key["can_listen"]:
        lines.append(("ok", f"hold key: {name} can be heard, with {listener}"))
    else:
        lines.append(("info", f"hold key: {name}, with {listener}"))
    if report["secure_input"]:
        lines.append(
            (
                "FAIL",
                "Secure Keyboard Entry is on, and it blocks the hold key. Turn it off: in Terminal it is in the "
                "Terminal menu, and a password field that has the keyboard switches it on as well.",
            )
        )
    elif report["secure_input"] is False:
        lines.append(("ok", "Secure Keyboard Entry: off"))

    if report["platform"] == "darwin":
        skydive = report["skydive"]
        installed = "installed" if skydive["installed"] else "not installed"
        lines.append(("info", f"Skydive: {installed}, {'running' if skydive['running'] else 'not running'}"))

    cfg = report["config"]
    if cfg["problem"]:
        lines.append(("FAIL", f"config: {cfg['problem']}"))
    elif cfg["present"]:
        lines.append(("ok", f"config: {cfg['path']} sets {', '.join(cfg['sets']) or 'nothing'}"))
    else:
        lines.append(("info", "no config file; `gazebox config --edit` creates one"))
    lines.append(
        (
            "info",
            "Claude credentials found in env"
            if report["claude_credentials"]
            else "no ANTHROPIC_API_KEY in env (only needed for --snap; `ant auth login` also works)",
        )
    )
    return lines


def doctor_text(report: dict) -> str:
    """What `gazebox doctor` prints."""
    system = f"macOS {report['macos']}" if report["macos"] else platform.system()
    host = (report.get("host_app") or {}).get("name")
    out = [
        f"gazebox {report['gazebox']}, Python {report['python']}, {system} on {report['machine']}",
        f"needs: {report['requires']}",
        f"data dir: {report['data_dir']}",
    ]
    if report["platform"] == "darwin":
        out.append(
            "macOS gives the permissions to the app gazebox is started from"
            + (f", which is {host}." if host else ", such as Terminal.")
        )
    out += [f"  {mark:<4} {text}" for mark, text in doctor_lines(report)]
    if report["ready"]:
        out.append("Ready. `gazebox` starts selecting.")
    elif set(report["missing"]) - {"platform"}:
        out.append("Not ready yet. Run `gazebox` and it takes you through what is missing.")
    else:  # nothing the walk-through could do anything about
        out.append("Not ready. The lines marked FAIL say what is in the way.")
    return "\n".join(out)


def first_missing_permission(report: dict) -> str | None:
    """The first permission gazebox needs that is off, in the order the walk-through asks for them."""
    return next((name for name in REQUIRED_PERMISSIONS if _off(report[name])), None)


# ---- what the walk-through does to the machine ----------------------------------------


def request_permission(name: str) -> str | None:
    """Ask macOS for a permission, which shows its prompt the first time only. What came of it:

      GRANTED  macOS says the permission is there, so it shows nothing
      ASKED    the request was made. macOS shows its prompt if it never has
               for this app, and does not say whether it did
      None     it could not be asked

    It does not wait for the user: the answer is read afterwards with the
    probes in gazebox.permissions. Call it from the main thread, and for one
    permission at a time, because macOS drops a request made while another
    prompt is open.
    """
    if sys.platform != "darwin":
        return None
    try:
        if name == "camera":
            from gazebox import tracker

            # A moment for the run loop, in which the prompt gets on screen.
            return ASKED if tracker.request_camera_access(wait_s=0.3) else None
        import Quartz

        # Both calls answer with whether the app has the permission.
        if name == "input_monitoring":
            granted = Quartz.CGRequestListenEventAccess()
        elif name == "screen_recording":
            granted = Quartz.CGRequestScreenCaptureAccess()
        else:
            return None
    except Exception:
        return None
    return GRANTED if granted else ASKED


def _answer(typed: str) -> str:
    """What a typed line means: "s" (skip the step), "q" (quit) or "" (anything else: go on)."""
    first = typed.strip().lower()[:1]
    return first if first in ("s", "q") else ""


def typed_line() -> str | None:
    """A line the user has typed in the terminal while gazebox was waiting for something else, or None.

    It never waits: None means nothing has been typed, or there is no
    terminal to type in.
    """
    try:
        import select

        if sys.stdin is None or not sys.stdin.isatty():
            return None
        ready, _, _ = select.select([sys.stdin], [], [], 0)
        return sys.stdin.readline() if ready else None
    except (OSError, ValueError, AttributeError):
        return None


def key_heard(
    settings: config.Settings,
    seconds: float,
    clock: Callable[[], float] = time.monotonic,
    typed: Callable[[], str | None] = lambda: None,
) -> bool | str:
    """Whether the hold key was seen going down within `seconds`, by the listener the settings name.

    The wait ends early when `typed` hands over a line from the terminal
    that says skip or quit; what comes back is then "s" or "q" and not a bool.
    """
    from gazebox.hotkey import HotkeyListener

    events: queue.SimpleQueue = queue.SimpleQueue()
    listener = HotkeyListener(settings.hotkey, events, settings.hotkey_backend)
    if not listener.start():
        return False
    try:
        deadline = clock() + seconds
        while clock() < deadline:
            # gazebox's own listener is served by the main run loop, and
            # nothing else runs that loop while setup waits in the terminal.
            if not macos.pump_run_loop(0.05):
                time.sleep(0.05)
            while not events.empty():
                if events.get()[0] == "down":
                    return True
            if not listener.alive:
                return False
            # Only s and q end the wait. A bare Enter may be left over from the prompt before.
            answer = _answer(typed() or "")
            if answer:
                return answer
        return False
    finally:
        listener.stop()


def screen_recording_now() -> str:
    """The Screen Recording permission as a process started now sees it.

    macOS fixes the answer when a process starts, so this one cannot see a
    change the user has made since. `gazebox doctor --json` in a new process can.
    """
    try:
        cmd = [sys.executable, "-m", "gazebox", "doctor", "--json", "--skip-camera"]
        done = subprocess.run(
            cmd, capture_output=True, text=True, timeout=60, cwd=config.child_cwd(), env=config.child_env()
        )
        return str(json.loads(done.stdout)["screen_recording"])
    except Exception:
        return permissions.screen_recording()


def calibrate_in_child(camera_index: int) -> int:
    """Run `gazebox calibrate` in a process of its own. 0 when it saved a calibration.

    The walk-through goes on in the terminal afterwards, so the window must
    not belong to this process: opening one turns the process into an app in
    the Dock, and when the window has closed that app still has the keyboard
    and runs no event loop, while the terminal waits for an Enter that cannot
    reach it. When a child process ends, macOS hands the keyboard back to
    the terminal. The child draws on the screen and prints its result here.
    """
    cmd = [sys.executable, "-m", "gazebox", "calibrate", "--camera", str(camera_index)]
    try:
        sys.stdout.flush()  # what was said so far goes out before what the child prints
        return subprocess.run(cmd, cwd=config.child_cwd(), env=config.child_env()).returncode
    except OSError as e:
        print(f"The calibration could not be started ({e}).")
        return 1


class System:
    """What the walk-through reads from the machine and does to it. The tests put stand-ins in its place."""

    def __init__(self, settings: config.Settings):
        self.settings = settings

    def report(self) -> dict:
        return report(self.settings, try_camera=False)

    def request(self, name: str) -> str | None:
        return request_permission(name)

    def open_settings(self, name: str) -> bool:
        return permissions.open_settings(name)

    def download_model(self) -> None:
        from gazebox.tracker import ensure_face_model

        ensure_face_model()

    def calibrate(self) -> int:
        return calibrate_in_child(self.settings.camera_index)

    def set_key_test_due(self, due: bool) -> None:
        set_key_test_due(due)

    def key_heard(self, seconds: float) -> bool | str:
        return key_heard(self.settings, seconds, typed=typed_line)

    def key_blocked(self) -> str | None:
        from gazebox.hotkey import listening_blocked

        return listening_blocked()

    def screen_recording_now(self) -> str:
        return screen_recording_now()


def terminal_there() -> bool:
    """Whether there is a terminal to answer in. There is none when an agent runs gazebox from its own shell."""
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def ask_terminal(prompt: str) -> str:
    """One answer typed in the terminal: "" (Enter: go on), "s" (skip the step) or "q" (quit).

    With no terminal to type in there is nobody to wait for, and that is "q".
    """
    if not terminal_there():
        print(f"{prompt}\nThere is no terminal to answer in. Run `gazebox` in a terminal window.")
        return "q"
    try:
        return _answer(input(prompt + " "))
    except (EOFError, KeyboardInterrupt):
        print()
        return "q"


# ---- the walk-through ---------------------------------------------------------------


class Walk:
    """One run of the walk-through. `run()` returns True when gazebox should start.

    Each pass reads the system again and takes the first step that is not
    met; a step does one thing, waits for the user where it has to, and hands
    back to the top. Every wait says what it is for and takes s and q.
    """

    def __init__(
        self,
        settings: config.Settings,
        system: System | None = None,
        say: Callable[[str], None] = print,
        ask: Callable[[str], str] = ask_terminal,
        thorough: bool = False,
    ):
        self.settings = settings
        self.system = system or System(settings)
        self.say, self.ask = say, ask
        # Whether anybody is there to answer. Asked before the first step that does something to
        # the machine. Questions that go to the terminal need one; other ways of asking answer.
        self.answered = terminal_there if ask is ask_terminal else (lambda: True)
        # `gazebox setup`: say what is in place as well, and try the key even
        # when its permission was on already.
        self.thorough = thorough
        self.skipped: set[str] = set()  # by the user, with s
        self.done: set[str] = set()  # dealt with in this run, whatever the next look says
        self.requested: set[str] = set()
        self.opened: set[str] = set()
        self.introduced: set[str] = set()
        # The key is to be tried in this run whatever the report says: under
        # `gazebox setup`, and once this run has dealt with Input Monitoring.
        # The report says the same from the note set_key_test_due() keeps, but
        # the note may not have been writable.
        self.try_key = thorough
        # Once Screen Recording has been dealt with here, this process's own
        # answer about it is out of date and a new process is asked.
        self.screen_recording_stale = False
        self.did_something = False

    def run(self) -> bool:
        first = True
        while True:
            try:
                report = self.system.report()
            except Exception as e:
                # This look stands in front of an app that may well work. When
                # the look itself breaks, the app must still get its chance.
                self.say(f"gazebox could not check what is in place ({type(e).__name__}: {e}). Starting anyway.")
                return True
            if (
                self.screen_recording_stale
                and "screen_recording" not in self.skipped
                and _off(report["screen_recording"])
            ):
                report["screen_recording"] = self.system.screen_recording_now()
            if first and report["hotkey"].get("problem"):
                # There is no such key to hold. Said now, as the app says it, and not after the
                # permissions and the calibration, when the walk first listens for the key.
                from gazebox.hotkey import UnknownKeyError

                raise UnknownKeyError(str(report["hotkey"]["problem"]).rstrip("."))
            if first and self.thorough:
                self._say_what_is_in_place(report)
            first = False
            if self.try_key:
                report["hotkey"] = dict(report["hotkey"], test_due=True)
            todo = next_step(report, self.skipped | self.done, self.requested)
            if todo is None:
                blocked = cannot_start(report)
                if blocked:
                    self.say(blocked)
                    return False
                if self.skipped:
                    self.say("Starting gazebox without what was skipped.")
                elif self.did_something or self.thorough:
                    self.say("Everything is in place. Starting gazebox.")
                return True
            step, action = todo
            if step != "platform" and not self.answered():
                # Every step from here asks macOS for something, opens a window or a page, or
                # downloads, and then waits for an answer. With nobody to give one, none of it is
                # done: a request would use up the one prompt macOS shows for this app.
                needed = ", ".join(STEP_NAMES[name] for name in unmet(report) if name in STEP_NAMES)
                self.say(
                    f"gazebox still needs {needed}, and there is no terminal here to answer in. "
                    "Run `gazebox` in a terminal window."
                )
                return False
            self.did_something = True
            answer = getattr(self, f"_{step}")(report, action)
            if answer == "q":
                self.say(STOPPED)
                return False
            if answer == "s":
                self.skipped.add(step)
                self.say(SKIPPED[step])

    # Each step returns "" (look again from the top), "s" or "q".

    def _host(self, report: dict) -> str:
        return (report.get("host_app") or {}).get("name") or "your terminal app"

    def _say_what_is_in_place(self, report: dict) -> None:
        missing = set(unmet(report))
        for name in REQUIRED_PERMISSIONS:
            if name not in missing:
                mark, text = permission_line(name, report)
                self.say(f"  {mark:<4} {text}")
        if "face_model" not in missing:
            self.say("  ok   face model")
        if "calibration" not in missing:
            error = report["calibration"]["error_px"]
            self.say("  ok   calibration" + (f": error {error:.0f} px" if error else ""))

    def _platform(self, report: dict, action: str) -> str:
        self.say(f"{report['unsupported']} It may not work here.")
        self.done.add("platform")
        return ""

    def _permission(self, name: str, report: dict, action: str) -> str:
        title, host, page = PERMISSION_TITLES[name], self._host(report), permissions.settings_path(name)
        if name not in self.introduced:
            self.introduced.add(name)
            self.say(
                f"\n{title}: {permission_purpose(name, self.settings)}\n"
                f"macOS gives it to {host}, the app gazebox was started from."
            )
        if name == "screen_recording":
            self.screen_recording_stale = True
        if name == "input_monitoring":
            # From here on the key is owed a trial, in this run or, when the
            # terminal app has to be quit first, in the next.
            self.try_key = True
            self.system.set_key_test_due(True)
        prompt = ""
        if action == "request":
            self.requested.add(name)
            outcome = self.system.request(name)
            if outcome == GRANTED:
                return ""  # on after all, macOS says: look again
            if name == "camera":
                # macOS says that it never asked about the camera, so its prompt comes now, unless the
                # app cannot ask at all, which the next pass says. The prompt has an Allow button,
                # so the page in System Settings is only for after a no.
                if outcome:
                    return self.ask(f"macOS is asking about the camera: choose Allow. Then press Enter here {ASK}:")
                # OpenCV asks in its own way when the camera is first opened, which is in the calibration.
                self.say("gazebox could not ask macOS for the camera itself. macOS asks when the camera is opened.")
                self.done.add(name)
                return ""
            # For the other two there is no telling whether a prompt is up. macOS shows it once per
            # app, cannot say for Screen Recording whether that was used up, and may show none at
            # all. And all the prompt offers is to open System Settings. So the page is opened
            # here and now, and the prompt is spoken of as something that may be there.
            if outcome:
                prompt = " If macOS shows a prompt as well, choose Open System Settings in it."
        if name == "camera" and report["camera"] == NOT_ASKED:
            # Asked for, and macOS still has no answer. Its prompt may still be on the screen. Or it
            # showed none: an app that does not declare a use for the camera cannot ask, though
            # Terminal can. The page in System Settings is no help yet, since macOS lists an app
            # there only once it has an answer about it.
            elsewhere = (
                ""
                if host == "Terminal"
                else f" If no prompt came up, {host} cannot ask for the camera: run gazebox from Terminal instead."
            )
            return self.ask(
                f"macOS still has no answer about the camera for {host}. If its prompt is on the screen, choose "
                f"Allow in it.{elsewhere} Then press Enter here {ASK}:"
            )
        if name not in self.opened:
            self.opened.add(name)
            where = f"System Settings is open at {page}" if self.system.open_settings(name) else f"Open {page}"
            return self.ask(
                f"{title} is off for {host}. {where}: switch on {host} there.{prompt} Then press Enter here {ASK}:"
            )
        return self.ask(
            f"{title} still reads as off for {host}. If you have switched it on, quit {host}, open it again and "
            f"run `gazebox`: it carries on from here. Press Enter to look again {ASK}:"
        )

    def _camera(self, report: dict, action: str) -> str:
        return self._permission("camera", report, action)

    def _input_monitoring(self, report: dict, action: str) -> str:
        return self._permission("input_monitoring", report, action)

    def _screen_recording(self, report: dict, action: str) -> str:
        return self._permission("screen_recording", report, action)

    def _face_model(self, report: dict, action: str) -> str:
        from gazebox.tracker import FaceModelError

        try:
            self.system.download_model()
        except FaceModelError as e:
            self.say(str(e))
            if report["face_model"].get("from_env"):
                # The user's own file, which is not there. Nothing is downloaded in its place.
                return self.ask(f"Press Enter when the file is there {ASK}:")
            return self.ask(f"Press Enter to try the download again {ASK}:")
        return ""

    def _calibration(self, report: dict, action: str) -> str:
        if "calibration" not in self.introduced:
            self.introduced.add("calibration")
            cal = report["calibration"]
            if cal["usable"] and cal["for_this_screen"] is False:
                made_for, now = cal["screen"], cal["current_screen"]
                why = (
                    f"The calibration on disk was made for a {made_for[0]} x {made_for[1]} screen, "
                    f"and this one is {now[0]} x {now[1]}."
                )
            elif cal["present"] and not cal["usable"]:
                why = f"The calibration on disk cannot be used: {cal['problem']}."
            else:
                why = "gazebox has to learn what your eyes look like when you look at each part of this screen."
            self.say(
                f"\nCalibration: {why}\nIt takes a window that fills the screen: press Space in it and follow "
                "17 dots with your eyes, for about 30 seconds. Esc leaves it."
            )
            # The window covers the terminal, so this is the place to read the lines above, or to say no.
            answer = self.ask(f"Press Enter to open the calibration window {ASK}:")
            if answer:
                return answer
        if self.system.calibrate() == 0:
            # One calibration a run, even if the next look still takes the screen for another.
            self.done.add("calibration")
            return ""
        return self.ask(f"No calibration was saved. Press Enter to try again {ASK}:")

    def _key_test(self, report: dict, action: str) -> str:
        from gazebox.hotkey import key_label

        key = key_label(self.settings.hotkey)
        self.say(
            f"\nHold {key} now for a moment, to see that gazebox hears it. Waiting up to {KEY_TEST_S:.0f} s "
            "(s and Enter skips this, q and Enter quits) ..."
        )
        heard = self.system.key_heard(KEY_TEST_S)
        if heard is True:
            self.say(f"Heard {key}.")
            self._key_test_settled()
            self.done.add("key_test")
            return ""
        if heard in ("s", "q"):  # typed while the key was being waited for
            answer = heard
        else:
            blocked = self.system.key_blocked()
            if blocked:
                self.say(blocked)
            else:
                host = self._host(report)
                self.say(
                    f"gazebox did not see {key}. If Input Monitoring was switched on just now, quit {host}, "
                    "open it again and run `gazebox`: it carries on from here."
                )
            answer = self.ask(f"Press Enter to try the key again {ASK}:")
        if answer == "s":
            self._key_test_settled()  # the user's choice, and not to be asked again on every start
        return answer

    def _key_test_settled(self) -> None:
        """The key was heard, or the user passed the trial over: it is owed no longer, in this run or the next."""
        self.try_key = False
        self.system.set_key_test_due(False)


def walk(settings: config.Settings, thorough: bool = False, **stand_ins) -> bool:
    """Take the user through whatever gazebox still needs. True when it should start now."""
    return Walk(settings, thorough=thorough, **stand_ins).run()
