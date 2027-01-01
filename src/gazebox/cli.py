"""Command line: gazebox [run] | setup | calibrate | config | eval | skydive | mcp | doctor."""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import sys

from gazebox import __version__, config

DESCRIPTION = (
    "Look at something on screen, hold a key and let go: that region is selected. "
    "`gazebox` alone sees that what it needs is in place (permissions, the face model, a calibration), "
    "takes you through whatever is missing, and starts with the settings in the config file "
    "(see `gazebox config`). "
    "It takes the flags of `gazebox run`, as in `gazebox --snap`; `gazebox run --help` lists them."
)
# What the config file can set and the flag that overrides it, for `gazebox config`.
FLAGS = {
    "hotkey": "--key",
    "hotkey_backend": "--hotkey-backend",
    "camera": "--camera",
    "mode": "--mode",
    "pin_seconds": "--pin",
    "marker_scale": "--marker-scale",
    "marker_follows_content": "--marker-follows-content / --no-marker-follows-content",
    "snap": "--snap / --no-snap",
    "model": "--model",
    "effort": "--effort",
    "warp": "--warp / --no-warp",
    "recenter": "--recenter",
    "double_tap_seconds": "--double-tap",
    "posture_threshold": "--posture-threshold",
    "chord_cancel": "--chord-cancel / --no-chord-cancel",
    "max_hold_seconds": "--max-hold",
    "box_follow": "--box-follow",
    "box_coverage": "--box-coverage",
    "trace": "--trace / --no-trace",
    "menu_bar": "--menu / --no-menu",
    "context": "--context / --no-context",
    "snap_elements": "--snap-elements / --no-snap-elements",
}


def build_parser(defaults: config.Settings, in_file: dict) -> argparse.ArgumentParser:
    """The parser, with `defaults` as the value of every flag that is not given.

    `defaults` is the built-in settings with the config file on top, so a flag
    that is left out does not undo what the file says. `in_file` is what the
    file itself sets: the marker time has no fixed default (it follows the
    mode), so only a figure from the file may stand in for --pin.
    """
    switch = argparse.BooleanOptionalAction
    mode = defaults.mode
    parser = argparse.ArgumentParser(prog="gazebox", description=DESCRIPTION)
    parser.add_argument("--version", action="version", version=f"gazebox {__version__}")
    sub = parser.add_subparsers(dest="cmd")

    cal = sub.add_parser("calibrate", help="look at dots to fit your gaze model (about 30 s)")
    cal.add_argument("--camera", type=int, default=defaults.camera_index)
    cal.add_argument(
        "--record",
        action="store_true",
        help="also save what the camera measured on every frame of this calibration (gaze features, face "
        "landmarks, head pose; never an image) to the recordings folder, for `gazebox eval`",
    )

    run = sub.add_parser("run", help="start the overlay; hold the key and look to select")
    run.add_argument("--camera", type=int, default=defaults.camera_index)
    run.add_argument(
        "--key",
        default=defaults.hotkey,
        help="the key to hold: right_option, right_command, right_control, right_shift, f13 to f19, "
        f"another pynput key name, or one character (default {defaults.hotkey}; alt_r is right Option)",
    )
    run.add_argument(
        "--hotkey-backend",
        default=defaults.hotkey_backend,
        choices=config.HOTKEY_BACKENDS,
        help="what listens for the key. pynput: the pynput library's listener, which reads any key. quartz: "
        "gazebox's own, which tells right Option from left when both are held and reads right_option, "
        "right_command, right_control, right_shift and f1 to f20 only. auto: pynput, and gazebox's own when "
        f"pynput does not start (default {defaults.hotkey_backend})",
    )
    run.add_argument("--snap", action=switch, default=defaults.snap, help="ask Claude to pick the target inside the box")
    run.add_argument("--model", default=defaults.model, help="Claude model for --snap")
    run.add_argument("--effort", default=defaults.effort, choices=config.EFFORTS)
    run.add_argument(
        "--review-timeout",
        type=float,
        default=defaults.review_timeout_s,
        metavar="SECONDS",
        help="with --snap: how long the other candidates stay on screen after the last tap",
    )
    run.add_argument(
        "--box-follow",
        default=defaults.box_follow,
        choices=config.BOX_FOLLOW_MODES,
        help=f"how the box moves while you hold (default {defaults.box_follow}). steady: it waits for your "
        "gaze to settle, then jumps there, and you get the box you saw. drag: it follows at once and trails "
        "behind, and you get the spot your gaze settled on, a little ahead of that box",
    )
    run.add_argument(
        "--chord-cancel",
        action=switch,
        default=defaults.chord_cancel,
        help="drop a hold when another key is pressed during it, so that typing with the key is not taken for a "
        "selection. --no-chord-cancel keeps such a hold going",
    )
    run.add_argument(
        "--max-hold",
        type=float,
        default=defaults.max_hold_s,
        metavar="SECONDS",
        help="a hold longer than this is dropped, in case macOS lost the key coming up "
        f"(default {defaults.max_hold_s:g}); 0 is no limit",
    )
    run.add_argument(
        "--recenter",
        default=defaults.recenter,
        choices=config.RECENTER_MODES,
        help="start: show a dot at start-up; look at it and tap the key, and it lines the gaze estimate up "
        "with how you sit today. off: skip the dot; a double tap of the key still re-centres "
        f"(default {defaults.recenter})",
    )
    run.add_argument(
        "--no-recenter",
        dest="recenter",
        action="store_const",
        const="off",
        default=defaults.recenter,
        help="the same as --recenter off",
    )
    run.add_argument(
        "--double-tap",
        type=float,
        default=defaults.double_tap_s,
        metavar="SECONDS",
        help="two taps of the key this close together, with nothing on screen, re-centre "
        f"(default {defaults.double_tap_s}); 0 turns the double tap off",
    )
    run.add_argument(
        "--box-coverage",
        type=float,
        default=defaults.box_coverage,
        metavar="SHARE",
        help="how often the box should contain what you look at, between 0 and 1 "
        f"(default {defaults.box_coverage}); lower gives a tighter box that misses more often",
    )
    run.add_argument(
        "--box-max-frac",
        type=float,
        default=defaults.box_max_frac,
        metavar="SHARE",
        help="the longest a side of the box may get, as a share of the screen height "
        f"(default {defaults.box_max_frac}); a coarse calibration needs a larger box than this allows, "
        "and a higher figure lets it have one",
    )
    run.add_argument(
        "--posture-threshold",
        type=float,
        default=defaults.posture_threshold,
        metavar="UNITS",
        help="how far your head may settle from where it was at calibration before the box widens "
        f"and the next hold says so (default {defaults.posture_threshold}, roughly 3 cm sideways or a "
        "turn of 3 degrees); 0 turns the check off, and a re-centre then no longer asks for a second look "
        "when your head has not moved",
    )
    run.add_argument("--show-gaze", action="store_true", help="draw a debug dot at the gaze point")
    run.add_argument(
        "--warp",
        action=switch,
        default=defaults.warp,
        help="move the mouse pointer to each selection, for tools that take the pointer for what you mean. It is "
        "never moved while selections are marked for Skydive, which takes a moving pointer for you taking over",
    )
    pin_in_file = in_file.get("pin_seconds")
    run.add_argument(
        "--pin",
        type=float,
        default=pin_in_file,
        metavar="SECONDS",
        help="keep a marker on each selection for at most this long, for any agent that watches the screen; 0 is "
        "no marker "
        + (
            f"(when left out: {config.SKYDIVE_PIN_S:.0f} while selections are marked for Skydive, no marker otherwise)"
            if pin_in_file is None
            else f"(default {pin_in_file:g}, from the config file)"
        ),
    )
    run.add_argument(
        "--mode",
        default=mode,
        choices=config.MODES,
        help="whether selections are marked for OpenAI Skydive, which watches the screen: each one keeps a marker "
        f"for up to {config.SKYDIVE_PIN_S:.0f} s, and the pointer is left alone. auto: while the Skydive app is "
        f"running. skydive: always. plain: never (default {mode})",
    )
    run.add_argument(
        "--skydive", dest="mode", action="store_const", const="skydive", default=mode, help="the same as --mode skydive"
    )
    low, high = config.MARKER_SCALES
    run.add_argument(
        "--marker-scale",
        type=float,
        default=defaults.marker_scale,
        metavar="FACTOR",
        help=f"the size of the marker's frame line and tag, from {low:g} to {high:g} (default "
        f"{defaults.marker_scale:g}). 1 is a 6 px line and a 20 pt tag on a laptop screen, about the smallest a "
        "screen agent has been seen to read; lower is less in the way and less sure to be read",
    )
    run.add_argument(
        "--marker-follows-content",
        action=switch,
        default=defaults.marker_follows_content,
        help="take the marker away when what it frames has been replaced (a scroll, a page change, a dialog that "
        "closed). --no-marker-follows-content keeps it until its time is up",
    )
    run.add_argument(
        "--trace",
        action=switch,
        default=defaults.trace,
        help="write a small file about every selection to the traces folder: gaze points, head position and turn, "
        "key timing and the box, no pixels and no key names. It lets a selection that missed be replayed later",
    )

    run.add_argument(
        "--menu",
        action=switch,
        default=defaults.menu_bar,
        help="show a gazebox item in the menu bar (pause, re-centre, recalibrate, Skydive mode, quit) and keep "
        "gazebox out of the Dock. --no-menu gives neither: gazebox then shows in the Dock",
    )

    run.add_argument(
        "--context",
        action=switch,
        default=defaults.context,
        help="keep more than the crop with each selection: a picture of the whole screen at that moment, and what "
        "gazebox reads at the spot (the app and window, the page or file, the control, the text in the box). "
        "--no-context keeps the crop alone",
    )
    run.add_argument(
        "--snap-elements",
        action=switch,
        default=defaults.snap_elements,
        help="when it is clear which control you looked at, make the selection that control: the marker frames it "
        "and names it. --no-snap-elements keeps the box as the selection",
    )

    first = sub.add_parser(
        "setup",
        help="go through what gazebox needs (permissions, the face model, a calibration, the key), then start",
    )
    first.add_argument("--camera", type=int, default=defaults.camera_index)

    cfg = sub.add_parser("config", help="show the settings in effect and where the config file is")
    cfg.add_argument(
        "--edit", action="store_true", help="create the config file if there is none, and open it in a text editor"
    )

    ev = sub.add_parser("eval", help="refit a recording from `gazebox calibrate --record` and print its error")
    ev.add_argument("file", help="a .npz file from the recordings folder")

    sky = sub.add_parser("skydive", help="print the custom instructions to paste into Skydive, and how to use them")
    sky.add_argument("--raw", action="store_true", help="print only the instruction text")
    sky.add_argument(
        "--open",
        action="store_true",
        help="also open Skydive, through a link the ChatGPT app does not document; when that does not work it says so",
    )

    sub.add_parser("mcp", help="run the MCP server (stdio) for Codex, ChatGPT and Claude Code")
    doc = sub.add_parser(
        "doctor", help="report on the permissions, the camera, the face model, the calibration and the key"
    )
    doc.add_argument("--json", action="store_true", help="print the report as one JSON object")
    doc.add_argument(
        "--fix", action="store_true", help="open the System Settings page of the first permission that is off"
    )
    doc.add_argument("--skip-camera", action="store_true", help="do not switch the camera on to see that it opens")
    return parser


def run_settings(parser: argparse.ArgumentParser, args: argparse.Namespace, defaults: config.Settings) -> config.Settings:
    """The settings for a run: `defaults` with the flags of `gazebox run` on top."""
    if not 0.0 < args.box_coverage < 1.0:
        parser.error("--box-coverage must be between 0 and 1, for example 0.95")
    if not 0.0 < args.box_max_frac <= 1.0:
        parser.error("--box-max-frac must be above 0 and at most 1, for example 0.6")
    if not config.max_hold_ok(args.max_hold):
        parser.error(f"--max-hold must be 0, for no limit, or {config.MIN_MAX_HOLD_S:g} second and more, for example 30")
    if not config.marker_scale_ok(args.marker_scale):
        low, high = config.MARKER_SCALES
        parser.error(f"--marker-scale must be from {low:g} to {high:g}, for example 1.5")
    return dataclasses.replace(
        defaults,
        camera_index=args.camera,
        hotkey=args.key,
        hotkey_backend=args.hotkey_backend,
        snap=args.snap,
        model=args.model,
        effort=args.effort,
        review_timeout_s=args.review_timeout,
        box_follow=args.box_follow,
        box_coverage=args.box_coverage,
        box_max_frac=args.box_max_frac,
        recenter=args.recenter,
        double_tap_s=max(0.0, args.double_tap),
        posture_threshold=max(0.0, args.posture_threshold),
        chord_cancel=args.chord_cancel,
        max_hold_s=float(args.max_hold),
        show_gaze=args.show_gaze,
        warp=args.warp,
        # Left out, the marker time stays open: it goes by whether selections are marked for Skydive.
        pin_s=max(0.0, args.pin) if args.pin is not None else None,
        mode=args.mode,
        marker_scale=args.marker_scale,
        marker_follows_content=args.marker_follows_content,
        trace=args.trace,
        menu_bar=args.menu,
        context=args.context,
        snap_elements=args.snap_elements,
    )


def no_command(argv: list[str]) -> bool:
    """Whether `argv` names no command: it is empty, or it starts with a flag of `gazebox run`.

    --help and --version are about gazebox itself and are left to the main
    parser, cut short too (--vers), since argparse takes them that way.
    """
    if not argv:
        return True
    first = argv[0]
    own = first == "-h" or (len(first) > 2 and any(flag.startswith(first) for flag in ("--help", "--version")))
    return first.startswith("-") and not own


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    # A config file with a mistake in it must not stop the commands that do
    # not use it, least of all the one that opens it for editing.
    try:
        in_file, broken = config.read_config(), None
    except config.ConfigError as e:
        in_file, broken = {}, e
    defaults = config.settings_from(in_file)
    parser = build_parser(defaults, in_file)
    # `gazebox` with no command is a run, and takes the flags of one. The word
    # is put in before argparse sees the line: left to itself it would take the
    # value of a flag, the f13 of `gazebox --key f13`, for the command.
    bare = no_command(argv)
    args, unknown = parser.parse_known_args(["run", *argv] if bare else argv)
    if unknown:
        # A plain word after flags that had no command in front: most likely the command, put last.
        misplaced = bare and any(not word.startswith("-") for word in unknown)
        hint = ". A command goes first, as in `gazebox calibrate --camera 1`" if misplaced else ""
        parser.error(f"unrecognized arguments: {' '.join(unknown)}{hint}")
    config.record_python()

    if args.cmd == "config":
        return show_config(in_file, broken, edit=args.edit)
    if args.cmd in ("run", "calibrate", "setup") and broken is not None:
        print(f"gazebox: {broken}", file=sys.stderr)
        return 2
    if args.cmd == "run":
        settings = run_settings(parser, args, defaults)
        return start(settings) if bare else run(settings)
    if args.cmd == "setup":
        return start(dataclasses.replace(defaults, camera_index=args.camera), thorough=True)
    if args.cmd == "calibrate":
        from gazebox.calibration import run_calibration_window

        return _plainly(lambda: run_calibration_window(args.camera, record=args.record))
    if args.cmd == "eval":
        return evaluate(args.file)
    if args.cmd == "skydive":
        from gazebox.skydive import main as skydive_main

        return skydive_main(raw=args.raw, open_app=args.open, settings=defaults)
    if args.cmd == "mcp":
        from gazebox.mcp_server import main as mcp_main

        return mcp_main()
    return doctor(as_json=args.json, fix=args.fix, try_camera=not args.skip_camera)


def start(settings: config.Settings, thorough: bool = False) -> int:
    """What `gazebox` with no command does: see that everything is in place, then start selecting.

    When something is missing (a permission, the face model, a calibration
    for this screen) the walk-through in setup.py deals with it first. With
    nothing missing this is `gazebox run`. `thorough` is `gazebox setup`: the
    walk-through also says what it found in place and tries the hold key.
    """
    from gazebox import setup

    def go() -> int:
        pid = setup.other_instance()
        if pid is not None:
            print(setup.already_running_text(pid))
            return 1
        if not setup.walk(settings, thorough=thorough):
            return 1
        from gazebox.app import run_app

        return run_app(settings)

    return _plainly(go)


def run(settings: config.Settings) -> int:
    from gazebox.app import run_app

    return _plainly(lambda: run_app(settings))


def _plainly(action) -> int:
    """Run `action`. A mistake the user can put right ends with its message and no traceback."""
    from gazebox.hotkey import NoKeyListenerError, UnknownKeyError
    from gazebox.tracker import FaceModelError

    try:
        return action()
    except UnknownKeyError as e:
        print(f"gazebox: {e}.\nSet the key with --key, or as hotkey in {config.config_path()}.", file=sys.stderr)
    except (FaceModelError, NoKeyListenerError) as e:
        print(f"gazebox: {e}", file=sys.stderr)
    except KeyboardInterrupt:  # Ctrl+C while still setting up, before there is an app to quit
        print()
        return 130
    return 1


def show_config(in_file: dict, broken: config.ConfigError | None, edit: bool = False) -> int:
    """`gazebox config`: where the file is and what is in effect. With `edit`, open the file."""
    path = config.config_path()
    if edit:
        return edit_config(path)
    if broken is not None:
        print(f"gazebox: {broken}", file=sys.stderr)
        return 2
    there = "" if path.exists() else "  (not there yet; `gazebox config --edit` creates it)"
    print(f"Config file: {path}{there}\n")
    rows = [(name, config.toml_value(value), source) for name, value, source in config.effective(in_file)]
    name_w = max(len(name) for name, _, _ in rows)
    value_w = max(len(value) for _, value, _ in rows)
    source_w = max(len(source) for _, _, source in rows)
    for name, value, source in rows:
        print(f"  {name:<{name_w}} = {value:<{value_w}}   {source:<{source_w}}   {FLAGS[name]}")
    print("\nA flag given to `gazebox run` overrides the file for that run.")
    return 0


def edit_config(path) -> int:
    """Make sure the config file exists, then open it in the user's text editor (macOS) or say where it is."""
    if not path.exists():
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(config.config_template(), encoding="utf-8")
        except OSError as e:
            print(f"gazebox: cannot create {path}: {e}", file=sys.stderr)
            return 1
        print(f"Created {path}. Every setting in it is commented out; remove the # in front of one to set it.")
    opened = False
    if platform.system() == "Darwin":
        import subprocess

        try:
            opened = subprocess.run(["open", "-t", str(path)], check=False).returncode == 0
        except OSError:
            opened = False
    if opened:
        print(f"Opened {path} in your text editor. Save it, then start gazebox again.")
    else:
        print(f"Edit {path} in a text editor, then start gazebox again.")
    return 0


def evaluate(file: str) -> int:
    """`gazebox eval`: fit a recorded calibration again with this version and print how good the fit is."""
    from gazebox.calibration import CalibrationError, RecordingError, load_recording, recording_text, refit

    try:
        recording = load_recording(file)
        _, report = refit(recording)
    except RecordingError as e:
        print(f"gazebox: {e}", file=sys.stderr)
        return 1
    except CalibrationError as e:
        print(f"gazebox: {file} cannot be fitted: {e}", file=sys.stderr)
        return 1
    print(recording_text(recording, report))
    return 0


def doctor(as_json: bool = False, fix: bool = False, try_camera: bool = True) -> int:
    """`gazebox doctor`: what is in place and what is not. 0 when gazebox is ready to run.

    It only reads: no permission is asked for and nothing is downloaded. The
    camera is switched on for a moment, and only when its permission is on.
    With `fix` the System Settings page of the first permission that is off
    is opened as well.
    """
    from gazebox import permissions, setup

    report = setup.report(try_camera=try_camera)
    said = ""
    if fix:
        name = setup.first_missing_permission(report)
        opened = permissions.open_settings(name) if name else False
        report["fix"] = {"permission": name, "opened": opened}
        host = (report.get("host_app") or {}).get("name") or "your terminal app"
        if name is None:
            said = "Nothing to fix: none of the permissions gazebox needs is off."
        else:
            page = permissions.settings_path(name)
            said = (
                f"Opened {page}. Switch on {host} there, then run `gazebox`."
                if opened
                else f"System Settings did not open. Go to {page} yourself and switch on {host}, then run `gazebox`."
            )
            if report[name] == permissions.NOT_ASKED:
                said += (
                    f"\n{host} is only listed there once macOS has asked about it. "
                    "If it is not, run `gazebox`: it asks."
                )
    if as_json:
        print(json.dumps(report, indent=1))
    else:
        print(setup.doctor_text(report))
        if said:
            print(said)
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
