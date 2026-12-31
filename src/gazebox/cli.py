"""Command line: gazebox calibrate | run | skydive | mcp | doctor."""

from __future__ import annotations

import argparse
import os
import platform
import sys

from gazebox import __version__, config


def main(argv: list[str] | None = None) -> int:
    defaults = config.Settings()
    parser = argparse.ArgumentParser(prog="gazebox", description=__doc__)
    parser.add_argument("--version", action="version", version=f"gazebox {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    cal = sub.add_parser("calibrate", help="look at dots to fit your gaze model (about 30 s)")
    cal.add_argument("--camera", type=int, default=defaults.camera_index)

    run = sub.add_parser("run", help="start the overlay; hold the key and look to select")
    run.add_argument("--camera", type=int, default=defaults.camera_index)
    run.add_argument("--key", default=defaults.hotkey, help="pynput key name (default alt_r = right Option)")
    run.add_argument("--snap", action="store_true", help="ask Claude to pick the target inside the box")
    run.add_argument("--model", default=defaults.model, help="Claude model for --snap")
    run.add_argument("--effort", default=defaults.effort, choices=["low", "medium", "high"])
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
        choices=["steady", "drag"],
        help="how the box moves while you hold. steady (default): it waits for your gaze to settle, "
        "then jumps there, and you get the box you saw. drag: it follows at once and trails behind, "
        "and you get the spot your gaze settled on, a little ahead of that box",
    )
    run.add_argument(
        "--no-chord-cancel",
        action="store_true",
        help="keep a hold going when another key is pressed (normally it is dropped, "
        "so that typing with the key is not taken for a selection)",
    )
    run.add_argument(
        "--no-recenter",
        action="store_true",
        help="skip the dot shown at start-up: look at it and tap the key, and it lines the gaze estimate up "
        "with how you sit today (a double tap of the key still re-centres)",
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
    run.add_argument("--warp", action="store_true", help="move the mouse pointer to each selection")
    run.add_argument(
        "--pin",
        type=float,
        default=None,
        metavar="SECONDS",
        help="keep a marker on each selection this long, for agents that watch the screen",
    )
    run.add_argument(
        "--skydive",
        action="store_true",
        help=f"work with OpenAI Skydive: same as --pin {config.SKYDIVE_PIN_S:.0f}, plus hints",
    )

    sky = sub.add_parser("skydive", help="print the custom instructions to paste into Skydive")
    sky.add_argument("--raw", action="store_true", help="print only the instruction text")

    sub.add_parser("mcp", help="run the MCP server (stdio) for Codex, ChatGPT and Claude Code")
    sub.add_parser("doctor", help="check camera, model, calibration and permissions")

    args = parser.parse_args(argv)
    config.record_python()

    if args.cmd == "calibrate":
        from gazebox.calibration import run_calibration_window

        return run_calibration_window(args.camera)
    if args.cmd == "run":
        from gazebox.app import run_app

        if not 0.0 < args.box_coverage < 1.0:
            parser.error("--box-coverage must be between 0 and 1, for example 0.95")
        if not 0.0 < args.box_max_frac <= 1.0:
            parser.error("--box-max-frac must be above 0 and at most 1, for example 0.6")
        settings = config.Settings(
            camera_index=args.camera,
            hotkey=args.key,
            snap=args.snap,
            model=args.model,
            effort=args.effort,
            review_timeout_s=args.review_timeout,
            box_follow=args.box_follow,
            box_coverage=args.box_coverage,
            box_max_frac=args.box_max_frac,
            recenter="off" if args.no_recenter else defaults.recenter,
            double_tap_s=max(0.0, args.double_tap),
            posture_threshold=max(0.0, args.posture_threshold),
            chord_cancel=not args.no_chord_cancel,
            show_gaze=args.show_gaze,
            warp=args.warp,
            pin_s=max(0.0, args.pin) if args.pin is not None else (config.SKYDIVE_PIN_S if args.skydive else 0.0),
            skydive=args.skydive,
        )
        return run_app(settings)
    if args.cmd == "skydive":
        from gazebox.skydive import main as skydive_main

        return skydive_main(raw=args.raw)
    if args.cmd == "mcp":
        from gazebox.mcp_server import main as mcp_main

        return mcp_main()
    return doctor()


def doctor() -> int:
    ok = True

    def line(good: bool, text: str) -> None:
        nonlocal ok
        ok = ok and good
        print(("  ok   " if good else "  FAIL ") + text)

    print(f"gazebox {__version__} on {platform.system()} {platform.release()}, Python {sys.version.split()[0]}")
    print(f"data dir: {config.home()}")

    try:
        from gazebox.tracker import ensure_face_model

        line(True, f"face model: {ensure_face_model()}")
    except Exception as e:
        line(False, f"face model download failed: {e}")

    try:
        import cv2

        cap = cv2.VideoCapture(0)
        opened = cap.isOpened()
        cap.release()
        line(opened, "camera 0 opens" if opened else "camera 0 did not open (Camera permission?)")
    except Exception as e:
        line(False, f"camera check failed: {e}")

    try:
        from gazebox.capture import grab_primary

        frame = grab_primary()
        line(True, f"screen capture {frame.shape[1]}x{frame.shape[0]} px")
    except Exception as e:
        line(False, f"screen capture failed: {e}")

    path = config.calibration_path()
    if path.exists():
        from gazebox.model import GazeModel

        m = GazeModel.load(path)
        err = f"{m.error_px:.0f} px" if m.error_px else "unknown"
        line(True, f"calibration found, error {err}")
    else:
        line(False, "no calibration yet: run `gazebox calibrate`")

    has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    print(
        "  info " + ("Claude credentials found in env" if has_key else
                     "no ANTHROPIC_API_KEY in env (only needed for --snap; `ant auth login` also works)")
    )
    if platform.system() == "Darwin":
        print(
            "  info macOS permissions for your terminal app (System Settings > Privacy & Security):\n"
            "       Camera, Screen Recording, Accessibility and Input Monitoring (for the hotkey)."
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
