"""Command line: gazebox calibrate | run | ask | mcp | doctor."""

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
    run.add_argument("--review-timeout", type=float, default=defaults.review_timeout_s)
    run.add_argument("--show-gaze", action="store_true", help="draw a debug dot at the gaze point")
    run.add_argument("--warp", action="store_true", help="move the mouse pointer to each selection")
    run.add_argument(
        "--freefall", action="store_true", help="work with Freefall: --warp plus push-to-talk hints"
    )

    ask = sub.add_parser("ask", help="send your latest selection plus an instruction to Freefall")
    ask.add_argument("instruction", help='what to do with it, e.g. "click it" or "explain this"')
    ask.add_argument("--mode", choices=["dry-run", "background", "drive", "guide"], help="Freefall input mode")
    ask.add_argument("--provider", help="Freefall model, vendor:model (e.g. ollama:qwen3-vl:4b)")
    ask.add_argument("--wait", action="store_true", help="wait for the task to finish")
    ask.add_argument("--max-age", type=float, default=300, help="ignore selections older than this (s)")
    ask.add_argument("--no-move", action="store_true", help="don't move the pointer to the selection")

    sub.add_parser("mcp", help="run the MCP server (stdio) for Claude Code")
    sub.add_parser("doctor", help="check camera, model, calibration and permissions")

    args = parser.parse_args(argv)

    if args.cmd == "calibrate":
        from gazebox.calibration import run_calibration_window

        return run_calibration_window(args.camera)
    if args.cmd == "run":
        from gazebox.app import run_app

        settings = config.Settings(
            camera_index=args.camera,
            hotkey=args.key,
            snap=args.snap,
            model=args.model,
            effort=args.effort,
            review_timeout_s=args.review_timeout,
            show_gaze=args.show_gaze,
            warp=args.warp or args.freefall,
            freefall=args.freefall,
        )
        return run_app(settings)
    if args.cmd == "ask":
        from gazebox.freefall import ask as freefall_ask

        return freefall_ask(
            args.instruction,
            mode=args.mode,
            provider=args.provider,
            wait=args.wait,
            max_age=args.max_age,
            move_pointer=not args.no_move,
        )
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
