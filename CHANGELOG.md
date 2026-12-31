# Changelog

What changed in each version of gazebox, newest first. Dates are year-month-day.

## Unreleased

## 0.3.0 - 2026-12-25

### Added

- Skydive mode. `gazebox run --skydive` leaves a marker on each selection: a magenta frame tagged `gazebox: this`. Skydive watches the screen, so it can see which thing you mean when you say "click this". The marker stays for 20 seconds. A tap of the key, Esc or a new selection clears it. Clicks pass through it, and the pointer is left where it is, because Skydive reads pointer movement as you taking over.
- `gazebox run --pin SECONDS` keeps the marker for a time you choose, for any agent that watches the screen.
- `gazebox skydive` prints the custom instructions that tell Skydive what the marker means. On a Mac it also copies them to the clipboard.
- A plugin for Codex and the ChatGPT desktop app in `plugins/gazebox`, with a skill and the MCP server. The repository works as a plugin marketplace: `codex plugin marketplace add zsq4228/gazebox`.
- gazebox records which Python it runs under in `~/.gazebox/python`. The plugin uses it to find gazebox when the app was started from the Dock, so an install in a virtualenv works.

### Changed

- The README is rewritten, in Chinese and English.

### Removed

- The Freefall integration: `gazebox ask` and `gazebox run --freefall`. `--warp` stays.

## 0.2.0 - 2026-12-21

### Added

- `gazebox run --warp` moves the pointer to each finished selection, so any tool that treats the pointer as "here" gets the place you looked at.
- `gazebox run --freefall` turned on `--warp` and printed hints for Freefall, whose spoken commands such as "click" then acted on what you had looked at.
- `gazebox ask "instruction"` handed the latest selection to Freefall together with an instruction. `--provider`, `--mode` and `--wait` were passed through.
- The README in Chinese as well as English.

## 0.1.0 - 2026-12-18

First version.

### Added

- `gazebox run`: hold right Option, look at something, release. The region around your gaze is captured, copied to the clipboard and saved in `~/.gazebox/selections`, which keeps the last 50.
- `gazebox calibrate`: follow 17 dots for about 30 seconds. The result is a gaze model and a measured error, and the selection box is sized from that error.
- The box follows your gaze with a dead zone, so your eyes do not end up chasing it. On release, the selection uses where you were looking over the previous 0.35 seconds and ignores the last 80 milliseconds.
- `gazebox run --snap` asks Claude to pick the most likely target inside the box. Tap the key for the next candidate, wait 2 seconds to accept, press Esc to cancel.
- `gazebox mcp`: an MCP server with one tool, `get_gaze_selection`, so Claude Code can fetch the region you looked at.
- `gazebox doctor` downloads the face model and checks the camera, screen capture and calibration.
- `--key` to use another key, `--camera` to use another camera, and `--show-gaze` to draw a debug dot.
- Tests that need no camera and no screen.
