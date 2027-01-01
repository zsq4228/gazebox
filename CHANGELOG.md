# Changelog

What changed in each version of gazebox, newest first. Dates are year-month-day.

## Unreleased

## 0.4.0 - 2027-01-01

gazebox runs on macOS 13 or later on Apple silicon. It no longer needs the Accessibility permission: Camera, Input Monitoring and Screen Recording are enough. A calibration made with 0.3 still loads and gives a square box. Calibrate again to get a box sized on each axis.

### Added

- `gazebox` with no command takes a new Mac from nothing to running. It goes through the Camera permission, the face model, the calibration, Input Monitoring, a test of the key and Screen Recording, names the app macOS gives each permission to and, for Input Monitoring and Screen Recording, opens the right page of System Settings. `s` and Enter skips a step, `q` and Enter quits, and the next `gazebox` carries on from there. `gazebox setup` does the same, and also says what is in place and tries the key. Where there is no terminal to answer in, as when an agent runs it, `gazebox` says what is missing and asks macOS for nothing.
- Skydive mode needs no flag. While the Skydive app is running, each selection stays marked, and gazebox notices by itself when Skydive starts or quits. `--mode auto`, `skydive` or `plain` sets it, as does `mode` in the config file or Skydive mode in the menu.
- Each selection says what it is. Besides the crop it keeps a scaled-down picture of the whole screen, the app and window, the URL or file, the control under your gaze when one is clearly ahead, and the text in the box. All of it is read on your Mac. Control names, the URL and the file need the Accessibility permission, which is optional. `--no-context` keeps the crop alone.
- When it is clear which control you looked at, the selection becomes that control. The marker closes onto it and its tag names it, as in `gazebox: this = Export report`. `--no-snap-elements` keeps the box.
- A menu bar item: pause and resume (the camera is off while paused), re-centre, recalibrate, Skydive mode, open the config file, quit. With it, gazebox has no Dock icon. `--no-menu` runs without it.
- A config file, `~/.gazebox/config.toml`. `gazebox config` lists every setting the config file can hold, with its value and where it comes from, and `gazebox config --edit` creates the file with every setting explained. `gazebox --snap` and other flags work without the word `run`.
- Re-centre. A dot in the middle of the screen measures how far the estimate is off today, from one look. It is shown at start-up, and a double tap of the key brings it back.
- gazebox notices when your head has moved since calibration. The next box is then larger and says "You have moved since calibrating."
- The MCP server has four tools, all read-only: `get_gaze_selection`, `wait_for_gaze_selection`, `get_gaze_context` and `list_gaze_selections`. A result is what gazebox read at the selection, as text, followed by the crop. The plugin gained a setup skill.
- `gazebox doctor --json` prints the report as one JSON object, `--fix` opens the System Settings page of the first permission that is off, and `--skip-camera` leaves the camera alone.
- `--trace` writes a small file about every selection (gaze points, head position and turn, key timing, the box; no pixels, no key names), so that a selection that missed can be replayed. `gazebox calibrate --record` saves what the camera measured during a calibration, without any image, and `gazebox eval FILE` fits it again.
- `--marker-scale` sets the marker's size, and `--no-marker-follows-content` keeps a marker up whatever is under it.
- `--hotkey-backend` chooses the key listener, and the key can be written `right_option`, `right_command`, `right_control` or `right_shift`.
- `gazebox skydive --open` also opens Skydive.
- `GAZEBOX_FACE_MODEL` names a face model file you already have, and nothing is downloaded.
- Installing with `uv tool install`, which needs no Python set up beforehand. The Qt download is a quarter of what it was.
- Figures in the README, and the README in Chinese as a file of its own, `README.zh-CN.md`.
- gazebox says so when Screen Recording is off: in the terminal at start, in the menu, and on screen with each selection, whose picture then shows only the desktop picture.
- A calibration made with `gazebox calibrate` in another terminal is taken up by the gazebox that is running, with no restart.

### Changed

- Each start shows a dot in the middle of the screen. Look at it and tap the key, and gazebox lines itself up with how you are sitting. Esc skips it, and it goes away by itself after 20 seconds. `--no-recenter` turns it off.
- The box is no longer square. Its width and height each come from the error that calibration measured on that axis, so that the box holds what you look at about 95% of the time. It is usually taller than wide. Each side stays between 160 px and 0.6 of the screen's height. Before, it was a square of three times the error.
- The box waits for your gaze to settle and then jumps there, and a release captures the box you saw. It stays still under a still gaze, also when the signal is jittery. Before, it trailed behind your gaze. `--box-follow drag` brings that back.
- Calibration fits all 17 dots and tests every one of them with a model fitted on the others. Before, 13 were fitted and 4 tested. Frames in which the eyes were plainly elsewhere are dropped, and a dot that got too few frames is shown once more.
- With `--snap`, the first candidate is taken at once. A tap takes the next one and Esc goes back to the whole region. Before, you waited 2 seconds to accept. Claude is only asked when gazebox could not name a control itself. It gets 30 seconds to answer, and a request that was cancelled no longer holds up the next one, or gazebox when it quits. When you have copied something else while Claude was looking, your clipboard is left alone.
- The marker has a thicker line and a larger tag, and both grow on a larger screen. For Skydive it stays up to 60 seconds, not 20. It also goes when what it frames scrolls away or changes.
- Esc no longer clears the marker. A tap of the key does. Esc still cancels a hold, goes back to the whole region while candidates are on screen, and skips the dot.
- `--warp` never moves the pointer while selections are marked for Skydive. It works without the Accessibility permission.
- A hold longer than 15 seconds is dropped, and so is a hold during which another key is pressed, so that typing with right Option is not taken for a selection. The overlay says which of the two it was. `--no-chord-cancel` turns the second off, and `--max-hold` moves the limit or, with 0, takes it away. In the config file these are `chord_cancel` and `max_hold_seconds`.
- `gazebox doctor` only reads. It no longer downloads the face model; `gazebox` does, with a progress line and a check of the file.
- `gazebox skydive` prints a new text for Skydive's Custom instructions. Paste it again; the old one still works.
- A second `gazebox` says that one is already running and exits.
- The data folder is made for your user alone when gazebox creates it. One that is there already keeps its permissions.

### Fixed

- A quick look, press and release captured the place you had looked at before. A release now never uses gaze from before the key went down.
- The text under the box or the dot was cut short with some fonts.
- Starting gazebox took the keyboard away from the terminal it was started in, so that Ctrl+C did nothing until the terminal was clicked. The app that was in front now stays in front.
- The MCP server told the agent to have you hold right Option whatever your key was. It now names the key in the config file.
- On a network that blocks the face model's server, the first run waited for minutes. It now gives up after a minute and says how to supply the file yourself.

## 0.3.0 - 2026-12-25

### Added

- Skydive mode. `gazebox run --skydive` leaves a marker on each selection: a magenta frame tagged `gazebox: this`. Skydive watches the screen, so it can see which thing you mean when you say "click this". The marker stays for 20 seconds. A tap of the key, Esc or a new selection clears it. Clicks pass through it. Skydive reads pointer movement as you taking over, but in this version `--skydive` did not stop `--warp` from moving the pointer when both were given.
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
