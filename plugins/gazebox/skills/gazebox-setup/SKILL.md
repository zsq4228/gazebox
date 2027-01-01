---
name: gazebox-setup
description: Install gazebox on the user's Mac and get it working (install, first run, macOS permissions, calibration, a first selection), or repair a setup that stopped working. Use right after the gazebox plugin is installed, when the user asks to set up, calibrate or troubleshoot gazebox or to use it with Skydive, and when the gazebox MCP tools are missing or fail to start. Do not use to fetch what the user is looking at.
---

# Set up gazebox

gazebox is a command-line tool for macOS 13 or later on Apple silicon. It
tracks gaze with the webcam: the user looks at something, holds right Option
and releases, and the region they looked at is saved. This plugin's MCP server
reads those saved selections. The plugin does not contain gazebox itself, so
gazebox has to be installed and running on the Mac.

Take one step at a time and wait for its result. You can run steps 1 and 2
yourself. From step 3 on, the user types the commands in their own terminal app
and tells you what they print: macOS gives its permissions to the app a command
is typed in, the calibration fills the screen, and gazebox keeps running.

## Steps

1. See what is there: `gazebox doctor --json`. If the command is not found but
   `~/.gazebox/python` exists, run it from that folder, not from the project:
   `(cd ~/.gazebox && "$(head -n 1 python)" -m gazebox doctor --json)`. Its permissions
   and `ready` are for `host_app`, the app it ran in: use them only if that is
   the user's terminal app. If `ready` is true, go to step 5. If `running_pid`
   is null, gazebox is not running: have the user type `gazebox` first.
2. Install it if it is missing, as a tool of its own. Do not clone it into
   the user's project or make a virtualenv there.

   ```bash
   uv tool install --python 3.12 "gazebox[all] @ https://github.com/zsq4228/gazebox/archive/refs/heads/main.zip"
   ```

   If uv is missing, `curl -LsSf https://astral.sh/uv/install.sh | sh`
   installs it; a new terminal window then finds it. Someone who runs gazebox
   from a clone updates the clone and runs `pip install -e ".[all]"` there.
3. `gazebox`, typed by the user. With no command it goes through whatever is
   missing and then starts: the Camera permission, the face model (3.8 MB),
   a calibration of 17 dots (about 30 seconds), the Input Monitoring
   permission, a test of the key, and the Screen Recording permission. macOS
   asks about the camera in a prompt with Allow. For the other two, gazebox
   opens the right page of System Settings and names the app to switch on.
   `s` and Enter skips a step, `q` and Enter quits; running `gazebox` again
   carries on. When it says to quit the terminal app and open it again, that
   is what Input Monitoring needs to take effect.
4. gazebox now runs, and stays running in that terminal window. A dot shows
   in the middle of the screen: the user looks at it and taps right Option
   (Esc skips it). While they hold right Option and look at something, a box
   appears. Releasing selects. `gazebox run` starts it without the checks.
5. Check the whole path: ask the user to select something, then call
   `get_gaze_selection`. If this chat has no gazebox tools, the server was not
   found when the chat started. Start a new chat now that gazebox has run.

`gazebox doctor` prints the same report for a person, and only reads. Lines
marked `todo` are what running `gazebox` deals with. Lines marked `FAIL` need
the user, and each says what to do. Accessibility is optional and gazebox
never asks for it: with it on for the terminal app, a selection also names
the control the user looked at. `gazebox calibrate` repeats the calibration,
which is worth doing when the lighting, the seat or the screen has changed.

## Skydive

Skydive does not load plugins or MCP servers, so it never calls this plugin's
tools. gazebox reaches it through the screen instead: while Skydive is
running, it leaves a magenta frame tagged "gazebox: this" on each selection,
and Skydive sees that frame like anything else on screen.

For a user who wants gazebox with Skydive, run `gazebox skydive` and follow
what it prints. It gives the text to paste into Skydive's Custom instructions
(ChatGPT desktop app > Settings > Integrations > Skydive). After that plain
`gazebox` is enough. The user selects first and speaks second, for example
"click this". A tap of right Option clears the marker.

## If something fails

- No box while holding right Option: gazebox is not running, or the terminal
  app lacks Input Monitoring, or it has not been quit and opened again since
  that was switched on. `gazebox doctor`, typed there, says which.
- A capture shows only the wallpaper: the terminal app lacks Screen Recording.
- The box sits far from where they look: double-tap right Option and look at
  the dot. If that does not help, run `gazebox calibrate` with the head where
  it will be while working.
- The MCP server does not start: gazebox has to have run once, which records
  where it is installed. Then start a new chat. `GAZEBOX_BIN`, set to the
  gazebox executable in the environment Codex is started from, overrides it.
