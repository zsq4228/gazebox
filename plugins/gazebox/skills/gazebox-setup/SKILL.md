---
name: gazebox-setup
description: Install gazebox on the user's Mac and get it working (install, gazebox doctor, macOS permissions, calibration, a first selection), or repair a setup that stopped working. Use right after the gazebox plugin is installed, when the user asks to set up, calibrate or troubleshoot gazebox or to use it with Skydive, and when the gazebox MCP tools are missing or fail to start. Do not use to fetch what the user is looking at.
---

# Set up gazebox

gazebox is a command-line tool for macOS. It tracks gaze with the webcam: the
user looks at something, holds right Option and releases, and the region they
looked at is saved. This plugin's MCP server reads those saved selections. The
plugin does not contain gazebox itself, so gazebox has to be installed and
running on the Mac.

Take one step at a time and wait for its result. You can run steps 1 and 2
yourself. From step 3 on, have the user run the commands in their own terminal
app and tell you what they print: macOS grants camera, screen and keyboard
access per app, `gazebox calibrate` opens a full-screen window, and
`gazebox run` keeps running.

## Steps

1. See what is there: `gazebox --version`. If the command is not found but
   `~/.gazebox/python` exists, gazebox lives in a virtualenv. Run it as
   `"$(head -n 1 ~/.gazebox/python)" -m gazebox --version`.
2. Install it if it is missing. It needs macOS and Python 3.10 or later:

   ```bash
   git clone https://github.com/zsq4228/gazebox.git && cd gazebox
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e ".[all]"
   ```

   A new terminal tab needs `source .venv/bin/activate` again, from the
   gazebox folder, before `gazebox` is found.
3. `gazebox doctor`. It downloads the face model, checks the camera, screen
   capture and calibration, and records where gazebox is installed so that
   this plugin can start it. Deal with every line marked FAIL before going on.
4. Permissions. In System Settings > Privacy & Security the terminal app needs
   Camera, Screen Recording, Accessibility and Input Monitoring. Only the user
   can grant them. Have them quit and reopen the terminal afterwards, then run
   `gazebox doctor` again.
5. `gazebox calibrate`. The user follows 17 dots for about 30 seconds, and it
   reports the error at the end. Calibrate again whenever the lighting, the
   seat or the screen changes.
6. `gazebox run`, left running in its own terminal tab. While the user holds
   right Option and looks at something, a box appears. Releasing selects.
7. Check the whole path: ask the user to select something, then call
   `get_gaze_selection`. If this chat has no gazebox tools, the server was not
   found when the chat started. Start a new chat once step 3 has run.

## Skydive

Skydive does not load plugins or MCP servers, so it never calls this plugin's
tools. gazebox reaches it through the screen instead: it leaves a magenta
frame tagged "gazebox: this" on each selection, and Skydive sees that frame
like anything else on screen.

For a user who wants gazebox with Skydive, run `gazebox skydive` and follow
what it prints. It gives the text to paste into Skydive's Custom instructions
(ChatGPT desktop app > Settings > Integrations > Skydive) and the command that
starts gazebox in Skydive mode. The user then selects first and speaks second,
for example "click this".

## If something fails

- No box while holding right Option: gazebox is not running, or the terminal
  lacks Accessibility or Input Monitoring.
- The capture shows only the wallpaper: the terminal lacks Screen Recording.
- The box sits far from where they look: run `gazebox calibrate` again, with
  the head where it will be while working.
- The MCP server does not start: run `gazebox doctor` once, which records
  where gazebox is installed, then start a new chat. `GAZEBOX_BIN`, set to the
  gazebox executable in the environment Codex is started from, overrides the
  search.
