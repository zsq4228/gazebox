<!-- English. The Chinese file is README.zh-CN.md: change both, and tests/test_readme.py compares them. The figures come from scripts/make_readme_assets.py. -->
<div align="center">
  <img src="docs/assets/logo.svg" width="96" alt="The gazebox logo">
  <h1>gazebox</h1>
  <p><b>A macOS tool that lets you point at things on screen by looking at them, so that Skydive, Codex and Claude Code can tell which thing you mean.</b></p>
  <p>English · <a href="README.zh-CN.md">简体中文</a></p>
  <p>
    <a href="https://github.com/zsq4228/gazebox/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/zsq4228/gazebox/ci.yml?branch=main&label=tests" alt="Tests"></a>
    <img src="https://img.shields.io/badge/platform-macOS-black?logo=apple" alt="Platform: macOS">
    <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10 or later">
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
  </p>
</div>

<!-- demo: replace hero.svg with a recording from a Mac once there is one (docs/assets/demo.gif, about 800 px wide, under 1 MB). docs/assets/README.md says what to record. -->
<p align="center">
  <img src="docs/assets/hero.svg" width="840" alt="Illustration: on a sketched screen a grey disc shows where the eye rests. While right Option is held, a blue box follows it, a little to one side. On release the region stays marked with a magenta frame tagged 'gazebox: this', and the words 'click this' go to Skydive.">
</p>
<p align="center"><sub>An illustration, not a screen recording. The box and the marker are drawn as gazebox draws them. The screen is a sketch, and the grey disc marks where you look: gazebox does not draw it.</sub></p>

gazebox tracks your gaze with the Mac's built-in webcam. A webcam is off by a few centimetres, so gazebox selects a region and not a pixel: hold <kbd>right Option</kbd>, look at something, release. The region is copied to the clipboard and saved with a description of what is in it. While Skydive is running it also stays marked on screen, where Skydive can see it.

## Quick start

You need a Mac with Apple silicon, macOS 13 or later, and its camera. [uv](https://docs.astral.sh/uv/) installs gazebox together with the Python it runs on.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal window, then:

```bash
uv tool install --python 3.12 "gazebox[all] @ https://github.com/zsq4228/gazebox/archive/refs/heads/main.zip"
gazebox
```

The first `gazebox` takes you through what is missing: three macOS permissions for your terminal app (Camera, Input Monitoring, Screen Recording), a 3.8 MB face model, a calibration of about 30 seconds and a test of the key. Later runs start at once. [First run](#first-run) has the details.

While you hold the key, a blue box shows where gazebox thinks you are looking. On release gazebox captures what is inside it. Each start also shows a dot in the middle of the screen. Look at it and tap the key, and gazebox lines itself up with how you are sitting today.

## Use it with Skydive

Skydive is the voice-and-screen mode of the ChatGPT desktop app.

> [!NOTE]
> Skydive loads no plugins and no MCP servers. This was checked against OpenAI's documentation and the shipped app on 2026-12-31. gazebox can only show it things on screen, and this version's marker has not been tried with Skydive yet.

Skydive watches your screen, and its settings have a Custom instructions field. gazebox uses those two things.

1. Run `gazebox skydive` once. Paste the text it prints into the ChatGPT desktop app under Settings > Integrations > Skydive > Custom instructions. It tells Skydive what the marker means.
2. Start `gazebox`. While Skydive is running, each selection stays marked with a magenta frame tagged `gazebox: this`. gazebox notices by itself when Skydive starts or quits.
3. Look at the target, hold <kbd>right Option</kbd>, release. Then tell Skydive what to do: "click this", "what is this".

<p align="center">
  <img src="docs/assets/marker.png" width="720" alt="Two panels. Left, on a white page: a magenta frame tagged 'gazebox: this' around a region with some text, a picture and a button. Right, on a dark page: the same kind of frame closed onto the button alone, tagged 'gazebox: this = Export'.">
</p>
<p align="center"><sub>gazebox's own overlay over a sketched page. Left: the marker on a region. Right: the marker closed onto one control, which needs the optional Accessibility permission.</sub></p>

- The marker stays until your next selection, a tap of the key, or 60 seconds. It goes sooner when what it frames scrolls away or changes. Clicks pass through it.
- Select first, then speak. Skydive often starts acting before you finish the sentence, and it reads mouse movement and typing as you taking over. The hold key may count as typing.
- If Skydive does not go by the frame, name it: "click the thing inside the magenta frame". `--marker-scale 1.5` draws the marker larger. If Skydive still ignores it, please open an issue.
- gazebox can only tell that the Skydive app is running, and that may be all the time once it is installed. To stop the marking, untick Skydive mode in gazebox's menu-bar item or start with `--mode plain`.

## Use it with Codex, ChatGPT and Claude Code

The repository is also a plugin for Codex and the ChatGPT desktop app. It installs into the same app Skydive belongs to, but Skydive never calls it. It serves Codex and ChatGPT tasks, voice in a task included, through four MCP tools that only read what gazebox saved.

```bash
codex plugin marketplace add zsq4228/gazebox
codex plugin add gazebox@gazebox
```

Or run only the first line, restart the ChatGPT desktop app and install gazebox from its plugin directory. Then select something and say "fix this".

| Tool | What the agent gets |
|---|---|
| `get_gaze_selection` | Your latest selection: what gazebox read there, then the crop |
| `wait_for_gaze_selection` | Your next selection, after it has asked you to make one |
| `get_gaze_context` | The whole screen at that moment, with the box framed |
| `list_gaze_selections` | Your recent selections, for "make this match that" |

The plugin does not contain gazebox. It starts the one you installed, and its setup skill takes an agent through installing it. Claude Code uses the same server:

```bash
claude mcp add gazebox -- "$(command -v gazebox)" mcp
```

## What a selection carries

| Part | What it holds | Needs |
|---|---|---|
| Crop | A PNG of the region, also on the clipboard | Screen Recording |
| Screen | A scaled-down picture of the whole screen at that moment | Screen Recording |
| Place | The app, the window title, and the URL or file the window shows | Accessibility for the URL and the file |
| Control | The control under your gaze and the path to it, when it is clear which one. Otherwise a shortlist. | Accessibility |
| Text | The lines of text in the box, nearest to your gaze first | Apple's Vision bindings, which `[all]` installs |

The description is made on your Mac: names come through the macOS accessibility interface, and text is read by Apple's Vision framework.

When it is clear which control you meant, the selection becomes that control. The frame closes onto it, and the tag reads `gazebox: this = Export` for a control named Export. `--no-snap-elements` keeps the box, and `--no-context` keeps the crop alone.

With `--snap`, gazebox asks Claude which thing you meant when it cannot name a control itself. It sends the crop to the Claude API, and the first of up to 3 candidates becomes the selection. Tap the key for the next one, or press <kbd>Esc</kbd> for the whole region. This needs `ANTHROPIC_API_KEY`, and the model is `claude-opus-5-5` unless `--model` names another.

## Why a box and not a cursor

<p align="center">
  <img src="docs/assets/box-scale.svg" width="720" alt="Three views of the same patch of screen, to scale, each with a ruler in degrees. A: the fovea, 1 to 2 degrees across. B: a ring from 2 to 5 degrees around it, with one gaze estimate on it. C: a magenta box around that estimate, which still contains the fovea, and 40 small marks, 38 of them inside the box.">
</p>
<p align="center"><sub>To scale, for an example calibration. The rulers are in degrees of visual angle.</sub></p>

- A: the part of the eye that sees sharply covers 1 to 2 degrees.
- B: a webcam's estimate of where you look is typically 2 to 5 degrees off, a few centimetres on a laptop screen. The dot is one such estimate. The range is what published webcam trackers report. gazebox's own error has not been measured across many people, and calibration tells you yours.
- C: the box around that estimate still holds what you looked at. The small marks are 40 places the real point could be for this estimate: 38 are inside the box and 2 are not.
- The box is sized from the error that calibration measured on you. Its width and height are set so that the box holds what you look at about 95% of the time. That is a calculation and not a count of hits, and it assumes that you sit as you did when you calibrated. Each side stays between 160 px and 0.6 of the screen's height. A coarse calibration hits that limit, and gazebox then says how often to expect a hit.
- The box waits for your gaze to settle and then jumps there, so your eyes do not end up chasing it. A release takes the box that was on screen 80 ms earlier, because the eyes often leave just as the key comes up.
- A double tap of the key brings the start-up dot back. When your head has moved since calibration, the next box is 1.5 times larger and says so.

## First run

`gazebox` with no command looks at what is in place and takes the first step that is missing. At every wait you can skip the step or quit, and the next `gazebox` carries on from there. `gazebox setup` also says what is in place and tries the key. `gazebox doctor` only reports: it asks for no permission and downloads nothing, though it switches the camera on for a moment.

macOS gives permissions to the app you start gazebox from, such as Terminal or iTerm, and not to gazebox. gazebox names that app and, for Input Monitoring and Screen Recording, opens the right page of System Settings. For the camera, macOS shows a prompt of its own.

| Permission | What gazebox does with it | Needed |
|---|---|---|
| Camera | Follows your gaze | yes |
| Input Monitoring | Notices the key while another app is in front. It keeps no record of any key. | yes |
| Screen Recording | Captures the region you select | yes |
| Accessibility | Names the control you looked at, and the page or file | no, and the first run does not ask for it |

To get control names, switch Accessibility on for the same app under System Settings > Privacy & Security > Accessibility and start gazebox again.

<p align="center">
  <img src="docs/assets/calibration.svg" width="480" alt="The calibration screen: 17 numbered dots spread over a dark screen.">
</p>
<p align="center"><sub>The 17 calibration dots at their real positions, numbered in the order they appear. On the real screen one dot shows at a time, and it is smaller.</sub></p>

Every dot is used for the fit and also tests it: its error is measured with a model fitted on the other 16. Calibrate again when the screen, the lighting or your seat changes, with `gazebox calibrate` or Recalibrate in the menu-bar item. That item also pauses tracking, which switches the camera off.

## How it works

```mermaid
flowchart TD
    lm["MediaPipe face landmarks from the webcam<br/>478 points, irises included"]
    lm --> feat["Iris offsets, face position,<br/>head yaw and pitch"]
    feat --> reg["Ridge regression fitted in calibration,<br/>plus today's re-centre offset"]
    reg --> live["Box on the median of 0.35 s,<br/>with a dead zone"]
    live --> shot["On release: screenshot of the box<br/>shown 80 ms earlier"]
    shot --> clip["Clipboard and marker"]
    shot --> read["Place and control, then text,<br/>kept for the MCP tools"]
```

The crop is saved, copied and marked as soon as the key comes up. The description follows: the accessibility lookup gets 0.25 seconds, and text recognition runs beside it and gets 2 seconds.

## Options

`gazebox config` lists the settings the config file can hold, each with its value and where it came from. `gazebox config --edit` creates `~/.gazebox/config.toml`, with every setting explained and commented out. A flag overrides the file for one run and goes straight after `gazebox`, as in `gazebox --snap`.

| In `config.toml` | Flag | What it sets | Default |
|---|---|---|---|
| `hotkey` | `--key` | The key to hold: `right_option`, `right_command`, `f13`, or one character | `right_option`, listed as `alt_r` |
| `mode` | `--mode` | Marking for Skydive: `auto` while it runs, `skydive` always, `plain` never | `auto` |
| `pin_seconds` | `--pin` | How long a marker stays at most, for any agent that watches the screen. 0 is no marker. | 60 while marking for Skydive |
| `marker_scale` | `--marker-scale` | The marker's size. 1 is a 6 px line and a 20 pt tag on a laptop screen. | 1 |
| `snap_elements` | `--no-snap-elements` | Let the selection become the control you looked at | on |
| `context` | `--no-context` | Keep the screen picture and the description with each selection | on |
| `snap` | `--snap` | Ask Claude to pick the target in the box | off |
| `warp` | `--warp` | Move the pointer to each selection, for tools that go by the pointer. Never while gazebox marks selections for Skydive. | off |
| `box_coverage` | `--box-coverage` | How often the box should hold what you look at | 0.95 |

`gazebox run --help` lists the rest.

## Privacy

| What | Where it goes | When |
|---|---|---|
| Camera frames | Worked on in memory on your Mac by MediaPipe. Never stored, never sent. | While gazebox tracks |
| Selections: the crop, the screen picture, the description | `~/.gazebox/selections`, the last 50. The crop also goes to the clipboard. | Every selection |
| The screen under a marker | Looked at about twice a second, in memory only | While a marker is up |
| Gaze points, head position and turn, key timing and the box. No pixels, no key names. | `~/.gazebox/traces`, the newest 200 | Only with `--trace` |
| Gaze features, face landmarks and head pose. No image. | `~/.gazebox/recordings` | Only with `gazebox calibrate --record` |
| The crop | The Anthropic API | Only with `--snap` |
| The selection, and the screen picture when asked for | The agent that calls the MCP tools | Only when it calls them |

gazebox sends nothing to Skydive: Skydive sees its own view of your screen, with the marker on it. With Accessibility off, gazebox sends no accessibility message to any app. With it on, it reads the controls under your gaze, changes nothing in other apps, and never reads what a password field holds. Its only download is the face model, once.

## Status and known limits

The macOS code runs in CI on real macOS 15 and macOS 26: the overlay in screen captures, key listening, reading controls and text, and a whole selection from key press to marker with a simulated camera. CI has no camera, cannot answer permission prompts and has no Skydive. The author tests those by hand on a Mac, and has not yet done so for this version.

<p align="center">
  <img src="docs/screenshots/ci-macos26-marker.png" width="480" alt="A macOS window with a button labelled Export report. A thick magenta frame surrounds the button, tagged 'gazebox: this = Export report'.">
</p>
<p align="center"><sub>A real screenshot from CI on macOS 26. A simulated camera looked 40 px beside the button, and the marker closed onto it.</sub></p>

- Primary display only. A calibration belongs to one screen size.
- The overlay may not show over a full-screen app in its own Space.
- <kbd>Esc</kbd> also reaches the app you are using. gazebox does not intercept keys.
- The marker shows in your own screenshots and recordings.
- Light from behind you and reflections on glasses make tracking much worse.
- In a dense toolbar no control is clearly ahead of the rest, and you get the box and a shortlist.
- A marker stays when most of what it frames is unchanged, and a video under it never clears it.

## Troubleshooting

<details>
<summary>The box sits away from what I look at</summary>

Double-tap the key and look at the dot. If that does not help, run `gazebox calibrate` with your head where it will be while you work.
</details>

<details>
<summary>Nothing happens when I hold the key</summary>

Run `gazebox doctor`. Usually Input Monitoring is off for the terminal app, or the app has not been quit and opened again since it was switched on. Secure Keyboard Entry also blocks the key. In Terminal it is in the Terminal menu.
</details>

<details>
<summary>The capture shows only the desktop picture</summary>

Screen Recording is off for the app gazebox was started from. Switch it on under System Settings > Privacy & Security > Screen & System Audio Recording (Screen Recording on older macOS), then quit that app and open it again.
</details>

## Related projects

As of 2026-12-31:

- [Fovea](https://hellofovea.com/) is a commercial Mac app. You look, say "this", and the agent gets a screenshot with the spot marked.
- [gaze-bridge](https://github.com/youfoundbruno/gaze-bridge) is open source: webcam gaze, a key to hold while you speak, snapping to controls, and an MCP server with a history tool.
- [GazeLab](https://github.com/jocelynjia0201/GazeLab) is an open-source Swift app that draws a gaze ring and a frame for Skydive, and keeps a log of its tests with Skydive. It also has an MCP server.
- [GazeMirror](https://github.com/jscholler/GazeMirror) shows Skydive a floating mini-map with a dot where you look.
- [Pinpoint](https://github.com/Ayush0054/pinpoint) draws a ring in place for Skydive and exposes it as an accessibility element.

gazebox differs in how large the selection is: the box is sized from the error that calibration measured on you. Like GazeLab, it is open source and has both a marker for an agent that watches the screen and an MCP server for agents that call tools.

## Roadmap

- More than one display.
- An editor plugin that turns a selection into a file and line.
- Two-step zoom for dense interfaces: look, the region enlarges, look again.
- Passing the selection to Skydive directly, if Skydive comes to support plugins.

## Development

```bash
git clone https://github.com/zsq4228/gazebox.git && cd gazebox
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The tests need no camera, no screen and no Mac. [CONTRIBUTING.md](CONTRIBUTING.md) covers the figures and what to attach to a report. [CHANGELOG.md](CHANGELOG.md) lists what changed in each version.

## Acknowledgements

gazebox is built on [MediaPipe](https://ai.google.dev/edge/mediapipe) (Apache-2.0) and [Qt for Python](https://doc.qt.io/qtforpython-6/) (LGPL). Letting gaze get near and something else finish is the idea of MAGIC pointing (Zhai, Morimoto and Ihde, 1999) and the Bubble Cursor (Grossman and Balakrishnan, 2005). It also uses the One Euro filter (Casiez, Roussel and Vogel, 2012).

## License

MIT. See [LICENSE](LICENSE).
