# gazebox

Look at something on your screen, hold a key, and hand *that* to AI.

gazebox turns your Mac's built-in webcam into a rough gaze pointer. It does not try
to find the exact pixel you are looking at, because webcams can't, and human gaze
is a patch rather than a point. It draws a box around where you are looking. When
you release the key, the box is captured. With `--snap`, Claude proposes the
element inside the box you most likely meant, and you accept it or tap to the next
one.

```
hold ⌥ (right Option)      a box follows your gaze
release                    the region is captured → clipboard + ~/.gazebox
  with --snap              Claude highlights the most likely target in the box
    tap ⌥                  next candidate
    wait 2 s               accept → clipboard + ~/.gazebox
    Esc                    cancel
```

Then you can paste it anywhere, or let Claude Code fetch it through the bundled
MCP server ("fix *this*").

> **Status: v0.1 prototype.** The geometry, regression, filtering, key handling,
> AI snapping and MCP server are covered by tests. Gaze accuracy, macOS
> permissions and the overlay on a real Mac display are the parts most likely to
> need tuning. Issues and PRs welcome.

## Why a box (and not a cursor)

- **Gaze is a patch, not a point.** The fovea covers about 1–2° of visual angle,
  and the eyes drift even during a fixation.
- **Webcam gaze is worse still.** It is typically off by 2–5°, a few centimetres on a
  laptop screen. gazebox measures your own error during calibration and sizes the
  box from it.
- **The last bit of precision comes from meaning, not motor control.** This is
  in the spirit of MAGIC pointing (Zhai et al., 1999), where gaze gets you near and
  the hand finishes, and of the Bubble Cursor (Grossman & Balakrishnan, 2005),
  where the target is the nearest one rather than the exact pixel. Here an AI
  model finishes the job by picking the *semantically* nearest thing: a whole
  function, a button, a paragraph.
- **The box doesn't chase your eyes.** The box only moves when your gaze leaves a dead
  zone, so it does not pull your eyes after it.
- **Selection uses where you were looking, not where you look at release.** On
  release, gazebox takes the median gaze over the preceding ~0.35 s and ignores
  the last ~80 ms, when the eyes often move away.

## Install (macOS)

Requires Python 3.10+.

```bash
git clone https://github.com/zsq4228/gazebox.git && cd gazebox
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"        # core + Claude snap + MCP server
gazebox doctor                 # downloads the face model and checks permissions
```

Grant these to **your terminal app** in *System Settings → Privacy & Security*:

| Permission | Why |
|---|---|
| Camera | gaze tracking |
| Screen Recording | capturing the selected region |
| Accessibility + Input Monitoring | the global hold-to-select key |

Restart the terminal after granting them.

## Use

```bash
gazebox calibrate              # follow 17 dots (~30 s); prints your accuracy
gazebox run                    # hold right Option, look, release
gazebox run --snap             # + Claude picks the target inside the box
gazebox run --key f13          # any pynput key name, or a single character
gazebox run --show-gaze        # debug dot (expect your eyes to chase it)
```

Recalibrate when the lighting, your seat or the screen setup changes. Keep your
head roughly where it was during calibration.

`--snap` sends **only the selected crop** to the Claude API (`ANTHROPIC_API_KEY`
or `ant auth login`). The default model is `claude-opus-5-5` at `--effort low`.
Use `--model` to pick another, e.g. `claude-haiku-5-5` for lower latency.

### Claude Code

```bash
claude mcp add gazebox -- "$(pwd)/.venv/bin/gazebox" mcp
```

Then select something and tell Claude Code "refactor this" or "what does this
error mean". It calls `get_gaze_selection` and receives the crop, the AI label,
the screen rectangle and the wider region for context.

## Privacy

- Camera frames are processed locally with MediaPipe and never stored or sent.
- Selections are saved under `~/.gazebox/selections` (the last 50) and copied to
  the clipboard.
- With `--snap`, the selected crop is sent to the Anthropic API. Without it,
  nothing leaves your machine.

## How it works

```
webcam ─► MediaPipe Face Landmarker (478 points incl. irises)
       ─► features: iris offset in each eye, face position, head yaw/pitch proxies
       ─► ridge regression fitted during calibration (head terms damped)
       ─► One Euro filter ─► sticky box ─► median at release
       ─► screenshot crop ─► [Claude: up to 3 candidate boxes] ─► review ─► clipboard / MCP
```

Code map: `features.py` (landmarks → features), `model.py` (regression),
`calibration.py`, `filters.py`, `hotkey.py` (hold/tap state machine),
`selection.py`, `capture.py`, `snap.py` (Claude), `overlay.py`, `app.py`,
`mcp_server.py`.

## Known limitations

- Primary display only, and calibration is per screen resolution.
- The overlay may not appear over full-screen apps in their own Space.
- Esc also reaches the app you are using (the listener doesn't swallow keys).
- Webcam accuracy depends heavily on lighting and glasses. Expect a box, not a
  cursor.

## Roadmap ideas

- Use the macOS Accessibility tree for exact element boxes before asking AI.
- Voice: say "this" or "explain this" while holding the key.
- An editor plugin that maps the box to `file:line`.
- Two-step zoom (look → region enlarges → look again) for dense UIs.
- Multi-monitor support.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The tests run headless (`QT_QPA_PLATFORM=offscreen`) with synthetic gaze
features, a fake camera, fake keys and a mocked Claude API.

## License

MIT
