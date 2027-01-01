# Contributing

gazebox is a small project in alpha. Bug reports are welcome, and accuracy reports are the most useful kind. For a code change larger than a small fix, open an issue first so the approach can be agreed before you write it.

## Set up

```bash
git clone https://github.com/zsq4228/gazebox.git && cd gazebox
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

gazebox runs on macOS 13 or later on Apple silicon. The code can be developed and tested on Linux as well.

## Run the tests

```bash
pytest
```

The tests need no camera and no screen. They use synthetic gaze data, fake keys, a made-up Mac and a mocked Claude API, and Qt paints offscreen. On Linux, Qt needs the system OpenGL libraries (`libgl1` and `libegl1` on Debian and Ubuntu).

One test file, `tests/test_real_tracker.py`, uses the real thing: it downloads the face model (3.8 MB) and runs MediaPipe on it, with made-up camera frames. Without a network it is skipped; in CI it has to run.

The code that only runs on a Mac has smoke tests in `tests/macos`. They post key events, move the pointer and open System Settings, so they only run where `GAZEBOX_MAC_GUI=1` is set. CI sets it on its macOS 15 and macOS 26 runners.

A change in behaviour comes with a test. For a bug, write the test that fails first.

## Change the README

The README is two files, `README.md` in English and `README.zh-CN.md` in Chinese. Change both. `tests/test_readme.py` fails when their headings or code blocks differ, when a link or picture is missing, and when a number, flag or setting in them is not the one in the code. It also stops the page from growing unnoticed: to add something, cut something, or raise the limit in the test on purpose.

## Regenerate the figures

The pictures in the README are drawn from the code by one script:

```bash
python scripts/make_readme_assets.py --raster
```

Run it after changing how the box or the marker looks, the calibration dots, the box size, or the `description` in `pyproject.toml`, and commit what it writes to `docs/assets`. The tests fail when the figures no longer match the code. [docs/assets/README.md](docs/assets/README.md) describes each file.

## Report a problem

The [bug report form](https://github.com/zsq4228/gazebox/issues/new?template=bug_report.yml) asks for what every report needs:

- what you did and what happened, and the command you ran
- the macOS version and the Mac model
- the output of `gazebox doctor --json`

Webcam gaze tracking depends on the room and on the person. When the box lands in the wrong place, a report is only useful with the conditions attached, and the form has fields for them:

- whether you wear glasses or contact lenses
- the lighting: where the light comes from, and whether a window or lamp is behind you
- the calibration error in pixels, which `gazebox calibrate` shows on its last screen and `gazebox doctor` prints again

Two files say more than a description can. Both hold numbers only.

- A trace. Start gazebox with `--trace`, make the selection that goes wrong, and attach the newest file from `~/.gazebox/traces`. It holds the gaze estimates, the head's position and turn, the key timing and the box of that selection. It holds no pixels and no key names.
- A recording. `gazebox calibrate --record` saves what the camera measured on every frame of a calibration to `~/.gazebox/recordings`: gaze features, face landmarks and head pose, and never an image. `gazebox eval FILE` fits it again. Landmarks describe the shape of your face, so attach one only if you are comfortable with that.

Check a screenshot for anything private before you attach it.
