# Contributing

gazebox is a small project in alpha. Bug reports are welcome, and accuracy reports are the most useful kind. For a code change larger than a small fix, open an issue first so the approach can be agreed before you write it.

## Set up

```bash
git clone https://github.com/zsq4228/gazebox.git && cd gazebox
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

gazebox runs on macOS. The code can be developed and tested on Linux as well.

## Run the tests

```bash
pytest
```

The tests need no camera and no screen. They use synthetic gaze data, fake keys and a mocked Claude API, and Qt paints offscreen. On Linux, Qt needs the system OpenGL libraries (`libgl1` and `libegl1` on Debian and Ubuntu).

A change in behaviour comes with a test. For a bug, write the test that fails first.

## Regenerate the figures

The pictures in the README are drawn from the code by one script:

```bash
python scripts/make_readme_assets.py --raster
```

Run it after changing how the box or the marker looks, the calibration dots, the box size, or the `description` in `pyproject.toml`, and commit what it writes to `docs/assets`. The tests fail when the figures no longer match the code. [docs/assets/README.md](docs/assets/README.md) describes each file.

## Report an accuracy problem

Webcam gaze tracking depends on the room and on the person, so a report is only useful with the conditions attached. The [bug report form](https://github.com/zsq4228/gazebox/issues/new?template=bug_report.yml) asks for each of these:

- the macOS version and the Mac model
- whether you wear glasses or contact lenses
- the lighting: where the light comes from, and whether a window or lamp is behind you
- the output of `gazebox doctor`
- the calibration error in pixels, which `gazebox calibrate` shows on its last screen and `gazebox doctor` prints again

Say also what you looked at and where the box landed. Check a screenshot for anything private before you attach it.
