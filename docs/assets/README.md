# README figures

Every file in this folder is written by `scripts/make_readme_assets.py`. Do not edit them by hand; change the script or the product and run it again.

```bash
python scripts/make_readme_assets.py --raster
```

Without `--raster` it writes only the four SVGs. `--check` writes nothing and exits with 1 when an SVG here is out of date. The tests run the same comparison, so a change to the marker or the box fails the suite until the figures are regenerated and committed.

The script needs the packages gazebox itself needs and nothing else. It opens no window. On Linux, Qt needs the system OpenGL libraries (`libgl1`, `libegl1`).

## The files

| File | Shown at | What it is |
|---|---|---|
| `logo.svg` | 96 px | The marker as a mark: frame, tag, and a dot for the gaze. Transparent background. The white line under the frame keeps it visible on a dark page. |
| `hero.svg` | 840 px | The flow on a sketched screen, as a 9-second loop. Described below. |
| `box-scale.svg` | 720 px | Why a box. Three views of the same patch of screen at one scale, each with a ruler in degrees. |
| `calibration.svg` | 480 px | The calibration screen with every dot at its real position, numbered in the order it appears. |
| `marker.png` | 720 px | The real overlay's marker at twice its on-screen size, over a sketched page that is light on the left half and dark on the right. Its height follows the box: 1440 x 970 today. |
| `social-preview.png` | not in the README | 1280 x 640. Upload it under Settings, General, Social preview. |

The hero, the scale figure and the calibration figure carry their own dark card, so one file serves GitHub's light and dark themes. The SVGs contain no scripts, no links and no fonts.

## What comes from the code

- The marker's colour and tag text: `gazebox.config.MARKER_RGB` and `MARKER_TAG`, as the overlay paints them.
- The size of the box: `gazebox.selection.box_size` and `box_around`, with the defaults in `gazebox.config.Settings`. Width and height are read separately.
- The calibration dots: `gazebox.calibration.CalibrationSession.targets`.
- Pixels to degrees: `gazebox.calibration.px_to_cm_and_deg`.
- The key on the keycap: `Settings.hotkey`.
- How the box and the marker are drawn (stroke widths, corner radius, the tag's size and place): the script runs the real `gazebox.overlay.Overlay` and records what it paints. In `marker.png` the marker is the overlay's own pixels.
- The tagline on the social preview: the first sentence of `description` in `pyproject.toml`.

If the box sizing, the calibration targets or the overlay's painting change shape in the code, the script stops and names the function in it that has to be updated.

## What is assumed

These are constants at the top of the script, because the code does not know them:

- The screen is 1440 x 900 logical pixels and 286 mm wide, a 13-inch Mac laptop. The viewing distance, 60 cm, is the one `px_to_cm_and_deg` uses.
- The example box is sized for a calibration error of 120 px, about 2.3 degrees on that screen.
- The fovea covers 1 to 2 degrees and a webcam estimate is off by 2 to 5 degrees. The README states both; change them in both places.
- The spoken phrase is "click this" and the agent is Skydive.

The backdrop is a sketch: bars for text, no real app. Text sizes in the SVGs are estimated from a table of Helvetica widths, so the files come out the same on every machine. The two PNGs use whatever font Qt finds, so they look best regenerated on a Mac.

## hero.svg

The resting picture is the marked state: the frame and its tag on the block, the spoken phrase, and the agent. It is what a reader sees with reduced motion turned on, and what a renderer that ignores CSS shows. The animation plays only inside `@media (prefers-reduced-motion: no-preference)`.

| Seconds | What happens |
|---|---|
| 0.0 | Clean screen. |
| 0.6 | The key goes down. |
| 0.9 | The box appears where the gaze is. |
| 1.5 and 2.1 | The gaze moves on, and the box follows in two steps. |
| 3.0 | The key comes up. The box goes away while the region is captured. |
| 3.25 | The marker appears on the same region. |
| 4.4 | "click this" is spoken. |
| 5.0 | The arrow and the agent appear. |
| 8.4 to 8.8 | Everything fades, and the loop starts again at 9.0. |

The hero leaves out the status pill gazebox shows for a moment after a selection, and it does not show the agent acting.

To check the animation, open `hero.svg` in a browser. To check single frames without one, call `hero_svg(at=seconds)` in the script; it returns that moment as a still SVG.

## box-scale.svg

The figure has no words, so the caption under it in each README explains the letters:

- A: the fovea, the part of the eye that sees sharply, covers 1 to 2 degrees.
- B: a webcam's estimate of where you look lands 2 to 5 degrees away. The dot is one such estimate.
- C: the box gazebox draws around that estimate. It still contains what you looked at.

## To record on a Mac

The hero is an illustration, and its caption in the README says so. Once gazebox has been run on a Mac, replace it with a real capture:

1. A 10-second screen recording of `gazebox run --skydive`, over a neutral window with nothing private on screen: hold the key, look, release, and let the marker sit. The marker is part of the screen image, so the macOS screen recorder captures it. Save it as `docs/assets/demo.gif`, about 800 px wide and under 1 MB.
2. A screenshot of the last screen of `gazebox calibrate`, with the measured error.
3. The text that `gazebox doctor` prints, for a `console` block in the README.

When the recording is in place, put it where the hero is, move `hero.svg` down to "How it works", and change its caption. `demo.gif` is the one file here the script does not write.
