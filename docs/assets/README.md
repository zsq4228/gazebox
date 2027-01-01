# README figures

Every file in this folder is written by `scripts/make_readme_assets.py`. Do not edit them by hand; change the script or the product and run it again.

```bash
python scripts/make_readme_assets.py --raster
```

Without `--raster` it writes only the four SVGs. `--check` writes nothing and exits with 1 when a figure here is out of date. The tests run the same comparison, so a change to the marker, the box, the calibration dots or the project's description fails the suite until the figures are regenerated and committed.

The script needs the packages gazebox itself needs and nothing else. It opens no window. On Linux, Qt needs the system OpenGL libraries (`libgl1`, `libegl1`).

## The files

| File | Shown at | What it is |
|---|---|---|
| `logo.svg` | 96 px | The marker as a mark: a square frame, its tag, and a dot for the gaze, off the middle of the frame. Transparent background. The white line under the frame keeps it visible on a dark page. |
| `hero.svg` | 840 px | The flow on a sketched screen, as a 9-second loop. Described below. |
| `box-scale.svg` | 720 px | Why a box, and how large. Three views of the same patch of screen at one scale, each with a ruler in degrees. Described below. |
| `calibration.svg` | 480 px | The calibration screen with all 17 dots at their real positions, numbered in the order they appear. On the real screen one dot shows at a time, and it is smaller. |
| `marker.png` | 720 px | The real overlay's marker, twice over the same piece of a sketched page: on the box as a release leaves it, over a white page, and closed onto one control with the control's name on the tag, over a near black page. The file is 1440 px wide, two file pixels to one pixel of the page, and the marker is drawn at 0.8 of the size it has on screen. Its height follows the box. |
| `social-preview.png` | not in the README | 1280 x 640. Upload it under Settings, General, Social preview. |
| `raster-inputs.json` | not shown | What the two PNGs were drawn from. See "When the PNGs are out of date". |

Every figure but the logo sits on its own dark card, so one file serves GitHub's light and dark themes. The SVGs contain no scripts, no links and no fonts.

## What comes from the code

- The marker's colour and tag text: `gazebox.config.MARKER_RGB`, `MARKER_TAG` and `marker_tag`, as the overlay paints them.
- The size of the box and how often it contains what is looked at: `gazebox.selection.HoldEstimator` with the defaults in `gazebox.config.Settings`. It is the object the running app asks. Width and height are read separately.
- Where the marker goes around a control: `gazebox.selection.marker_rect`.
- The calibration dots: `gazebox.calibration.CalibrationSession.points`.
- Pixels to degrees: `gazebox.calibration.px_to_cm_and_deg`.
- The key on the keycap: `Settings.hotkey`.
- How the box and the marker are drawn (stroke widths, corner radius, the tag's size and place): the script runs the real `gazebox.overlay.Overlay` and records what it paints. In `marker.png` the marker is the overlay's own pixels.
- The tagline on the social preview: the first sentence of `description` in `pyproject.toml`. The header sentence of `README.md` is that same sentence, and a test compares the two.

If the box sizing, the calibration dots or the overlay's painting change shape in the code, the script stops and names the function in it that has to be updated.

## What is assumed

These are constants at the top of the script, because the code does not know them:

- The screen is 1440 x 900 logical pixels and 286 mm wide, a 13-inch Mac laptop. The viewing distance, 60 cm, is the one `px_to_cm_and_deg` uses.
- The example calibration measured an error of 85 px across and 110 px up and down (root mean square). gazebox sizes a box of 380 x 492 px from that. Such a calibration reports a mean error of about 123 px, which is 2.3 degrees on that screen.
- The example estimate misses by that mean error, up and to the right of where the eye rests. Every figure with a box in it shows this one miss.
- The fovea covers 1 to 2 degrees and a webcam estimate is off by 2 to 5 degrees. The README states both; change them in both places. A test compares them.
- The spoken phrase is "click this" and the agent is Skydive.
- The control that the second marker in `marker.png` closes onto is named "Export".
- The README shows the hero 840 px wide, and text under 9.5 px there cannot be read.

The backdrop is a sketch: bars for text, no real app. Text sizes in the SVGs are estimated from a table of Helvetica widths, so the files come out the same on every machine. The two PNGs use whatever font Qt finds, so they look best regenerated on a Mac.

## What the figures add that gazebox does not draw

- The grey disc in the hero and on the social preview, and the white one in `box-scale.svg`, is where the eye rests. It is the fovea to scale: the inner disc is 1 degree across and the outer one 2. gazebox never draws it. Without it the hero would show a box that moves by itself.
- The small dots and rings in `box-scale.svg`. gazebox draws one box and nothing else.
- An enlarged tag in the hero, when the tag is too small to read. The tag's words are 20 pt on the reference screen and come out about 10 px tall when the hero is shown 840 px wide, which can be read, so today nothing is enlarged. If the tag is made smaller, or the hero is shown narrower, so that the words fall under 9.5 px, the script outlines the tag and shows that area again, larger, the way a drawing shows a detail.

The README's caption and alt text for the hero say that the disc marks where you look and is not drawn by gazebox.

## The box is drawn off-centre on purpose

In the hero, the first panel of `marker.png` and the social preview, the eye rests on a small block of content and the frame sits up and to the right of it, by the example error. The block is inside the frame but not in its middle, and the frame's sides cut through the lines of text around it. That is what a selection looks like: the box is centred on the webcam's estimate, the estimate is a few degrees off, and the box is large so that it still holds what you looked at. A frame drawn tight on the block would show a tool far more accurate than the README says it is.

The box is taller than it is wide because the example calibration's error is larger up and down than across, which `gazebox.selection.box_dims` notes is the usual case.

The script puts the eye at the middle of the block, or as near the middle as keeps the whole block inside the box with 20 px to spare. If the box in the code shrinks so far that the block cannot fit, the script says so and the block has to be made smaller.

## hero.svg

The resting picture is the marked state: the eye on the block, the frame and its tag, the enlarged tag, the spoken phrase, and the agent. It is what a reader sees with reduced motion turned on, and what a renderer that ignores CSS shows. The animation plays only inside `@media (prefers-reduced-motion: no-preference)`.

| Seconds | What happens |
|---|---|
| 0.0 | Clean screen. |
| 0.2 | The disc appears on the chart: the eye is somewhere before any key is touched. |
| 0.6 | The key goes down. |
| 0.9 | The box appears, up and to the right of the disc. |
| 1.4 | The eye moves to the top of the right-hand column. The box sets off a quarter of a second after the eye does and lands where it would be drawn around the new estimate. |
| 2.1 | The eye moves to the block, and the box follows in the same way. |
| 3.0 | The key comes up. The box goes away while the region is captured. The disc stays. |
| 3.25 | The marker appears on the same region. |
| 3.7 | The tag is shown enlarged, when it is too small to read. Today it is not. |
| 4.4 | "click this" is spoken. |
| 5.0 | The arrow and the agent appear. |
| 8.4 to 8.8 | Everything fades, and the loop starts again at 9.0. |

The strip under the screen reads left to right: an eye beside the disc, which says what the disc stands for; the key; the spoken phrase; the agent.

The hero leaves out the status text gazebox shows for a moment after a selection, the dot it shows at start-up, and the frame closing onto a control. It does not show the agent acting.

To check the animation, open `hero.svg` in a browser. To check single frames without one, call `hero_svg(at=seconds)` in the script; it returns that moment as a still SVG.

## box-scale.svg

The figure has no words, so the list under it in each README explains the letters:

- A: the fovea, the part of the eye that sees sharply, covers 1 to 2 degrees.
- B: a webcam's estimate of where you look lands 2 to 5 degrees away. The dot is one such estimate.
- C: the box gazebox draws around that estimate. It still contains what you looked at. The figure over the tile, 95%, is how often it does.

C also shows the rule the box is sized by. gazebox knows the estimate and not the eye, so the question is where, for this estimate, the place really looked at can be. The 40 small marks answer it: they are spread around the estimate the way the example calibration's error spreads them. They are placed by rule and not drawn at random, so the figure is the same on every run: the i-th mark lies as far out as that share of all cases does, each a golden angle on from the last. The first mark's bearing is the smallest whole number of degrees that keeps every mark 13 px clear of the box's edge, so that none lies under the frame's line, where it could not be told for a hit or a miss. The script then counts with the real box. 38 of the 40 fall inside it and are drawn as dots, and 2 fall outside and are drawn as rings. Those two are the selections that would have missed.

The rule itself is in `gazebox.selection.box_dims`: each side reaches 2.24 times the root-mean-square error on its axis to either side of the estimate, which holds the point 95% of the time (`box_coverage`), and stays between 160 px and 0.6 of the screen's height.

## When the PNGs are out of date

The SVGs come out the same on every machine, so the tests compare them byte for byte with what the script writes. The PNGs depend on the fonts of the machine that drew them and cannot be compared that way. `--raster` therefore writes `raster-inputs.json` next to them: for each PNG, the size of the box, a digest of what the overlay painted for the marker (for `marker.png`, both markers), and for the social preview the tagline. `--check` and the tests compare that note with what the code and `pyproject.toml` say now.

So a new `description` in `pyproject.toml` fails the tests until `--raster` has been run again. The note does not cover the script's own layout code: after changing `marker_png` or `social_preview_png`, run with `--raster` and look at the result.

## To record on a Mac

The hero is an illustration, and its caption in the README says so. Once gazebox has been run on a Mac, replace it with a real capture:

1. A 10-second screen recording of `gazebox --skydive`, over a neutral window with nothing private on screen: hold the key, look, release, and let the marker sit. The marker is part of the screen image, so the macOS screen recorder captures it. Save it as `docs/assets/demo.gif`, about 800 px wide and under 1 MB.
2. A screenshot of the last screen of `gazebox calibrate`, with the measured error.
3. The text that `gazebox doctor` prints, for a `console` block in the README.

When the recording is in place, put it where the hero is, move `hero.svg` down to "How it works", and change its caption. `demo.gif` is the one file here the script does not write.
