---
name: gaze-selection
description: Fetch the part of the screen the user selected with their eyes using gazebox. Use when the user refers to something on their screen without naming it ("this", "that", "here", "这个", "这里"), or mentions gazebox or what they are looking at.
---

# Gaze selection

gazebox is an eye-tracking tool on the user's Mac. The user holds a key, looks at
something on screen and releases. gazebox captures the region they looked at. The
`get_gaze_selection` tool of the `gazebox` MCP server returns the most recent one.

## When to call it

Call `get_gaze_selection` when the user points at something with words alone:
"fix this", "what does that mean", "把这个改一下". Call it before asking them to
describe or paste the thing.

Don't call it when the user has already named the file, function or text they mean.

## What comes back

A JSON summary followed by one or two images.

- `kind: "target"`: an element the user confirmed, with a `label` describing it.
  A second image shows the wider region around it.
- `kind: "region"`: a box around where the user looked. It comes from webcam eye
  tracking and is approximate (`calibration_error_px` says how much). The thing
  they mean is somewhere inside, usually near the centre. Use their words to
  decide which part.
- `age_seconds`: how long ago they selected it.
- `screen_rect_xywh`: where it was on screen, in points.

## What to do with it

1. Read the image. Work out what the user means from it and from what they said.
2. If it shows code or text from the workspace, search for a distinctive string
   from the image to find the file and line before you edit anything. Don't edit
   from the image alone.
3. If two things in the image fit what the user said, ask which one.

## When there is nothing to fetch

- "No gaze selection yet" or a selection that is too old: ask the user to select
  again (hold right Option, look, release). Don't guess what they meant.
- The tool is missing or fails to start: gazebox isn't installed or has not been
  run. Point the user to https://github.com/zsq4228/gazebox and `gazebox doctor`.
