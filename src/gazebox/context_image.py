"""The screen around a selection.

A crop of the box is often too tight to tell what the thing is or where it
sits. When a selection is made, `save_context_image` keeps a downscaled copy
of the whole screenshot next to the crop. When an agent asks for it,
`render_context` draws the selected box into a copy. The stored image stays
as the screen was, so a second selection that shares it (a target picked
inside a region) can be drawn into the same image.

The stored image shows everything that was on screen, not only the box.

numpy and OpenCV are imported inside the functions that need them: the MCP
server imports this module and has to start without them.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from gazebox import config
from gazebox.store import inside_store

# Vision models shrink an image whose long edge is above roughly this, so
# nothing is gained by keeping or sending more.
MAX_EDGE = 1568
SUFFIX = ".context.jpg"
STORE_QUALITY = 75
RENDER_QUALITY = 80
# How bright the screen outside the box stays in a rendered image: dimmed enough
# to set the box off, light enough to read what is around it.
DIM = 0.7


def _xywh(rect) -> tuple[float, float, float, float] | None:
    """A Rect, or four numbers, as (x, y, w, h); None for anything else."""
    if hasattr(rect, "as_list"):
        rect = rect.as_list()
    try:
        x, y, w, h = (float(v) for v in rect)
    except (TypeError, ValueError):
        return None
    return x, y, w, h


def box_in_image(rect, px_per_point: float) -> list[int]:
    """`rect`, in logical screen pixels, in the pixels of an image that shows the whole screen."""
    x, y, w, h = _xywh(rect)
    x0, y0 = round(x * px_per_point), round(y * px_per_point)
    return [x0, y0, max(1, round((x + w) * px_per_point) - x0), max(1, round((y + h) * px_per_point) - y0)]


def save_context_image(frame, rect, scale: float) -> dict:
    """Keep a downscaled copy of the screenshot beside the crops, and say where the box is in it.

    `frame` is the full screenshot the app has just taken (RGB, physical
    pixels), `rect` the selected box in logical pixels and `scale` the
    physical pixels per logical pixel. Returns the fields to put into the
    selection's record:

      context_image  path of the JPEG; its long edge is at most MAX_EDGE
      context_rect   [x, y, w, h] of the box in that image's pixels
      context_scale  that image's pixels per logical pixel

    Where the app calls it: in `GazeboxApp._follow_up` (app.py), a moment
    after the capture, so that writing the picture does not hold up the crop
    or the marker. It passes the frame `grab_primary()` returned and the
    scale worked out from it, puts the fields into the selection's record and
    writes that record again (`selection.rewrite_selection`). No
    `save_selection` may run between the two: its pruning removes a context
    image that no saved selection points at. None can, because both happen
    in one call on the Qt thread, where every selection is saved.

    Returns {} when the image cannot be written. A full disk then costs the
    context, not the selection.
    """
    from gazebox.capture import encode_jpeg, resize_to_fit

    try:
        small, factor = resize_to_fit(frame, MAX_EDGE)
        data = encode_jpeg(small, STORE_QUALITY)
        folder = config.selections_dir()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f") + SUFFIX)
        px = float(scale) * factor
        fields = {"context_image": str(path), "context_rect": box_in_image(rect, px), "context_scale": px}
        path.write_bytes(data)
    except Exception as e:  # whatever went wrong, the selection itself must still be saved
        print(f"Could not save the screen around this selection ({e}). The selection itself was saved.")
        return {}
    return fields


def reuse_context(record: dict | None, rect) -> dict:
    """The context fields for another box on the screenshot that `record` was made from.

    A target picked inside a region has no screenshot of its own. It points at
    the region's context image and carries its own box. Returns {} when
    `record` has no context image.

    Where the app calls it: in `GazeboxApp._commit` (app.py), when a target is
    saved for the first time, with the region's record (`self.region_record`)
    and the target's rect. The fields go into the target's metadata. A
    selection that becomes a control keeps its record and its picture, and
    only its box moves: `box_in_image` gives the new one.
    """
    if not record:
        return {}
    image, px = record.get("context_image"), record.get("context_scale")
    if not image or not isinstance(px, (int, float)) or px <= 0:
        return {}
    return {"context_image": image, "context_rect": box_in_image(rect, px), "context_scale": px}


def drop_unused_context_images(folder: Path) -> None:
    """Delete the context images in `folder` that no selection saved there points at.

    Selections can share one image, so it goes when the last of them has gone
    and not before.
    """
    images = list(folder.glob("*" + SUFFIX))
    if not images:
        return
    used = set()
    for path in folder.glob("*.json"):
        try:
            ref = json.loads(path.read_text()).get("context_image")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(ref, str):
            used.add(Path(ref).name)
    for image in images:
        if image.name not in used:
            image.unlink(missing_ok=True)


def _source(record: dict) -> tuple[str, str] | None:
    """Which stored image shows what is around this selection: (path, "screen" or "region").

    Only a file in the selections folder counts: a record is text that
    anything could have written, and its paths are not followed elsewhere.
    """
    for key, kind in (("context_image", "screen"), ("region_image", "region")):
        path = record.get(key)
        if isinstance(path, str) and inside_store(path) and Path(path).is_file():
            return path, kind
    return None


def _box(record: dict, kind: str, width: int) -> tuple[float, float, float, float] | None:
    """The selection's box in the pixels of its context image, which is `width` pixels wide."""
    if kind == "screen":
        return _xywh(record.get("context_rect"))
    # The wider region a target was picked from: both rects are in logical
    # screen pixels, and the image shows exactly the region.
    rect, region = _xywh(record.get("rect")), _xywh(record.get("region_rect"))
    if rect is None or region is None or region[2] <= 0:
        return None
    px = width / region[2]
    return (rect[0] - region[0]) * px, (rect[1] - region[1]) * px, rect[2] * px, rect[3] * px


def frame_box(image, box) -> tuple[object, list[int]]:
    """A copy of `image` (an OpenCV BGR array) with `box` framed and everything outside it dimmed.

    The frame is drawn around the box and not over it, in the colour of
    gazebox's on-screen marker, with a thin white line outside so that it shows
    on any background. Returns the copy and the box as it was drawn: whole
    pixels, kept inside the image.
    """
    import numpy as np

    h, w = image.shape[:2]
    x, y, bw, bh = box
    x0, y0 = int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))
    x1, y1 = int(np.clip(round(x + bw), x0 + 1, w)), int(np.clip(round(y + bh), y0 + 1, h))
    out = np.rint(image * DIM).astype(np.uint8)
    out[y0:y1, x0:x1] = image[y0:y1, x0:x1]
    line = max(2, round(max(w, h) / 400))
    r, g, b = config.MARKER_RGB
    for width, colour in ((line + 2, (255, 255, 255)), (line, (b, g, r))):
        ax0, ay0, ax1, ay1 = max(x0 - width, 0), max(y0 - width, 0), min(x1 + width, w), min(y1 + width, h)
        out[ay0:y0, ax0:ax1] = colour
        out[y1:ay1, ax0:ax1] = colour
        out[ay0:ay1, ax0:x0] = colour
        out[ay0:ay1, x1:ax1] = colour
    return out, [x0, y0, x1 - x0, y1 - y0]


def render_context(record: dict) -> tuple[bytes, dict] | None:
    """What was around a saved selection, with its box drawn in: JPEG bytes, and what the image is.

    The image is the screen saved with the selection. A target picked with
    `--snap` whose record has no such image is shown inside the wider region
    it was picked from. Returns None when the record has neither, or the
    file is gone or cannot be read.

    The second value says what the picture shows: "shows" ("screen" or
    "region"), "image_wh" and "box_xywh" (the box in the returned image's
    pixels).
    """
    source = _source(record)
    if source is None:
        return None
    import cv2

    path, kind = source
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        return None
    h, w = image.shape[:2]
    box = _box(record, kind, w)
    if box is None:
        return None
    factor = min(1.0, MAX_EDGE / max(w, h))
    if factor < 1.0:
        image = cv2.resize(image, (max(1, round(w * factor)), max(1, round(h * factor))), interpolation=cv2.INTER_AREA)
        box = tuple(v * factor for v in box)
    drawn, box_px = frame_box(image, box)
    ok, buf = cv2.imencode(".jpg", drawn, [cv2.IMWRITE_JPEG_QUALITY, RENDER_QUALITY])
    if not ok:
        return None
    return buf.tobytes(), {"shows": kind, "image_wh": [drawn.shape[1], drawn.shape[0]], "box_xywh": box_px}
