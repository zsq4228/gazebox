"""Geometry for the selection box, and storage for finished selections."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from gazebox import config

KEEP_SELECTIONS = 50


@dataclass(frozen=True)
class Rect:
    """Axis-aligned rectangle in logical screen pixels."""

    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2

    def as_list(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]


def settle_point(
    history: Iterable[tuple[float, float, float]],
    release_t: float,
    window: float,
    skip: float,
) -> tuple[float, float] | None:
    """Median gaze over [release - skip - window, release - skip].

    Falls back to the last few samples if the window is empty (e.g. a dropped
    camera frame or a blink at the wrong moment).
    """
    history = list(history)
    lo, hi = release_t - skip - window, release_t - skip
    pts = [(x, y) for t, x, y in history if lo <= t <= hi]
    if not pts:
        pts = [(x, y) for _, x, y in history[-5:]]
    if not pts:
        return None
    mx, my = np.median(np.array(pts), axis=0)
    return float(mx), float(my)


def box_size(error_px: float | None, scale: float, lo: int, hi: int, default: int) -> int:
    """Side length of the box: big enough to contain the expected gaze error."""
    if not error_px:
        return default
    return int(np.clip(2 * scale * error_px, lo, hi))


def box_around(center: tuple[float, float], size: int, screen_w: int, screen_h: int) -> Rect:
    """A size x size box centred on `center`, shifted to stay fully on screen."""
    w = min(size, screen_w)
    h = min(size, screen_h)
    x = int(round(center[0] - w / 2))
    y = int(round(center[1] - h / 2))
    x = max(0, min(x, screen_w - w))
    y = max(0, min(y, screen_h - h))
    return Rect(x, y, w, h)


def save_selection(png: bytes, meta: dict) -> dict:
    """Write the image and its metadata, point latest.json at it, prune old ones."""
    folder = config.selections_dir()
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    sel_id = now.strftime("%Y%m%d-%H%M%S-%f")
    image_path = folder / f"{sel_id}.png"
    image_path.write_bytes(png)
    record = {
        "id": sel_id,
        "created_at": now.isoformat(),
        "image": str(image_path),
        **meta,
    }
    (folder / f"{sel_id}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
    latest = config.latest_path()
    tmp = latest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    tmp.replace(latest)
    _prune(folder)
    return record


def _prune(folder: Path) -> None:
    records = sorted(folder.glob("*.json"))
    for old in records[:-KEEP_SELECTIONS]:
        old.unlink(missing_ok=True)
        old.with_suffix(".png").unlink(missing_ok=True)


def latest_selection() -> dict | None:
    path = config.latest_path()
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    if not Path(record.get("image", "")).exists():
        return None
    return record
