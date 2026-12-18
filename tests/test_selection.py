import json
from pathlib import Path

from gazebox import config
from gazebox.capture import crop
from gazebox.selection import (
    KEEP_SELECTIONS,
    Rect,
    box_around,
    box_size,
    latest_selection,
    save_selection,
    settle_point,
)

import numpy as np


def test_settle_point_uses_median_and_skips_the_release_moment():
    history = [(t / 100, 500.0, 300.0) for t in range(0, 100)]
    history += [(1.0 + t / 100, 1400.0, 50.0) for t in range(0, 5)]  # eyes leave as key goes up
    history[90] = (0.90, 5000.0, 5000.0)  # one outlier
    assert settle_point(history, release_t=1.05, window=0.35, skip=0.08) == (500.0, 300.0)


def test_settle_point_falls_back_to_recent_samples():
    history = [(0.0, 10.0, 20.0)]
    assert settle_point(history, release_t=5.0, window=0.3, skip=0.1) == (10.0, 20.0)
    assert settle_point([], release_t=5.0, window=0.3, skip=0.1) is None


def test_box_size_and_clamping():
    assert box_size(None, 1.5, 160, 640, 360) == 360
    assert box_size(100, 1.5, 160, 640, 360) == 300
    assert box_size(20, 1.5, 160, 640, 360) == 160
    assert box_size(900, 1.5, 160, 640, 360) == 640
    assert box_around((10, 10), 300, 1440, 900) == Rect(0, 0, 300, 300)
    assert box_around((1435, 895), 300, 1440, 900) == Rect(1140, 600, 300, 300)
    assert box_around((720, 450), 2000, 1440, 900) == Rect(0, 0, 1440, 900)


def test_crop_maps_logical_to_physical_pixels():
    frame = np.zeros((1800, 2880, 3), dtype=np.uint8)
    frame[200:400, 100:300] = 255
    out = crop(frame, Rect(50, 100, 100, 100), scale=2.0)
    assert out.shape == (200, 200, 3) and out.min() == 255


def test_save_and_latest_roundtrip():
    record = save_selection(b"\x89PNG fake", {"kind": "region", "rect": [1, 2, 3, 4]})
    latest = latest_selection()
    assert latest["id"] == record["id"] and latest["rect"] == [1, 2, 3, 4]
    assert Path(latest["image"]).read_bytes() == b"\x89PNG fake"
    assert json.loads(config.latest_path().read_text())["kind"] == "region"


def test_old_selections_are_pruned():
    for i in range(KEEP_SELECTIONS + 5):
        save_selection(b"x", {"i": i})
    assert len(list(config.selections_dir().glob("*.json"))) == KEEP_SELECTIONS
    assert len(list(config.selections_dir().glob("*.png"))) == KEEP_SELECTIONS
    assert latest_selection()["i"] == KEEP_SELECTIONS + 4
