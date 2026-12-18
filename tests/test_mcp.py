import asyncio
import json

import numpy as np

from gazebox.capture import encode_png
from gazebox.mcp_server import build_server
from gazebox.selection import save_selection


def call(server, **args):
    return asyncio.run(server.call_tool("get_gaze_selection", args))


def test_no_selection_yet():
    result = call(build_server())
    text = " ".join(c.text for c in result.content if c.type == "text")
    assert "No gaze selection yet" in text


def test_returns_metadata_and_images():
    png = encode_png(np.full((20, 30, 3), 200, dtype=np.uint8))
    region = save_selection(png, {"kind": "region", "rect": [0, 0, 30, 20]})
    save_selection(
        png,
        {
            "kind": "target",
            "rect": [5, 5, 10, 10],
            "label": "Save button",
            "region_image": region["image"],
            "other_candidates": ["Cancel button"],
        },
    )
    result = call(build_server())
    kinds = [c.type for c in result.content]
    assert kinds.count("image") == 2
    info = json.loads(next(c.text for c in result.content if c.type == "text"))
    assert info["label"] == "Save button" and info["kind"] == "target"
    assert info["other_candidates"] == ["Cancel button"]


def test_stale_selection_is_reported():
    save_selection(encode_png(np.zeros((4, 4, 3), dtype=np.uint8)), {"kind": "region"})
    result = call(build_server(), max_age_seconds=-1)
    assert all(c.type == "text" for c in result.content)
    assert "older than" in result.content[0].text
