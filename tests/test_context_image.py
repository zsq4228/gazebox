"""The screen around a selection: saved clean when it is made, drawn into when an agent asks."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from gazebox import config
from gazebox.capture import encode_png
from gazebox.context_image import (
    DIM,
    MAX_EDGE,
    SUFFIX,
    box_in_image,
    drop_unused_context_images,
    frame_box,
    render_context,
    reuse_context,
    save_context_image,
)
from gazebox.selection import KEEP_SELECTIONS, Rect, save_selection

GREY = 200
MAGENTA_BGR = config.MARKER_RGB[::-1]


def retina_screen() -> np.ndarray:
    """A 1440 x 900 screen at scale 2, plain grey."""
    return np.full((1800, 2880, 3), GREY, dtype=np.uint8)


def decode(jpeg: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def close_to(pixel, colour, tolerance=40) -> bool:
    """JPEG smears colours a little, most of all next to an edge."""
    return bool(np.all(np.abs(np.asarray(pixel, dtype=int) - np.asarray(colour, dtype=int)) <= tolerance))


def test_box_in_image_scales_and_rounds():
    assert box_in_image(Rect(100, 200, 300, 150), 2.0) == [200, 400, 600, 300]
    assert box_in_image([100, 200, 300, 150], 0.5) == [50, 100, 150, 75]
    assert box_in_image(Rect(0, 0, 1, 1), 0.1) == [0, 0, 1, 1]  # never thinner than a pixel


def test_save_context_image_shrinks_the_screenshot_and_says_where_the_box_is():
    fields = save_context_image(retina_screen(), Rect(100, 200, 300, 150), scale=2.0)
    path = Path(fields["context_image"])
    assert path.parent == config.selections_dir() and path.name.endswith(SUFFIX)
    image = cv2.imread(str(path))
    assert image.shape[:2] == (980, 1568) and max(image.shape) == MAX_EDGE
    px = 1568 / 1440
    assert fields["context_scale"] == pytest.approx(px)
    left, top, right, bottom = (round(v * px) for v in (100, 200, 400, 350))
    assert fields["context_rect"] == [left, top, right - left, bottom - top] == [109, 218, 327, 163]
    assert path.stat().st_size < 100_000


def test_a_screen_that_already_fits_is_kept_at_its_size():
    frame = np.full((900, 1440, 3), GREY, dtype=np.uint8)
    fields = save_context_image(frame, Rect(10, 20, 300, 300), scale=1.0)
    assert cv2.imread(fields["context_image"]).shape[:2] == (900, 1440)
    assert fields["context_scale"] == 1.0 and fields["context_rect"] == [10, 20, 300, 300]


def test_the_stored_image_is_the_screen_with_nothing_drawn_on_it():
    fields = save_context_image(retina_screen(), Rect(100, 200, 300, 150), scale=2.0)
    image = cv2.imread(fields["context_image"])
    assert int(image.min()) >= GREY - 3 and int(image.max()) <= GREY + 3


def test_save_context_image_gives_up_quietly_when_it_cannot_write(monkeypatch, tmp_path, capsys):
    blocker = tmp_path / "a-file"
    blocker.write_text("not a folder")
    monkeypatch.setenv("GAZEBOX_HOME", str(blocker))
    assert save_context_image(retina_screen(), Rect(100, 200, 300, 150), scale=2.0) == {}
    said = capsys.readouterr().out
    assert "Could not save the screen around this selection" in said and "The selection itself was saved" in said
    assert save_context_image("not an image", Rect(1, 2, 3, 4), scale=2.0) == {}


def test_a_target_reuses_the_context_image_of_its_region():
    fields = save_context_image(retina_screen(), Rect(100, 200, 300, 300), scale=2.0)
    region = save_selection(b"region", {"kind": "region", "rect": [100, 200, 300, 300], **fields})
    target = reuse_context(region, Rect(150, 250, 80, 40))
    px = fields["context_scale"]
    assert target["context_image"] == fields["context_image"] and target["context_scale"] == px
    assert target["context_rect"] == box_in_image(Rect(150, 250, 80, 40), px)
    assert len(list(config.selections_dir().glob("*" + SUFFIX))) == 1
    assert reuse_context({"kind": "region"}, Rect(1, 2, 3, 4)) == {}
    assert reuse_context(None, Rect(1, 2, 3, 4)) == {}


def test_a_context_image_is_pruned_with_the_last_selection_that_points_at_it():
    fields = save_context_image(retina_screen(), Rect(100, 200, 300, 300), scale=2.0)
    region = save_selection(b"region", {"kind": "region", **fields})
    save_selection(b"target", {"kind": "target", **reuse_context(region, Rect(150, 250, 80, 40))})
    image = Path(fields["context_image"])
    for _ in range(KEEP_SELECTIONS - 1):
        save_selection(b"later", {"kind": "region"})
    assert not Path(region["image"]).exists()  # the region has gone, its target has not
    assert image.exists()
    save_selection(b"later", {"kind": "region"})
    assert not image.exists()
    assert len(list(config.selections_dir().glob("*.json"))) == KEEP_SELECTIONS


def test_a_context_image_nobody_points_at_is_removed_at_the_next_prune():
    fields = save_context_image(retina_screen(), Rect(100, 200, 300, 300), scale=2.0)
    kept = save_context_image(retina_screen(), Rect(100, 200, 300, 300), scale=2.0)
    save_selection(b"x", {"kind": "region", **kept})
    assert not Path(fields["context_image"]).exists() and Path(kept["context_image"]).exists()


def test_pruning_survives_a_record_it_cannot_read():
    fields = save_context_image(retina_screen(), Rect(100, 200, 300, 300), scale=2.0)
    save_selection(b"x", {"kind": "region", **fields})
    folder = config.selections_dir()
    (folder / "20990101-000000-000001.json").write_text("{ not json")
    (folder / "20990101-000000-000002.json").write_text('["a", "list"]')
    drop_unused_context_images(folder)
    assert Path(fields["context_image"]).exists()


def test_frame_box_frames_the_box_dims_the_rest_and_leaves_the_inside_alone():
    image = np.full((400, 600, 3), GREY, dtype=np.uint8)
    out, box = frame_box(image, (100, 80, 200, 120))
    assert box == [100, 80, 200, 120]
    assert image.min() == GREY  # the original is not drawn on
    assert (out[80:200, 100:300] == GREY).all()
    assert tuple(out[10, 10]) == (round(GREY * DIM),) * 3
    for y, x in ((79, 200), (200, 200), (140, 99), (140, 300)):  # just outside each edge
        assert tuple(int(v) for v in out[y, x]) == MAGENTA_BGR
    assert tuple(out[76, 200]) == (255, 255, 255)  # the white line outside the frame


def test_frame_box_keeps_a_box_that_runs_off_the_image_inside_it():
    image = np.full((100, 200, 3), GREY, dtype=np.uint8)
    out, box = frame_box(image, (150, -20, 100, 60))
    assert box == [150, 0, 50, 40]
    assert out.shape == image.shape and (out[0:40, 150:200] == GREY).all()


def test_render_context_draws_the_box_into_a_copy_of_the_screen():
    fields = save_context_image(retina_screen(), Rect(400, 300, 300, 200), scale=2.0)
    record = save_selection(b"crop", {"kind": "region", "rect": [400, 300, 300, 200], **fields})
    stored = Path(fields["context_image"]).read_bytes()
    jpeg, shown = render_context(record)
    assert jpeg[:2] == b"\xff\xd8"
    assert shown == {"shows": "screen", "image_wh": [1568, 980], "box_xywh": fields["context_rect"]}
    out = decode(jpeg)
    x, y, w, h = shown["box_xywh"]
    assert out.shape[:2] == (980, 1568)
    assert close_to(out[y + h // 2, x + w // 2], (GREY,) * 3, 6)  # inside: as it was
    assert close_to(out[30, 30], (GREY * DIM,) * 3, 6)  # outside: dimmed
    assert close_to(out[y - 2, x + w // 2], MAGENTA_BGR) and close_to(out[y + h // 2, x + w + 1], MAGENTA_BGR)
    assert Path(fields["context_image"]).read_bytes() == stored  # the stored image stays clean


def test_render_context_shows_a_snap_target_inside_its_region_when_no_screen_was_kept():
    region_png = config.selections_dir() / "region.png"
    region_png.parent.mkdir(parents=True)
    region_png.write_bytes(encode_png(np.full((300, 400, 3), GREY, dtype=np.uint8)))  # a 200 x 150 region at scale 2
    record = {
        "kind": "target",
        "rect": [150, 120, 50, 40],
        "region_rect": [100, 100, 200, 150],
        "region_image": str(region_png),
    }
    jpeg, shown = render_context(record)
    assert shown == {"shows": "region", "image_wh": [400, 300], "box_xywh": [100, 40, 100, 80]}
    out = decode(jpeg)
    assert close_to(out[80, 150], (GREY,) * 3, 6) and close_to(out[250, 350], (GREY * DIM,) * 3, 6)


def test_render_context_prefers_the_screen_to_the_region():
    fields = save_context_image(retina_screen(), Rect(400, 300, 300, 200), scale=2.0)
    region = save_selection(encode_png(np.zeros((400, 600, 3), dtype=np.uint8)), {"kind": "region", **fields})
    target = {
        "kind": "target",
        "rect": [450, 350, 50, 40],
        "region_rect": [400, 300, 300, 200],
        "region_image": region["image"],
        **reuse_context(region, Rect(450, 350, 50, 40)),
    }
    _, shown = render_context(target)
    assert shown["shows"] == "screen" and shown["box_xywh"] == target["context_rect"]


def test_render_context_shrinks_an_image_that_is_too_large():
    big = config.selections_dir() / ("big" + SUFFIX)
    big.parent.mkdir(parents=True)
    cv2.imwrite(str(big), np.full((1000, 3136, 3), GREY, dtype=np.uint8))
    jpeg, shown = render_context({"context_image": str(big), "context_rect": [1000, 200, 400, 300]})
    assert shown["image_wh"] == [1568, 500] and shown["box_xywh"] == [500, 100, 200, 150]
    assert decode(jpeg).shape[:2] == (500, 1568)


def test_render_context_says_none_when_there_is_nothing_to_show():
    assert render_context({"kind": "region", "rect": [1, 2, 3, 4]}) is None
    fields = save_context_image(retina_screen(), Rect(400, 300, 300, 200), scale=2.0)
    assert render_context({"context_image": fields["context_image"]}) is None  # no box to draw
    assert render_context({**fields, "context_rect": "nonsense"}) is None
    Path(fields["context_image"]).write_bytes(b"not a jpeg")
    assert render_context(fields) is None
    Path(fields["context_image"]).unlink()
    assert render_context(fields) is None
