"""Reading saved selections back (gazebox.store), which the MCP server does without numpy."""

import json
import os
import subprocess
import sys
from pathlib import Path

from gazebox import config, selection, store
from gazebox.selection import make_latest, save_selection


def test_latest_selection_is_what_latest_json_points_at():
    assert store.latest_selection() is None
    first = save_selection(b"one", {"kind": "region"})
    second = save_selection(b"two", {"kind": "region"})
    assert store.latest_selection() == second
    make_latest(first)
    assert store.latest_selection() == first


def test_selection_module_still_offers_latest_selection():
    assert selection.latest_selection is store.latest_selection


def test_load_selection_by_id():
    first = save_selection(b"one", {"kind": "region", "rect": [1, 2, 3, 4]})
    save_selection(b"two", {"kind": "region"})
    assert store.load_selection(first["id"]) == first
    assert store.load_selection("20200101-000000-000000") is None


def test_an_id_that_is_not_an_id_never_reaches_a_file_name(tmp_path):
    record = save_selection(b"one", {"kind": "region"})
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(record))
    for bad in ("../../outside", str(outside.with_suffix("")), "latest", "", "*", None, 7, record["id"] + "/.."):
        assert store.load_selection(bad) is None


def test_recent_selections_come_newest_first_and_stop_at_the_limit():
    ids = [save_selection(b"x", {"i": i})["id"] for i in range(6)]
    assert [r["id"] for r in store.recent_selections(4)] == ids[::-1][:4]
    assert [r["id"] for r in store.recent_selections(50)] == ids[::-1]
    assert store.recent_selections(0) == []


def test_no_selections_folder_yet_reads_as_empty():
    assert not config.selections_dir().exists()
    assert store.recent_selections(5) == [] and store.latest_selection() is None


def test_a_record_whose_crop_is_gone_is_not_returned():
    kept = save_selection(b"one", {"kind": "region"})
    gone = save_selection(b"two", {"kind": "region"})
    Path(gone["image"]).unlink()
    assert store.latest_selection() is None
    assert store.load_selection(gone["id"]) is None
    assert store.recent_selections(5) == [kept]


def test_unreadable_records_are_skipped():
    kept = save_selection(b"one", {"kind": "region"})
    folder = config.selections_dir()
    (folder / "20990101-000000-000001.json").write_text("{ not json")
    (folder / "20990101-000000-000002.json").write_text('["a", "list"]')
    (folder / "20990101-000000-000003.json").write_text('{"id": "no image named"}')
    assert store.recent_selections(5) == [kept]
    assert store.load_selection("20990101-000000-000001") is None
    config.latest_path().write_text("{ not json")
    assert store.latest_selection() is None


def test_created_at_reads_the_time_a_record_carries():
    record = save_selection(b"one", {})
    made = store.created_at(record)
    assert made.tzinfo is not None and made.isoformat() == record["created_at"]
    assert store.created_at({"created_at": "2026-12-31T10:00:00"}).tzinfo is not None  # no zone: read as UTC
    assert store.created_at({}) is None and store.created_at({"created_at": "yesterday"}) is None


def test_reading_selections_loads_none_of_the_heavy_modules():
    """The MCP server is started by the chat app for every thread: numpy, OpenCV and Qt would only slow that."""
    code = (
        "import sys\n"
        "import gazebox.store, gazebox.context_image, gazebox.mcp_server\n"
        "gazebox.store.latest_selection(); gazebox.store.recent_selections(3)\n"
        "heavy = [m for m in ('numpy', 'cv2', 'mediapipe', 'PySide6') if m in sys.modules]\n"
        "print(heavy)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], env=dict(os.environ), capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"
