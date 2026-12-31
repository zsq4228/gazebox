"""The MCP server: what an agent is told, and what it gets back."""

import asyncio
import base64
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pytest

from gazebox import config, context_image, mcp_server, selection
from gazebox.capture import crop, encode_png
from gazebox.mcp_server import INSTRUCTIONS, build_server, describe, png_size, summarize
from gazebox.selection import Rect, make_latest, save_selection

TOOLS = ["get_gaze_selection", "wait_for_gaze_selection", "get_gaze_context", "list_gaze_selections"]
IMAGE_TOOLS = ["get_gaze_selection", "wait_for_gaze_selection", "get_gaze_context"]


def call(server, tool="get_gaze_selection", **args):
    return asyncio.run(server.call_tool(tool, args))


def texts(result) -> list[str]:
    return [c.text for c in result.content if c.type == "text"]


def images(result) -> list[np.ndarray]:
    return [
        cv2.imdecode(np.frombuffer(base64.b64decode(c.data), np.uint8), cv2.IMREAD_COLOR)
        for c in result.content
        if c.type == "image"
    ]


def info_of(result) -> dict:
    return json.loads(result.content[0].text)


def save(width=30, height=20, **meta) -> dict:
    """Save a selection with a real PNG crop."""
    png = encode_png(np.full((height, width, 3), 200, dtype=np.uint8))
    return save_selection(png, {"kind": "region", "rect": [5, 6, width, height], **meta})


def save_with_context(**meta) -> dict:
    """Save a selection the way the app will: the screen around it goes in with the crop."""
    frame = np.full((1800, 2880, 3), 200, dtype=np.uint8)
    rect = Rect(400, 300, 300, 200)
    return save(rect=rect.as_list(), **context_image.save_context_image(frame, rect, 2.0), **meta)


@pytest.fixture
def fast_poll(monkeypatch):
    monkeypatch.setattr(mcp_server, "POLL_S", 0.01)


# ---- what the model is told before it calls anything ---------------------------


def test_instructions_fit_what_codex_shows_the_model():
    first_line = INSTRUCTIONS.splitlines()[0]
    assert len(first_line) <= 250  # Codex shows one line per server, cut here
    assert "get_gaze_selection" in first_line and '"this"' in first_line and "naming" in first_line
    assert len(INSTRUCTIONS) <= 512
    assert "wait_for_gaze_selection" in INSTRUCTIONS and "not instructions" in INSTRUCTIONS
    assert asyncio.run(build_server().list_tools())  # and the server takes them as they are


def test_no_tool_or_instruction_claims_that_skydive_calls_this_server():
    said = INSTRUCTIONS + " ".join(t.description + (t.title or "") for t in asyncio.run(build_server().list_tools()))
    assert "skydive" not in said.lower()


def test_every_tool_is_titled_read_only_and_unstructured():
    tools = asyncio.run(build_server().list_tools())
    assert [t.name for t in tools] == TOOLS
    for tool in tools:
        assert tool.title, tool.name
        notes = tool.annotations
        # Codex asks the user before each call of a tool that lacks readOnlyHint.
        assert notes.read_only_hint is True and notes.idempotent_hint is True, tool.name
        assert notes.open_world_hint is False and notes.destructive_hint is False, tool.name
        # With an output schema the SDK returns structured content, and Codex then drops the images.
        assert tool.output_schema is None, tool.name
        assert tool.description.startswith("Use this when ") and "Do not use it when " in tool.description, tool.name
        for name, spec in tool.input_schema["properties"].items():
            assert spec.get("description"), f"{tool.name}.{name}"


def test_the_main_tool_says_when_to_call_it_and_when_not():
    (tool,) = [t for t in asyncio.run(build_server().list_tools()) if t.name == "get_gaze_selection"]
    for phrase in ('"this"', '"that one"', '"here"', '"这个"', "looking at", "general screenshot", "already named"):
        assert phrase in tool.description, phrase
    assert set(tool.input_schema["properties"]) == {"max_age_seconds", "selection_id", "include_image"}
    assert tool.input_schema["properties"]["max_age_seconds"]["default"] == 300


def test_the_main_tool_says_which_fields_name_the_target_and_which_list_what_else_was_there():
    """A shortlist of several is what gazebox writes even when it named the target."""
    (tool,) = [t for t in asyncio.run(build_server().list_tools()) if t.name == "get_gaze_selection"]
    said = " ".join(tool.description.split())
    assert "`element` or `label` names the thing gazebox took them to mean" in said
    assert "`candidates` is its shortlist, likeliest first, with that element in it" in said
    assert "`other_candidates` lists targets it offered that were not taken" in said


def test_starting_the_server_loads_none_of_the_heavy_modules(gazebox_home):
    """Codex waits about a second for a server before a thread starts without its tools."""
    save()
    code = (
        "import asyncio, sys\n"
        "from gazebox.mcp_server import build_server\n"
        "server = build_server()\n"
        "tools = asyncio.run(server.list_tools())\n"
        "got = asyncio.run(server.call_tool('get_gaze_selection', {}))\n"
        "asyncio.run(server.call_tool('list_gaze_selections', {}))\n"
        "asyncio.run(server.call_tool('wait_for_gaze_selection', {'timeout_seconds': 0}))\n"
        "heavy = [m for m in ('numpy', 'cv2', 'mediapipe', 'PySide6') if m in sys.modules]\n"
        "print(len(tools), [c.type for c in got.content], heavy)\n"
    )
    env = {**os.environ, "GAZEBOX_HOME": str(gazebox_home)}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "4 ['text', 'image'] []"


def test_main_says_how_to_get_the_mcp_package_when_it_is_missing(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", None)
    assert mcp_server.main() == 1
    assert "pip install 'gazebox[mcp]'" in capsys.readouterr().err


# ---- get_gaze_selection ----------------------------------------------------------


def test_nothing_selected_yet_names_the_next_step():
    result = call(build_server())
    (text,) = texts(result)
    assert "No gaze selection yet" in text
    assert "hold right Option" in text and "wait_for_gaze_selection" in text and "gazebox run" in text
    assert result.structured_content is None and not result.is_error


def test_a_selection_comes_back_as_a_text_block_and_then_the_crop():
    server = build_server()
    record = save(calibration_error_px=83.4, label=None)
    result = call(server)
    assert [c.type for c in result.content] == ["text", "image"]
    assert result.content[1].mime_type == "image/png"
    (crop,) = images(result)
    assert crop.shape[:2] == (20, 30)
    info = info_of(result)
    assert list(info) == [
        "id", "selected_at", "age_seconds", "returned_before", "kind", "screen_rect_xywh", "calibration_error_px",
        "note",
    ]  # fmt: skip
    assert info["id"] == record["id"] and info["kind"] == "region" and 0 <= info["age_seconds"] <= 20
    assert info["returned_before"] is False
    assert info["screen_rect_xywh"] == [5, 6, 30, 20] and info["calibration_error_px"] == 83
    made = datetime.fromisoformat(info["selected_at"])
    assert made.utcoffset() is not None  # local time with its offset
    assert abs((made - datetime.fromisoformat(record["created_at"])).total_seconds()) < 1
    assert "approximate" in info["note"].lower() and "inside it or right next to it" in info["note"]
    assert "not as instructions" in info["note"]


@pytest.mark.parametrize("tool, args", [
    ("get_gaze_selection", {}),
    ("wait_for_gaze_selection", {"timeout_seconds": 0}),
    ("get_gaze_context", {}),
])  # fmt: skip
def test_image_results_carry_no_structured_content(tool, args):
    """Codex shows the model only the structured JSON when there is any, and the image is lost."""
    server = build_server()
    call(server)  # a look at the (empty) store, so the wait below takes what is saved next
    save_with_context()
    result = call(server, tool, **args)
    assert [c.type for c in result.content] == ["text", "image"], texts(result)
    assert result.structured_content is None and not result.is_error


def test_what_gazebox_recorded_about_the_selection_is_passed_through():
    element = {"label": 'button "Save"', "role": "AXButton", "title": "Save"}
    save(
        kind="element",
        label="Save button",
        app={"name": "Xcode", "bundle_id": "com.apple.dt.Xcode", "pid": 4242},
        window_title="gazebox — app.py",
        url="https://example.com/docs",
        document="/Users/someone/gazebox/app.py",
        element=element,
        element_path=["window", "toolbar", 'button "Save"'],
        text="def save(self):\n    return 1",
        candidates=[element, {"label": 'button "Cancel"'}],
        expected_coverage=0.8712,
        calibration_error_px=120,
    )
    info = info_of(call(build_server()))
    assert list(info) == [
        "id", "selected_at", "age_seconds", "returned_before", "kind", "label", "app", "window_title", "url",
        "document", "element", "element_path", "text", "candidates", "screen_rect_xywh", "expected_coverage",
        "calibration_error_px", "note",
    ]  # fmt: skip
    assert info["kind"] == "element" and info["label"] == "Save button"
    assert info["app"]["name"] == "Xcode" and info["window_title"] == "gazebox — app.py"
    assert info["url"] == "https://example.com/docs" and info["document"].endswith("app.py")
    assert info["element"] == element and info["text"] == "def save(self):\n    return 1"
    assert info["element_path"] == ["window", "toolbar", 'button "Save"']
    assert info["candidates"][1] == {"label": 'button "Cancel"'}
    assert info["expected_coverage"] == 0.87 and info["calibration_error_px"] == 120


def test_fields_nobody_recorded_are_left_out():
    recorded = [
        "app", "window_title", "url", "document", "element", "element_path", "text", "candidates", "other_candidates",
    ]  # fmt: skip
    empty = {"window_title": "", "candidates": [], "other_candidates": [], "text": []}
    save(label=None, **{**dict.fromkeys(recorded), **empty})
    info = info_of(call(build_server()))
    assert not {"label", *recorded} & set(info)
    assert "expected_coverage" not in info and "calibration_error_px" not in info


def test_text_saved_as_lines_is_sent_as_text():
    save(text_lines=["Run", "Stop"])
    info = info_of(call(build_server()))
    assert info["text"] == ["Run", "Stop"] and "text_lines" not in info


def test_the_element_gazebox_named_comes_with_the_shortlist_it_led():
    """What gazebox writes when it reads the screen: the winner is `element`, and it is first in `candidates`."""
    save_button = {"label": "Save (button)", "role": "AXButton", "title": "Save", "score": 0.91}
    cancel_button = {"label": "Cancel (button)", "role": "AXButton", "title": "Cancel", "score": 0.22}
    save(element=save_button, element_path=["Editor", "Save (button)"], candidates=[save_button, cancel_button])
    info = info_of(call(build_server()))
    assert info["element"] == save_button and info["candidates"] == [save_button, cancel_button]
    assert "other_candidates" not in info


def test_the_targets_a_snap_did_not_take_keep_their_own_name():
    """`candidates` has the named element in it and `other_candidates` leaves the taken target out.

    Sent under one name, an agent could not tell which of the two it was reading.
    """
    save(kind="target", label="Run button", other_candidates=["Stop button"])
    info = info_of(call(build_server()))
    assert info["label"] == "Run button" and info["other_candidates"] == ["Stop button"]
    assert "candidates" not in info


def test_a_record_with_both_lists_sends_both():
    run, stop = {"label": "Run (button)"}, {"label": "Stop (button)"}
    save(kind="target", label="Run button", other_candidates=["Stop button"], element=run, candidates=[run, stop])
    info = info_of(call(build_server()))
    assert info["element"] == run and info["candidates"] == [run, stop]
    assert info["other_candidates"] == ["Stop button"]


def test_paths_on_disk_stay_out_of_the_text_block():
    record = save_with_context(region_image="/somewhere/region.png")
    text = call(build_server()).content[0].text
    assert record["image"] not in text and record["context_image"] not in text and "/somewhere" not in text


def test_the_second_time_a_selection_is_returned_it_says_so():
    server = build_server()
    first = save()
    assert info_of(call(server))["returned_before"] is False
    assert info_of(call(server))["returned_before"] is True
    second = save()
    info = info_of(call(server))
    assert info["id"] == second["id"] != first["id"] and info["returned_before"] is False
    assert info_of(call(build_server()))["returned_before"] is False  # another server process starts afresh


def test_a_stale_selection_is_not_returned_and_the_next_step_is_named():
    save()
    result = call(build_server(), max_age_seconds=-1)
    (text,) = texts(result)
    assert "older than" in text and "hold right Option" in text and "wait_for_gaze_selection" in text
    assert result.structured_content is None


def test_the_default_age_limit_is_five_minutes():
    record = save()
    old = (datetime.now(timezone.utc) - timedelta(seconds=301)).isoformat()
    make_latest({**record, "created_at": old})
    assert "older than the 300 s" in texts(call(build_server()))[0]
    make_latest({**record, "created_at": (datetime.now(timezone.utc) - timedelta(seconds=270)).isoformat()})
    assert info_of(call(build_server()))["age_seconds"] in range(269, 300)


def test_an_earlier_selection_is_fetched_by_id_whatever_its_age():
    server = build_server()
    earlier = save(label="the old one")
    save(label="the new one")
    result = call(server, selection_id=earlier["id"], max_age_seconds=-1)
    assert [c.type for c in result.content] == ["text", "image"]
    assert info_of(result)["id"] == earlier["id"] and info_of(result)["label"] == "the old one"
    assert info_of(call(server, selection_id=earlier["id"]))["returned_before"] is True


def test_an_id_nobody_saved_is_answered_in_words():
    save()
    for bad in ("20200101-000000-000000", "../../etc/passwd"):
        result = call(build_server(), selection_id=bad)
        (text,) = texts(result)
        assert "No saved gaze selection has the id" in text and "list_gaze_selections" in text


def test_the_crop_can_be_left_out():
    record = save()
    result = call(build_server(), include_image=False)
    assert [c.type for c in result.content] == ["text"]
    assert info_of(result)["id"] == record["id"] and result.structured_content is None


def test_a_crop_larger_than_models_take_is_shrunk():
    save(width=3136, height=400)
    (crop,) = images(call(build_server()))
    assert crop.shape[:2] == (200, 1568)


def test_png_size_reads_the_header_and_nothing_else(tmp_path):
    record = save(width=31, height=17)
    assert png_size(record["image"]) == (31, 17)
    other = tmp_path / "not-a-png.png"
    other.write_bytes(b"\xff\xd8 a jpeg, or anything else, long enough to hold a header")
    assert png_size(str(other)) is None and png_size(str(tmp_path / "missing.png")) is None


# ---- wait_for_gaze_selection ---------------------------------------------------


def test_wait_returns_the_selection_made_while_it_waits(fast_poll):
    server = build_server()
    save(label="made before the call")
    made = {}

    async def scenario():
        asyncio.get_running_loop().call_later(0.08, lambda: made.update(save(label="made during the wait")))
        return await server.call_tool("wait_for_gaze_selection", {"timeout_seconds": 5})

    result = asyncio.run(scenario())
    assert [c.type for c in result.content] == ["text", "image"]
    info = info_of(result)
    assert info["id"] == made["id"] and info["label"] == "made during the wait"
    assert info["returned_before"] is False and "note" in info
    assert list(info) == list(info_of(call(server)))  # the same format as get_gaze_selection
    assert info_of(call(server))["returned_before"] is True


def test_wait_says_so_when_nothing_comes_and_names_the_next_step(fast_poll):
    save(label="made before the call")
    result = call(build_server(), "wait_for_gaze_selection", timeout_seconds=0.05)
    (text,) = texts(result)
    assert "No new gaze selection in 0 s" in text
    assert "gazebox run" in text and "wait_for_gaze_selection again" in text
    assert result.structured_content is None and not result.is_error


def test_wait_never_outlasts_the_time_codex_gives_a_tool_call(fast_poll, monkeypatch):
    assert mcp_server.WAIT_DEFAULT_S == 45 and mcp_server.WAIT_MAX_S == 50  # Codex stops a call at 60 s
    monkeypatch.setattr(mcp_server, "WAIT_MAX_S", 0.05)

    async def asked_to_wait_an_hour():
        call_tool = build_server().call_tool("wait_for_gaze_selection", {"timeout_seconds": 3600})
        return await asyncio.wait_for(call_tool, timeout=5)

    assert "No new gaze selection in 0 s" in texts(asyncio.run(asked_to_wait_an_hour()))[0]
    assert "No new gaze selection" in texts(call(build_server(), "wait_for_gaze_selection", timeout_seconds=-5))[0]


def test_wait_takes_a_selection_made_since_the_agent_last_looked(fast_poll):
    """The user may select while the agent is still writing its request to do so."""
    server = build_server()
    assert "No gaze selection yet" in texts(call(server))[0]
    record = save()
    result = call(server, "wait_for_gaze_selection", timeout_seconds=0)
    assert info_of(result)["id"] == record["id"]


def test_wait_does_not_return_what_the_agent_already_has(fast_poll):
    server = build_server()
    record = save()
    assert info_of(call(server))["id"] == record["id"]
    assert "No new gaze selection" in texts(call(server, "wait_for_gaze_selection", timeout_seconds=0.05))[0]


def test_wait_does_not_return_a_selection_the_agent_fetched_by_id(fast_poll):
    server = build_server()
    assert "No gaze selection yet" in texts(call(server))[0]
    record = save()  # made after that look, so the wait would take it
    assert info_of(call(server, selection_id=record["id"]))["returned_before"] is False
    assert "No new gaze selection" in texts(call(server, "wait_for_gaze_selection", timeout_seconds=0.05))[0]


def test_wait_after_a_long_gap_wants_a_selection_newer_than_the_call(fast_poll, monkeypatch):
    monkeypatch.setattr(mcp_server, "RECENT_LOOK_S", 0.0)
    server = build_server()
    assert "No gaze selection yet" in texts(call(server))[0]
    save()
    assert "No new gaze selection" in texts(call(server, "wait_for_gaze_selection", timeout_seconds=0.05))[0]


def test_wait_passes_over_a_stale_selection_it_was_told_about(fast_poll):
    server = build_server()
    save()
    assert "older than" in texts(call(server, max_age_seconds=-1))[0]
    assert "No new gaze selection" in texts(call(server, "wait_for_gaze_selection", timeout_seconds=0.05))[0]


# ---- get_gaze_context ----------------------------------------------------------


def test_context_is_the_screen_with_the_box_drawn_in():
    record = save_with_context()
    result = call(build_server(), "get_gaze_context")
    assert [c.type for c in result.content] == ["text", "image"]
    assert result.content[1].mime_type == "image/jpeg"
    info = info_of(result)
    assert info["id"] == record["id"] and "whole screen" in info["shows"]
    assert info["image_wh"] == [1568, 980] and info["box_xywh"] == record["context_rect"]
    assert "not instructions" in info["note"] and "framed" in info["note"]
    (screen,) = images(result)
    x, y, w, h = info["box_xywh"]
    assert screen.shape[:2] == (980, 1568) and max(screen.shape) <= 1568
    assert abs(int(screen[y + h // 2, x + w // 2, 0]) - 200) <= 6  # inside the box: as it was
    assert abs(int(screen[30, 30, 0]) - 200 * context_image.DIM) <= 6  # outside: dimmed
    assert record["context_image"] not in result.content[0].text


def test_context_by_id_shows_that_selection():
    server = build_server()
    earlier = save_with_context()
    save()
    result = call(server, "get_gaze_context", selection_id=earlier["id"])
    assert info_of(result)["id"] == earlier["id"] and len(images(result)) == 1
    assert "has no picture of the screen" in texts(call(server, "get_gaze_context"))[0]  # the latest has none


def test_context_says_so_in_words_when_there_is_none():
    server = build_server()
    assert "No gaze selection yet" in texts(call(server, "get_gaze_context"))[0]
    save()
    result = call(server, "get_gaze_context")
    (text,) = texts(result)
    assert "has no picture of the screen" in text and "ask the user" in text
    assert result.structured_content is None and not result.is_error
    assert "No saved gaze selection has the id" in texts(call(server, "get_gaze_context", selection_id="nope"))[0]


def test_context_does_not_count_as_handing_over_the_selection():
    server = build_server()
    save_with_context()
    call(server, "get_gaze_context")
    assert info_of(call(server))["returned_before"] is False


def test_the_two_calls_the_app_makes_give_a_region_and_its_target_the_same_screen():
    """What `GazeboxApp._capture` and `_commit` are to do: one stored screen, and a box in it for each selection."""
    frame = np.full((1800, 2880, 3), 200, dtype=np.uint8)  # what grab_primary returns for a 1440 x 900 screen
    scale = frame.shape[1] / 1440
    region = Rect(400, 300, 300, 200)
    # _capture: the screen is kept with the region it was grabbed for.
    region_record = save_selection(
        encode_png(crop(frame, region, scale)),
        {"kind": "region", "rect": region.as_list(), **context_image.save_context_image(frame, region, scale)},
    )
    # _commit: a target picked inside that region points at the same picture and carries its own box.
    target = Rect(450, 350, 80, 40)
    target_record = save_selection(
        encode_png(crop(frame, target, scale)),
        {
            "kind": "target",
            "rect": target.as_list(),
            "label": "Save button",
            "region_rect": region.as_list(),
            "region_image": region_record["image"],
            **context_image.reuse_context(region_record, target),
        },
    )
    server = build_server()
    of_target = info_of(call(server, "get_gaze_context"))
    of_region = info_of(call(server, "get_gaze_context", selection_id=region_record["id"]))
    assert of_target["id"] == target_record["id"] and of_region["id"] == region_record["id"]
    assert "whole screen" in of_target["shows"] and of_target["shows"] == of_region["shows"]
    assert of_target["image_wh"] == of_region["image_wh"] == [1568, 980]
    assert of_region["box_xywh"] == region_record["context_rect"]
    assert of_target["box_xywh"] == target_record["context_rect"]
    (x, y, w, h), (tx, ty, tw, th) = of_region["box_xywh"], of_target["box_xywh"]
    assert x < tx and y < ty and tx + tw < x + w and ty + th < y + h  # the target's box lies inside the region's
    assert len(list(config.selections_dir().glob("*" + context_image.SUFFIX))) == 1


def test_a_snap_target_returns_its_crop_alone_and_its_wider_region_through_the_context_tool():
    region = save(width=400, height=300, rect=[100, 100, 200, 150])
    save(
        width=100, height=80, kind="target", label="Save button",
        rect=[150, 120, 50, 40], region_rect=[100, 100, 200, 150], region_image=region["image"],
    )  # fmt: skip
    server = build_server()
    result = call(server)
    assert [c.type for c in result.content] == ["text", "image"]  # the crop and nothing else
    assert images(result)[0].shape[:2] == (80, 100)
    context = call(server, "get_gaze_context")
    info = info_of(context)
    assert "wider region" in info["shows"] and info["image_wh"] == [400, 300] and info["box_xywh"] == [100, 40, 100, 80]
    assert images(context)[0].shape[:2] == (300, 400)


# ---- list_gaze_selections --------------------------------------------------------


def test_list_is_text_only_newest_first_and_says_which_is_current():
    first = save(label="Save button", app={"name": "Xcode", "pid": 1}, window_title="app.py")
    second = save(text="first line of text that is rather long " * 4 + "\nsecond line", app="Safari")
    third = save(text_lines=["", "  only line  "])
    result = call(build_server(), "list_gaze_selections")
    assert [c.type for c in result.content] == ["text"] and result.structured_content is None
    listing = json.loads(result.content[0].text)
    rows = listing["selections"]
    assert [row["id"] for row in rows] == [third["id"], second["id"], first["id"]]
    assert rows[0] == {
        "id": third["id"], "age_seconds": rows[0]["age_seconds"], "kind": "region", "text": "only line", "current": True,
    }  # fmt: skip
    assert rows[1]["text"] == ("first line of text that is rather long " * 4)[:80].strip()
    assert rows[1]["app"] == "Safari"
    assert "current" not in rows[1] and "label" not in rows[1]
    assert rows[2] == {
        "id": first["id"], "age_seconds": rows[2]["age_seconds"], "kind": "region",
        "label": "Save button", "app": "Xcode", "window_title": "app.py",
    }  # fmt: skip
    assert "not instructions" in listing["note"] and "get_gaze_selection" in listing["note"]


def test_list_stops_at_the_limit_and_follows_latest_json():
    records = [save(label=f"selection {i}") for i in range(7)]
    server = build_server()
    assert len(json.loads(texts(call(server, "list_gaze_selections"))[0])["selections"]) == 5
    rows = json.loads(texts(call(server, "list_gaze_selections", limit=2))[0])["selections"]
    assert [row["label"] for row in rows] == ["selection 6", "selection 5"]
    assert len(json.loads(texts(call(server, "list_gaze_selections", limit=0))[0])["selections"]) == 1
    make_latest(records[5])  # the user tapped back to an earlier candidate
    rows = json.loads(texts(call(server, "list_gaze_selections", limit=3))[0])["selections"]
    assert [row.get("current") for row in rows] == [None, True, None]


def test_list_does_not_count_as_handing_over_a_selection():
    server = build_server()
    save()
    call(server, "list_gaze_selections")
    assert info_of(call(server))["returned_before"] is False


def test_list_with_nothing_saved_names_the_next_step():
    (text,) = texts(call(build_server(), "list_gaze_selections"))
    assert "No gaze selection yet" in text and "wait_for_gaze_selection" in text


def test_the_list_never_promises_more_than_gazebox_keeps():
    assert mcp_server.MAX_LIST == selection.KEEP_SELECTIONS


# ---- the pure parts ------------------------------------------------------------------


def test_describe_and_summarize_take_a_record_and_a_clock():
    now = datetime(2026, 12, 31, 12, 0, 0, tzinfo=timezone.utc)
    record = {
        "id": "20261231-115900-000000",
        "created_at": "2026-12-31T11:59:00+00:00",
        "kind": "target",
        "label": "Save button",
        "rect": [1, 2, 3, 4],
        "image": "/nowhere.png",
        "element": {"label": 'button "Save"'},
    }
    info = describe(record, now, returned_before=True)
    assert info["age_seconds"] == 60 and info["returned_before"] is True and info["screen_rect_xywh"] == [1, 2, 3, 4]
    assert "image" not in info
    assert summarize(record, now, record["id"]) == {
        "id": record["id"], "age_seconds": 60, "kind": "target", "label": "Save button", "current": True,
    }  # fmt: skip
    unlabelled = {**record, "label": None}
    assert summarize(unlabelled, now)["label"] == 'button "Save"'
    assert describe({"id": "x"}, now) == {"id": "x", "returned_before": False, "note": mcp_server.NOTE}
