"""Freefall hand-off: task text, the MCP round trip (against a fake Freefall), and `gazebox ask`."""

import asyncio
import os
import shutil

import numpy as np
import pytest

from gazebox import freefall
from gazebox.capture import encode_png
from gazebox.selection import save_selection


def fake_freefall(outcomes=("", "", "completed")):
    """An in-process MCP server with Freefall's tool names and result shapes."""
    from mcp.server.mcpserver import MCPServer

    server = MCPServer(name="freefall")
    calls = {"run": [], "status": 0}

    @server.tool()
    def freefall_run_task(text: str, mode: str | None = None, provider: str | None = None, decider: str | None = None) -> dict:
        calls["run"].append(dict(text=text, mode=mode, provider=provider))
        return {"task_id": 7, "title": text.splitlines()[0], "state": "active", "notes": [], "origin": "model"}

    @server.tool()
    def freefall_task_status(id: int) -> dict:
        i = min(calls["status"], len(outcomes) - 1)
        calls["status"] += 1
        outcome = outcomes[i] or None
        state = "done" if outcome == "completed" else "active"
        return {"task_id": id, "state": state, "notes": [], "origin": "model", "outcome": outcome}

    return server, calls


def select(label="Save button", rect=(100, 200, 80, 40)):
    png = encode_png(np.zeros((4, 4, 3), dtype=np.uint8))
    return save_selection(png, {"kind": "target", "rect": list(rect), "label": label})


def test_task_text_names_target_and_pointer():
    text = freefall.task_text("click it", {"rect": [100, 200, 80, 40], "label": "Save button"})
    assert text.startswith("click it\n")
    assert '"Save button"' in text and "x=100 y=200" in text and "(140, 220)" in text
    plain = freefall.task_text("what is this?", {"rect": [0, 0, 10, 10], "label": None})
    assert "the thing the user looked at" in plain


def test_run_task_waits_for_outcome():
    server, calls = fake_freefall()
    seen = []
    result = asyncio.run(
        freefall.run_task(server, "click it", mode="dry-run", provider="ollama:qwen3-vl:4b", wait=True, poll=0.01, on_update=seen.append)
    )
    assert result["outcome"] == "completed" and result["task_id"] == 7
    assert calls["run"] == [{"text": "click it", "mode": "dry-run", "provider": "ollama:qwen3-vl:4b"}]
    assert len(seen) == 3


def test_run_task_without_wait_returns_the_started_task():
    server, _ = fake_freefall()
    result = asyncio.run(freefall.run_task(server, "click it"))
    assert result["task_id"] == 7 and "outcome" not in result


def test_ask_moves_pointer_and_sends_context(monkeypatch):
    moved = []
    monkeypatch.setattr("gazebox.pointer.warp_cursor", lambda x, y: moved.append((x, y)))
    select()
    server, calls = fake_freefall()
    assert freefall.ask("click it", provider="openrouter:anthropic/claude-haiku-5.5", server=server) == 0
    assert moved == [(140.0, 220.0)]
    sent = calls["run"][0]
    assert sent["provider"] == "openrouter:anthropic/claude-haiku-5.5"
    assert sent["text"].startswith("click it") and "Save button" in sent["text"]


def test_ask_refuses_without_a_fresh_selection(monkeypatch):
    monkeypatch.setattr("gazebox.pointer.warp_cursor", lambda x, y: None)
    server, calls = fake_freefall()
    assert freefall.ask("click it", server=server) == 1
    select()
    assert freefall.ask("click it", max_age=-1, server=server) == 1
    assert calls["run"] == []


@pytest.mark.skipif(
    not os.environ.get("GAZEBOX_TEST_FREEFALL_BIN"),
    reason="set GAZEBOX_TEST_FREEFALL_BIN to a real `freefall` executable",
)
def test_real_freefall_mcp_server(tmp_path):
    """Talk to the real `freefall mcp` (its own venv, mcp 1.x) from gazebox's mcp 2.x client."""
    from mcp.client.client import Client
    from mcp.client.stdio import StdioServerParameters

    binary = os.environ["GAZEBOX_TEST_FREEFALL_BIN"]
    assert shutil.which(binary) or os.path.exists(binary)
    params = StdioServerParameters(command=binary, args=["mcp"], env={**os.environ, "HOME": str(tmp_path)})

    async def probe():
        async with Client(params) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            tasks = await c.call_tool("freefall_tasks", {})
            return names, tasks

    names, tasks = asyncio.run(probe())
    assert {"freefall_run_task", "freefall_task_status", "freefall_act", "freefall_observe"} <= names
    assert not tasks.is_error
