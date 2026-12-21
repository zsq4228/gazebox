"""Hand a gaze selection to Freefall (https://github.com/walidboulanouar/freefall).

Freefall is an open-source voice-and-screen agent that works with any model
(OpenAI, Anthropic, Gemini, OpenRouter, DeepSeek, Ollama, LM Studio...).
gazebox supplies the "where"; Freefall and the model you picked in it do the
"what".

Two ways in:
  1. Pointer: `gazebox run --freefall` moves the pointer to what you looked at.
     Hold Freefall's talk shortcut (Ctrl+Space) and say "click", "double
     click", "right click" or "scroll down": the Freefall app runs these
     instant commands at the pointer, with no model call. Only the app is needed.
  2. Task: for anything the model has to understand ("what is this", "type
     hello here"), `gazebox ask "instruction"` moves the pointer to your latest
     selection and starts a Freefall task over MCP (`freefall mcp`), with the
     selection described in the task text. The app's planner is not told the
     pointer position, so the description is what carries "this". This needs
     the `freefall` command.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from gazebox.selection import latest_selection

DEFAULT_PORT = 8765
TERMINAL_OUTCOMES = {"completed", "stopped", "needs_input"}


def freefall_command() -> list[str]:
    """The command that starts Freefall's MCP server. Override with GAZEBOX_FREEFALL_CMD."""
    return shlex.split(os.environ.get("GAZEBOX_FREEFALL_CMD", "freefall")) + ["mcp"]


def brain_running(port: int = DEFAULT_PORT) -> bool:
    """True when a Freefall brain (the app, or `freefall serve`) has its control socket up."""
    return (Path.home() / ".freefall" / f"control-{port}.sock").exists()


def selection_point(record: dict) -> tuple[float, float]:
    x, y, w, h = record["rect"]
    return x + w / 2, y + h / 2


def selection_age(record: dict, now: datetime | None = None) -> float:
    now = now or datetime.now(timezone.utc)
    return (now - datetime.fromisoformat(record["created_at"])).total_seconds()


def task_text(instruction: str, record: dict) -> str:
    """The instruction plus a short, factual note on what the user looked at."""
    x, y, w, h = record["rect"]
    cx, cy = selection_point(record)
    what = f'"{record["label"]}"' if record.get("label") else "the thing the user looked at"
    return (
        f"{instruction.strip()}\n\n"
        f"(From gazebox: the user selected {what} with their eyes, a {w}x{h} pt area at "
        f"x={x} y={y} in screen points, centre ({cx:.0f}, {cy:.0f}). 'This', 'that' and "
        f"'here' mean that thing. The mouse pointer has been moved onto it.)"
    )


def _structured(result) -> Any:
    """The JSON a Freefall tool returned (text content), or raise on a tool error."""
    texts = [c.text for c in result.content if getattr(c, "type", "") == "text"]
    if result.is_error:
        raise RuntimeError(" ".join(texts) or "Freefall tool error")
    if getattr(result, "structured_content", None):
        data = result.structured_content
        return data.get("result", data) if isinstance(data, dict) else data
    for t in texts:
        try:
            return json.loads(t)
        except json.JSONDecodeError:
            continue
    return texts[0] if texts else None


async def run_task(
    server,
    text: str,
    mode: str | None = None,
    provider: str | None = None,
    wait: bool = False,
    timeout: float = 120.0,
    poll: float = 1.0,
    on_update: Callable[[dict], None] | None = None,
) -> dict:
    """Start a Freefall task over MCP and optionally wait for its outcome.

    `server` is anything mcp.client.Client accepts: StdioServerParameters for the
    real `freefall mcp`, or an in-process server in tests.
    """
    from mcp.client.client import Client

    args: dict[str, Any] = {"text": text}
    if mode:
        args["mode"] = mode
    if provider:
        args["provider"] = provider
    async with Client(server) as client:
        started = _structured(await client.call_tool("freefall_run_task", args))
        if not wait or not isinstance(started, dict):
            return started
        task_id = started.get("task_id", started.get("id"))
        if task_id is None:
            return started
        deadline = time.monotonic() + timeout
        status = started
        while time.monotonic() < deadline:
            status = _structured(await client.call_tool("freefall_task_status", {"id": task_id}))
            if on_update:
                on_update(status)
            if isinstance(status, dict) and status.get("outcome") in TERMINAL_OUTCOMES:
                return status
            await asyncio.sleep(poll)
        return {**(status if isinstance(status, dict) else {}), "outcome": "timeout"}


def ask(
    instruction: str,
    mode: str | None = None,
    provider: str | None = None,
    wait: bool = False,
    max_age: float = 300.0,
    move_pointer: bool = True,
    server=None,
) -> int:
    """CLI entry: latest selection + instruction -> Freefall task. Returns an exit code."""
    record = latest_selection()
    if record is None:
        print("No gaze selection yet. Run `gazebox run`, hold the key and look at something first.")
        return 1
    age = selection_age(record)
    if age > max_age:
        print(f"The latest selection is {age:.0f} s old (limit {max_age:.0f} s). Select again.")
        return 1
    if move_pointer:
        from gazebox.pointer import warp_cursor

        warp_cursor(*selection_point(record))
    if server is None:
        from mcp.client.stdio import StdioServerParameters

        cmd = freefall_command()
        server = StdioServerParameters(command=cmd[0], args=cmd[1:])
        if not brain_running():
            print("note: no Freefall brain found (~/.freefall/control-8765.sock). Open the Freefall app first.")

    def show(status: dict) -> None:
        label = status.get("state") or status.get("status") or ""
        print(f"  … {label}")

    try:
        result = asyncio.run(
            run_task(server, task_text(instruction, record), mode, provider, wait, on_update=show if wait else None)
        )
    except FileNotFoundError:
        print(
            "Could not start `freefall mcp`. Install Freefall's command line (see its README) "
            "or point GAZEBOX_FREEFALL_CMD at it."
        )
        return 1
    except Exception as e:
        print(f"Freefall refused the task: {e}")
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False) if isinstance(result, (dict, list)) else result)
    if isinstance(result, dict) and result.get("outcome") in ("stopped", "timeout"):
        return 1
    return 0
