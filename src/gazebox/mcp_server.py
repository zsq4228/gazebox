"""MCP server so an agent can see what you looked at.

Codex and the ChatGPT desktop app: install the plugin in plugins/gazebox, which
starts this server through its launcher script.

Claude Code:
    claude mcp add gazebox -- /path/to/.venv/bin/gazebox mcp
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from gazebox.selection import latest_selection

INSTRUCTIONS = (
    "gazebox lets the user point at things on their screen by looking at them and holding a key. "
    "When the user says 'this', 'here', 'that one' or otherwise refers to something on their "
    "screen without naming it, call get_gaze_selection to see what they selected."
)


def describe(record: dict, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    age = (now - datetime.fromisoformat(record["created_at"])).total_seconds()
    info = {
        "kind": record.get("kind"),
        "label": record.get("label"),
        "age_seconds": round(age),
        "screen_rect_xywh": record.get("rect"),
        "calibration_error_px": record.get("calibration_error_px"),
    }
    if record.get("other_candidates"):
        info["other_candidates"] = record["other_candidates"]
    return info


def build_server():
    from mcp.server.mcpserver import Image, MCPServer

    from gazebox import __version__

    server = MCPServer(name="gazebox", version=__version__, instructions=INSTRUCTIONS)

    @server.tool(
        description=(
            "Return the screen region the user most recently selected with their gaze: "
            "a screenshot crop plus metadata (what it is, when, where on screen). "
            "kind='target' means an AI-refined element; the wider region is included for context."
        )
    )
    def get_gaze_selection(max_age_seconds: int = 900):
        record = latest_selection()
        if record is None:
            return "No gaze selection yet. Ask the user to hold the gazebox key while looking at the thing they mean."
        info = describe(record)
        if info["age_seconds"] > max_age_seconds:
            return (
                f"The latest gaze selection is {info['age_seconds']} s old, older than {max_age_seconds} s. "
                "Ask the user to select again."
            )
        out: list = [json.dumps(info, ensure_ascii=False), Image(path=record["image"])]
        region = record.get("region_image")
        if region and Path(region).exists():
            out += ["Wider region around the target, for context:", Image(path=region)]
        return out

    return server


def main() -> int:
    build_server().run()
    return 0
