"""Reading saved selections back.

`gazebox run` writes each selection into ~/.gazebox/selections (see
selection.py) and points latest.json at the current one. The MCP server only
reads them, in a process that ChatGPT, Codex or Claude Code starts. Nothing
here imports numpy, OpenCV or Qt, so that process starts as fast as it can.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from gazebox import config

# A selection is named after the moment it was saved (selection.save_selection).
# Ids arrive from an agent as text, so anything else is refused before it gets
# near a file name.
ID_PATTERN = re.compile(r"\d{8}-\d{6}-\d{6}")


def _read(path: Path) -> dict | None:
    """The record in `path`, or None when it is missing, unreadable, or its crop is gone."""
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    image = record.get("image")
    if not isinstance(image, str) or not Path(image).is_file():
        return None
    return record


def latest_selection() -> dict | None:
    """The current selection: the one latest.json points at."""
    return _read(config.latest_path())


def load_selection(selection_id: str) -> dict | None:
    """The saved selection with this id, or None when there is none (any more)."""
    if not isinstance(selection_id, str) or not ID_PATTERN.fullmatch(selection_id):
        return None
    return _read(config.selections_dir() / f"{selection_id}.json")


def recent_selections(limit: int) -> list[dict]:
    """Up to `limit` saved selections, the newest first."""
    out: list[dict] = []
    if limit <= 0:
        return out
    # Ids are timestamps, so sorting the file names sorts by time.
    for path in sorted(config.selections_dir().glob("*.json"), reverse=True):
        record = _read(path)
        if record is not None:
            out.append(record)
            if len(out) >= limit:
                break
    return out


def created_at(record: dict) -> datetime | None:
    """When the selection was made, as an aware datetime, or None when the record does not say."""
    try:
        made = datetime.fromisoformat(record["created_at"])
    except (KeyError, TypeError, ValueError):
        return None
    return made if made.tzinfo else made.replace(tzinfo=timezone.utc)
