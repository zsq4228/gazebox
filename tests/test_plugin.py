"""The Codex / ChatGPT plugin package under plugins/gazebox."""

import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import gazebox
from gazebox import config

REPO = Path(__file__).resolve().parents[1]
PLUGIN = REPO / "plugins" / "gazebox"
LAUNCHER = PLUGIN / "scripts" / "launch-gazebox-mcp"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def test_manifest_points_at_files_that_exist():
    m = load(PLUGIN / ".codex-plugin" / "plugin.json")
    assert m["name"] == "gazebox" and m["version"] == gazebox.__version__
    assert re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?", m["name"])
    assert (PLUGIN / m["skills"]).is_dir() and (PLUGIN / m["mcpServers"]).is_file()
    for key in ("displayName", "shortDescription", "longDescription", "developerName", "category", "capabilities", "defaultPrompt", "websiteURL"):
        assert m["interface"][key], key
    assert [p.name for p in (PLUGIN / ".codex-plugin").iterdir()] == ["plugin.json"]


def test_mcp_config_runs_the_bundled_launcher():
    server = load(PLUGIN / ".mcp.json")["mcpServers"]["gazebox"]
    assert server["command"].startswith("./") and (PLUGIN / server["command"]).resolve() == LAUNCHER
    assert os.access(LAUNCHER, os.X_OK) and LAUNCHER.read_text().startswith("#!/bin/sh\n")
    assert "\r" not in LAUNCHER.read_text()


def test_marketplace_entry_resolves_to_the_plugin():
    market = load(REPO / ".agents" / "plugins" / "marketplace.json")
    (entry,) = market["plugins"]
    assert entry["name"] == "gazebox" and entry["source"]["path"].startswith("./")
    assert (REPO / entry["source"]["path"]).resolve() == PLUGIN
    assert entry["policy"]["installation"] and entry["policy"]["authentication"] and entry["category"]


def test_skill_frontmatter_matches_its_folder_and_names_the_real_tool():
    (skill_dir,) = [d for d in (PLUGIN / "skills").iterdir() if d.is_dir()]
    text = (skill_dir / "SKILL.md").read_text()
    front = re.match(r"---\n(.*?)\n---\n", text, re.S).group(1)
    fields = dict(line.split(": ", 1) for line in front.splitlines())
    assert fields["name"] == skill_dir.name and len(fields["description"]) > 40

    from gazebox.mcp_server import build_server

    tools = [t.name for t in asyncio.run(build_server().list_tools())]
    assert tools == ["get_gaze_selection"] and "`get_gaze_selection`" in text


def launcher_env(home: Path, **extra) -> dict:
    """What a Dock-launched app gives a child process: no venv, a bare PATH."""
    return {"HOME": str(home), "PATH": "/usr/bin:/bin", "GAZEBOX_HOME": str(home / ".gazebox"), **extra}


def test_launcher_finds_gazebox_through_the_recorded_python(tmp_path, gazebox_home):
    from mcp.client.client import Client
    from mcp.client.stdio import StdioServerParameters

    config.record_python()
    assert config.python_path_file().read_text().strip() == sys.executable
    env = launcher_env(tmp_path, GAZEBOX_HOME=str(gazebox_home))
    for key in ("LD_LIBRARY_PATH",):  # needed only on this headless test box
        if key in os.environ:
            env[key] = os.environ[key]
    params = StdioServerParameters(command=str(LAUNCHER), args=[], env=env, cwd=str(PLUGIN))

    async def probe():
        async with Client(params) as client:
            tools = [t.name for t in (await client.list_tools()).tools]
            result = await client.call_tool("get_gaze_selection", {})
            return tools, result

    tools, result = asyncio.run(probe())
    assert tools == ["get_gaze_selection"]
    assert "No gaze selection yet" in result.content[0].text


def test_launcher_says_what_to_do_when_gazebox_is_missing(tmp_path):
    out = subprocess.run([str(LAUNCHER)], env=launcher_env(tmp_path), capture_output=True, text=True, timeout=20)
    assert out.returncode == 127
    assert "gazebox doctor" in out.stderr and "GAZEBOX_BIN" in out.stderr


def test_launcher_honours_gazebox_bin(tmp_path):
    fake = tmp_path / "fake-gazebox"
    fake.write_text('#!/bin/sh\necho "ran with: $1"\n')
    fake.chmod(0o755)
    out = subprocess.run([str(LAUNCHER)], env=launcher_env(tmp_path, GAZEBOX_BIN=str(fake)), capture_output=True, text=True, timeout=20)
    assert out.returncode == 0 and out.stdout.strip() == "ran with: mcp"
