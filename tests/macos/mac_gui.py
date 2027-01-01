"""Shared by the macOS GUI smoke tests: the real system calls, on a real window server.

Tests in this directory are skipped unless this is a Mac and GAZEBOX_MAC_GUI=1
(the macOS job in .github/workflows/ci.yml sets it). They post key events,
move the pointer and open System Settings for a few seconds, and they need
Screen Recording, Input Monitoring and Accessibility for the app they are
started from, so they must never run by accident.

A test module opts in with:

    from mac_gui import requires_mac_gui, run_scenario, smoke_out
    pytestmark = requires_mac_gui

This is a plain module with plain functions, and not a conftest.py with
fixtures, on purpose: the other tests do `from conftest import ...`, and a
second file of that name would shadow theirs.

Screenshots and the JSON each scenario reports go to $GAZEBOX_SMOKE_OUT, which
CI uploads, or to a temporary directory.
"""

import functools
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ENABLED = sys.platform == "darwin" and os.environ.get("GAZEBOX_MAC_GUI") == "1"

requires_mac_gui = pytest.mark.skipif(not ENABLED, reason="macOS GUI smoke test: needs a Mac and GAZEBOX_MAC_GUI=1")


def cannot_run_here(reason: str) -> None:
    """Leave a smoke test that this Mac does not let run, by skipping it. In CI that is a failure.

    The runners are set up so that every smoke test can run, and this is the
    only run the macOS code gets: a test that was skipped there would pass
    for one that was run.
    """
    if os.environ.get("CI"):
        pytest.fail(f"{reason}. In CI every smoke test has to run.")
    pytest.skip(reason)


@functools.lru_cache(maxsize=None)
def smoke_out() -> Path:
    """Where screenshots and scenario reports are kept (one directory per test run)."""
    named = os.environ.get("GAZEBOX_SMOKE_OUT")
    path = Path(named).resolve() if named else Path(tempfile.mkdtemp(prefix="gazebox-smoke-"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_scenario(name: str, timeout: float = 90.0) -> dict:
    """Run one scenario from gui_scenarios.py and return the dict it reported.

    Each scenario gets its own process: Qt allows one application object per
    process, and a system call that crashes then fails one test and not the run.
    """
    out_dir = smoke_out()
    report = out_dir / f"{name}.json"
    report.unlink(missing_ok=True)
    env = dict(os.environ, QT_QPA_PLATFORM="cocoa")
    cmd = [sys.executable, str(HERE / "gui_scenarios.py"), name, str(out_dir)]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        pytest.fail(f"scenario {name} did not finish in {timeout:.0f} s\n{e.stdout}\n{e.stderr}")
    log = f"exit code {done.returncode}\n--- stdout\n{done.stdout[-4000:]}\n--- stderr\n{done.stderr[-4000:]}"
    assert report.exists(), f"scenario {name} wrote no report\n{log}"
    result = json.loads(report.read_text())
    assert "crashed" not in result, f"scenario {name} raised\n{json.dumps(result, indent=1)}\n{log}"
    return result
