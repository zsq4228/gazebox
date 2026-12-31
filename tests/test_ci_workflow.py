"""The CI workflow and the smoke tests have to agree on names that neither can check alone."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


@pytest.fixture(scope="module")
def workflow() -> str:
    return WORKFLOW.read_text()


def job(workflow: str, name: str) -> str:
    """The text of one job: from its `  name:` line to the next line indented like it."""
    match = re.search(rf"^  {name}:\n(.*?)(?=^  \S|\Z)", workflow, re.M | re.S)
    assert match, f"no job named {name}"
    return match.group(1)


def test_runs_on_push_and_pull_request(workflow):
    trigger = re.search(r"^on:\n((?:  .*\n)+)", workflow, re.M).group(1)
    assert "push:" in trigger and "pull_request:" in trigger


def test_linux_job(workflow):
    linux = job(workflow, "linux")
    assert "ubuntu-latest" in linux
    assert 'python-version: ["3.10", "3.12"]' in linux
    for package in ("libegl1", "libgl1", "libxkbcommon0", "libfontconfig1", "libdbus-1-3", "libgles2"):
        assert package in linux
    assert 'pip install -e ".[dev]"' in linux
    assert "pytest -q" in linux


def test_macos_job_runs_the_suite_offscreen_then_the_gui_smoke_tests(workflow):
    macos = job(workflow, "macos")
    assert "os: [macos-15, macos-26]" in macos
    assert 'python-version: "3.12"' in macos
    assert 'pip install -e ".[dev]"' in macos and "pyobjc-framework-Vision" in macos
    offscreen, gui = macos.index("QT_QPA_PLATFORM: offscreen"), macos.index("GAZEBOX_MAC_GUI")
    assert offscreen < gui
    assert "QT_QPA_PLATFORM: cocoa" in macos[gui:]
    assert "upload-artifact" in macos[gui:] and "if: always()" in macos[gui:]


def test_a_failing_unit_test_does_not_keep_the_gui_smoke_tests_from_running(workflow):
    """They are the only run the macOS code gets, so they must not wait on the rest of the suite."""
    steps = re.split(r"^      - ", job(workflow, "macos"), flags=re.M)[1:]
    offscreen = next(step for step in steps if "QT_QPA_PLATFORM: offscreen" in step)
    smoke = next(step for step in steps if 'GAZEBOX_MAC_GUI: "1"' in step)
    assert "if: ${{ !cancelled() }}" in smoke
    # The failure itself still fails the job.
    assert "continue-on-error" not in offscreen and "continue-on-error" not in smoke


def test_workflow_and_smoke_tests_use_the_same_names(workflow):
    helper = (ROOT / "tests" / "macos" / "mac_gui.py").read_text()
    macos = job(workflow, "macos")
    # the switch that lets the smoke tests run
    assert 'GAZEBOX_MAC_GUI: "1"' in macos
    assert 'os.environ.get("GAZEBOX_MAC_GUI") == "1"' in helper
    # the directory the tests write to is the one that gets uploaded
    out_dir = re.search(r"GAZEBOX_SMOKE_OUT: (\S+)", macos).group(1)
    assert f"path: {out_dir}" in macos
    assert 'os.environ.get("GAZEBOX_SMOKE_OUT")' in helper
    # the directory the job runs exists and holds tests
    target = re.search(r"pytest .*?(tests/\S+)", macos[macos.index("GAZEBOX_MAC_GUI") :]).group(1)
    assert list((ROOT / target).glob("test_*.py"))


def test_no_second_conftest_shadows_the_shared_one():
    """Tests import helpers with `from conftest import ...`; another conftest.py below tests/ would take that name."""
    assert [p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").rglob("conftest.py")] == ["tests/conftest.py"]


def test_camera_permission_framework_is_a_macos_only_dependency():
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert re.search(r"pyobjc-framework-AVFoundation\s*;\s*sys_platform\s*==\s*\\?['\"]darwin", pyproject)
