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


def test_the_runs_that_skip_tests_list_them_with_the_reason(workflow):
    """Both jobs skip the macOS smoke tests in their first run of the suite. -rs puts each one in the log."""
    steps = re.split(r"^      - ", job(workflow, "linux") + job(workflow, "macos"), flags=re.M)[1:]
    suite_runs = [step for step in steps if "python -m pytest" in step and "tests/macos" not in step]
    assert len(suite_runs) == 2 and all("python -m pytest -q -rs" in step for step in suite_runs)
    # The smoke step reports every test, skipped ones included.
    smoke = next(step for step in steps if 'GAZEBOX_MAC_GUI: "1"' in step)
    assert "python -m pytest -q -rA tests/macos" in smoke


def test_a_smoke_test_that_cannot_run_is_skipped_at_a_desk_and_fails_in_ci(monkeypatch):
    """The smoke tests are the only run the macOS code gets, so in CI none of them may pass by not running."""
    monkeypatch.syspath_prepend(str(ROOT / "tests" / "macos"))
    import mac_gui

    monkeypatch.delenv("CI", raising=False)
    with pytest.raises(pytest.skip.Exception, match="not granted here"):
        mac_gui.cannot_run_here("Input Monitoring is not granted here")
    monkeypatch.setenv("CI", "true")  # as GitHub Actions sets it
    with pytest.raises(pytest.fail.Exception, match="not granted here. In CI every smoke test has to run."):
        mac_gui.cannot_run_here("Input Monitoring is not granted here")
    # No smoke test skips itself in any other way.
    for test_file in (ROOT / "tests" / "macos").glob("test_*.py"):
        assert "pytest.skip(" not in test_file.read_text(), test_file.name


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


def uv_tool_step(workflow: str) -> str:
    steps = re.split(r"^      - ", job(workflow, "macos"), flags=re.M)[1:]
    return next(step for step in steps if "uv tool install" in step)


def test_macos_job_installs_gazebox_as_a_uv_tool_and_runs_that_one(workflow):
    step = uv_tool_step(workflow)
    assert 'uv tool install --python 3.12 ".[all]"' in step
    # The editable install from the first step is on the PATH as well. What is
    # run here is the tool, by where uv put it.
    assert 'tool="$(uv tool dir --bin)/gazebox"' in step
    assert '"$tool" --version' in step and '"$tool" doctor --json > doctor.json' in step
    # A runner has no camera and no calibration, so the doctor says "not ready" there. That must not end the step.
    assert re.search(r'doctor --json > doctor\.json \|\| ', step)
    assert "if: ${{ !cancelled() }}" in step and "continue-on-error" not in step
    macos = job(workflow, "macos")
    assert macos.index("GAZEBOX_MAC_GUI") < macos.index("uv tool install") < macos.index("upload-artifact")
    assert "cp doctor.json smoke-out/" in step  # so that what a real Mac answered can be read afterwards


def doctor_check(workflow: str) -> str:
    """The Python that the workflow runs over doctor.json."""
    block = re.search(r"python - <<'PY'\n(.*?)\n\s*PY\n", uv_tool_step(workflow), re.S).group(1)
    lines = block.split("\n")
    indent = min(len(line) - len(line.lstrip()) for line in lines if line.strip())
    return "\n".join(line[indent:] for line in lines)


def test_the_doctor_check_in_the_workflow_asks_for_a_key_per_permission(workflow):
    from gazebox import permissions

    check = doctor_check(workflow)
    compile(check, "ci.yml", "exec")
    for name in permissions.PANES:
        assert f'"{name}"' in check


def test_the_doctor_check_in_the_workflow_passes_on_what_the_doctor_prints(workflow, monkeypatch, tmp_path, capsys, fake_pynput):
    """The check is written for a report nobody here has seen from a real Mac, so it is run on a made-up one."""
    import json

    import made_up_mac
    from gazebox import cli

    mac = made_up_mac.install(monkeypatch)
    mac.summary.update(camera="not_asked")  # as on a runner: no camera, and nobody to ask
    assert cli.main(["doctor", "--json"]) == 1
    (tmp_path / "doctor.json").write_text(capsys.readouterr().out)
    monkeypatch.chdir(tmp_path)
    exec(compile(doctor_check(workflow), "ci.yml", "exec"), {})

    # It does notice a probe that gave no real answer.
    report = json.loads((tmp_path / "doctor.json").read_text())
    report["input_monitoring"] = "unknown"
    (tmp_path / "doctor.json").write_text(json.dumps(report))
    with pytest.raises(AssertionError):
        exec(compile(doctor_check(workflow), "ci.yml", "exec"), {})
