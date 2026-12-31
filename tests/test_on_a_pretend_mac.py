"""The macOS unit tests, run once more on a machine that answers like a Mac (see pretend_mac.py).

The macOS job in CI runs the whole suite before the GUI smoke tests. A unit
test that reaches the real system fails there, and nothing here would have
said so beforehand.
"""

import re
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# The tests of the modules that talk to macOS, and of the ones that call those: first run and the
# doctor, the camera permission, the key listeners, the pointer, and the app with its menu.
MAC_UNIT_TESTS = [
    "test_permissions.py", "test_macos.py", "test_context.py", "test_hotkey_quartz.py", "test_menubar.py",
    "test_setup.py", "test_cli.py", "test_tracker.py", "test_hotkey.py", "test_pointer.py", "test_app.py",
    "test_app_context.py", "test_calibration_window.py", "test_ci_workflow.py",
]  # fmt: skip

pytestmark = pytest.mark.skipif(sys.platform == "darwin", reason="on a Mac the ordinary run meets the real system")


def run_pytest(*args: str) -> subprocess.CompletedProcess:
    paths = [str(ROOT / "src"), str(ROOT / "tests"), os.environ.get("PYTHONPATH", "")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(path for path in paths if path))
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "pretend_mac", "-p", "no:cacheprovider", *args]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env, timeout=600)


def test_the_macos_unit_tests_pass_where_the_system_answers():
    done = run_pytest(*(str(ROOT / "tests" / name) for name in MAC_UNIT_TESTS))
    assert done.returncode == 0, done.stdout[-8000:] + done.stderr[-2000:]


def test_a_test_that_reaches_the_real_system_is_caught(tmp_path):
    """The check above is only worth something if the plugin notices."""
    careless = tmp_path / "test_careless.py"
    careless.write_text(
        "import sys\n"
        "from gazebox import macos, permissions\n"
        "def test_asks_the_real_iokit():\n"
        "    assert permissions.input_monitoring() == 'granted'\n"
        "def test_moves_the_real_pointer():\n"
        "    assert macos.warp_pointer(10, 10) is False\n"
        "def test_brings_its_own(monkeypatch):\n"
        "    monkeypatch.setattr(permissions, '_hid_listen_access', lambda: 1)\n"
        "    monkeypatch.setitem(sys.modules, 'Quartz', None)\n"
        "    assert permissions.input_monitoring() == 'denied'\n"
        "    assert macos.warp_pointer(10, 10) is False\n"
    )
    done = run_pytest("-rE", str(careless))
    assert done.returncode != 0, done.stdout
    assert "IOKit.IOHIDCheckAccess" in done.stdout and "Quartz.CGWarpMouseCursorPosition" in done.stdout, done.stdout
    # pytest's summary lines read "ERROR path::test_name" with or without " - reason" after them.
    blamed = re.findall(r"^ERROR \S*::(\w+)", done.stdout, re.M)
    assert blamed == ["test_asks_the_real_iokit", "test_moves_the_real_pointer"], done.stdout
