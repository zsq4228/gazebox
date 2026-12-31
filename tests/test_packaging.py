"""What pyproject.toml promises an installer has to be what the code needs."""

import importlib.metadata
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
# Everything that is run from a checkout or an install: the package, the scripts, the tests.
SOURCES = [path for folder in ("src", "scripts", "tests") for path in sorted((ROOT / folder).rglob("*.py"))]


def dependencies() -> list[str]:
    block = re.search(r"(?ms)^dependencies = \[\n(.*?)^\]", PYPROJECT).group(1)
    return re.findall(r'(?m)^\s*"([^"]+)",', block)


def qt_modules_imported() -> dict[str, list[str]]:
    """Qt module -> the files that import it, as `from PySide6.X import` or `from PySide6 import X` or `PySide6.X`."""
    found: dict[str, list[str]] = {}
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        names = set(re.findall(r"\bPySide6\.(Qt\w+)", text))
        for listed in re.findall(r"(?m)^\s*from PySide6 import ([\w, ]+)", text):
            names |= {name.split()[0] for name in listed.split(",") if name.strip().startswith("Qt")}
        for name in names:
            found.setdefault(name, []).append(path.relative_to(ROOT).as_posix())
    return found


def test_qt_comes_from_the_essentials_wheel_and_not_from_the_whole_of_pyside6():
    """The whole of PySide6 is four times the download, for add-ons gazebox does not use."""
    names = [re.split(r"[<>=!~; \[]", dep, maxsplit=1)[0].lower() for dep in dependencies()]
    assert "pyside6-essentials" in names and "pyside6" not in names and "pyside6-addons" not in names
    for extra in re.findall(r'(?m)^(?:snap|mcp|ocr|all|dev) = \[(.*)\]$', PYPROJECT):
        assert "pyside6" not in extra.lower()


def test_nothing_gazebox_imports_from_qt_is_in_the_add_ons_only():
    used = qt_modules_imported()
    assert {"QtCore", "QtGui", "QtWidgets"} <= set(used)  # the search does find them
    try:
        files = importlib.metadata.files("PySide6_Essentials") or []
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("PySide6-Essentials is not installed as a distribution of its own")
    # A module is there as a compiled library, with a stub file beside it; either says so.
    module = re.compile(r"PySide6/(Qt\w+)\.(?:pyi|abi3\.so|pyd)")
    in_essentials = {match.group(1) for f in files if (match := module.fullmatch(f.as_posix()))}
    assert {"QtCore", "QtGui", "QtWidgets"} <= in_essentials  # the wheel's file list is read the right way
    missing = {name: where for name, where in used.items() if name not in in_essentials}
    assert not missing, f"not in PySide6-Essentials: {missing}"


def test_the_classifiers_say_macos():
    classifiers = re.search(r"(?ms)^classifiers = \[\n(.*?)^\]", PYPROJECT).group(1)
    for wanted in ("Operating System :: MacOS", "Operating System :: MacOS :: MacOS X", "Environment :: MacOS X"):
        assert f'"{wanted}"' in classifiers
    assert "Windows" not in classifiers and "POSIX" not in classifiers and "OS Independent" not in classifiers


def test_the_doctor_states_the_same_requirement_as_the_comment_beside_the_classifiers():
    """There is no classifier for a processor, so pyproject.toml says it in words and the doctor says it to the user."""
    from gazebox import setup

    assert setup.REQUIRES == "macOS 13 or later on Apple silicon"
    assert "Apple silicon" in PYPROJECT and "arm64" in PYPROJECT
