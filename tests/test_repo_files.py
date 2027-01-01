"""The repository's supporting files say what the code says."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import gazebox
from gazebox import cli, config

ROOT = Path(__file__).resolve().parents[1]


def test_changelog_starts_with_unreleased_and_covers_the_current_version():
    headings = re.findall(r"(?m)^## (.+)$", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    assert headings[0] == "Unreleased"
    released = [h.split(" - ") for h in headings[1:]]
    assert all(len(r) == 2 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", r[1]) for r in released), headings
    versions = [tuple(int(n) for n in r[0].split(".")) for r in released]
    assert versions == sorted(versions, reverse=True), "newest version first"
    assert released[0][0] == gazebox.__version__, "add the new version under Unreleased when the version changes"
    assert [r[1] for r in released] == sorted((r[1] for r in released), reverse=True)


def test_the_version_is_the_same_wherever_it_is_written():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'(?m)^version = "([^"]+)"$', pyproject).group(1) == gazebox.__version__
    manifest = (ROOT / "plugins" / "gazebox" / ".codex-plugin" / "plugin.json").read_text(encoding="utf-8")
    assert re.search(r'"version": "([^"]+)"', manifest).group(1) == gazebox.__version__


def test_changelog_says_what_a_user_of_the_last_version_will_notice():
    """The entry for this version names the changes in behaviour, in the words the code uses for them."""
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    entry = text.split(f"## {gazebox.__version__} - ", 1)[1].split("\n## ", 1)[0]
    s = config.Settings()
    for said in (
        f"about {s.box_coverage:.0%} of the time",
        f"between {s.box_min} px and {s.box_max_frac:g} of the screen's height",
        f"up to {config.SKYDIVE_PIN_S:.0f} seconds",
        f"longer than {s.max_hold_s:.0f} seconds",
        "Esc no longer clears the marker",
        "the first candidate is taken at once",
        "captured the place you had looked at before",
        "`README.zh-CN.md`",
    ):
        assert said in entry, said
    # Every command and flag the entry names is one the program has.
    parser = cli.build_parser(s, {})
    known = set()
    for action in parser._actions:
        for name, sub in (getattr(action, "choices", None) or {}).items():
            known.add(name)
            known.update(option for a in sub._actions for option in a.option_strings)
    for flag in set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", entry)):
        assert flag in known, f"CHANGELOG.md names {flag}, which gazebox does not have"
    for command in set(re.findall(r"`gazebox ([a-z]+)", entry)):
        assert command in known, f"CHANGELOG.md names `gazebox {command}`, which gazebox does not have"


def test_project_urls_point_at_the_repository():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    block = re.search(r"(?ms)^\[project\.urls\]\n(.*?)(?=^\[)", text)
    assert block, "pyproject.toml needs a [project.urls] table"
    urls = dict(re.findall(r'(?m)^(\w+) = "([^"]+)"$', block.group(1)))
    assert set(urls) == {"Homepage", "Issues", "Changelog"}
    assert all(u.startswith(urls["Homepage"]) for u in urls.values())
    assert urls["Changelog"].endswith("/CHANGELOG.md") and (ROOT / "CHANGELOG.md").exists()


FORM = ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.yml"
# What every report needs.
REQUIRED_FIELDS = {"what-happened", "command", "macos", "mac-model", "doctor"}
# What an accuracy report is useless without. A bug in setup has no calibration
# to report on, so the form asks for these and does not insist.
ACCURACY_FIELDS = {"eyewear", "lighting", "calibration-error", "trace"}


def form_fields() -> dict[str, bool]:
    """Every field of the form: its id, and whether it has to be filled in."""
    blocks = FORM.read_text(encoding="utf-8").split("\n  - type: ")[1:]
    fields = {}
    for block in blocks:
        found = re.search(r"(?m)^    id: ([\w-]+)$", block)
        if found:
            assert found.group(1) not in fields, f"two fields are called {found.group(1)}"
            fields[found.group(1)] = bool(re.search(r"(?m)^      required: true$", block))
    return fields


def test_bug_report_form_asks_for_what_a_report_needs_and_insists_only_where_every_bug_has_an_answer():
    fields = form_fields()
    assert REQUIRED_FIELDS | ACCURACY_FIELDS <= set(fields)
    assert {name for name, required in fields.items() if required} == REQUIRED_FIELDS
    text = FORM.read_text(encoding="utf-8")
    for command in ("gazebox doctor --json", "`--trace`", "gazebox calibrate --record"):
        assert command in text, command


def test_issue_templates_are_valid_forms():
    yaml = pytest.importorskip("yaml")
    form = yaml.safe_load(FORM.read_text(encoding="utf-8"))
    assert form["name"] and form["description"] and isinstance(form["body"], list)
    for item in form["body"]:
        assert item["type"] in {"markdown", "input", "textarea", "dropdown", "checkboxes"}
        if item["type"] == "markdown":
            assert item["attributes"]["value"].strip()
            continue
        assert item["id"] and item["attributes"]["label"]
        if item["type"] == "dropdown":
            assert len(item["attributes"]["options"]) >= 2
    required = {item["id"] for item in form["body"] if item.get("validations", {}).get("required")}
    assert required == REQUIRED_FIELDS
    config = yaml.safe_load((FORM.parent / "config.yml").read_text(encoding="utf-8"))
    assert isinstance(config["blank_issues_enabled"], bool)


def test_contributing_names_commands_that_exist():
    text = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "scripts/make_readme_assets.py" in text and (ROOT / "scripts" / "make_readme_assets.py").exists()
    assert 'pip install -e ".[dev]"' in text and "pytest" in text
    assert "tests/test_readme.py" in text and (ROOT / "tests" / "test_readme.py").exists()
    assert "README.zh-CN.md" in text and (ROOT / "README.zh-CN.md").exists()
    # What it asks a reporter to run is what the program takes.
    parser = cli.build_parser(config.Settings(), {})
    assert parser.parse_args(["doctor", "--json"]).json is True
    assert parser.parse_args(["run", "--trace"]).trace is True
    assert parser.parse_args(["calibrate", "--record"]).record is True
    assert parser.parse_args(["eval", "a.npz"]).file == "a.npz"
    for command in ("`gazebox doctor --json`", "`--trace`", "`gazebox calibrate --record`", "`gazebox eval FILE`"):
        assert command in text, command
    assert str(config.traces_dir().name) in text and str(config.recordings_dir().name) in text
    for target in re.findall(r"\]\((?!https?:)([^)#]+)", text):
        assert (ROOT / target).exists(), f"CONTRIBUTING.md links to {target}, which does not exist"
