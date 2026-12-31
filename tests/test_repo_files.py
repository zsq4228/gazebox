"""The repository's supporting files say what the code says."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import gazebox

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


def test_project_urls_point_at_the_repository():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    block = re.search(r"(?ms)^\[project\.urls\]\n(.*?)(?=^\[)", text)
    assert block, "pyproject.toml needs a [project.urls] table"
    urls = dict(re.findall(r'(?m)^(\w+) = "([^"]+)"$', block.group(1)))
    assert set(urls) == {"Homepage", "Issues", "Changelog"}
    assert all(u.startswith(urls["Homepage"]) for u in urls.values())
    assert urls["Changelog"].endswith("/CHANGELOG.md") and (ROOT / "CHANGELOG.md").exists()


FORM = ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.yml"
# What an accuracy report is useless without.
REQUIRED_FIELDS = {"what-happened", "macos", "mac-model", "eyewear", "lighting", "calibration-error", "doctor"}


def test_bug_report_form_asks_for_what_an_accuracy_report_needs():
    text = FORM.read_text(encoding="utf-8")
    ids = re.findall(r"(?m)^    id: ([\w-]+)$", text)
    assert len(ids) == len(set(ids)) and REQUIRED_FIELDS <= set(ids)
    assert "gazebox doctor" in text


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
    assert REQUIRED_FIELDS <= required
    config = yaml.safe_load((FORM.parent / "config.yml").read_text(encoding="utf-8"))
    assert isinstance(config["blank_issues_enabled"], bool)


def test_contributing_names_commands_that_exist():
    text = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "scripts/make_readme_assets.py" in text and (ROOT / "scripts" / "make_readme_assets.py").exists()
    assert 'pip install -e ".[dev]"' in text and "pytest" in text
    for target in re.findall(r"\]\((?!https?:)([^)#]+)", text):
        assert (ROOT / target).exists(), f"CONTRIBUTING.md links to {target}, which does not exist"
