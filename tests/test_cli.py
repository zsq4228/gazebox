import pytest

from gazebox import cli


def run_settings(monkeypatch, argv):
    seen = {}
    monkeypatch.setattr("gazebox.app.run_app", lambda settings: seen.setdefault("s", settings) and 0)
    assert cli.main(argv) == 0
    return seen["s"]


def test_the_box_is_steady_unless_asked_to_drag(monkeypatch):
    assert run_settings(monkeypatch, ["run"]).box_follow == "steady"
    assert run_settings(monkeypatch, ["run", "--box-follow", "drag"]).box_follow == "drag"
    with pytest.raises(SystemExit):
        cli.main(["run", "--box-follow", "glide"])


def test_hold_safety_defaults_and_the_switch_for_chords(monkeypatch):
    s = run_settings(monkeypatch, ["run"])
    assert s.chord_cancel and s.max_hold_s == 15.0 and s.settle_lead_s == 0.14
    assert not run_settings(monkeypatch, ["run", "--no-chord-cancel"]).chord_cancel
