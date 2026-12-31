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


def test_the_start_up_dot_is_on_unless_switched_off(monkeypatch):
    assert run_settings(monkeypatch, ["run"]).recenter == "start"
    assert run_settings(monkeypatch, ["run", "--no-recenter"]).recenter == "off"


def test_box_coverage_and_posture_threshold_can_be_set(monkeypatch, capsys):
    s = run_settings(monkeypatch, ["run"])
    assert s.box_coverage == 0.95 and s.box_min == 160 and s.box_max_frac == 0.6
    assert s.posture_threshold == 1.0 and s.double_tap_s == 0.45
    s = run_settings(monkeypatch, ["run", "--box-coverage", "0.9", "--posture-threshold", "1.5"])
    assert s.box_coverage == 0.9 and s.posture_threshold == 1.5
    assert run_settings(monkeypatch, ["run", "--posture-threshold", "0"]).posture_threshold == 0.0
    for bad in ("1", "0", "95"):
        with pytest.raises(SystemExit):
            cli.main(["run", "--box-coverage", bad])
        assert "--box-coverage must be between 0 and 1" in capsys.readouterr().err
