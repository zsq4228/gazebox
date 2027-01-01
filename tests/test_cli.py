import dataclasses
import json
import pathlib
import sys
import types

import numpy as np
import pytest

import made_up_mac
from gazebox import __version__, cli, config, permissions, setup


@pytest.fixture(autouse=True)
def nothing_missing(monkeypatch):
    """`gazebox` with no command looks first at what is in place. Here everything is, unless a test says otherwise."""
    walks = []
    monkeypatch.setattr(setup, "walk", lambda settings, thorough=False: walks.append((settings, thorough)) or True)
    return walks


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


def test_the_limit_on_a_hold_can_be_moved_or_taken_away(monkeypatch, capsys):
    assert run_settings(monkeypatch, ["run", "--max-hold", "40"]).max_hold_s == 40.0
    assert run_settings(monkeypatch, ["run", "--max-hold", "0"]).max_hold_s == 0.0  # no limit
    # A limit shorter than a hold takes to begin would drop every hold.
    for bad in ("0.1", "-1"):
        with pytest.raises(SystemExit):
            cli.main(["run", "--max-hold", bad])
        assert "--max-hold must be 0, for no limit, or 1 second and more" in capsys.readouterr().err


def test_what_a_hold_does_can_be_set_in_the_config_file_and_a_flag_still_overrides_it(monkeypatch):
    """Someone who types accents with right Option wants the chord rule off on every run, not on the ones
    where the flag is remembered."""
    write_config("chord_cancel = false\nmax_hold_seconds = 0\ndouble_tap_seconds = 0\nposture_threshold = 0\n")
    s = run_settings(monkeypatch, ["run"])
    assert (s.chord_cancel, s.max_hold_s, s.double_tap_s, s.posture_threshold) == (False, 0.0, 0.0, 0.0)
    s = run_settings(
        monkeypatch, ["run", "--chord-cancel", "--max-hold", "20", "--double-tap", "0.5", "--posture-threshold", "2"]
    )
    assert (s.chord_cancel, s.max_hold_s, s.double_tap_s, s.posture_threshold) == (True, 20.0, 0.5, 2.0)
    for line, said in (
        ('chord_cancel = "no"', "chord_cancel must be true or false"),
        ("max_hold_seconds = 0.5", "max_hold_seconds must be 0, for no limit, or a number of seconds, 1 or more"),
        ("double_tap_seconds = -1", "double_tap_seconds must be a number of seconds, 0 or more"),
        ("posture_threshold = true", "posture_threshold must be a number, 0 or more"),
    ):
        write_config(line + "\n")
        with pytest.raises(config.ConfigError) as refused:
            config.read_config()
        assert said in str(refused.value)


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


def test_a_negative_posture_threshold_means_off(monkeypatch):
    assert run_settings(monkeypatch, ["run", "--posture-threshold", "-1"]).posture_threshold == 0.0


def test_the_double_tap_can_be_retimed_or_switched_off(monkeypatch):
    assert run_settings(monkeypatch, ["run", "--double-tap", "0.6"]).double_tap_s == 0.6
    assert run_settings(monkeypatch, ["run", "--double-tap", "0"]).double_tap_s == 0.0
    assert run_settings(monkeypatch, ["run", "--double-tap", "-1"]).double_tap_s == 0.0
    # The dot at start-up is a separate switch.
    assert run_settings(monkeypatch, ["run", "--double-tap", "0"]).recenter == "start"
    assert run_settings(monkeypatch, ["run", "--no-recenter"]).double_tap_s == 0.45


def test_the_box_cap_can_be_set(monkeypatch, capsys):
    assert run_settings(monkeypatch, ["run", "--box-max-frac", "0.71"]).box_max_frac == 0.71
    assert run_settings(monkeypatch, ["run", "--box-max-frac", "1"]).box_max_frac == 1.0
    for bad in ("0", "-0.5", "1.5"):
        with pytest.raises(SystemExit):
            cli.main(["run", "--box-max-frac", bad])
        assert "--box-max-frac must be above 0 and at most 1" in capsys.readouterr().err


def test_run_help_lists_the_switches_for_what_cannot_be_judged_without_a_mac(capsys):
    with pytest.raises(SystemExit):
        cli.main(["run", "--help"])
    text = capsys.readouterr().out
    for flag in ("--no-recenter", "--double-tap", "--box-coverage", "--box-max-frac", "--posture-threshold"):
        assert flag in text


# ---- the config file ---------------------------------------------------------------


def write_config(text):
    path = config.config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


EVERYTHING = """
hotkey = "f13"
camera = 1
mode = "skydive"
snap = true
model = "claude-haiku-4-5"
effort = "high"
warp = true
recenter = "off"
box_follow = "drag"
box_coverage = 0.9
trace = true
"""


def test_without_a_config_file_the_settings_are_the_built_in_ones(monkeypatch):
    assert not config.config_path().exists()
    assert config.read_config() == {} and config.load_settings() == config.Settings()
    assert run_settings(monkeypatch, ["run"]) == config.Settings()
    write_config("# nothing set\n")
    assert config.load_settings() == config.Settings()


def test_gazebox_alone_runs_with_what_the_config_file_says(monkeypatch):
    write_config(EVERYTHING)
    for argv in ([], ["run"]):
        s = run_settings(monkeypatch, argv)
        assert (s.hotkey, s.camera_index, s.mode, s.pin_s) == ("f13", 1, "skydive", None)
        assert config.pin_seconds(s, skydive=True) == config.SKYDIVE_PIN_S  # the marker time goes by the mode
        assert (s.snap, s.model, s.effort, s.warp) == (True, "claude-haiku-4-5", "high", True)
        assert (s.recenter, s.box_follow, s.box_coverage, s.trace) == ("off", "drag", 0.9, True)
        assert s == config.load_settings()
    # What the file does not mention stays as built in.
    assert s.chord_cancel and s.double_tap_s == 0.45 and s.box_max_frac == 0.6


def test_the_first_run_check_has_one_place_to_go(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "start", lambda settings: seen.append(("start", settings)) or 0)
    monkeypatch.setattr(cli, "run", lambda settings: seen.append(("run", settings)) or 0)
    assert cli.main([]) == 0 and cli.main(["run"]) == 0
    assert [name for name, _ in seen] == ["start", "run"] and seen[0][1] == seen[1][1] == config.Settings()
    # Flags do not take `gazebox` past it: only the word `run` does.
    assert cli.main(["--trace"]) == 0 and cli.main(["run", "--trace"]) == 0
    assert [name for name, _ in seen[2:]] == ["start", "run"] and seen[2][1] == seen[3][1] != config.Settings()


@pytest.mark.parametrize(
    "flags",
    [
        ["--skydive"],
        ["--trace"],
        ["--key", "right_shift"],  # the value of a flag is not to be taken for a command
        ["--key=f14"],
        ["--camera", "0", "--no-snap"],
        ["--pin", "5", "--mode", "plain", "--box-follow", "steady"],
        ["--show-gaze", "--effort", "low"],
    ],
    ids=" ".join,
)
def test_flags_with_no_command_are_the_flags_of_a_run(monkeypatch, flags):
    took_effect = False
    for text in ("", EVERYTHING):
        write_config(text)
        with_run = run_settings(monkeypatch, ["run", *flags])
        assert run_settings(monkeypatch, flags) == with_run
        took_effect = took_effect or with_run != config.load_settings()
    assert took_effect  # the two agree on more than what the file says


def test_help_and_version_with_no_command_are_about_gazebox_itself(capsys):
    from gazebox import __version__

    for flag in ("--version", "--vers"):  # argparse takes a flag cut short, and still does
        with pytest.raises(SystemExit) as e:
            cli.main([flag])
        assert e.value.code == 0 and capsys.readouterr().out == f"gazebox {__version__}\n"
    for flag in ("-h", "--help", "--he"):
        with pytest.raises(SystemExit) as e:
            cli.main([flag])
        out = capsys.readouterr().out
        assert e.value.code == 0 and out.startswith("usage: gazebox [-h] [--version]")
        assert all(command in out for command in ("calibrate", "config", "eval", "doctor"))
        # It says that the flags of a run can be given straight away, and where they are listed.
        assert "gazebox run --help" in " ".join(out.split())


def test_a_flag_overrides_the_file_and_a_flag_left_out_does_not(monkeypatch):
    write_config(EVERYTHING)
    s = run_settings(monkeypatch, ["run", "--key", "right_shift"])
    assert s.hotkey == "right_shift" and (s.camera_index, s.snap, s.box_follow) == (1, True, "drag")

    overrides = {
        ("--camera", "0"): ("camera_index", 0),
        ("--no-snap",): ("snap", False),
        ("--model", "claude-opus-5-5"): ("model", "claude-opus-5-5"),
        ("--effort", "medium"): ("effort", "medium"),
        ("--no-warp",): ("warp", False),
        ("--recenter", "start"): ("recenter", "start"),
        ("--box-follow", "steady"): ("box_follow", "steady"),
        ("--box-coverage", "0.8"): ("box_coverage", 0.8),
        ("--no-trace",): ("trace", False),
        ("--mode", "plain"): ("mode", "plain"),
        ("--mode", "auto"): ("mode", "auto"),
        ("--pin", "5"): ("pin_s", 5.0),
        ("--marker-scale", "1.5"): ("marker_scale", 1.5),
        ("--no-marker-follows-content",): ("marker_follows_content", False),
    }
    from_file = config.load_settings()
    for flags, (field, value) in overrides.items():
        s = run_settings(monkeypatch, ["run", *flags])
        assert getattr(s, field) == value != getattr(from_file, field), flags
        for other in dataclasses.fields(config.Settings):
            if other.name != field:
                assert getattr(s, other.name) == getattr(from_file, other.name), (flags, other.name)

    # And the other way round: the file says nothing, the flags switch things on.
    config.config_path().unlink()
    s = run_settings(monkeypatch, ["run", "--snap", "--warp", "--trace", "--no-recenter", "--skydive"])
    assert s.snap and s.warp and s.trace and s.recenter == "off" and s.mode == "skydive" and s.pin_s is None


def test_the_mode_is_auto_unless_the_file_or_a_flag_says_otherwise(monkeypatch):
    def mode(file_text, *flags):
        write_config(file_text)
        return run_settings(monkeypatch, ["run", *flags]).mode

    assert config.MODES == ("auto", "skydive", "plain") and config.Settings().mode == "auto"
    assert mode("") == "auto"
    assert mode("", "--skydive") == "skydive" == mode("", "--mode", "skydive")  # --skydive still forces it
    assert mode("", "--mode", "plain") == "plain"
    assert mode('mode = "skydive"') == "skydive" and mode('mode = "plain"') == "plain" and mode('mode = "auto"') == "auto"
    assert mode('mode = "skydive"', "--mode", "plain") == "plain" and mode('mode = "skydive"', "--mode", "auto") == "auto"
    assert mode('mode = "plain"', "--skydive") == "skydive"
    with pytest.raises(SystemExit):
        cli.main(["run", "--mode", "freefall"])


def test_the_marker_time_follows_the_mode_unless_someone_set_it(monkeypatch):
    def pin(file_text, *flags):
        """What was set, then how long a marker stays with Skydive marking off and on."""
        write_config(file_text)
        s = run_settings(monkeypatch, ["run", *flags])
        return s.pin_s, config.pin_seconds(s, skydive=False), config.pin_seconds(s, skydive=True)

    # Nobody said: no marker, and a minute while selections are marked for Skydive.
    assert pin("") == (None, 0.0, 60.0) == pin("", "--skydive") == pin("", "--mode", "plain")
    assert pin('mode = "skydive"') == (None, 0.0, 60.0)
    # Somebody said, on the command line or in the file: that figure, whatever the mode.
    assert pin("", "--pin", "8") == (8.0, 8.0, 8.0) == pin("", "--skydive", "--pin", "8")
    assert pin("", "--pin", "0") == (0.0, 0.0, 0.0) == pin("", "--skydive", "--pin", "0")  # no marker: they asked
    assert pin("", "--pin", "-4") == (0.0, 0.0, 0.0)
    assert pin('mode = "skydive"\npin_seconds = 5') == (5.0, 5.0, 5.0)
    assert pin('mode = "skydive"\npin_seconds = 0') == (0.0, 0.0, 0.0)
    assert pin("pin_seconds = 7") == (7.0, 7.0, 7.0) == pin("pin_seconds = 7", "--skydive")
    assert pin("pin_seconds = 7", "--pin", "0") == (0.0, 0.0, 0.0)
    assert pin("pin_seconds = 7.5", "--mode", "plain") == (7.5, 7.5, 7.5)


def test_the_marker_s_size_and_whether_it_follows_the_screen_can_be_set(monkeypatch, capsys):
    s = run_settings(monkeypatch, ["run"])
    assert s.marker_scale == 1.0 and s.marker_follows_content is True
    s = run_settings(monkeypatch, ["run", "--marker-scale", "0.65", "--no-marker-follows-content"])
    assert s.marker_scale == 0.65 and s.marker_follows_content is False
    write_config("marker_scale = 2\nmarker_follows_content = false\n")
    s = run_settings(monkeypatch, ["run"])
    assert s.marker_scale == 2.0 and isinstance(s.marker_scale, float) and s.marker_follows_content is False
    s = run_settings(monkeypatch, ["run", "--marker-scale", "1", "--marker-follows-content"])
    assert s.marker_scale == 1.0 and s.marker_follows_content is True
    for bad in ("0", "0.1", "-1", "9", "nan", "inf"):
        with pytest.raises(SystemExit):
            cli.main(["run", "--marker-scale", bad])
        assert "--marker-scale must be from 0.25 to 4, for example 1.5" in capsys.readouterr().err


def test_calibrate_takes_its_camera_from_the_file_too(monkeypatch):
    seen = []
    monkeypatch.setattr(
        "gazebox.calibration.run_calibration_window", lambda camera, record=False: seen.append((camera, record)) or 0
    )
    write_config("camera = 2\n")
    assert cli.main(["calibrate"]) == 0 and cli.main(["calibrate", "--camera", "0", "--record"]) == 0
    assert seen == [(2, False), (0, True)]


def config_error(argv, capsys):
    assert cli.main(argv) == 2  # an exit code, not an exception
    err = capsys.readouterr().err
    assert err.startswith("gazebox: ") and "Traceback" not in err
    return err


@pytest.mark.parametrize(
    "text, says",
    [
        ('hotkye = "f13"', 'unknown key "hotkye" (did you mean "hotkey"?).'),
        ("dock_icon = true", 'unknown key "dock_icon"; the keys are hotkey, hotkey_backend, camera, mode, pin_seconds'),
        ('hotkey_backend = "carbon"', 'hotkey_backend must be "pynput" or "quartz" or "auto", not "carbon"'),
        ('menu_bar = "no"', 'menu_bar must be true or false, not "no"'),
        ('[run]\nsnap = true', "[run]: gazebox uses no sections; write the keys at the top of the file"),
        ("hotkey = 13", 'hotkey must be the name of a key in quotes, such as "right_option", not 13'),
        ('hotkey = ""', "hotkey must be the name of a key in quotes"),
        ('camera = "auto"', 'camera must be a camera number (0 is the first camera), not "auto"'),
        ("camera = -1", "camera must be a camera number (0 is the first camera), not -1"),
        ("camera = true", "camera must be a camera number (0 is the first camera), not true"),
        ('mode = "freefall"', 'mode must be "auto" or "skydive" or "plain", not "freefall"'),
        ("mode = true", 'mode must be "auto" or "skydive" or "plain", not true'),
        ("marker_scale = 0", "marker_scale must be a number from 0.25 to 4, such as 1.5, not 0"),
        ("marker_scale = 10", "marker_scale must be a number from 0.25 to 4, such as 1.5, not 10"),
        ('marker_scale = "big"', 'marker_scale must be a number from 0.25 to 4, such as 1.5, not "big"'),
        ("marker_scale = nan", "marker_scale must be a number from 0.25 to 4, such as 1.5, not nan"),
        ('marker_follows_content = "no"', 'marker_follows_content must be true or false, not "no"'),
        ('pin_seconds = "twenty"', 'pin_seconds must be a number of seconds, 0 or more, not "twenty"'),
        ("pin_seconds = -1", "pin_seconds must be a number of seconds, 0 or more, not -1"),
        ("pin_seconds = inf", "pin_seconds must be a number of seconds, 0 or more, not inf"),
        ('snap = "yes"', 'snap must be true or false, not "yes"'),
        ("snap = 1", "snap must be true or false, not 1"),
        ("model = false", "model must be a model name in quotes, not false"),
        ('effort = "max"', 'effort must be "low" or "medium" or "high", not "max"'),
        ("warp = 0", "warp must be true or false, not 0"),
        ("recenter = false", 'recenter must be "start" or "off", not false'),
        ('box_follow = "glide"', 'box_follow must be "steady" or "drag", not "glide"'),
        ("box_coverage = 95", "box_coverage must be a share between 0 and 1, such as 0.95, not 95"),
        ("box_coverage = true", "box_coverage must be a share between 0 and 1, such as 0.95, not true"),
        ('trace = "on"', 'trace must be true or false, not "on"'),
        ("trace = [true]", "trace must be true or false, not [true]"),
    ],
)
def test_a_mistake_in_the_file_is_one_clear_error_that_names_the_key_and_the_file(monkeypatch, capsys, text, says):
    path = write_config(text + "\n")
    monkeypatch.setattr("gazebox.app.run_app", lambda settings: pytest.fail("ran with a broken config"))
    for argv in ([], ["run"], ["run", "--snap"], ["--snap"]):
        err = config_error(argv, capsys)
        assert f"gazebox: {path}: {says}" in err and err.count(str(path)) == 1
        assert "`gazebox config --edit` opens it" in err
    with pytest.raises(config.ConfigError):
        config.load_settings()


def test_several_mistakes_are_reported_together(capsys):
    path = write_config('hotkye = "f13"\nsnap = "yes"\npin_seconds = 20\nbox_coverage = 2\n')
    err = config_error(["run"], capsys)
    assert f"gazebox: {path} has 3 mistakes:" in err
    assert '\n  unknown key "hotkye" (did you mean "hotkey"?)\n' in err
    assert '\n  snap must be true or false, not "yes"\n' in err and "\n  box_coverage must be a share" in err
    assert "pin_seconds" not in err  # that line is fine


def test_a_file_that_is_not_toml_says_where_it_goes_wrong(capsys):
    path = write_config('hotkey = "f13"\nsnap = yes please\n')
    err = config_error(["run"], capsys)
    assert f"gazebox: {path} is not valid TOML: " in err and "line 2" in err
    assert "`gazebox config --edit` opens it" in err

    path.write_bytes(b"hotkey = \xff\xfe\n")
    assert f"gazebox: cannot read {path}: " in config_error(["calibrate"], capsys)


def test_a_broken_file_does_not_stop_the_commands_that_do_not_read_it(monkeypatch, capsys):
    path = write_config("snap = maybe\n")
    monkeypatch.setattr("gazebox.skydive.main", lambda **said: 0)
    monkeypatch.setattr(cli.platform, "system", lambda: "Linux")  # on a Mac this would open a real editor
    assert cli.main(["skydive"]) == 0
    assert cli.main(["config", "--edit"]) == 0  # least of all the one that opens it
    assert f"Edit {path} in a text editor" in capsys.readouterr().out
    assert path.read_text() == "snap = maybe\n"
    # `gazebox config` cannot list what is in effect, and says why.
    assert f"gazebox: {path} is not valid TOML" in config_error(["config"], capsys)


def test_install_command_names_this_python_and_the_tool_that_installs_into_it(monkeypatch):
    monkeypatch.setattr(config.sys, "executable", "/Users/me/my tools/gazebox/bin/python")
    assert config.install_command("mcp", has_pip=True) == "'/Users/me/my tools/gazebox/bin/python' -m pip install mcp"
    # An environment uv made has no pip of its own.
    assert config.install_command("mcp", has_pip=False) == (
        "uv pip install --python '/Users/me/my tools/gazebox/bin/python' mcp"
    )
    assert config.install_command("tomli") in (
        "'/Users/me/my tools/gazebox/bin/python' -m pip install tomli",
        "uv pip install --python '/Users/me/my tools/gazebox/bin/python' tomli",
    )


def test_python_3_10_reads_the_file_with_tomli(monkeypatch):
    try:
        import tomllib
    except ModuleNotFoundError:  # this is Python 3.10: the parser is the tomli package, as it is for a user
        import tomli as tomllib

    monkeypatch.setitem(sys.modules, "tomllib", None)  # as if the standard library had none
    write_config('hotkey = "f15"\n')
    monkeypatch.setitem(sys.modules, "tomli", tomllib)
    assert config.load_settings().hotkey == "f15"
    # An install that was updated in place has no tomli yet. It says what to do ...
    monkeypatch.setitem(sys.modules, "tomli", None)
    # The line names the Python gazebox runs in: the `pip` a shell finds may belong to another one.
    monkeypatch.setattr(config.sys, "executable", "/Users/me/gazebox/.venv/bin/python")
    with pytest.raises(config.ConfigError) as refused:
        config.load_settings()
    assert str(refused.value).endswith(
        "on this Python that needs the tomli package.\n"
        f"Install it: {config.install_command('tomli')}\nThen run gazebox again."
    )
    assert "/Users/me/gazebox/.venv/bin/python" in str(refused.value) and " install" in str(refused.value)
    # ... and carries on as it always did for as long as there is no config file.
    config.config_path().unlink()
    assert config.load_settings() == config.Settings()
    assert "tomli>=2; python_version < '3.11'" in (pathlib.Path(cli.__file__).parents[2] / "pyproject.toml").read_text()


def test_config_prints_the_path_and_each_value_with_where_it_came_from(capsys):
    assert cli.main(["config"]) == 0
    out = capsys.readouterr().out
    path = config.config_path()
    assert out.startswith(f"Config file: {path}  (not there yet; `gazebox config --edit` creates it)\n")
    rows = {line.split()[0]: line.split() for line in out.splitlines() if line.startswith("  ")}
    assert list(rows) == [key.name for key in config.CONFIG_KEYS] == [
        "hotkey", "hotkey_backend", "camera", "mode", "pin_seconds", "marker_scale", "marker_follows_content",
        "snap", "model", "effort", "warp", "recenter", "double_tap_seconds", "posture_threshold", "chord_cancel",
        "max_hold_seconds", "box_follow", "box_coverage", "trace", "menu_bar", "context", "snap_elements",
    ]  # fmt: skip
    assert rows["hotkey"][:4] == ["hotkey", "=", '"alt_r"', "default"] and rows["hotkey"][-1] == "--key"
    assert rows["mode"][:4] == ["mode", "=", '"auto"', "default"] and rows["mode"][-1] == "--mode"
    # The marker time has no figure of its own: the row says what it comes to, and when.
    assert " ".join(rows["pin_seconds"][:7]) == "pin_seconds = 60 default while Skydive runs"
    assert rows["marker_scale"][:4] == ["marker_scale", "=", "1", "default"]
    assert rows["marker_follows_content"][2:] == ["true", "default", "--marker-follows-content", "/", "--no-marker-follows-content"]
    assert rows["snap"][:4] == ["snap", "=", "false", "default"] and rows["box_coverage"][2] == "0.95"
    assert all(row[3] == "default" for row in rows.values())
    assert not path.exists()  # looking creates nothing

    write_config('mode = "skydive"\nhotkey = "right_command"\ntrace = true\n')
    assert cli.main(["config"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"Config file: {path}\n")
    rows = {line.split()[0]: line.split(None, 3) for line in out.splitlines() if line.startswith("  ")}
    assert rows["hotkey"][2] == '"right_command"' and rows["hotkey"][3].startswith("file ")
    assert rows["mode"][2] == '"skydive"' and rows["mode"][3].startswith("file ")
    assert rows["pin_seconds"][2] == "60" and rows["pin_seconds"][3].startswith("default in skydive mode ")
    assert rows["trace"][2] == "true" and rows["trace"][3].startswith("file ")
    assert rows["snap"][3].startswith("default ")
    assert "A flag given to `gazebox run` overrides the file for that run." in out

    write_config('mode = "plain"\n')
    assert cli.main(["config"]) == 0
    rows = {line.split()[0]: line.split() for line in capsys.readouterr().out.splitlines() if line.startswith("  ")}
    assert rows["pin_seconds"][:5] == ["pin_seconds", "=", "0", "default", "--pin"]  # plain mode: no marker
    write_config("pin_seconds = 12\n")
    assert cli.main(["config"]) == 0
    rows = {line.split()[0]: line.split() for line in capsys.readouterr().out.splitlines() if line.startswith("  ")}
    assert rows["pin_seconds"][:5] == ["pin_seconds", "=", "12", "file", "--pin"]


def test_every_key_has_a_flag_that_overrides_it(capsys):
    assert set(cli.FLAGS) == {key.name for key in config.CONFIG_KEYS}
    with pytest.raises(SystemExit):
        cli.main(["run", "--help"])
    text = capsys.readouterr().out
    for flags in cli.FLAGS.values():
        for flag in flags.split(" / "):
            assert flag in text, flag


def test_config_edit_writes_a_template_that_sets_nothing_and_explains_everything(monkeypatch, capsys):
    monkeypatch.setattr(cli.platform, "system", lambda: "Linux")
    path = config.config_path()
    assert cli.main(["config", "--edit"]) == 0
    out = capsys.readouterr().out
    assert f"Created {path}." in out and f"Edit {path} in a text editor, then start gazebox again." in out

    text = path.read_text()
    assert text == config.config_template()
    assert config.read_config() == {} and config.load_settings() == config.Settings()
    for key in config.CONFIG_KEYS:
        assert f"\n# {key.name} = " in text
    assert all(line == "" or line.startswith("#") for line in text.splitlines())

    # With the "# " taken off every setting it is a file that gazebox accepts,
    # and it says what the built-in settings say. Only the marker time differs:
    # the example is the one Skydive mode uses, since plain mode has no marker.
    switched_on = "\n".join(
        line[2:] if any(line.startswith(f"# {key.name} = ") for key in config.CONFIG_KEYS) else line
        for line in text.splitlines()
    )
    path.write_text(switched_on)
    assert set(config.read_config()) == {key.name for key in config.CONFIG_KEYS}
    assert config.load_settings() == dataclasses.replace(config.Settings(), pin_s=config.SKYDIVE_PIN_S)


def test_config_edit_keeps_a_file_that_is_there_and_opens_it_on_a_mac(monkeypatch, capsys):
    path = write_config('hotkey = "f13"\n')
    ran = []
    monkeypatch.setattr(cli.platform, "system", lambda: "Darwin")
    monkeypatch.setattr("subprocess.run", lambda cmd, check=False: ran.append(cmd) or types.SimpleNamespace(returncode=0))
    assert cli.main(["config", "--edit"]) == 0
    assert ran == [["open", "-t", str(path)]] and path.read_text() == 'hotkey = "f13"\n'
    out = capsys.readouterr().out
    assert "Created" not in out and f"Opened {path} in your text editor." in out

    # When `open` cannot do it, the path is still on the terminal.
    for failure in (lambda cmd, check=False: types.SimpleNamespace(returncode=1), None):

        def run(cmd, check=False, failure=failure):
            if failure is None:
                raise FileNotFoundError("open")
            return failure(cmd, check)

        monkeypatch.setattr("subprocess.run", run)
        assert cli.main(["config", "--edit"]) == 0
        assert f"Edit {path} in a text editor" in capsys.readouterr().out


def test_the_choices_in_the_file_are_the_ones_the_code_knows():
    from gazebox import app, filters

    assert config.BOX_FOLLOW_MODES == filters.FOLLOW_MODES and config.RECENTER_MODES == app.RECENTER_MODES


# ---- running without a command, and mistakes on the way in --------------------------


def refused(argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2
    return capsys.readouterr().err


def test_a_flag_gazebox_does_not_know_is_refused_by_name(monkeypatch, capsys):
    monkeypatch.setattr("gazebox.app.run_app", lambda settings: pytest.fail("ran"))
    for argv in (["--no-such-flag"], ["run", "--no-such-flag"], ["--trace", "--no-such-flag"]):
        err = refused(argv, capsys)
        assert "unrecognized arguments: --no-such-flag" in err and "goes first" not in err
    assert "argument --effort: invalid choice: 'max'" in refused(["--effort", "max"], capsys)
    assert "--box-coverage must be between 0 and 1" in refused(["--box-coverage", "95"], capsys)


def test_a_command_after_the_flags_gets_a_hint(monkeypatch, capsys):
    monkeypatch.setattr("gazebox.app.run_app", lambda settings: pytest.fail("ran"))
    monkeypatch.setattr("gazebox.calibration.run_calibration_window", lambda *a, **k: pytest.fail("calibrated"))
    err = refused(["--camera", "1", "calibrate"], capsys)
    assert "unrecognized arguments: calibrate" in err
    assert "A command goes first, as in `gazebox calibrate --camera 1`" in err
    # With the command in its place there is nothing to hint at.
    err = refused(["run", "--camera", "1", "calibrate"], capsys)
    assert "unrecognized arguments: calibrate" in err and "goes first" not in err


def test_a_key_name_gazebox_does_not_know_ends_with_a_message_and_no_traceback(monkeypatch, capsys, fake_pynput):
    from gazebox import hotkey

    monkeypatch.setattr("gazebox.app.run_app", lambda settings: hotkey.resolve_key(settings.hotkey) and 0)
    assert cli.main(["run", "--key", "right_option"]) == 0
    write_config('hotkey = "right_optoin"\n')
    assert cli.main([]) == 1
    err = capsys.readouterr().err
    assert err.startswith("gazebox: unknown key 'right_optoin'. Use right_option, right_command")
    assert f"Set the key with --key, or as hotkey in {config.config_path()}." in err


def test_a_machine_with_nothing_to_listen_for_keys_with_ends_with_one_line_and_no_traceback(monkeypatch, capsys):
    """Anywhere but on macOS, with no display to connect to, pynput refuses to load. gazebox has said by then
    that it may not work there, and a traceback is not how to say that it does not."""
    from gazebox import hotkey

    monkeypatch.setitem(sys.modules, "pynput", None)  # makes the import fail, as it does there
    monkeypatch.setattr("gazebox.app.run_app", lambda settings: hotkey.resolve_key(settings.hotkey) and 0)
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("gazebox: the hold key cannot be listened for on this machine (") and err.count("\n") == 1
    # The doctor still gives its report there: it does not hold an unreadable table of keys against the key.
    from gazebox import setup

    assert setup.hotkey_facts(config.Settings(), "unsupported")["problem"] is None


# ---- recordings ---------------------------------------------------------------------


def test_eval_fits_a_recording_again_and_prints_the_error(tmp_path, capsys):
    import gaze_sim
    from gazebox import calibration as cal

    session = gaze_sim.calibrate(np.random.default_rng(1))
    recorder = cal.CalibrationRecorder()
    for dot, frames in enumerate(session.samples):
        when = session._slot_start(dot) + session.settle  # the first moment of the dot that counts
        recorder.take(session, [(when + i / 1000, f) for i, f in enumerate(frames)])
    path = recorder.recording(session, screen_mm=(288.0, 180.0)).save(tmp_path / "mine.npz")
    _, report = session.finish()

    assert cli.main(["eval", str(path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Recording made 2") and "17 dots, screen 1440 x 900 px." in out
    assert f"Accuracy: {report.error_px:.0f} px" in out and "each dot tested with a fit that left it out" in out
    assert f"Typical error across: {report.rms_x_px:.0f} px, up and down: {report.rms_y_px:.0f} px" in out
    assert "Face landmarks: none." in out and "17 of 17 dots used" in out


def test_eval_says_what_is_wrong_with_a_file_it_cannot_use(tmp_path, capsys):
    assert cli.main(["eval", str(tmp_path / "nowhere.npz")]) == 1
    assert capsys.readouterr().err == f"gazebox: there is no file {tmp_path / 'nowhere.npz'}\n"
    (tmp_path / "calibration.json").write_text("{}")
    assert cli.main(["eval", str(tmp_path / "calibration.json")]) == 1
    err = capsys.readouterr().err
    assert "calibration.json is not a gazebox recording" in err and "`gazebox calibrate --record` makes one" in err

    # A recording of a calibration that saw the face on too few dots: there is nothing to fit.
    from gazebox import calibration as cal

    session = cal.CalibrationSession(1440, 900)
    session.start(0.0)
    recorder = cal.CalibrationRecorder()
    recorder.take(session, [(1.0 + i / 100, np.full(8, 0.1 * i)) for i in range(20)])
    path = recorder.recording(session).save(tmp_path / "too-few.npz")
    assert cli.main(["eval", str(path)]) == 1
    assert capsys.readouterr().err.startswith(f"gazebox: {path} cannot be fitted: only 1 of 17 dots got enough")


# ---- doctor -------------------------------------------------------------------------


@pytest.fixture
def mac(monkeypatch, fake_pynput):
    """setup.report() reads a made-up Mac, on which everything is in place until a test says otherwise."""
    answers = made_up_mac.install(monkeypatch)
    made_up_mac.everything_in_place()
    answers.settings_opened = []
    monkeypatch.setattr(permissions, "open_settings", lambda name: answers.settings_opened.append(name) or True)
    return answers


def test_doctor_says_what_the_config_file_sets_or_what_is_wrong_with_it(mac, capsys):
    assert cli.main(["doctor"]) == 0
    assert "  info no config file; `gazebox config --edit` creates one" in capsys.readouterr().out
    path = write_config('hotkey = "f13"\ntrace = true\n')
    assert cli.main(["doctor"]) == 0
    assert f"  ok   config: {path} sets hotkey, trace" in capsys.readouterr().out
    write_config("hotkey = 13\n")
    assert cli.main(["doctor"]) == 1
    assert f"  FAIL config: {path}: hotkey must be the name of a key" in capsys.readouterr().out


def test_doctor_exits_with_0_only_when_gazebox_is_ready_to_run(mac, capsys):
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    first = out.splitlines()[0]
    assert first.startswith(f"gazebox {__version__}, Python ") and "macOS 26.1 on arm64" in first
    assert "needs: macOS 13 or later on Apple silicon" in out
    assert "macOS gives the permissions to the app gazebox is started from, which is Terminal." in out
    assert "  ok   Camera: on for Terminal" in out and "  ok   camera 0 opens" in out
    assert "  ok   calibration: error 80 px, made " in out and "for a 1440 x 900 screen, which is this one" in out
    assert out.rstrip().endswith("Ready. `gazebox` starts selecting.")

    mac.summary["screen_recording"] = "denied"
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "  todo Screen Recording: off for Terminal." in out
    assert out.rstrip().endswith("Not ready yet. Run `gazebox` and it takes you through what is missing.")


def test_doctor_does_not_take_a_screen_grab_for_proof_of_screen_recording(mac, monkeypatch, capsys):
    """A grab succeeds without the permission and shows only the desktop picture, so it proves nothing."""
    monkeypatch.setattr("gazebox.capture.grab_primary", lambda: pytest.fail("doctor grabbed the screen"))
    mac.summary["screen_recording"] = "denied"
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "screen capture" not in out and "Screen Recording: off for Terminal" in out
    assert "System Settings > Privacy & Security > Screen & System Audio Recording" in out


def test_doctor_before_the_camera_prompt_was_answered_fails_nothing_and_opens_nothing(mac, capsys):
    mac.summary["camera"] = "not_asked"
    assert cli.main(["doctor"]) == 1  # not ready, and not broken either
    out = capsys.readouterr().out
    assert mac.opened == []  # opening it now would fail, and make OpenCV ask from the wrong place
    assert "  todo Camera: macOS has not asked about Terminal yet. Run `gazebox` and it asks." in out
    assert "FAIL" not in out and "did not open" not in out


def test_doctor_only_reads(mac, monkeypatch, capsys):
    """No download, no request to macOS, no page opened: looking must change nothing."""
    config.face_model_path().unlink()
    monkeypatch.setattr("gazebox.tracker.ensure_face_model", lambda *a, **k: pytest.fail("doctor downloaded"))
    monkeypatch.setattr("gazebox.tracker.request_camera_access", lambda *a, **k: pytest.fail("doctor asked macOS"))
    monkeypatch.setattr(setup, "request_permission", lambda name: pytest.fail("doctor asked macOS"))
    mac.summary.update(camera="not_asked", input_monitoring="not_asked", screen_recording="denied")
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert f"  todo face model: not at {config.face_model_path()} yet. `gazebox` downloads it (3.8 MB)" in out
    assert mac.settings_opened == [] and mac.opened == []


def test_doctor_names_accessibility_as_optional(mac, capsys):
    assert cli.main(["doctor"]) == 0  # it is off on the made-up Mac, and gazebox is ready all the same
    out = capsys.readouterr().out
    assert "  info Accessibility: off for Terminal. gazebox runs without it. With it on, a selection also says" in out


def test_doctor_json_prints_the_same_as_one_object(mac, capsys):
    mac.summary.update(input_monitoring="not_asked", secure_input=True)
    assert cli.main(["doctor", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)  # nothing but the object
    for name in ("camera", "input_monitoring", "screen_recording", "accessibility"):
        assert report[name] == mac.summary[name]
    assert report["host_app"]["name"] == "Terminal" and report["secure_input"] is True
    assert report["gazebox"] == __version__ and report["requires"] == "macOS 13 or later on Apple silicon"
    assert report["camera_opens"] is True and report["face_model"]["present"] is True
    assert report["calibration"]["error_px"] == 80.0 and report["calibration"]["screen"] == [1440, 900]
    assert report["calibration"]["for_this_screen"] is True and report["calibration"]["age_days"] >= 0
    assert report["hotkey"] == {
        "key": "alt_r", "label": "right Option", "backend": "pynput", "can_listen": False, "problem": None,
        "test_due": False,
    }  # fmt: skip
    assert report["skydive"] == {"installed": False, "running": False}
    assert report["missing"] == ["input_monitoring"] and report["ready"] is False

    mac.summary.update(input_monitoring="granted", secure_input=False)
    assert cli.main(["doctor", "--json"]) == 0 and json.loads(capsys.readouterr().out)["ready"] is True


def test_doctor_can_leave_the_camera_alone(mac, capsys):
    assert cli.main(["doctor", "--skip-camera"]) == 0
    assert mac.opened == [] and "camera 0" not in capsys.readouterr().out
    assert cli.main(["doctor", "--json", "--skip-camera"]) == 0
    assert json.loads(capsys.readouterr().out)["camera_opens"] is None and mac.opened == []


def test_doctor_fix_opens_the_page_of_the_first_permission_that_is_off(mac, capsys):
    mac.summary.update(input_monitoring="denied", screen_recording="denied")
    assert cli.main(["doctor", "--fix"]) == 1
    assert mac.settings_opened == ["input_monitoring"]  # one page, the first; Accessibility is never one of them
    out = capsys.readouterr().out
    assert out.rstrip().endswith(
        "Opened System Settings > Privacy & Security > Input Monitoring. Switch on Terminal there, then run `gazebox`."
    )

    mac.summary.update(camera="not_asked")
    assert cli.main(["doctor", "--fix"]) == 1 and mac.settings_opened[-1] == "camera"
    out = capsys.readouterr().out
    assert "Opened System Settings > Privacy & Security > Camera." in out
    assert "Terminal is only listed there once macOS has asked about it. If it is not, run `gazebox`: it asks." in out


def test_doctor_fix_with_nothing_to_fix_or_no_way_to_open_the_page(mac, monkeypatch, capsys):
    assert cli.main(["doctor", "--fix"]) == 0 and mac.settings_opened == []
    assert capsys.readouterr().out.rstrip().endswith("Nothing to fix: none of the permissions gazebox needs is off.")

    monkeypatch.setattr(permissions, "open_settings", lambda name: False)
    mac.summary["camera"] = "denied"
    assert cli.main(["doctor", "--fix"]) == 1
    assert (
        "System Settings did not open. Go to System Settings > Privacy & Security > Camera yourself and "
        "switch on Terminal, then run `gazebox`." in capsys.readouterr().out
    )
    # With --json the report says what was done, and stays one object.
    monkeypatch.setattr(permissions, "open_settings", lambda name: True)
    assert cli.main(["doctor", "--fix", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["fix"] == {"permission": "camera", "opened": True}


# ---- first run: `gazebox` alone, and `gazebox setup` ----------------------------------------


def test_gazebox_alone_looks_at_what_is_in_place_before_it_runs(monkeypatch, nothing_missing):
    ran = []
    monkeypatch.setattr("gazebox.app.run_app", lambda settings: ran.append(settings) or 0)
    assert cli.main([]) == 0
    assert nothing_missing == [(config.Settings(), False)] and ran == [config.Settings()]
    # `gazebox run` is for whoever knows that everything is there: no walk.
    assert cli.main(["run"]) == 0 and len(nothing_missing) == 1 and len(ran) == 2


def test_gazebox_does_not_start_when_the_walk_was_quit(monkeypatch):
    monkeypatch.setattr(setup, "walk", lambda settings, thorough=False: False)
    monkeypatch.setattr("gazebox.app.run_app", lambda settings: pytest.fail("started after q"))
    assert cli.main([]) == 1 and cli.main(["setup"]) == 1


def test_gazebox_setup_walks_thoroughly_and_then_starts(monkeypatch, nothing_missing):
    ran = []
    monkeypatch.setattr("gazebox.app.run_app", lambda settings: ran.append(settings) or 0)
    write_config('mode = "skydive"\ncamera = 1\n')
    assert cli.main(["setup"]) == 0
    [(settings, thorough)] = nothing_missing
    assert thorough is True and settings == config.load_settings() and ran == [settings]
    assert settings.mode == "skydive" and settings.pin_s is None and settings.camera_index == 1
    assert cli.main(["setup", "--camera", "2"]) == 0 and ran[-1].camera_index == 2
    with pytest.raises(SystemExit):
        cli.main(["setup", "--snap"])  # the flags of a run belong to `gazebox`, which sets up as well


def test_setup_with_a_broken_config_file_says_so(capsys):
    path = write_config("snap = maybe\n")
    assert f"gazebox: {path} is not valid TOML" in config_error(["setup"], capsys)


def test_a_second_gazebox_says_that_one_is_running_and_exits(monkeypatch, nothing_missing, capsys):
    monkeypatch.setattr(setup, "other_instance", lambda: 4321)
    monkeypatch.setattr("gazebox.app.GazeboxApp", lambda *a, **k: pytest.fail("started a second gazebox"))
    for argv in ([], ["setup"], ["--snap"]):
        assert cli.main(argv) == 1
        out = capsys.readouterr().out
        assert out.startswith("gazebox is already running (process 4321). Quit that one first")
    assert nothing_missing == []  # before anything is asked of the user
    # `gazebox run` finds out in the same way, from the app itself.
    made_up_mac.save_calibration()
    assert cli.main(["run"]) == 1
    assert capsys.readouterr().out.startswith("gazebox is already running (process 4321).")


def test_ctrl_c_while_setting_up_ends_without_a_traceback(monkeypatch, capsys):
    def interrupted(settings, thorough=False):
        raise KeyboardInterrupt

    monkeypatch.setattr(setup, "walk", interrupted)
    assert cli.main([]) == 130
    assert "Traceback" not in capsys.readouterr().err


def test_the_key_listener_and_the_menu_can_be_chosen(monkeypatch):
    s = run_settings(monkeypatch, ["run"])
    assert s.hotkey_backend == "pynput" and s.menu_bar is True
    for backend in config.HOTKEY_BACKENDS:
        assert run_settings(monkeypatch, ["run", "--hotkey-backend", backend]).hotkey_backend == backend
    assert run_settings(monkeypatch, ["--no-menu"]).menu_bar is False
    with pytest.raises(SystemExit):
        cli.main(["run", "--hotkey-backend", "carbon"])
    write_config('hotkey_backend = "auto"\nmenu_bar = false\n')
    s = run_settings(monkeypatch, ["run"])
    assert s.hotkey_backend == "auto" and s.menu_bar is False
    s = run_settings(monkeypatch, ["run", "--hotkey-backend", "quartz", "--menu"])
    assert s.hotkey_backend == "quartz" and s.menu_bar is True


def test_context_and_the_snap_to_a_control_are_on_and_each_can_be_switched_off(monkeypatch, capsys):
    s = run_settings(monkeypatch, ["run"])
    assert s.context is True and s.snap_elements is True
    s = run_settings(monkeypatch, ["run", "--no-context"])
    assert s.context is False and s.snap_elements is True
    s = run_settings(monkeypatch, ["--no-snap-elements", "--snap"])  # with no command, and beside --snap
    assert s.snap_elements is False and s.context is True and s.snap is True
    assert run_settings(monkeypatch, ["run", "--no-snap"]).snap_elements is True  # --no-snap is still Claude's switch

    write_config("context = false\nsnap_elements = false\n")
    s = run_settings(monkeypatch, ["run"])
    assert s.context is False and s.snap_elements is False
    s = run_settings(monkeypatch, ["run", "--context", "--snap-elements"])  # a flag overrides the file for one run
    assert s.context is True and s.snap_elements is True
    capsys.readouterr()
    assert cli.main(["config"]) == 0
    rows = {line.split()[0]: line.split(None, 3) for line in capsys.readouterr().out.splitlines() if line[:2] == "  "}
    assert rows["context"][2] == "false" and rows["context"][3].startswith("file ")
    assert rows["context"][3].rstrip().endswith("--context / --no-context")
    assert rows["snap_elements"][3].rstrip().endswith("--snap-elements / --no-snap-elements")

    write_config('context = "off"\n')
    assert cli.main(["run"]) == 2
    assert 'context must be true or false, not "off"' in capsys.readouterr().err


def test_the_template_says_what_context_keeps_and_what_the_snap_does():
    text = config.config_template()
    assert "# context = true" in text and "# snap_elements = true" in text
    assert "a picture of the whole\n# screen at that moment" in text and "false keeps the crop alone" in text
    assert "the selection becomes that\n# control" in text


def test_help_names_setup_and_what_doctor_can_do(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "setup" in out and "takes you through whatever is missing" in out
    with pytest.raises(SystemExit):
        cli.main(["doctor", "--help"])
    out = capsys.readouterr().out
    assert "--json" in out and "--fix" in out and "--skip-camera" in out
