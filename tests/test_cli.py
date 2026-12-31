import dataclasses
import pathlib
import sys
import types

import numpy as np
import pytest

from gazebox import cli, config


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
        assert (s.hotkey, s.camera_index, s.skydive, s.pin_s) == ("f13", 1, True, config.SKYDIVE_PIN_S)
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
        ("--mode", "plain"): ("skydive", False),
        ("--pin", "5"): ("pin_s", 5.0),
    }
    from_file = config.load_settings()
    for flags, (field, value) in overrides.items():
        s = run_settings(monkeypatch, ["run", *flags])
        assert getattr(s, field) == value != getattr(from_file, field), flags
        changed = {"pin_s"} if field == "skydive" else set()
        for other in dataclasses.fields(config.Settings):
            if other.name not in changed | {field}:
                assert getattr(s, other.name) == getattr(from_file, other.name), (flags, other.name)

    # And the other way round: the file says nothing, the flags switch things on.
    config.config_path().unlink()
    s = run_settings(monkeypatch, ["run", "--snap", "--warp", "--trace", "--no-recenter", "--skydive"])
    assert s.snap and s.warp and s.trace and s.recenter == "off" and s.skydive and s.pin_s == config.SKYDIVE_PIN_S


def test_the_marker_time_follows_the_mode_unless_someone_set_it(monkeypatch):
    def pin(file_text, *flags):
        write_config(file_text)
        s = run_settings(monkeypatch, ["run", *flags])
        return s.pin_s, s.skydive

    assert pin("") == (0.0, False)
    assert pin("", "--skydive") == (20.0, True) == pin("", "--mode", "skydive")
    assert pin("", "--skydive", "--pin", "3") == (3.0, True)
    assert pin("", "--pin", "-4") == (0.0, False)
    assert pin('mode = "skydive"') == (20.0, True)
    assert pin('mode = "skydive"', "--mode", "plain") == (0.0, False)
    assert pin('mode = "skydive"\npin_seconds = 5') == (5.0, True)
    assert pin('mode = "skydive"\npin_seconds = 0') == (0.0, True)  # Skydive hints, no marker: they asked for it
    assert pin("pin_seconds = 7") == (7.0, False)
    assert pin("pin_seconds = 7", "--skydive") == (7.0, True)
    assert pin("pin_seconds = 7", "--pin", "0") == (0.0, False)
    assert pin("pin_seconds = 7.5", "--mode", "plain") == (7.5, False)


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
        ("menu_bar = true", 'unknown key "menu_bar"; the keys are hotkey, camera, mode, pin_seconds, snap, model'),
        ('[run]\nsnap = true', "[run]: gazebox uses no sections; write the keys at the top of the file"),
        ("hotkey = 13", 'hotkey must be the name of a key in quotes, such as "right_option", not 13'),
        ('hotkey = ""', "hotkey must be the name of a key in quotes"),
        ('camera = "auto"', 'camera must be a camera number (0 is the first camera), not "auto"'),
        ("camera = -1", "camera must be a camera number (0 is the first camera), not -1"),
        ("camera = true", "camera must be a camera number (0 is the first camera), not true"),
        ('mode = "freefall"', 'mode must be "plain" or "skydive", not "freefall"'),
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
    monkeypatch.setattr("gazebox.skydive.main", lambda raw=False: 0)
    assert cli.main(["skydive"]) == 0
    assert cli.main(["config", "--edit"]) == 0  # least of all the one that opens it
    assert f"Edit {path} in a text editor" in capsys.readouterr().out
    assert path.read_text() == "snap = maybe\n"
    # `gazebox config` cannot list what is in effect, and says why.
    assert f"gazebox: {path} is not valid TOML" in config_error(["config"], capsys)


def test_python_3_10_reads_the_file_with_tomli(monkeypatch):
    import tomllib

    monkeypatch.setitem(sys.modules, "tomllib", None)  # as if the standard library had none
    write_config('hotkey = "f15"\n')
    monkeypatch.setitem(sys.modules, "tomli", tomllib)
    assert config.load_settings().hotkey == "f15"
    # An install that was updated in place has no tomli yet. It says what to do ...
    monkeypatch.setitem(sys.modules, "tomli", None)
    with pytest.raises(config.ConfigError, match="needs the tomli package.\nInstall it .*pip install tomli"):
        config.load_settings()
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
        "hotkey", "camera", "mode", "pin_seconds", "snap", "model", "effort", "warp", "recenter", "box_follow",
        "box_coverage", "trace",
    ]  # fmt: skip
    assert rows["hotkey"][:4] == ["hotkey", "=", '"alt_r"', "default"] and rows["hotkey"][-1] == "--key"
    assert rows["pin_seconds"][:4] == ["pin_seconds", "=", "0", "default"]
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
    assert rows["pin_seconds"][2] == "20" and rows["pin_seconds"][3].startswith("default in skydive mode ")
    assert rows["trace"][2] == "true" and rows["trace"][3].startswith("file ")
    assert rows["snap"][3].startswith("default ")
    assert "A flag given to `gazebox run` overrides the file for that run." in out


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


def test_doctor_says_what_the_config_file_sets_or_what_is_wrong_with_it(monkeypatch, capsys, tmp_path):
    import cv2

    camera = types.SimpleNamespace(isOpened=lambda: True, release=lambda: None)
    monkeypatch.setattr(cv2, "VideoCapture", lambda index: camera)
    monkeypatch.setattr("gazebox.capture.grab_primary", lambda: np.zeros((10, 20, 3), dtype=np.uint8))
    monkeypatch.setattr("gazebox.tracker.ensure_face_model", lambda: tmp_path / "face_landmarker.task")

    cli.main(["doctor"])
    assert "  info no config file; `gazebox config --edit` creates one" in capsys.readouterr().out
    path = write_config('hotkey = "f13"\ntrace = true\n')
    cli.main(["doctor"])
    assert f"  ok   config: {path} sets hotkey, trace" in capsys.readouterr().out
    write_config("hotkey = 13\n")
    assert cli.main(["doctor"]) == 1
    assert f"  FAIL config: {path}: hotkey must be the name of a key" in capsys.readouterr().out
