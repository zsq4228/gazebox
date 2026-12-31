from gazebox import cli, config, skydive


def test_instructions_describe_the_marker_the_overlay_draws():
    text = skydive.INSTRUCTIONS
    assert f'"{config.MARKER_TAG}"' in text and config.MARKER_COLOR_NAME in text
    assert "clicks pass through" in text and "approximate" in text


def test_the_tag_names_a_control_after_the_words_skydive_was_told_to_look_for():
    assert config.marker_tag() == config.marker_tag(None) == config.marker_tag("") == config.MARKER_TAG
    assert config.marker_tag("Export report") == "gazebox: this = Export report"
    assert config.marker_tag("  Save \n as…  ") == "gazebox: this = Save as…"  # one line, whatever the app called it
    # A name that would not be read at a glance is left out whole, not cut to something else.
    assert config.marker_tag("x" * config.TAG_NAME_CHARS) == "gazebox: this = " + "x" * config.TAG_NAME_CHARS
    assert config.marker_tag("x" * (config.TAG_NAME_CHARS + 1)) == config.MARKER_TAG
    assert config.marker_tag("bell\x07") == config.MARKER_TAG  # nor one with characters that do not print
    for name in ("Export report", "保存", "x" * 80):
        assert config.marker_tag(name).startswith(config.MARKER_TAG)
    # The instructions pasted into Skydive show the same form.
    assert f'"{config.marker_tag("Export report")}"' in skydive.INSTRUCTIONS


def test_raw_prints_only_the_instructions(capsys):
    assert skydive.main(raw=True) == 0
    assert capsys.readouterr().out == skydive.INSTRUCTIONS


def test_setup_prints_steps_and_where_to_paste(capsys, monkeypatch):
    monkeypatch.setattr(skydive, "copy_to_clipboard", lambda text: True)
    assert skydive.main() == 0
    out = capsys.readouterr().out
    assert skydive.WHERE in out and "already copied" in out
    assert "gazebox run --skydive" in out and config.MARKER_TAG in out


def run_settings(monkeypatch, argv):
    seen = {}
    monkeypatch.setattr("gazebox.app.run_app", lambda settings: seen.setdefault("s", settings) and 0)
    assert cli.main(argv) == 0
    return seen["s"]


def test_skydive_flag_pins_without_moving_the_pointer(monkeypatch):
    s = run_settings(monkeypatch, ["run", "--skydive"])
    assert s.pin_s == config.SKYDIVE_PIN_S and s.skydive and not s.warp


def test_pin_seconds_can_be_set_or_turned_off(monkeypatch):
    assert run_settings(monkeypatch, ["run", "--pin", "8"]).pin_s == 8.0
    assert run_settings(monkeypatch, ["run", "--skydive", "--pin", "0"]).pin_s == 0.0
    assert run_settings(monkeypatch, ["run"]).pin_s == 0.0


def test_cli_records_its_python_for_the_plugin_launcher(monkeypatch):
    import sys

    run_settings(monkeypatch, ["run"])
    assert config.python_path_file().read_text().strip() == sys.executable
