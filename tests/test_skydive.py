import pytest

from gazebox import cli, config, skydive


def test_instructions_describe_the_marker_the_overlay_draws():
    text = skydive.INSTRUCTIONS
    assert f'"{config.MARKER_TAG}"' in text and f"{config.MARKER_COLOR_NAME} frame" in text
    # What the words that point mean, and that the frame is only roughly where they point.
    assert '"This", "that", "here" and "it" mean what is inside that frame.' in text
    assert "The frame is approximate." in text
    # More than one thing may fit: ask, do not guess.
    assert "If more than one thing in or beside it fits what I said, ask me which." in text
    # The frame is gazebox's, not a drawing of Skydive's own and not a control to act on.
    assert "gazebox draws the frame and tag, not you" in text and "not one of your own drawings" in text
    assert "do not click or close them" in text and "Act on what is under them" in text


def test_the_instructions_are_short_enough_to_be_followed():
    words = skydive.INSTRUCTIONS.split()
    assert skydive.INSTRUCTION_WORDS == 120 and 60 <= len(words) <= skydive.INSTRUCTION_WORDS
    # Nothing in them sends anyone to the Esc key, which stops Skydive.
    assert "esc" not in skydive.INSTRUCTIONS.lower()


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
    monkeypatch.setattr(skydive.macos, "open_url", lambda url: pytest.fail("Skydive was opened without --open"))
    assert skydive.main() == 0
    out = capsys.readouterr().out
    assert skydive.WHERE in out and "already copied" in out
    assert config.MARKER_TAG in out and all(f"   | {line}" in out for line in skydive.INSTRUCTIONS.splitlines())
    # gazebox marks selections by itself while Skydive runs, and the flag still forces it.
    assert "2. Start gazebox:\n   gazebox\n" in out and "`gazebox run --skydive`" in out
    assert "as long as Skydive is running" in out
    # How long the marker lasts, and what to say when the instructions are not acted on.
    assert "until your next selection, a tap of\n   right Option, or 60 s" in out
    assert "it goes when what it frames scrolls away or changes" in out
    assert skydive.SPOKEN_FALLBACK == "the thing inside the magenta frame"
    assert 'If Skydive does not go by the frame, name it: "click the thing inside the magenta frame".' in out
    assert "Select first, then speak" in out


def test_the_steps_keep_the_user_s_hands_off_the_keys_that_mean_something_to_skydive(capsys, monkeypatch):
    monkeypatch.setattr(skydive, "copy_to_clipboard", lambda text: False)
    assert skydive.main() == 0
    out = capsys.readouterr().out
    assert "already copied" not in out
    assert "esc" not in out.lower()  # two presses of it stop Skydive
    flat = " ".join(out.split())
    assert (
        "Do not hold right Option while Skydive is waiting for you to confirm an action: "
        "it may take a key press for your answer."
    ) in flat
    # Why the selection comes first. That a bare modifier key counts as typing is likely and not confirmed.
    assert (
        "Select first, then speak: Skydive often starts acting before you have finished the sentence, and it "
        "reads mouse movement and typing as you taking over. Holding right Option may count as typing."
    ) in flat


def test_the_steps_name_the_key_that_is_in_use(capsys, monkeypatch):
    monkeypatch.setattr(skydive, "copy_to_clipboard", lambda text: False)
    assert skydive.main(settings=config.Settings(hotkey="right_command")) == 0
    out = capsys.readouterr().out
    assert "hold right Command, release" in out and "Do not hold right Command while" in out
    assert "Holding right Command may count as typing." in out
    assert "right Option" not in out
    # The command line hands over the key from the config file.
    config.config_path().parent.mkdir(parents=True, exist_ok=True)
    config.config_path().write_text('hotkey = "f13"\n')
    assert cli.main(["skydive"]) == 0
    assert "hold F13, release" in capsys.readouterr().out


def steps_with(capsys, monkeypatch, toml: str) -> str:
    """What `gazebox skydive` prints when the config file holds `toml`, as one line of words."""
    monkeypatch.setattr(skydive, "copy_to_clipboard", lambda text: False)
    config.config_path().parent.mkdir(parents=True, exist_ok=True)
    config.config_path().write_text(toml)
    assert cli.main(["skydive"]) == 0
    return " ".join(capsys.readouterr().out.split())


def test_the_steps_go_by_the_config_file(capsys, monkeypatch):
    """They say what `gazebox` will do on this Mac. Someone whose file says otherwise would start it as told,
    see no marker, or one that goes sooner than the steps said, and take Skydive for the cause."""
    usual = steps_with(capsys, monkeypatch, "")
    assert "2. Start gazebox: gazebox It marks your selections for as long as Skydive is running." in usual
    assert "or 60 s, and it goes when what it frames scrolls away or changes." in usual and "config file" not in usual

    always = steps_with(capsys, monkeypatch, 'mode = "skydive"\n')
    assert '2. Start gazebox: gazebox It marks every selection, as mode = "skydive" in your config file says' in always
    assert "for as long as Skydive is running" not in always

    never = steps_with(capsys, monkeypatch, 'mode = "plain"\n')
    assert "2. Start gazebox: gazebox --mode auto" in never
    assert 'Your config file says mode = "plain", and with that no selection is marked.' in never
    assert "--mode auto marks them for as long as Skydive is running, --skydive whether or not it is." in never

    shorter = steps_with(capsys, monkeypatch, "pin_seconds = 20\n")
    assert "a tap of right Option, or 20 s, and it goes when" in shorter and "60 s" not in shorter

    none = steps_with(capsys, monkeypatch, "pin_seconds = 0\n")
    assert "Your config file says pin_seconds = 0, which means no marker at all, and Skydive needs one to see" in none
    assert "Take that line out, or start gazebox with --pin 60." in none and "or 0 s" not in none

    stays = steps_with(capsys, monkeypatch, "marker_follows_content = false\n")
    assert "a tap of right Option, or 60 s. Then tell Skydive" in stays and "scrolls away" not in stays
    for said in (usual, always, never, shorter, none, stays):
        assert "esc" not in said.lower() and "Select first, then speak" in said


def test_open_also_opens_skydive_through_the_link_the_app_knows(capsys, monkeypatch):
    monkeypatch.setattr(skydive, "copy_to_clipboard", lambda text: False)
    opened = []
    monkeypatch.setattr(skydive.macos, "open_url", lambda url: opened.append(url) or True)
    assert cli.main(["skydive", "--open"]) == 0
    assert opened == ["codex://skydive"] == [skydive.OPEN_LINK]
    out = capsys.readouterr().out
    assert "1. Paste this into Skydive's custom instructions" in out and "did not open" not in out
    assert cli.main(["skydive"]) == 0 and opened == ["codex://skydive"]  # only when asked


@pytest.mark.parametrize("failure", ["refused", "raised"])
def test_when_the_link_does_not_work_one_line_says_so_and_nothing_else_happens(capsys, monkeypatch, failure):
    monkeypatch.setattr(skydive, "copy_to_clipboard", lambda text: False)

    def no(url):
        if failure == "raised":
            raise OSError("no such scheme")
        return False

    monkeypatch.setattr(skydive.macos, "open_url", no)
    assert cli.main(["skydive", "--open"]) == 0
    out = capsys.readouterr().out
    assert out.endswith("\n\nSkydive did not open through codex://skydive. Open it from the ChatGPT app.\n")
    assert out.count("did not open") == 1 and "Traceback" not in out
    assert "1. Paste this into Skydive's custom instructions" in out  # the rest is as without --open

    # With --raw the output stays the text alone, for a pipe; the line goes to the other stream.
    assert cli.main(["skydive", "--raw", "--open"]) == 0
    said = capsys.readouterr()
    assert said.out == skydive.INSTRUCTIONS
    assert said.err == "Skydive did not open through codex://skydive. Open it from the ChatGPT app.\n"


def test_nothing_is_opened_anywhere_but_on_a_mac(monkeypatch):
    monkeypatch.setattr(skydive.macos.sys, "platform", "linux")
    monkeypatch.setattr(skydive.macos.subprocess, "run", lambda *args, **kwargs: pytest.fail("ran something"))
    assert skydive.open_skydive() is False


def run_settings(monkeypatch, argv):
    seen = {}
    monkeypatch.setattr("gazebox.app.run_app", lambda settings: seen.setdefault("s", settings) and 0)
    assert cli.main(argv) == 0
    return seen["s"]


def test_skydive_flag_pins_without_moving_the_pointer(monkeypatch):
    s = run_settings(monkeypatch, ["run", "--skydive"])
    assert s.mode == "skydive" and not s.warp
    assert config.pin_seconds(s, skydive=True) == config.SKYDIVE_PIN_S == 60.0


def test_pin_seconds_can_be_set_or_turned_off(monkeypatch):
    assert run_settings(monkeypatch, ["run", "--pin", "8"]).pin_s == 8.0
    assert run_settings(monkeypatch, ["run", "--skydive", "--pin", "0"]).pin_s == 0.0
    s = run_settings(monkeypatch, ["run"])
    assert s.pin_s is None and config.pin_seconds(s, skydive=False) == 0.0  # nothing is marked unless Skydive runs


def test_cli_records_its_python_for_the_plugin_launcher(monkeypatch):
    import sys

    run_settings(monkeypatch, ["run"])
    assert config.python_path_file().read_text().strip() == sys.executable
