"""Working with OpenAI Skydive (the voice-and-screen mode of the ChatGPT desktop app).

Skydive does not load plugins or MCP servers, so nothing can be handed to it
through an API. It does watch the screen, and it has a Custom instructions
field. gazebox uses those two things:

  1. While Skydive is running, gazebox leaves a marker on each selection (a
     magenta frame tagged "gazebox: this", with the control's name after it
     when gazebox could tell which control was meant). Skydive sees it like
     anything else on screen. `gazebox run --skydive` does so whether or not
     Skydive is running.
  2. `gazebox skydive` prints a short text for Skydive's Custom instructions
     that says what the marker means.

After that, select something with your eyes and tell Skydive "click this" or
"what is this".
"""

from __future__ import annotations

import platform
import subprocess
import sys

from gazebox import config, macos
from gazebox.config import MARKER_COLOR_NAME, MARKER_TAG, SKYDIVE_PIN_S, marker_tag

# What Skydive is told about the marker. It is kept short (INSTRUCTION_WORDS
# at most): the longer a custom instruction, the less surely it is followed.
# It has to say what the marker looks like in the words the overlay draws,
# that it is gazebox's and not something Skydive drew itself or a control to
# act on, that the frame comes from rough gaze tracking, and what to do when
# more than one thing fits.
INSTRUCTION_WORDS = 120
INSTRUCTIONS = f"""\
I use gazebox to point at things on my screen by looking at them.

gazebox draws a thick {MARKER_COLOR_NAME} frame around what I picked, with a tag reading "{MARKER_TAG}" (or, when it knows the control, "{marker_tag("Export report")}").

- "This", "that", "here" and "it" mean what is inside that frame.
- The frame is approximate. If more than one thing in or beside it fits what I said, ask me which.
- gazebox draws the frame and tag, not you: they are not one of your own drawings or part of any app. Act on what is under them; do not click or close them.
- With no such frame on screen, go by my words.
"""

WHERE = "ChatGPT desktop app > Settings > Integrations > Skydive > Custom instructions > Edit"
# What to say when Skydive does not act on the instructions: it names the marker itself.
SPOKEN_FALLBACK = f"the thing inside the {MARKER_COLOR_NAME} frame"
# The ChatGPT app opens Skydive for this link. It is in no list of the app's
# links, so it may stop working with any update.
OPEN_LINK = "codex://skydive"


def copy_to_clipboard(text: str) -> bool:
    """Put text on the macOS clipboard. False anywhere pbcopy isn't available."""
    if platform.system() != "Darwin":
        return False
    try:
        subprocess.run(["pbcopy"], input=text.encode(), check=True, timeout=5)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def open_skydive() -> bool:
    """Ask the ChatGPT app to open Skydive. False when the link did not open, as anywhere but on a Mac."""
    try:
        return bool(macos.open_url(OPEN_LINK))
    except Exception:
        return False


def main(raw: bool = False, open_app: bool = False, settings: config.Settings | None = None) -> int:
    """`gazebox skydive`: print (and copy) the custom instructions and the steps.

    `settings` are the ones `gazebox` would run with, the config file's on
    top of the defaults, so that the steps say what it will do here. With
    `open_app`, Skydive is opened as well; when that does not work, one line
    says so and that is all.
    """
    if raw:
        print(INSTRUCTIONS, end="")
    else:
        print_steps(settings or config.Settings())
    if open_app and not open_skydive():
        problem = f"Skydive did not open through {OPEN_LINK}. Open it from the ChatGPT app."
        if raw:
            print(problem, file=sys.stderr)  # what --raw prints is the text and nothing else
        else:
            print("\n" + problem)
    return 0


def start_step(settings: config.Settings) -> str:
    """Step 2, how to start gazebox so that it marks selections for Skydive, given what the config file sets."""
    if settings.mode == "plain":
        text = (
            "2. Start gazebox:\n"
            "   gazebox --mode auto\n"
            '   Your config file says mode = "plain", and with that no selection is marked. --mode auto marks\n'
            "   them for as long as Skydive is running, --skydive whether or not it is."
        )
    elif settings.mode == "skydive":
        text = (
            "2. Start gazebox:\n"
            "   gazebox\n"
            '   It marks every selection, as mode = "skydive" in your config file says, whether or not Skydive\n'
            "   is running."
        )
    else:
        text = (
            "2. Start gazebox:\n"
            "   gazebox\n"
            "   It marks your selections for as long as Skydive is running. `gazebox run --skydive` marks them\n"
            "   whether or not it is."
        )
    if config.pin_seconds(settings, True) <= 0:
        text += (
            "\n   Your config file says pin_seconds = 0, which means no marker at all, and Skydive needs one to see.\n"
            f"   Take that line out, or start gazebox with --pin {SKYDIVE_PIN_S:.0f}."
        )
    return text


def print_steps(settings: config.Settings) -> None:
    from gazebox.hotkey import key_label

    held = key_label(settings.hotkey)
    seconds = config.pin_seconds(settings, True)
    if seconds <= 0:
        seconds = SKYDIVE_PIN_S  # what the fix that step 2 names gives
    follows = ", and it goes when what it frames scrolls away or changes" if settings.marker_follows_content else ""
    copied = copy_to_clipboard(INSTRUCTIONS)
    print("1. Paste this into Skydive's custom instructions" + (" (already copied to your clipboard):" if copied else ":"))
    print(f"   {WHERE}\n")
    for line in INSTRUCTIONS.splitlines():
        print(f"   | {line}")
    print(
        f"\n{start_step(settings)}\n\n"
        f"3. Look at something, hold {held}, release. The marker stays until your next selection, a tap of\n"
        f"   {held}, or {seconds:.0f} s{follows}.\n"
        '   Then tell Skydive what to do: "click this", "what is this", "rename this to draft".\n\n'
        f'If Skydive does not go by the frame, name it: "click {SPOKEN_FALLBACK}".\n'
        "Select first, then speak: Skydive often starts acting before you have finished the sentence, and it reads\n"
        f"mouse movement and typing as you taking over. Holding {held} may count as typing.\n"
        f"Do not hold {held} while Skydive is waiting for you to confirm an action: it may take a key press for\n"
        "your answer."
    )
