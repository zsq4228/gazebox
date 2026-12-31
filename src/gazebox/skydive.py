"""Working with OpenAI Skydive (the voice-and-screen mode of the ChatGPT desktop app).

Skydive does not load plugins or MCP servers, so nothing can be handed to it
through an API. It does watch the screen, and it has a Custom instructions
field. gazebox uses those two things:

  1. `gazebox run --skydive` leaves a marker on each selection (a magenta frame
     tagged "gazebox: this", with the control's name after it when gazebox
     could tell which control was meant). Skydive sees it like anything else
     on screen.
  2. `gazebox skydive` prints a short text for Skydive's Custom instructions
     that says what the marker means.

After that, select something with your eyes and tell Skydive "click this" or
"what is this".
"""

from __future__ import annotations

import platform
import subprocess

from gazebox.config import MARKER_COLOR_NAME, MARKER_TAG, SKYDIVE_PIN_S

INSTRUCTIONS = f"""\
I use gazebox, an eye-tracking tool, to point at things on my screen by looking at them.

When I pick something, gazebox draws a {MARKER_COLOR_NAME} frame around it with a small tag that reads "{MARKER_TAG}". The frame stays for a short while and then disappears on its own.

- When I say "this", "that", "here" or "it" without naming the thing, I mean what is inside that frame.
- The frame comes from webcam eye tracking, so it is approximate. The thing I mean is inside it or right next to it. Use what I say to work out which element.
- When gazebox can tell which control I looked at, the frame sits on that control and the tag adds its name, for example "{MARKER_TAG} = Export report".
- The frame and its tag are only drawn on top of the screen, and clicks pass through them. Act on what is under the frame. Don't click, close or drag the frame or the tag.
- If there is no such frame on screen, go by my words alone, and ask me if it is unclear what I mean.
"""

WHERE = "ChatGPT desktop app > Settings > Integrations > Skydive > Custom instructions > Edit"


def copy_to_clipboard(text: str) -> bool:
    """Put text on the macOS clipboard. False anywhere pbcopy isn't available."""
    if platform.system() != "Darwin":
        return False
    try:
        subprocess.run(["pbcopy"], input=text.encode(), check=True, timeout=5)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def main(raw: bool = False) -> int:
    """`gazebox skydive`: print (and copy) the custom instructions and the steps."""
    if raw:
        print(INSTRUCTIONS, end="")
        return 0
    copied = copy_to_clipboard(INSTRUCTIONS)
    print("1. Paste this into Skydive's custom instructions" + (" (already copied to your clipboard):" if copied else ":"))
    print(f"   {WHERE}\n")
    for line in INSTRUCTIONS.splitlines():
        print(f"   | {line}")
    print(
        "\n2. Start gazebox in Skydive mode:\n"
        "   gazebox run --skydive\n\n"
        f"3. Look at something, hold right Option, release. It stays marked for {SKYDIVE_PIN_S:.0f} s.\n"
        '   Then tell Skydive what to do: "click this", "what is this", "rename this to draft".\n'
        "   Tap right Option or press Esc to clear the marker early.\n\n"
        "Select first, then speak: Skydive treats mouse and keyboard input as you taking over."
    )
    return 0
