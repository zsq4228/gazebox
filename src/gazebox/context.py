"""What is under the gaze, in words (macOS).

`collect(point, rect, png_bytes)` is called when a selection is made and
returns a JSON-ready dict:

  app, window_title    the window under the gaze point        (Quartz window list)
  element, candidates  the control the user most likely means (Accessibility hit-tests)
  url, document        the page or file that window shows     (Accessibility)
  text_lines           text in the selected region            (Vision OCR, optional)

Every part fails soft: a missing permission, framework or answer leaves its
keys empty and never raises. Anywhere but macOS everything is empty. With
Accessibility off for this process no accessibility message is sent to any
app: the permission is read first, with the call that never prompts.

Points and frames are global screen points with the origin at the top left of
the main display, the space gazebox's own rects are in.

Webcam gaze is off by a few centimetres, so the element under the gaze point
is only a first guess. `collect` also looks at rings of eight points around
it, `rank_elements` scores what was found by how far it is from the gaze
point, and `pick` names a winner only when one candidate is well ahead.
A confident wrong name is worse than an honest box, so a winner has to be as
sure as that lead makes it look. The rings reach as far out as a second
control could be and still be a rival (`rival_reach`), and no winner is named
when the lookup was cut short: a candidate that is alone only because nobody
looked further is not ahead of anything. A hit-test sees what is under the
point asked and nothing else, so a small control between two points can
still go unseen.

What this module leaves alone on purpose. It only reads: it never changes a
setting in another app, including the ones that make Chromium and Electron
build their accessibility tree. It asks about the elements under 25 points
(`look_points`) and their ancestors and never lists a window's whole tree,
which can take a second on a heavy page. It never reads what a password
field holds. It runs no scripts in other apps.

Accessibility calls can be slow or hang when an app is busy. Each one gets a
messaging timeout, a lookup stops at its deadline, and `collect` runs lookups
on daemon threads that it stops waiting for, so it returns on time whatever
macOS does. It still waits up to `ocr_deadline_s` for text, so call it from a
worker thread, not the Qt thread. The control is known long before the text
is, and `collect(early=...)` hands it over then.

The ranking, sorting and labelling functions take plain values and are tested
without a Mac; tests/macos/ runs the system calls on a real one.
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import sys
import threading
import time
from urllib.parse import unquote, urlsplit

DEADLINE_S = 0.25  # one whole accessibility lookup
CALL_TIMEOUT_S = 0.1  # one accessibility message; the first one to an app is the slow one
MIN_CALL_TIMEOUT_S = 0.02  # macOS reads a timeout of 0 as "use the default", which is seconds
OCR_DEADLINE_S = 2.0  # Vision loads its model on the first call, which takes over a second
# Chinese first: the order seen to read Chinese and English side by side on macOS 15 and 26. Its
# price is that ASCII brackets and colons come back full-width, which plain_punctuation repairs in
# lines of code. English first has not been seen to read Chinese at all; the macOS smoke run
# reports what each order returns ("chinese_read" in text_recognition.json).
OCR_LANGUAGES = ("zh-Hans", "en-US")
# The smallest text Vision is asked to look for, as a fraction of the image height. None leaves
# Vision's default of 1/32. The macOS smoke run reports what a lower value finds and costs on an
# image the size of the screen ("small_text" in gaze_context.json).
OCR_MIN_TEXT_HEIGHT: float | None = None

OCR_PACKAGE = "pyobjc-framework-Vision"  # what the `ocr` extra in pyproject.toml installs

RING_POINTS = 8
RINGS = 3  # around the gaze point: the first at half the gaze error, the last as far out as a rival can be
MAX_REACH_SIGMAS = 2.0  # however large the margin, no ring lies further out than this
CHAIN_DEPTH = 32  # the element under the gaze, followed up to its window
RING_DEPTH = 7  # an element on the ring and six ancestors
MIN_FRAME_PX = 8
MAX_AREA_RATIO = 4.0  # a frame more than this many times the box's area says nothing the box does not
PICK_MARGIN = 0.5  # how far ahead the best candidate must be, on a scale where 1 is "a control under the gaze"
SHORTLIST = 3
PATH_ITEMS = 5
MAX_TEXT = 200
DEFAULT_SIGMA_PX = 120.0

# AXError values (AXError.h).
_AX_CANNOT_COMPLETE = -25204  # the app did not answer in time
_AX_API_DISABLED = -25211  # this process has no Accessibility permission

# Reasons a record gives for a part it does not have. A record goes as it is to whatever agent asks for
# the selection, so a reason says what is missing and stops there. What to do about it is for the person
# at the terminal, and start-up prints it there (app.controls_blocked, app.text_blocked): a command to
# run, with the path of this Python in it, is not something to hand an agent that has a shell.
_NO_PERMISSION = "Accessibility is off."
_NO_FRAMEWORK = "The macOS accessibility framework could not be loaded."
_NO_OCR = "Text recognition is not installed."
# Reasons for a lookup that saw less than it set out to. With any of them no single element is named.
_NO_ANSWER = "The app did not answer in time, so no single element is named. If it was busy, select again."
_OUT_OF_TIME = "There was no time to look all around the gaze, so no single element is named."
_LOOKUP_FAILED = "The lookup broke off part-way, so no single element is named."

_AX_ATTRIBUTES = ["AXRole", "AXSubrole", "AXTitle", "AXDescription", "AXPosition", "AXSize", "AXURL", "AXDocument"]
_MASK_CHARS = frozenset("\u2022\u25cf\u2219\u00b7*")  # what toolkits draw in place of each typed character
SECURE_FIELD = "AXSecureTextField"  # AppKit reports it as the subrole of an AXTextField, some toolkits as the role

# Roles whose value is short and says what the element is. A text area is not
# among them: its value is the whole document.
_VALUE_ROLES = frozenset(
    {
        "AXStaticText", "AXTextField", "AXComboBox", "AXHeading", "AXCheckBox", "AXRadioButton", "AXSlider",
        "AXPopUpButton", "AXMenuButton", "AXIncrementor", "AXDateField", "AXTimeField", "AXLevelIndicator",
        "AXProgressIndicator", "AXValueIndicator", "AXCell",
    }
)  # fmt: skip

# How likely a role is to be what someone means by "this": things you act on,
# things you read, the boxes they sit in, and the window itself.
_CONTROL, _CONTENT, _OTHER, _CONTAINER, _SHELL = 1.0, 0.8, 0.5, 0.3, 0.1
_ROLE_WEIGHTS = {
    **dict.fromkeys(
        (
            "AXButton", "AXLink", "AXTextField", "AXTextArea", SECURE_FIELD, "AXComboBox", "AXCheckBox",
            "AXRadioButton", "AXPopUpButton", "AXMenuButton", "AXMenuItem", "AXMenuBarItem", "AXRow", "AXCell",
            "AXSlider", "AXIncrementor", "AXDisclosureTriangle", "AXColorWell", "AXDateField", "AXTimeField",
            "AXDockItem",
        ),
        _CONTROL,
    ),
    **dict.fromkeys(("AXStaticText", "AXImage", "AXHeading"), _CONTENT),
    **dict.fromkeys(
        (
            "AXGroup", "AXScrollArea", "AXWebArea", "AXSplitGroup", "AXTabGroup", "AXToolbar", "AXList", "AXTable",
            "AXOutline", "AXBrowser", "AXLayoutArea", "AXLayoutItem", "AXMenu", "AXMenuBar", "AXGrid", "AXScrollBar",
            "AXSplitter", "AXUnknown",
        ),
        _CONTAINER,
    ),
    **dict.fromkeys(("AXWindow", "AXSheet", "AXDrawer", "AXPopover", "AXApplication"), _SHELL),
}  # fmt: skip

# Role and subrole names as a person would say them. Anything else is spelled
# out from its AX name: AXDisclosureTriangle becomes "disclosure triangle".
_ROLE_NAMES = {
    "AXStaticText": "text",
    "AXWebArea": "web page",
    "AXCheckBox": "checkbox",
    "AXPopUpButton": "pop-up button",
    "AXMenuBarItem": "menu",
    "AXTabGroup": "tabs",
    SECURE_FIELD: "password field",
}
_SUBROLE_NAMES = {
    SECURE_FIELD: "password field",
    "AXSearchField": "search field",
    "AXCloseButton": "close button",
    "AXMinimizeButton": "minimize button",
    "AXZoomButton": "zoom button",
    "AXFullScreenButton": "full screen button",
    "AXTabButton": "tab",
    "AXSwitch": "switch",
    "AXToggle": "toggle",
    "AXDialog": "dialog",
    "AXSystemDialog": "dialog",
}
_LABEL_CHARS = 60

# Full-width forms of ASCII punctuation, letters and digits ("（" for "("), and
# the scripts in whose lines those forms are the right ones.
_FULL_WIDTH = {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)}
_EAST_ASIAN = re.compile("[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff]")

_now = time.monotonic


# ---- geometry -------------------------------------------------------------


def _xywh(rect) -> tuple[float, float, float, float] | None:
    """A rect given as an object with x, y, w, h or as four numbers; None when it is neither."""
    try:
        if hasattr(rect, "w"):
            values = (rect.x, rect.y, rect.w, rect.h)
        else:
            values = tuple(rect)
        x, y, w, h = (float(v) for v in values)
    except (TypeError, ValueError, AttributeError):
        return None
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w < 0 or h < 0:
        return None
    return x, y, w, h


def distance_to_frame(point, frame) -> float:
    """How far a point is from a frame's nearest edge; 0 inside it."""
    x, y, w, h = frame
    dx = max(x - point[0], 0.0, point[0] - (x + w))
    dy = max(y - point[1], 0.0, point[1] - (y + h))
    return math.hypot(dx, dy)


def ring_points(point, radius: float, count: int = RING_POINTS) -> list[tuple[float, float]]:
    """The point itself, then `count` points evenly spaced on a circle around it."""
    x, y = float(point[0]), float(point[1])
    points = [(x, y)]
    if radius > 0:
        for i in range(count):
            angle = 2 * math.pi * i / count
            points.append((x + radius * math.cos(angle), y + radius * math.sin(angle)))
    return points


def rival_reach(margin: float = PICK_MARGIN) -> float:
    """How far from the gaze point, in sigmas, a second control still keeps one under the gaze from winning.

    A control under the gaze scores 1 and wins only when it leads by `margin`.
    So another control is its rival for as long as it scores more than
    1 - margin, which the Gaussian of `rank_elements` turns into a distance:
    1.18 sigma for a margin of 0.5. Capped at 2 sigma, so that a large margin
    does not send the lookup all over the screen.
    """
    if margin <= 0:
        return 0.0
    if margin >= 1:
        return MAX_REACH_SIGMAS
    return min(MAX_REACH_SIGMAS, math.sqrt(-2.0 * math.log(1.0 - margin)))


def look_points(point, sigma_px: float, margin: float = PICK_MARGIN, rings: int = RINGS) -> list[tuple[float, float]]:
    """The points `collect` hit-tests, nearest first: the gaze point, then rings of eight around it.

    The first ring is half the gaze error (`sigma_px`) out. The last is as far
    out as a control can be and still be a rival (`rival_reach`), and the
    others lie evenly between the two. The first ring alone would leave out
    the band a winner is decided in: a button 0.6 sigma from the gaze scores
    0.84, far too much to name its neighbour with confidence, and would never
    be looked at.
    """
    sigma = max(float(sigma_px or 0.0), 0.0)
    inner, outer = sigma / 2, rival_reach(margin) * sigma
    points = ring_points(point, inner)
    if rings > 1 and outer > inner:
        for ring in range(1, rings):
            points += ring_points(point, inner + (outer - inner) * ring / (rings - 1))[1:]
    return points


def _contains(outer, inner, slack: float = 1.0) -> bool:
    return (
        outer[0] - slack <= inner[0]
        and outer[1] - slack <= inner[1]
        and inner[0] + inner[2] <= outer[0] + outer[2] + slack
        and inner[1] + inner[3] <= outer[1] + outer[3] + slack
    )


def _nested(a, b) -> bool:
    """One frame lies inside the other: a control and the cell, row or group it sits in."""
    return _contains(a, b) or _contains(b, a)


# ---- windows --------------------------------------------------------------


def pick_window(windows, x: float, y: float, own_pid: int | None = None) -> dict | None:
    """The topmost ordinary window under a point. `windows` is the on-screen list, front to back.

    Only layer 0 counts: the Dock owns a screen-sized window at layer 20, and
    menus, overlays and gazebox's own frame live on higher layers too.
    """
    for window in windows:
        if window.get("layer", 0) != 0 or window.get("pid") == own_pid:
            continue
        if window.get("alpha", 1.0) <= 0:
            continue  # fully transparent: nothing there to look at
        bounds = window.get("bounds")
        if bounds and bounds[0] <= x < bounds[0] + bounds[2] and bounds[1] <= y < bounds[1] + bounds[3]:
            return window
    return None


# ---- elements -------------------------------------------------------------


def is_masked(value) -> bool:
    """Whether a field's value is only masking characters, as a password field shows it."""
    return isinstance(value, str) and bool(value) and set(value) <= _MASK_CHARS


def is_secure(element) -> bool:
    """Whether an element is a password field.

    AppKit says so in the role or subrole. Qt does not: its password field is a
    plain AXTextField whose value is a row of bullets, so a value that is
    nothing but masking characters also counts.
    """
    return SECURE_FIELD in (element.get("role"), element.get("subrole")) or bool(element.get("masked"))


def _spelled_out(ax_name: str) -> str:
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", ax_name.removeprefix("AX"))
    return words.lower() or "element"


def _kind(element) -> str:
    subrole, role = element.get("subrole"), element.get("role")
    if element.get("masked"):
        return _ROLE_NAMES[SECURE_FIELD]
    if subrole in _SUBROLE_NAMES:
        return _SUBROLE_NAMES[subrole]
    if role in _ROLE_NAMES:
        return _ROLE_NAMES[role]
    return _spelled_out(role) if role else "element"


def element_name(element) -> str:
    """What an element is called, on one line: its title, or what it says when it has none. Empty when neither."""
    name = element.get("title")
    if not name and isinstance(element.get("value"), str):
        name = element["value"]  # a line of text or a filled-in field is named by what it says
    return " ".join(str(name).split()) if name else ""


def describe(element) -> str:
    """A short label for an element: `Export report (button)`, or just `button` when it has no name."""
    name = element_name(element)
    if len(name) > _LABEL_CHARS:
        name = name[: _LABEL_CHARS - 1].rstrip() + "…"
    kind = _kind(element)
    return f"{name} ({kind})" if name else kind


def role_weight(element) -> float:
    return _ROLE_WEIGHTS.get(element.get("role"), _OTHER)


def _element_key(element):
    frame = _xywh(element.get("frame"))
    return element.get("role"), tuple(round(v) for v in frame) if frame else None


def unique_elements(chains) -> list[dict]:
    """Every element of the chains once, in the order met. Two with the same role and frame are one.

    Elements without a frame cannot be placed, so they are left out.
    """
    seen, out = set(), []
    for chain in chains:
        for element in chain:
            key = _element_key(element)
            if key[1] is None or key in seen:
                continue
            seen.add(key)
            out.append(element)
    return out


def rank_elements(elements, gaze_xy, sigma_px: float, box=None) -> list[dict]:
    """Score candidate elements against a gaze point, best first.

    The score is a role weight times a Gaussian of the distance from the gaze
    point to the element's frame (0 inside the frame), with the calibration
    error as sigma. So a miss no bigger than the tracker's usual error costs
    little, and controls come before the groups they sit in.

    Frames smaller than 8 x 8 are dropped (separators, hidden helpers), and so
    are frames more than four times the area of `box`, the selection rect: a
    whole pane is not what a box inside it points at. Without a box, a square
    of three sigma a side stands in, which is how gazebox sizes its box.

    Returns copies of the elements with "score" and "distance" added. Equal
    scores put the smaller frame first, the more specific of two nested ones.
    """
    sigma = max(float(sigma_px or 0.0), 1.0)
    size = _xywh(box) if box is not None else None
    max_area = MAX_AREA_RATIO * (size[2] * size[3] if size else (3 * sigma) ** 2)
    ranked = []
    for index, element in enumerate(elements):
        frame = _xywh(element.get("frame"))
        if frame is None or frame[2] < MIN_FRAME_PX or frame[3] < MIN_FRAME_PX:
            continue
        area = frame[2] * frame[3]
        if area > max_area:
            continue
        distance = distance_to_frame(gaze_xy, frame)
        score = role_weight(element) * math.exp(-0.5 * (distance / sigma) ** 2)
        ranked.append((-score, area, index, {**element, "score": score, "distance": distance}))
    ranked.sort(key=lambda entry: entry[:3])
    return [entry[3] for entry in ranked]


def pick(ranked, margin: float = PICK_MARGIN, limit: int = SHORTLIST) -> tuple[dict | None, list[dict]]:
    """(the confident winner or None, the shortlist of up to three candidates).

    `ranked` is what `rank_elements` returned. The shortlist is its best
    entries that are different things: a frame nested with one already listed
    (the cell around a chosen button, the text inside a chosen row) is the
    same target seen larger or smaller, so it is neither a rival nor listed.

    There is a winner only when the first candidate's score leads the second's
    by `margin` (or is at least `margin` when it stands alone). Because the
    lead is a difference, a far-off element never wins just for being the
    only one around.
    """
    shortlist: list[dict] = []
    for element in ranked:
        if any(_nested(element["frame"], chosen["frame"]) for chosen in shortlist):
            continue
        shortlist.append(element)
        if len(shortlist) == limit:
            break
    if not shortlist:
        return None, []
    lead = shortlist[0]["score"] - (shortlist[1]["score"] if len(shortlist) > 1 else 0.0)
    return (shortlist[0] if lead >= margin else None), shortlist


def element_path(element, chains, limit: int = PATH_ITEMS) -> list[str]:
    """Labels from the window down to the element, at most `limit`, keeping the innermost.

    Ancestors without a name are left out: an unnamed group is how the app is
    built, not where the user would say the element is.
    """
    key = _element_key(element)
    for chain in chains:
        for index, item in enumerate(chain):
            if _element_key(item) != key:
                continue
            outward = [item] + [above for above in chain[index + 1 :] if above.get("title")]
            return [describe(step) for step in reversed(outward[:limit])]
    return [describe(element)]


# ---- URL and document -----------------------------------------------------


# A parameter written into a step of a web address's path, as in /cart;jsessionid=1A2B. A step
# with a semicolon and no "=" after it is a name (/wiki/Foo;bar) and is left alone.
_PATH_PARAMETER = re.compile(r";[^/;=]+=[^/;]*")
# What a value starts with when it is a web address: http:// or https:// and a host, or a bare
# host as an address field shows it, which is a name with a dot in it that ends in letters,
# localhost, or four numbers, then a port if any, and then a slash, a query or the end.
_ADDRESS_START = re.compile(
    r"(?:https?://[^/?#]+|(?:localhost|(?:[a-z0-9-]+\.)+[a-z]{2,}|(?:\d{1,3}\.){3}\d{1,3})(?::\d+)?)(?=[/?#;]|$)",
    re.IGNORECASE,
)


def clean_url(url) -> str | None:
    """A web or file URL without its query, fragment and login; None for anything else.

    The query and fragment are where session tokens and search terms live,
    and a web address can carry the same in its path (`;jsessionid=...`).
    """
    if not isinstance(url, str):
        return None
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return None
    if parts.scheme not in ("http", "https", "file") or (parts.scheme != "file" and not host):
        return None
    if ":" in host:
        host = f"[{host}]"  # an IPv6 address
    # Not in a file's path: there a semicolon and an equals sign are part of a name.
    path = parts.path if parts.scheme == "file" else _PATH_PARAMETER.sub("", parts.path)
    cleaned = f"{parts.scheme}://{host}{port}{path}"
    return cleaned if len(cleaned) <= 500 else None


def address_without_query(value):
    """An element's value without its query and fragment when the value is one web address; otherwise as it is.

    A browser's address field is a text field like any other, and its value
    is the page's address with the query still on it: what `clean_url` takes
    off the page's `url`. A value counts as an address when it is one word
    that starts as an address does (`_ADDRESS_START`). Anything else, a
    sentence with an address in it included, is what a person typed or
    reads there and stays word for word.
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or any(ch.isspace() for ch in text) or not _ADDRESS_START.match(text):
        return value
    end = min((at for at in (text.find("?"), text.find("#")) if at >= 0), default=len(text))
    cleaned = _PATH_PARAMETER.sub("", text[:end])
    return value if cleaned == text else cleaned


def chain_url(chain) -> str | None:
    """The page an element chain belongs to.

    The first URL on the way up is the web area's in a browser, or the file's
    for an icon in Finder. Failing that, a window whose document is a web
    address.
    """
    for element in chain:
        url = clean_url(element.get("url"))
        if url:
            return url
    for element in chain:
        document = element.get("document")
        if isinstance(document, str) and document.startswith(("http://", "https://")):
            url = clean_url(document)
            if url:
                return url
    return None


def chain_document(chain) -> str | None:
    """The path of the file an element chain's window shows, when the app says."""
    for element in chain:
        document = element.get("document")
        if isinstance(document, str) and document.startswith("file://"):
            try:
                path = unquote(urlsplit(document).path)
            except ValueError:
                continue
            if path:
                return path
    return None


# ---- text lines -----------------------------------------------------------


def nearest_lines(lines, gaze_xy_in_crop, limit: int = 12, max_chars: int = 1000, size=(1.0, 1.0)) -> list[dict]:
    """OCR lines ordered by distance from the gaze point, nearest first.

    Each line has a "box" [x, y, w, h] in fractions of the crop, origin top
    left, as `ocr_lines` returns them. `gaze_xy_in_crop` and `size` (the
    crop's width and height) are in one unit, so distances are true distances
    on screen; with the default size the gaze point is in fractions too. The
    distance is to the nearest edge of the line, since a line is long and thin.

    At most `limit` lines and `max_chars` characters come back; the line that
    crosses the character limit is cut short.
    """
    gaze = gaze_xy_in_crop if gaze_xy_in_crop is not None else (size[0] / 2, size[1] / 2)
    placed = []
    for index, line in enumerate(lines):
        text = str(line.get("text") or "").strip()
        if not text:
            continue
        box = _xywh(line.get("box"))
        if box is None:
            placed.append((math.inf, math.inf, index, line))
            continue
        frame = (box[0] * size[0], box[1] * size[1], box[2] * size[0], box[3] * size[1])
        off_centre = abs(frame[1] + frame[3] / 2 - gaze[1])
        placed.append((distance_to_frame(gaze, frame), off_centre, index, line))
    placed.sort(key=lambda entry: entry[:3])
    out, room = [], max_chars
    for _, _, _, line in placed[: max(0, limit)]:
        text = str(line["text"]).strip()
        if room <= 0:
            break
        if len(text) > room:
            out.append({**line, "text": text[:room]})
            break
        out.append(line)
        room -= len(text)
    return out


# ---- the record -----------------------------------------------------------


def _sigma(error_px, box) -> float:
    """The gaze error to rank with: the calibration's, or the one the box was sized for."""
    if error_px and error_px > 0:
        return float(error_px)
    if box and min(box[2], box[3]) > 0:
        return min(box[2], box[3]) / 3
    return DEFAULT_SIGMA_PX


def _brief(element) -> dict:
    """An element as it is stored with a selection."""
    frame = element.get("frame")
    out = {
        "label": describe(element),
        "role": element.get("role"),
        "subrole": element.get("subrole"),
        "title": element.get("title"),
        "value": element.get("value"),
        "frame": [round(v, 1) for v in frame] if frame else None,
    }
    if "score" in element:
        out["score"] = round(element["score"], 3)
    return out


def assemble(
    point, rect, window, centre, chains, lines, sigma_px: float, margin: float = PICK_MARGIN, complete: bool = True
) -> dict:
    """Turn what was read off the screen into the record `collect` returns.

    `window` is the window under the gaze point, `centre` the element chain at
    the gaze point, `chains` every chain found (the centre's among them) and
    `lines` the OCR lines of the crop. Any of them may be empty.

    `complete` says whether every point around the gaze was looked at. When
    not, the best candidate may lead only because its rivals were never seen,
    so it is listed first among the candidates and not named as the element.
    """
    x, y = float(point[0]), float(point[1])
    box = _xywh(rect)
    window = window or {}
    elements = unique_elements(chains)
    winner, shortlist = pick(rank_elements(elements, (x, y), sigma_px, box), margin)
    if not complete:
        winner = None
    if box and box[2] > 0 and box[3] > 0:
        near = nearest_lines(lines, (x - box[0], y - box[1]), size=(box[2], box[3]))
    else:
        near = nearest_lines(lines, None)
    app = None
    if window.get("pid") is not None:
        app = {"name": window.get("app"), "bundle_id": window.get("bundle_id"), "pid": window["pid"]}
    return {
        "gaze_point": [round(x), round(y)],
        "app": app,
        "window_title": window.get("title"),
        "window_rect": window.get("bounds"),
        "url": chain_url(centre),
        "document": chain_document(centre),
        "element": _brief(winner) if winner else None,
        "element_path": element_path(winner, chains) if winner else None,
        "candidates": [_brief(element) for element in shortlist],
        "text_lines": [line["text"] for line in near],
    }


# ---- macOS: windows -------------------------------------------------------


def _text(value, limit: int = MAX_TEXT) -> str | None:
    """A non-empty string value as a plain str, cut to `limit`; None for anything else.

    An attribute an element does not have comes back from the batch read as
    an error value, not as a string.
    """
    if not isinstance(value, str):
        return None
    text = str(value)
    return text[:limit] if text.strip() else None


def _number(value, kind, default):
    try:
        return kind(value)
    except (TypeError, ValueError):
        return default


def _window_list() -> list[dict]:
    """Every window on screen, front to back, as plain values. Free to raise.

    Owner, layer and bounds need no permission; titles need Screen Recording
    and are None without it.
    """
    import Quartz

    options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    windows = []
    for info in Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID) or []:
        bounds = info.get("kCGWindowBounds") or {}
        try:
            frame = [float(bounds[key]) for key in ("X", "Y", "Width", "Height")]
            pid = int(info["kCGWindowOwnerPID"])
        except (KeyError, TypeError, ValueError):
            continue
        windows.append(
            {
                "pid": pid,
                "app": _text(info.get("kCGWindowOwnerName")),
                "title": _text(info.get("kCGWindowName")),
                "layer": _number(info.get("kCGWindowLayer"), int, 0),
                "alpha": _number(info.get("kCGWindowAlpha"), float, 1.0),
                "bounds": frame,
                "id": _number(info.get("kCGWindowNumber"), int, None),
            }
        )
    return windows


def _with_bundle_id(window: dict | None) -> dict | None:
    """Add the owning app's bundle id (and its name, when the window list had none)."""
    if window is None:
        return None
    name = bundle_id = None
    try:
        from gazebox import permissions

        name, bundle_id = permissions._running_app(window["pid"])
    except Exception:
        pass
    return {**window, "app": window.get("app") or name, "bundle_id": bundle_id}


def window_at(x: float, y: float) -> dict | None:
    """The topmost ordinary window under a point that is not gazebox's own.

    Returns {"app", "bundle_id", "pid", "title", "bounds", "id", ...}, or None
    when there is no such window (the desktop, the Dock) or off macOS.
    """
    if sys.platform != "darwin":
        return None
    try:
        return _with_bundle_id(pick_window(_window_list(), float(x), float(y), os.getpid()))
    except Exception:
        return None


# ---- macOS: accessibility -------------------------------------------------


class _Budget:
    """Time left for one lookup."""

    def __init__(self, seconds: float):
        self._end = _now() + max(0.0, float(seconds))

    def left(self) -> float:
        return self._end - _now()

    def spent(self) -> bool:
        return self.left() <= 0

    def call_timeout(self) -> float:
        return min(CALL_TIMEOUT_S, max(MIN_CALL_TIMEOUT_S, self.left()))


def _may_ask() -> bool:
    """Whether macOS lets this process read other apps' elements. True when that cannot be told.

    This is the check that never shows a prompt, the one `gazebox doctor`
    makes. A lookup asks it first and sends nothing when the answer is no, so
    a Mac with Accessibility off, which is how every Mac starts out, gets no
    accessibility message from gazebox at all.
    """
    try:
        from gazebox import permissions

        return permissions.accessibility() != permissions.DENIED
    except Exception:
        return True


class _Lookup:
    """Accessibility hit-tests within one budget. No element is read twice.

    Neighbouring points mostly hit the same element or share its ancestors,
    so remembering what was read cuts the messages sent to the other app to a
    fraction.
    """

    def __init__(self, budget: _Budget):
        import ApplicationServices

        self._ax = ApplicationServices
        self._budget = budget
        # Why no call is worth making: the permission is off, as read now or as an app's answer says later.
        self.blocked: str | None = None if _may_ask() else _NO_PERMISSION
        self.out_of_time = False  # a message was not sent because the budget was spent
        self.unanswered = False  # a message was sent and the app did not answer it in time
        self._apps: dict = {}
        self._failures: dict = {}
        self._items: dict = {}
        self._parents: dict = {}
        self._kept: list = []

    def _key(self, element):
        """Something to remember an element by: itself, since equal elements compare and hash equal."""
        try:
            hash(element)
            return element
        except TypeError:
            self._kept.append(element)  # an id is only good while the object lives
            return id(element)

    def _ready(self, element) -> bool:
        """Give an element what is left of the budget for one message. False when nothing is left."""
        if self._budget.spent():
            self.out_of_time = True
            return False
        # Set on each element, never system-wide: that would change every
        # accessibility call this process makes.
        self._ax.AXUIElementSetMessagingTimeout(element, self._budget.call_timeout())
        return True

    def _answered(self, err) -> bool:
        """Whether a call got its answer. One that the app did not answer in time is remembered."""
        if err == _AX_CANNOT_COMPLETE:
            self.unanswered = True
        return err == 0

    @property
    def cut_short(self) -> str | None:
        """Why this lookup saw less than it was asked to look at; None when every question was put and answered."""
        if self.unanswered:
            return _NO_ANSWER
        return _OUT_OF_TIME if self.out_of_time else None

    def hit(self, pid: int, x: float, y: float):
        """The element of one app under a point, or None."""
        if self.blocked:
            return None
        if pid == os.getpid() or self._failures.get(pid, 0) >= 2:
            return None  # an app that timed out twice is busy: do not spend the rest of the budget on it
        app = self._apps.get(pid)
        if app is None:
            app = self._apps[pid] = self._ax.AXUIElementCreateApplication(pid)
        if not self._ready(app):
            return None
        err, element = self._ax.AXUIElementCopyElementAtPosition(app, float(x), float(y), None)
        if err == _AX_API_DISABLED:
            self.blocked = _NO_PERMISSION
        elif err == _AX_CANNOT_COMPLETE:
            self._failures[pid] = self._failures.get(pid, 0) + 1
        return element if self._answered(err) else None

    def _frame(self, position, size) -> list[float] | None:
        try:
            ok_position, point = self._ax.AXValueGetValue(position, self._ax.kAXValueCGPointType, None)
            ok_size, extent = self._ax.AXValueGetValue(size, self._ax.kAXValueCGSizeType, None)
            if ok_position and ok_size:
                return [float(point.x), float(point.y), float(extent.width), float(extent.height)]
        except Exception:
            pass
        return None

    def _value(self, element):
        if not self._ready(element):
            return None
        err, value = self._ax.AXUIElementCopyAttributeValue(element, "AXValue", None)
        if not self._answered(err):
            return None
        if isinstance(value, str):
            return address_without_query(_text(value))
        if isinstance(value, int):
            return int(value)  # a checkbox's 0 or 1
        if isinstance(value, float):
            return float(value)
        return None

    def read(self, element) -> dict | None:
        """An element's role, name, value and frame as plain values; None when it did not answer."""
        key = self._key(element)
        if key in self._items:
            return self._items[key]
        if not self._ready(element):
            return None
        err, values = self._ax.AXUIElementCopyMultipleAttributeValues(element, _AX_ATTRIBUTES, 0, None)
        item = None
        if self._answered(err) and values is not None:
            raw = dict(zip(_AX_ATTRIBUTES, values))
            item = {
                "role": _text(raw["AXRole"]),
                "subrole": _text(raw["AXSubrole"]),
                "title": _text(raw["AXTitle"]) or _text(raw["AXDescription"]),
                "value": None,
                "frame": self._frame(raw["AXPosition"], raw["AXSize"]),
            }
            url, document = _url_text(raw["AXURL"]), _text(raw["AXDocument"], 2000)
            if url:
                item["url"] = url
            if document:
                item["document"] = document
            # The value is asked for on its own, after the role is known, so a
            # password field is never asked for it at all.
            if item["role"] in _VALUE_ROLES and not is_secure(item):
                value = self._value(element)
                if is_masked(value):
                    item["masked"] = True  # a password field that does not say so in its role
                else:
                    item["value"] = value
        self._items[key] = item
        return item

    def parent(self, element):
        key = self._key(element)
        if key in self._parents:
            return self._parents[key]
        if not self._ready(element):
            return None
        err, parent = self._ax.AXUIElementCopyAttributeValue(element, "AXParent", None)
        parent = parent if self._answered(err) else None
        self._parents[key] = parent
        return parent

    def chain(self, element, depth: int) -> list[dict]:
        """An element and its ancestors, innermost first, ending with its window."""
        chain: list[dict] = []
        while element is not None and len(chain) < depth:
            item = self.read(element)
            if item is None or item["role"] == "AXApplication":
                break
            chain.append(item)
            if item["role"] == "AXWindow":
                break
            element = self.parent(element)
        return chain


def _url_text(value) -> str | None:
    """An AXURL value as text. It arrives as an NSURL; a missing one is an error value."""
    if isinstance(value, str):
        return _text(value, 2000)
    try:
        return _text(value.absoluteString(), 2000)
    except Exception:
        return None


def element_chain(pid: int, x: float, y: float, deadline_s: float = DEADLINE_S) -> list[dict]:
    """The accessibility element of app `pid` under a point, then its ancestors up to the window.

    Each item is {"role", "subrole", "title", "value", "frame"}, plus "url" or
    "document" when the element has one. "title" is the element's title or,
    without one, its description. A password field's value is never read.
    Empty when nothing answers in time, Accessibility is off, or off macOS.
    """
    if sys.platform != "darwin":
        return []
    try:
        lookup = _Lookup(_Budget(deadline_s))
        element = lookup.hit(int(pid), x, y)
        return lookup.chain(element, CHAIN_DEPTH) if element is not None else []
    except Exception:
        return []


def _look(points, budget: _Budget, found: dict, only_pid: int | None = None) -> None:
    """Hit-test each point, the gaze point first, filling `found` as answers arrive.

    `found` is filled step by step so that a caller who stops waiting can use
    what is there. Each point is asked of the app whose window is on top at
    that point: asking another app would return a control hidden underneath.
    With `only_pid`, points on other apps' windows are skipped.

    At the end `found["cut_short"]` holds the reason when the lookup saw less
    than these points: it ran out of time, an app did not answer, or a call
    raised. A point with no window under it has nothing to ask and is not
    such a reason.
    """
    try:
        windows = _window_list()
    except Exception:
        windows = []
    own = os.getpid()
    owners = [pick_window(windows, x, y, own) for x, y in points]
    found["window"] = _with_bundle_id(owners[0])
    if only_pid is not None:
        if any(window["layer"] == 0 for window in windows):
            owners = [owner if owner and owner["pid"] == only_pid else None for owner in owners]
        else:
            owners = [{"pid": only_pid}] * len(points)  # no window list to go by: ask the app everywhere
    try:
        lookup = _Lookup(budget)
    except Exception:
        found["blocked"] = _NO_FRAMEWORK
        return
    cut_short = _LOOKUP_FAILED  # what stands if a call below raises
    try:
        for index, ((x, y), owner) in enumerate(zip(points, owners)):
            if owner is None:
                continue
            element = lookup.hit(owner["pid"], x, y)
            chain = lookup.chain(element, CHAIN_DEPTH if index == 0 else RING_DEPTH) if element is not None else []
            if index == 0:
                found["centre"] = chain
            if chain:
                found["chains"].append(chain)
            if lookup.blocked:
                break
        cut_short = lookup.cut_short
    finally:
        found["blocked"] = lookup.blocked
        found["cut_short"] = cut_short


def _new_found() -> dict:
    return {"window": None, "centre": [], "chains": [], "blocked": None, "cut_short": None}


def candidates_near(pid: int, point, radius: float, deadline_s: float = DEADLINE_S) -> list[dict]:
    """Elements of app `pid` at a point and at eight points on a ring around it, with their ancestors.

    Each element comes once (same role and frame), in the shape `element_chain`
    returns, ready for `rank_elements`. Ring points that fall on another app's
    window are skipped. The whole lookup stops at the deadline and returns
    what it has.

    One ring says what is at that distance and nothing about what lies
    between or beyond, and the list does not say whether the lookup was cut
    short. `collect` looks at several rings (`look_points`) and names an
    element only when it saw them all.
    """
    if sys.platform != "darwin":
        return []
    found = _new_found()
    try:
        _look(ring_points(point, float(radius)), _Budget(deadline_s), found, only_pid=int(pid))
    except Exception:
        pass
    return unique_elements(found["chains"])


def lookup_available() -> bool:
    """Whether the framework a lookup asks other apps through is there to load."""
    if sys.platform != "darwin":
        return False
    try:
        import ApplicationServices  # noqa: F401
    except Exception:
        return False
    return True


# ---- macOS: text recognition ----------------------------------------------


def ocr_available() -> bool:
    """Whether the Vision framework is installed (the `ocr` extra)."""
    if sys.platform != "darwin":
        return False
    try:
        import Vision  # noqa: F401
    except Exception:
        return False
    return True


def _has_pip() -> bool:
    """Whether the Python gazebox runs in has pip. An environment made by uv has none."""
    try:
        return importlib.util.find_spec("pip") is not None
    except Exception:
        return True


def ocr_install_command() -> str:
    """The line to paste into a terminal to get text recognition, for the Python gazebox is running in.

    It names that Python and the package. `pip install 'gazebox[ocr]'` works
    only where pip already knows gazebox with that extra: an install made from
    a clone before the extra existed does not, and pip then installs nothing.
    And the `pip` a shell finds may belong to another Python.
    """
    from gazebox import config

    return config.install_command(OCR_PACKAGE, _has_pip())


def _vision_lines(png: bytes, languages: list[str], min_text_height: float | None = None) -> list[dict]:
    import Vision

    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(0)  # accurate; the fast level reads fewer languages
    request.setUsesLanguageCorrection_(False)  # code and identifiers stay as written
    request.setRecognitionLanguages_(languages)
    if min_text_height:
        try:
            request.setMinimumTextHeight_(float(min_text_height))
        except Exception:
            pass  # recognition without the setting is better than none
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(png, None)
    done = handler.performRequests_error_([request], None)
    if not (done[0] if isinstance(done, tuple) else done):
        return []
    lines = []
    for observation in request.results() or []:
        best = observation.topCandidates_(1)
        if not best:
            continue
        text = str(best[0].string()).strip()
        if not text:
            continue
        box = observation.boundingBox()  # fractions of the image, origin bottom left
        width, height = float(box.size.width), float(box.size.height)
        lines.append(
            {
                "text": text,
                "confidence": round(float(best[0].confidence()), 2),
                "box": [
                    round(float(box.origin.x), 4),
                    round(1.0 - float(box.origin.y) - height, 4),
                    round(width, 4),
                    round(height, 4),
                ],
            }
        )
    return lines


def plain_punctuation(text: str) -> str:
    """Full-width brackets, colons and the like as ASCII, in a line with no Chinese, Japanese or Korean in it.

    With Chinese among its languages, Vision can return `refund（order）：` for
    `refund(order):`, which no search of the code would find. In a line of
    Chinese those characters are what was written, so such a line is left as it is.
    """
    return text if _EAST_ASIAN.search(text) else text.translate(_FULL_WIDTH)


def ocr_lines(png_bytes: bytes, languages=OCR_LANGUAGES) -> list[dict]:
    """Text lines Vision reads in a PNG, in the order Vision gives them.

    Each line is {"text", "confidence", "box"}; the box is [x, y, w, h] in
    fractions of the image with the origin at the top left. Empty when Vision
    is not installed, the image cannot be read, or off macOS.

    This blocks until Vision is done. The first call in a process loads the
    model and took 1.4 and 2.1 s on GitHub's macOS runners; later calls are
    much quicker. `collect` puts a deadline on it and `warm_up` gets the
    first call out of the way.
    """
    if sys.platform != "darwin" or not png_bytes:
        return []
    try:
        lines = _vision_lines(bytes(png_bytes), list(languages), OCR_MIN_TEXT_HEIGHT)
    except Exception:
        return []
    return [{**line, "text": plain_punctuation(line["text"])} for line in lines]


def _warm_up_png() -> bytes:
    """A small image with a word on it, so the whole recognition pipeline loads."""
    import cv2
    import numpy as np

    image = np.full((64, 256, 3), 255, np.uint8)
    cv2.putText(image, "gazebox", (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 2, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return encoded.tobytes()


def _load_frameworks() -> None:
    """Import the macOS frameworks a lookup uses. The first import of each takes a while."""
    for name in ("Quartz", "AppKit", "ApplicationServices"):
        try:
            __import__(name)
        except Exception:
            pass  # whoever needs it reports that it is missing


def warm_up() -> threading.Thread | None:
    """Get the slow first times out of the way: loading the frameworks and the text recognition model.

    Call it when the app starts, so the first selection does not wait for
    them. Returns at once with the thread doing the work (join it to wait),
    or None when there is nothing to do.
    """
    if sys.platform != "darwin":
        return None

    def load() -> None:
        _load_frameworks()
        if ocr_available():
            ocr_lines(_warm_up_png())

    job = _start("ocr", load)
    return job.thread if job else None


# ---- collect --------------------------------------------------------------


class _Job:
    """A call on a daemon thread of its own that the caller may stop waiting for.

    A call stuck inside macOS cannot be interrupted. On a daemon thread it
    holds up neither the caller nor the interpreter's exit. The thread ends
    with the call, and with it goes whatever the frameworks set aside to
    release later, which a long-lived worker thread would pile up.
    """

    def __init__(self, fn, name: str):
        self.result = None
        self.seconds: float | None = None
        self._done = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(fn,), name=name, daemon=True)
        self.thread.start()

    def _run(self, fn) -> None:
        start = time.monotonic()
        try:
            self.result = fn()
        except Exception:
            self.result = None
        self.seconds = time.monotonic() - start
        self._done.set()

    def wait(self, timeout: float) -> bool:
        """True once the call has returned; False when `timeout` seconds pass first."""
        return self._done.wait(max(0.0, timeout))

    @property
    def running(self) -> bool:
        return not self._done.is_set()


# Calls left behind by earlier selections. A lookup that never came back must
# not be joined by a new one on every selection; text recognition may overlap
# once, while the model is still loading.
_JOB_LIMITS = {"elements": 1, "window": 1, "ocr": 2}
_jobs: dict[str, list[_Job]] = {kind: [] for kind in _JOB_LIMITS}
_jobs_lock = threading.Lock()
_GRACE_S = 0.05  # a lookup checks its deadline between messages, so it ends a moment after it


def _start(kind: str, fn) -> _Job | None:
    """Run `fn` in the background, or return None when too many of its kind are still running."""
    with _jobs_lock:
        _jobs[kind] = [job for job in _jobs[kind] if job.running]
        if len(_jobs[kind]) >= _JOB_LIMITS[kind]:
            return None
        job = _Job(fn, f"gazebox-{kind}")
        _jobs[kind].append(job)
        return job


def _ms(seconds: float | None) -> int | None:
    return None if seconds is None else round(seconds * 1000)


def _gather(points, png_bytes, deadline_s: float, ocr_deadline_s: float, lookup_over=None):
    """Run the lookup and the text recognition side by side, each for no longer than its deadline.

    `points` are the points to hit-test, the gaze point first. Returns (found,
    lines, timing in ms, reasons for what was left out or cut short).

    `lookup_over`, when given, is called with (found, timing, reasons) as they
    stand once the lookup is over and before the wait for the text.
    """
    _load_frameworks()  # before the clock starts: a first import must not eat the lookup's deadline
    start = time.monotonic()
    lines: list[dict] = []
    timing: dict = {}
    skipped: dict = {}
    reader = None
    if png_bytes:
        if not ocr_available():
            skipped["ocr"] = _NO_OCR
        else:
            reader = _start("ocr", lambda: ocr_lines(png_bytes))
            if reader is None:
                skipped["ocr"] = "Earlier text recognition is still running."
    live = _new_found()  # the lookup's thread writes here, possibly after we have stopped waiting for it
    looker = _start("elements", lambda: _look(points, _Budget(deadline_s), live))
    if looker is None:
        skipped["elements"] = "An earlier lookup has not returned."
        # The window under the gaze does not need the accessibility calls that lookup is stuck in.
        namer = _start("window", lambda: live.update(window=window_at(*points[0])))
        if namer is not None:
            namer.wait(deadline_s)
    elif looker.wait(deadline_s + _GRACE_S):
        timing["elements"] = _ms(looker.seconds)
        if live["blocked"] or live["cut_short"]:
            skipped["elements"] = live["blocked"] or live["cut_short"]
    else:
        skipped["elements"] = "Timed out."  # a call is stuck inside macOS, past its own timeout
    # What the lookup has found so far, whether or not it is still going.
    found = {"window": live["window"], "centre": list(live["centre"]), "chains": list(live["chains"])}
    if lookup_over is not None:
        lookup_over(found, dict(timing), dict(skipped))
    if reader is not None:
        if reader.wait(ocr_deadline_s - (time.monotonic() - start)):
            lines = reader.result or []
            timing["ocr"] = _ms(reader.seconds)
        else:
            skipped["ocr"] = "Timed out."
    return found, lines, timing, skipped


def collect(
    point,
    rect,
    png_bytes: bytes | None,
    deadline_s: float = DEADLINE_S,
    *,
    error_px: float | None = None,
    ocr_deadline_s: float = OCR_DEADLINE_S,
    margin: float = PICK_MARGIN,
    early=None,
) -> dict:
    """Describe what is under a selection. Call it from a worker thread.

    Nothing macOS does or fails to do makes it raise.

    `point` is the gaze point and `rect` the selected box (an object with x,
    y, w, h or four numbers), both in screen points; `png_bytes` is the
    capture of `rect`. `error_px` is the calibration error: it sets how far
    around the gaze point to look and how strict the ranking is. Without it,
    a third of the box's side is used, which is how gazebox sizes the box.

    Returns, with None or an empty list for whatever could not be found:

      gaze_point    [x, y]
      app           {"name", "bundle_id", "pid"} of the window under the gaze
      window_title, window_rect
      url           the page (or file) the element belongs to, without query or fragment
      document      path of the file the window shows
      element       the element the user most likely means, when one is well ahead:
                    {"label", "role", "subrole", "title", "value", "frame", "score"}
      element_path  labels from its window down to it
      candidates    the best three, the element first when there is one
      text_lines    text in the box, nearest to the gaze first
      timing_ms     how long the lookup and the text recognition took
      skipped       a reason for each part that was left out or cut short

    An element is only named when the lookup saw everything it set out to
    (`look_points`). Cut short by its deadline or by an app that did not
    answer, it still lists the candidates it found and says why under
    skipped["elements"].

    The accessibility lookup gets `deadline_s`; text recognition runs beside
    it and gets `ocr_deadline_s`, since its first call in a process is slow
    (`warm_up` at start avoids that wait). It reads what is drawn, and a
    password field draws bullets.

    The lookup is over in a fraction of the time the text takes. `early`,
    when given, is called once on the calling thread at that moment, with the
    record as it stands: everything above, `text_lines` still empty. The same
    record with the text in it is returned at the end. Whatever `early`
    raises is dropped. Anywhere but macOS nothing is looked up and it is not
    called.
    """
    x, y = float(point[0]), float(point[1])
    box = _xywh(rect)
    sigma = _sigma(error_px, box)

    def record_of(found, lines, timing, skipped) -> dict:
        complete = "elements" not in skipped  # the lookup ran to its end and saw every point
        try:
            window, centre, chains = found["window"], found["centre"], found["chains"]
            record = assemble((x, y), box, window, centre, chains, lines, sigma, margin, complete)
        except Exception:
            record = assemble((x, y), box, None, [], [], [], sigma, margin)
        record["timing_ms"] = timing
        record["skipped"] = skipped
        return record

    def lookup_over(found, timing, skipped) -> None:
        try:
            early(record_of(found, [], timing, skipped))
        except Exception:
            pass  # the caller's trouble with the first half must not cost it the second

    found, lines, timing, skipped = _new_found(), [], {}, {}
    if sys.platform == "darwin":
        points = look_points((x, y), sigma, margin)
        found, lines, timing, skipped = _gather(
            points, png_bytes, deadline_s, ocr_deadline_s, lookup_over if early is not None else None
        )
    return record_of(found, lines, timing, skipped)
