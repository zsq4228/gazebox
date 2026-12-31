"""The marker's size on a screen, and the decision that what it frames has been replaced: numbers and arrays only."""

import numpy as np
import pytest

import made_up_screens as screens
from gazebox import marker
from gazebox.marker import ContentWatch
from gazebox.selection import Rect, marker_inside, marker_rect

# ---- how large the marker is drawn ---------------------------------------------------------


def test_the_line_is_six_px_and_the_tag_twenty_points_on_a_laptop_and_both_grow_with_a_larger_screen():
    for screen in ((1440, 900), (1512, 982), (1728, 1117), (1920, 1080), (1024, 768)):
        assert marker.stroke_px(*screen) == 6.0 and marker.tag_pt(*screen) == 20.0, screen
    # From there on the line is 0.5% of the short side, and the tag keeps its size against the line.
    assert marker.stroke_px(2560, 1440) == pytest.approx(7.2) == pytest.approx(0.005 * 1440)
    assert marker.tag_pt(2560, 1440) == pytest.approx(24.0)
    assert marker.stroke_px(3840, 2160) == pytest.approx(10.8) and marker.tag_pt(3840, 2160) == pytest.approx(36.0)
    assert marker.stroke_px(1440, 2560) == pytest.approx(7.2)  # a screen turned on its side: the short side counts


def test_the_user_s_scale_is_applied_on_top():
    assert marker.stroke_px(1512, 982, 1.5) == 9.0 and marker.tag_pt(1512, 982, 1.5) == 30.0
    assert marker.stroke_px(1512, 982, 0.5) == 3.0 and marker.tag_pt(1512, 982, 0.5) == 10.0
    assert marker.stroke_px(2560, 1440, 2.0) == pytest.approx(14.4)


def test_how_far_the_frame_is_painted_from_its_rectangle():
    # The white line under the coloured one is twice as wide, so it reaches one line's width each way.
    assert marker.reach_px(1512, 982) == 6 and marker.reach_px(2560, 1440) == 8 and marker.reach_px(1512, 982, 0.5) == 3
    # Where the corners are rounded the line reaches 1.2 widths inwards; one px more for its soft edge.
    assert marker.inset_px(1512, 982) == 9 and marker.inset_px(1512, 982, 2.0) == 16
    for screen, scale in (((1512, 982), 1.0), ((2560, 1440), 1.0), ((800, 600), 0.3), ((3840, 2160), 4.0)):
        assert marker.inset_px(*screen, scale) > marker.reach_px(*screen, scale) >= marker.stroke_px(*screen, scale)


def test_the_marker_around_a_control_stands_as_far_out_as_its_line_reaches_in():
    assert marker_rect(Rect(200, 300, 120, 32), 1440, 900) == Rect(194, 294, 132, 44)
    # A larger line on a larger screen, or at a larger scale, stands further out.
    assert marker_rect(Rect(200, 300, 120, 32), 2560, 1440) == Rect(192, 292, 136, 48)
    assert marker_rect(Rect(200, 300, 120, 32), 1440, 900, 2.0) == Rect(188, 288, 144, 56)
    assert marker_rect(Rect(200, 300, 120, 32), 1440, 900, 0.5) == Rect(197, 297, 126, 38)
    # Whatever the size, something of the smallest control is left inside the frame to look at.
    for scale in (0.25, 1.0, 4.0):
        frame = marker_rect(Rect(500, 400, 2, 2), 1440, 900, scale)
        assert min(frame.w, frame.h) > 2 * marker.inset_px(1440, 900, scale)


def test_the_inside_of_a_frame_is_what_the_marker_leaves_unpainted():
    assert marker_inside(Rect(200, 300, 286, 286), 1440, 900) == Rect(209, 309, 268, 268)
    assert marker_inside(Rect(200, 300, 286, 286), 1440, 900, 2.0) == Rect(216, 316, 254, 254)
    # The frame around the smallest control still has an inside; a frame that is all line has none.
    assert marker_inside(marker_rect(Rect(500, 400, 2, 2), 1440, 900), 1440, 900) == Rect(498, 398, 6, 6)
    assert marker_inside(Rect(500, 400, 18, 40), 1440, 900) is None and marker_inside(Rect(500, 400, 40, 18), 1440, 900) is None


# ---- small pictures of the inside of the frame ----------------------------------------------


def test_a_thumbnail_has_cells_of_about_two_points_whatever_the_grab_s_scale():
    for pixels_per_point in (1, 2):
        grab = np.zeros((360 * pixels_per_point, 300 * pixels_per_point, 3), dtype=np.uint8)
        assert marker.thumbnail(grab, 300, 360).shape == (180, 150, 3)
    # A very large frame gets larger cells and a tiny one smaller ones, never more cells than pixels.
    assert marker.thumbnail(np.zeros((900, 1400, 3), dtype=np.uint8), 1400, 900).shape == (450, 640, 3)
    assert marker.thumbnail(np.zeros((12, 12, 3), dtype=np.uint8), 12, 12).shape == (8, 8, 3)
    assert marker.thumbnail(np.zeros((6, 5, 3), dtype=np.uint8), 5, 6).shape == (6, 5, 3)
    with pytest.raises(ValueError):
        marker.thumbnail(np.zeros((0, 40, 3), dtype=np.uint8), 40, 0)


def test_a_thumbnail_is_an_average_so_a_grab_at_twice_the_scale_gives_the_same_picture():
    rng = np.random.default_rng(0)
    points = rng.integers(0, 256, (120, 200, 3), dtype=np.uint8)
    retina = np.repeat(np.repeat(points, 2, axis=0), 2, axis=1)
    one, two = marker.thumbnail(points, 200, 120), marker.thumbnail(retina, 200, 120)
    assert one.shape == two.shape == (60, 100, 3)
    assert np.abs(one.astype(int) - two.astype(int)).max() <= 1
    assert marker.same(one, two) and not marker.replaced(one, two)


# ---- made-up screens --------------------------------------------------------------------------
#
# Two kinds. Pages of blots, which need no font and are the same on every
# machine, and screens drawn by Qt with real text (made_up_screens.py): lines
# of real text are far more alike than rows of blots, and that is what a
# desktop shows.

LIGHT, DARK = (255, 255, 255), (30, 31, 36)
INK = {LIGHT: (30, 30, 30), DARK: (220, 223, 228)}
SIDE = 360  # a box of this many px
PITCH = 22  # from one line of text to the next
BOX = 268  # the inside of the box a calibration of average error gives, in points


def text_page(seed: int, background=LIGHT, lines: int = 60, width: int = SIDE) -> np.ndarray:
    """A tall page of made-up text: words of letter-sized blots in rows, on a plain background."""
    rng = np.random.default_rng(seed)
    page = np.empty((lines * PITCH, width, 3), dtype=np.uint8)
    page[:] = background
    for row in range(lines):
        y, x = row * PITCH + 6, 8
        end = width - int(rng.integers(8, width // 2))  # lines are ragged on the right
        while x < end:
            for _ in range(int(rng.integers(2, 9))):  # a word
                if x + 6 >= end:
                    break
                blot = rng.random((10, 6)) < 0.45
                page[y : y + 10, x : x + 6][blot] = INK[background]
                x += 8
            x += 8
    return page


def view(page: np.ndarray, top: int, height: int = SIDE) -> np.ndarray:
    return marker.thumbnail(np.ascontiguousarray(page[top : top + height]), page.shape[1], height)


def framed(picture: np.ndarray, top: float = 0, w: int = BOX, h: int = BOX, left: float = 0) -> np.ndarray:
    """The look at a frame w x h points over one of the screens Qt drew, its corner at (`left`, `top`) points."""
    return marker.thumbnail(screens.look(picture, top, w, h, left), w, h)


def inside_of(control) -> Rect:
    """Where the app looks for a control at `control` (x, y, w, h): inside the marker that goes around it."""
    return marker_inside(marker_rect(Rect(*control), 800, 600), 800, 600)


def control_look(name: str, key: bool = True, **how) -> np.ndarray:
    """The look at one of made_up_screens.CONTROLS, drawn as the key window draws it or as another window does."""
    r = inside_of(screens.CONTROLS[name][1])
    return framed(screens.window_with(name, key, **how), r.y, r.w, r.h, r.x)


def painted_over(picture: np.ndarray, fn) -> np.ndarray:
    """A copy of `picture` (2 px to the point) that `fn` has drawn on."""
    now = picture.copy()
    fn(now)
    return now


def blocks(seed: int, shape=(60, 60)) -> np.ndarray:
    """A thumbnail with something else in every cell: a picture, a frame of a video."""
    return np.random.default_rng(seed).integers(0, 256, (*shape, 3), dtype=np.uint8)


def feed_all(watch: ContentWatch, pictures, start: float = 0.0, every: float = 0.2):
    """Feed one picture every `every` seconds. Returns the time at which the watch said to clear, or None."""
    for i, picture in enumerate(pictures):
        t = start + i * every
        if watch.feed(t, picture):
            return t
    return None


# ---- what counts as replaced: pages of blots ------------------------------------------------


@pytest.mark.parametrize("background", [LIGHT, DARK], ids=["light", "dark"])
@pytest.mark.parametrize("by", [7, 11, PITCH, 33, 2 * PITCH, 100, 5 * PITCH, 400])
def test_a_scrolled_page_of_text_is_replaced_though_most_of_it_is_background_before_and_after(background, by):
    page = text_page(1, background)
    assert marker.replaced(view(page, 200), view(page, 200 + by))
    assert not marker.same(view(page, 200), view(page, 200 + by))


@pytest.mark.parametrize("background", [LIGHT, DARK], ids=["light", "dark"])
def test_another_page_a_closed_dialog_and_another_app_are_replaced(background):
    page, other = text_page(1, background), text_page(2, background)
    assert marker.replaced(view(page, 200), view(other, 200))  # a page change
    plain = np.empty((SIDE, SIDE, 3), dtype=np.uint8)
    plain[:] = (236, 236, 236) if background == LIGHT else (50, 50, 54)
    dialog = marker.thumbnail(plain, SIDE, SIDE)
    assert marker.replaced(dialog, view(page, 200))  # the dialog closed, and the page under it shows
    assert marker.replaced(view(page, 200), dialog)  # a dialog opened over what was marked
    other_background = DARK if background == LIGHT else LIGHT
    assert marker.replaced(view(page, 200), view(text_page(3, other_background), 200))  # another app, in other colours


@pytest.mark.parametrize("background", [LIGHT, DARK], ids=["light", "dark"])
def test_a_detail_that_changes_is_not_a_replacement(background):
    page = text_page(1, background)
    before = page[200 : 200 + SIDE].copy()
    ink = np.array(INK[background])

    def after(change) -> np.ndarray:
        return marker.thumbnail(painted_over(before, change), SIDE, SIDE)

    def highlight(now):  # a button under the pointer: its background takes a strong tint
        now[150:182, 100:220] = (64, 156, 255)

    def tint(now):  # everything a little lighter or darker, as a whole panel that is hovered
        now[:] = np.clip(now.astype(int) + (-18 if background == LIGHT else 18), 0, 255)

    def caret(now):
        now[100:118, 60:62] = ink

    def typed(now):  # a few words typed into a field in the box
        now[240:250, 40:200][np.random.default_rng(5).random((10, 160)) < 0.3] = ink

    def row(now):  # one row of a list is selected
        now[5 * PITCH : 6 * PITCH] = np.clip(now[5 * PITCH : 6 * PITCH].astype(int) + (-60, -30, 0), 0, 255)

    start = marker.thumbnail(before, SIDE, SIDE)
    for change in (highlight, tint, caret, typed, row):
        assert not marker.replaced(start, after(change)), change.__name__
    assert not marker.replaced(start, start)


@pytest.mark.parametrize("background", [LIGHT, DARK], ids=["light", "dark"])
def test_the_same_thing_in_another_light_is_not_a_replacement(background):
    """Every cell changes and nothing was replaced: a window that goes dim, a control that takes another
    colour under the pointer when the marker frames that control alone, a page shown in the other appearance."""
    page = text_page(1, background)[200 : 200 + SIDE]
    start = marker.thumbnail(page, SIDE, SIDE)
    for factor in (0.8, 0.6):
        dimmed = np.clip(page.astype(float) * factor + (0 if background == LIGHT else 60), 0, 255).astype(np.uint8)
        assert not marker.replaced(start, marker.thumbnail(dimmed, SIDE, SIDE)), factor
    other_background = DARK if background == LIGHT else LIGHT
    assert not marker.replaced(start, view(text_page(1, other_background), 200))  # the same text, light for dark
    button = np.empty((32, 120, 3), dtype=np.uint8)
    button[:] = (52, 199, 89)
    button[11:21, 40:80][np.random.default_rng(3).random((10, 40)) < 0.5] = (255, 255, 255)  # its label
    hovered = button.copy()
    hovered[(button == (52, 199, 89)).all(axis=2)] = (120, 230, 150)
    a, b = marker.thumbnail(button, 120, 32), marker.thumbnail(hovered, 120, 32)
    assert not marker.replaced(a, b) and not marker.same(a, b)
    # Another button in its place is something else.
    other = button.copy()
    other[:] = (235, 90, 90)
    other[11:21, 20:100][np.random.default_rng(4).random((10, 80)) < 0.5] = (255, 255, 255)
    assert marker.replaced(a, marker.thumbnail(other, 120, 32))


def test_an_empty_frame_is_replaced_by_something_and_not_by_another_emptiness():
    white, grey = np.full((60, 60, 3), 255, dtype=np.uint8), np.full((60, 60, 3), 200, dtype=np.uint8)
    assert not marker.replaced(white, grey)  # nothing there before, nothing there now
    assert marker.replaced(white, blocks(1)) and marker.replaced(blocks(1), white)
    assert marker.replaced(blocks(1), blocks(2))


def test_grey_pictures_are_taken_as_they_are():
    a = np.full((40, 40), 200, dtype=np.uint8)
    b = a.copy()
    b[:20] = 40
    assert marker.replaced(a, b) and not marker.replaced(a, a) and marker.same(a, a) and not marker.same(a, b)


def test_what_shows_something_else_is_counted_in_windows_around_each_cell():
    """One cell that differs is seen from every window it lies in: five by five of them. That is how a caret,
    one cell wide, comes to count as a strip, and a letter as itself and what is around it."""
    plain = np.full((40, 60, 3), 255, dtype=np.uint8)
    dotted = plain.copy()
    dotted[20, 30] = 0
    assert marker.WINDOW == 5 and marker.compare(plain, dotted) == (25, 25, 2400)
    assert marker.compare(plain, plain) == (0, 0, 2400) and marker.compare(dotted, dotted) == (0, 25, 2400)
    # Light on dark for dark on light is the same pattern, and so is the same thing fainter.
    assert marker.compare(dotted, 255 - dotted) == (0, 25, 2400)
    fainter = plain.copy()
    fainter[20, 30] = 100
    assert marker.compare(dotted, fainter) == (0, 25, 2400)
    # Too faint to say whether anything is there: it is neither something to see nor a change.
    faint = plain.copy()
    faint[20, 30] = 230
    assert marker.compare(plain, faint) == (0, 0, 2400)
    # Something beside it that was not there is another pattern in the windows that hold both.
    two = dotted.copy()
    two[20, 33] = 0
    other, anything, _ = marker.compare(dotted, two)
    assert anything == 40 and 10 <= other <= 25


# ---- what counts as replaced: real text ------------------------------------------------------


def needs_its_font(kind: str) -> None:
    if screens.PAGES[kind].get("han") and not screens.draws_han():
        pytest.skip("no font with Chinese on this machine: every character would be the same empty box")


@pytest.mark.parametrize("kind", list(screens.PAGES))
@pytest.mark.parametrize("lines", [1, 2, 5, 12])
def test_text_scrolled_by_whole_lines_is_replaced(kind, lines):
    """The lines of text are where they were, and they are other lines. A terminal scrolls this way with every
    line it prints, and a page with every notch of a mouse wheel."""
    needs_its_font(kind)
    page, pitch = screens.page(kind), screens.PAGES[kind]["pitch"]
    before, now = framed(page, 10 * pitch), framed(page, (10 + lines) * pitch)
    assert marker.replaced(before, now) and not marker.same(before, now)


@pytest.mark.parametrize("kind", list(screens.PAGES))
def test_another_page_of_text_on_the_same_lines_is_replaced_and_the_same_page_is_not(kind):
    needs_its_font(kind)
    pitch = screens.PAGES[kind]["pitch"]
    before, other = framed(screens.page(kind, 1), 10 * pitch), framed(screens.page(kind, 2), 10 * pitch)
    assert marker.replaced(before, other)
    again = framed(screens.page(kind, 1).copy(), 10 * pitch)
    assert not marker.replaced(before, again) and marker.same(before, again)


@pytest.mark.parametrize("what", ["prose", "terminal", "files", "sheet"])
def test_no_scroll_distance_goes_unseen(what):
    """Every distance from two points to a hundred, in the half points a trackpad scrolls by."""
    picture = {"files": screens.file_list, "sheet": screens.sheet}.get(what, lambda: screens.page(what))()
    before = framed(picture, 200)
    unseen = [by / 2 for by in range(4, 201) if not marker.replaced(before, framed(picture, 200 + by / 2))]
    assert unseen == []


def test_a_list_of_files_and_a_spreadsheet_scrolled_by_whole_rows_or_exchanged_are_replaced():
    files, numbers = screens.file_list(1), screens.sheet(1)
    for rows in (1, 2, 5, 11):
        assert marker.replaced(framed(files, 240), framed(files, 240 + rows * screens.FILE_PITCH)), rows
        assert marker.replaced(framed(numbers, 210), framed(numbers, 210 + rows * screens.SHEET_PITCH)), rows
    assert marker.replaced(framed(files, 240), framed(screens.file_list(3), 240))  # another folder
    assert marker.replaced(framed(numbers, 210), framed(screens.sheet(2), 210))  # another sheet
    people = screens.chat(1)
    assert marker.replaced(framed(people, 128), framed(people, 128 + screens.CHAT_PITCH))


def test_a_frame_on_one_row_sees_the_row_go():
    """A marker on a control frames little: one row of a list, one conversation. The next row has its icon,
    its name and its date in the same places."""
    files = screens.file_list(1, w=420)
    row = dict(w=414, h=18)
    for at in (7, 8, 9):  # the frame on this row of the list
        top = at * screens.FILE_PITCH + 3
        for by in (screens.FILE_PITCH, 2 * screens.FILE_PITCH, 12, 100):
            assert marker.replaced(framed(files, top, **row), framed(files, top + by, **row)), (at, by)
        assert marker.replaced(framed(files, top, **row), framed(screens.file_list(3, w=420), top, **row)), at
    people = screens.chat(1)
    assert marker.replaced(framed(people, 131, h=58), framed(people, 131 + screens.CHAT_PITCH, h=58))


def test_a_page_beside_a_sidebar_that_stays_is_replaced_when_it_scrolls():
    """A box takes in part of a sidebar as often as not. The sidebar is a large area in another colour that
    never changes, and there is little to see in it."""
    for tint in ((232, 232, 236), (44, 44, 50)):
        before = framed(screens.with_sidebar(200, tint=tint))
        for by in (60, 7):
            assert marker.replaced(before, framed(screens.with_sidebar(200 + by, tint=tint))), (tint, by)
        assert not marker.replaced(before, framed(screens.with_sidebar(200, tint=tint)))


def test_a_row_that_is_selected_or_shown_as_another_window_s_is_not_a_replacement():
    """What Skydive's own click does to a list: the row takes the accent colour and its text turns white.
    When the user then clicks elsewhere, it turns grey."""
    plain, chosen = framed(screens.file_list(1), 240), framed(screens.file_list(1, selected=12), 240)
    not_key = framed(screens.file_list(1, selected=12, key=False), 240)
    moved_on = framed(screens.file_list(1, selected=15), 240)
    for before, now in ((plain, chosen), (chosen, plain), (chosen, not_key), (not_key, chosen), (chosen, moved_on)):
        assert not marker.replaced(before, now)
    # The frame on that row alone: all of it changes colour, and it is the same row.
    row = dict(w=262, h=18)
    alone = [framed(screens.file_list(1, **how), 12 * screens.FILE_PITCH + 3, **row) for how in ({}, {"selected": 12}, {"selected": 12, "key": False})]
    for before in alone:
        for now in alone:
            assert not marker.replaced(before, now)
    assert not marker.same(alone[0], alone[1])


@pytest.mark.parametrize("name", list(screens.CONTROLS))
def test_a_control_that_loses_its_accent_colour_is_the_same_control(name):
    """The window stops being the key window when the user clicks into any other, Skydive's included: its
    controls go from the accent colour with white writing to white or grey with dark writing."""
    key, not_key = control_look(name, True), control_look(name, False)
    assert not marker.same(key, not_key)  # it does look different
    assert not marker.replaced(key, not_key) and not marker.replaced(not_key, key)
    # Over time: three seconds after the marker went up the window loses the key, and the marker stays.
    watch, t = ContentWatch(0.0, key), 0.25
    while t < 12.0:
        assert watch.feed(t, key if t < 3.0 else not_key) is False, t
        t += 0.2 if watch.unsettled else 0.5
    assert not watch.unsettled


def test_another_control_where_the_marked_one_was_is_replaced():
    save, delete = control_look("a default button"), control_look("a default button", label="Delete")
    assert marker.replaced(save, delete)
    assert marker.replaced(control_look("a default button", False), control_look("a default button", False, label="Export"))
    # A frame around a checkbox by itself is eight cells a side: fewer windows than a detail may fill in a
    # larger frame. Half of such a frame showing something else is enough.
    r = inside_of(screens.CONTROLS["a ticked checkbox"][1])
    tick, letters = control_look("a ticked checkbox"), framed(screens.page("prose"), 203, r.w, r.h, 20)
    assert tick.shape == letters.shape == (8, 8, 3) and tick.shape[0] * tick.shape[1] < marker.DETAIL_CELLS
    assert marker.replaced(tick, letters) and marker.replaced(letters, tick)


def test_a_box_around_one_button_on_an_empty_window_keeps_its_marker_when_the_button_goes_pale():
    """Nothing else is in the box, so the button is all there is to see, and all of it changes."""
    box = dict(w=200, h=150, left=40)
    key, not_key = (framed(screens.window_with("a default button", k), 0, **box) for k in (True, False))
    assert not marker.replaced(key, not_key) and not marker.replaced(not_key, key)


def test_a_page_shown_in_the_other_appearance_is_not_a_replacement():
    light, dark = framed(screens.page("prose"), 200), framed(screens.page("prose, dark"), 200)
    assert not marker.replaced(light, dark) and not marker.replaced(dark, light)
    assert marker.replaced(light, framed(screens.page("prose, dark", seed=2), 200))  # other text in it is


def test_details_in_real_text_are_not_a_replacement():
    page = screens.page("prose")
    before = screens.look(page, 200, BOX, BOX)
    other = screens.look(screens.page("prose", 9), 200, BOX, BOX)

    def retyped(now):  # a line of it is typed over
        now[60:100, :320] = other[60:100, :320]

    def lit(now):  # a button under the pointer
        now[300:364, 200:440] = (64, 156, 255)

    def tooltip(now):
        now[200:248, 120:420] = (250, 250, 210)
        now[216:232, 140:400:3] = (40, 40, 40)

    def caret(now):
        now[82:116, 240:242] = (30, 30, 30)

    def all_selected(now):  # every line gets the selection colour behind it
        paper = np.abs(now.astype(int) - 255).max(axis=2) < 80
        now[paper] = (179, 215, 255)

    start = marker.thumbnail(before, BOX, BOX)
    for change in (retyped, lit, tooltip, caret, all_selected):
        assert not marker.replaced(start, marker.thumbnail(painted_over(before, change), BOX, BOX)), change.__name__


def test_a_change_too_small_to_be_more_than_a_detail_is_never_a_replacement(monkeypatch):
    """In a frame with nothing else in it the smallest change is all there is to see. A caret that comes or
    goes for good, a badge, a few words typed into an empty box: the frame is as empty as it was."""

    def empty(w, h):
        return np.full((h * screens.PX, w * screens.PX, 3), 255, dtype=np.uint8)

    def caret(now):
        now[4 : min(36, now.shape[0] - 4), 20:22] = 0

    def badge(now):
        now[200:224, 200:224] = (255, 59, 48)

    def words(now):
        c = screens.Canvas(BOX, BOX)
        c.text(20, 40, 200, 20, "hello world", (30, 30, 30))
        now[:] = c.array()

    details = [(caret, w, h) for w, h in ((282, 10), (100, 16), (60, 16), (200, 200))] + [(badge, BOX, BOX), (words, BOX, BOX)]
    pairs = []
    for change, w, h in details:
        before = marker.thumbnail(empty(w, h), w, h)
        now = marker.thumbnail(painted_over(empty(w, h), change), w, h)
        pairs.append((before, now))
        assert not marker.replaced(before, now) and not marker.replaced(now, before), (change.__name__, w, h)
    # It is the smallness that decides: with neither bar in the way, each of them would count as replaced.
    monkeypatch.setattr(marker, "MIN_SHARE", 0.0)
    monkeypatch.setattr(marker, "DETAIL_CELLS", 0)
    assert all(marker.replaced(before, now) for before, now in pairs)


def test_each_bar_for_a_detail_holds_something_back_by_itself(monkeypatch):
    def empty(w, h):
        return np.full((h * screens.PX, w * screens.PX, 3), 255, dtype=np.uint8)

    def caret(now):
        now[4:36, 20:22] = 0

    def words(now):
        c = screens.Canvas(BOX, BOX)
        c.text(20, 40, 200, 20, "hello world", (30, 30, 30))
        now[:] = c.array()

    narrow = marker.thumbnail(empty(60, 16), 60, 16), marker.thumbnail(painted_over(empty(60, 16), caret), 60, 16)
    wide = marker.thumbnail(empty(BOX, BOX), BOX, BOX), marker.thumbnail(painted_over(empty(BOX, BOX), words), BOX, BOX)
    assert (marker.MIN_SHARE, marker.DETAIL_CELLS) == (0.04, 80)
    # A caret in a narrow field is a large share of the field and small in itself: the size in cells holds it.
    monkeypatch.setattr(marker, "DETAIL_CELLS", 0)
    assert marker.replaced(*narrow) and not marker.replaced(*wide)
    monkeypatch.undo()
    # A few words in a large empty box are large in themselves and a small share of the box: the share holds them.
    monkeypatch.setattr(marker, "MIN_SHARE", 0.0)
    assert marker.replaced(*wide) and not marker.replaced(*narrow)


def test_what_is_replaced_has_to_be_a_good_part_of_what_there_is_to_see(monkeypatch):
    """Something that slides over part of the frame: a banner, a panel. A fifth or a quarter of the text under
    it is a detail; well over half of it, and what was marked may well be gone."""
    page = screens.look(screens.page("prose"), 200, BOX, BOX)
    start = marker.thumbnail(page, BOX, BOX)

    def covered(share: float) -> np.ndarray:
        def panel(now):
            now[: int(BOX * share) * screens.PX] = (245, 245, 247)
            now[40:56, 40:400:3] = (30, 30, 30)

        return marker.thumbnail(painted_over(page, panel), BOX, BOX)

    assert [marker.replaced(start, covered(share)) for share in (0.2, 0.25, 0.6, 0.75)] == [False, False, True, True]
    assert marker.REPLACED_SHARE == 0.4
    monkeypatch.setattr(marker, "REPLACED_SHARE", 0.0)
    assert marker.replaced(start, covered(0.2))  # that share is what kept the marker on a fifth


# ---- the decision over time -----------------------------------------------------------------


def test_a_screen_that_stays_as_it_was_never_clears_the_marker():
    watch = ContentWatch(0.0)
    still = view(text_page(1), 200)
    assert feed_all(watch, [still] * 200, every=0.5) is None  # 100 seconds
    assert not watch.unsettled


def test_one_replacement_clears_the_marker_once_the_new_picture_has_stayed_put():
    watch = ContentWatch(0.0)
    page = text_page(1)
    before, after = view(page, 200), view(page, 200 + 3 * PITCH)  # scrolled by three lines
    assert feed_all(watch, [before] * 6, every=0.5) is None  # up to 2.5 s
    assert watch.feed(3.0, after) is False and watch.unsettled  # there, and not yet known to stay
    assert watch.feed(3.2, after) is False and watch.feed(3.4, after) is False
    assert watch.feed(3.5, after) is False  # half a second is not long enough
    assert watch.feed(3.0 + marker.SETTLE_S, after) is True
    assert marker.SETTLE_S == 0.6 and marker.MIN_AGE_S == 1.5


def test_real_text_that_scrolls_by_a_line_clears_the_marker_once_it_has_stopped():
    page = screens.page("terminal")
    looks = [framed(page, 170)] * 10 + [framed(page, 187)] * 6  # one line of 17 points, two seconds in
    assert feed_all(ContentWatch(0.0), looks, every=0.2) == pytest.approx(2.0 + marker.SETTLE_S)


def test_nothing_clears_the_marker_in_its_first_second_and_a_half():
    watch = ContentWatch(100.0)
    before, after = blocks(1), blocks(2)
    assert watch.feed(100.25, before) is False
    answers = [(t, watch.feed(100.0 + t, after)) for t in (0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.45, 1.5, 1.7)]
    assert [t for t, clear in answers if clear] == [1.5, 1.7]  # settled long before, and held back until then


def test_content_that_keeps_moving_never_clears_the_marker():
    """A video: every look shows another picture, each one nothing like what the marker was put on."""
    watch = ContentWatch(0.0)
    frames = [blocks(seed) for seed in range(300)]
    assert feed_all(watch, frames, every=0.2) is None  # a minute of it
    assert watch.unsettled  # it would still go if the video stopped


def test_a_spinner_or_a_slow_fade_the_size_of_the_frame_never_clears_the_marker():
    base = blocks(1).astype(int)
    # A fade: every cell drifts a little between looks, far from where it started and never still.
    fade = [np.clip(base + 90 * np.sin(i / 3.0), 0, 255).astype(np.uint8) for i in range(300)]
    assert feed_all(ContentWatch(0.0), fade, every=0.2) is None
    # A spinner: a bright spot goes round and round a dark frame.
    spinner = []
    for i in range(300):
        picture = np.full((20, 20, 3), 40, dtype=np.uint8)
        x, y = 10 + 7 * np.cos(i * 0.9), 10 + 7 * np.sin(i * 0.9)
        picture[int(y) - 2 : int(y) + 3, int(x) - 2 : int(x) + 3] = 230
        spinner.append(picture)
    assert feed_all(ContentWatch(0.0), spinner, every=0.2) is None


def test_when_the_moving_stops_on_another_picture_the_marker_goes_after_the_settle_time():
    """A scroll with an animation, a page that loads in steps: pictures that do not last, then one that does."""
    watch = ContentWatch(0.0)
    page = text_page(1)
    pictures = [view(page, 200)] * 10 + [view(page, 200 + 9 * step) for step in range(1, 12)] + [view(page, 320)] * 6
    cleared = feed_all(watch, pictures, every=0.2)
    stopped = (10 + 11) * 0.2  # the first look at the picture that stays
    assert cleared == pytest.approx(stopped + marker.SETTLE_S)


def test_a_small_local_change_such_as_a_hover_highlight_never_clears_the_marker():
    before = text_page(1)[200 : 200 + SIDE].copy()
    hovered = before.copy()
    hovered[150:182, 100:220] = (64, 156, 255)
    a, b = marker.thumbnail(before, SIDE, SIDE), marker.thumbnail(hovered, SIDE, SIDE)
    watch = ContentWatch(0.0)
    assert feed_all(watch, [a] * 5 + [b] * 100 + [a] * 5, every=0.5) is None
    assert not watch.unsettled  # it was never taken for something else


def test_a_blinking_caret_never_clears_the_marker_even_in_a_frame_with_nothing_else_in_it():
    field = np.full((28, 300, 3), 255, dtype=np.uint8)
    with_caret = field.copy()
    with_caret[4:24, 10:12] = 0
    off, on = marker.thumbnail(field, 300, 28), marker.thumbnail(with_caret, 300, 28)
    blink = [off if (i // 3) % 2 == 0 else on for i in range(300)]  # 0.6 s on, 0.6 s off
    assert feed_all(ContentWatch(0.0), blink, every=0.2) is None


def test_something_that_covers_the_frame_for_a_moment_and_goes_again_does_not_clear_the_marker():
    """A menu that drops over the marked thing and closes again within the settle time."""
    watch = ContentWatch(0.0)
    under = view(text_page(1), 200)
    menu = blocks(3, shape=under.shape[:2])
    assert feed_all(watch, [under] * 10 + [menu, menu] + [under] * 20, every=0.2) is None
    assert not watch.unsettled
    # One that stays open has taken the place of what was marked.
    watch = ContentWatch(0.0)
    assert feed_all(watch, [under] * 10 + [menu] * 10, every=0.2) == pytest.approx(2.0 + marker.SETTLE_S)


def test_a_second_change_starts_the_wait_again():
    watch = ContentWatch(0.0)
    first, second, third = blocks(1), blocks(2), blocks(3)
    times = {}
    for i, picture in enumerate([first] * 10 + [second] * 2 + [third] * 5):
        times[round(i * 0.2, 1)] = watch.feed(i * 0.2, picture)
    assert [t for t, clear in times.items() if clear] == [3.0, 3.2]  # 0.6 s after the third picture came at 2.4


def test_what_was_there_at_selection_time_is_what_every_look_is_compared_with():
    """The marker says "this is what was selected". A look that already shows something else, the first one
    included, is of something else: the page changed in the moment it took the marker to go up."""
    selected, other = blocks(1), blocks(2)
    watch = ContentWatch(0.0, selected)
    assert watch.reference is selected and not watch.unsettled
    assert watch.feed(0.25, other) is False and watch.unsettled
    assert feed_all(watch, [other] * 10, start=0.45) == pytest.approx(1.65)  # the first look at or after 1.5 s
    # Something that was only passing when the first look was taken leaves the marker where it is.
    watch = ContentWatch(0.0, selected)
    assert feed_all(watch, [other] + [selected] * 50, start=0.25) is None and not watch.unsettled


def test_with_nothing_from_selection_time_the_first_look_is_what_later_ones_are_compared_with():
    watch = ContentWatch(0.0)
    assert watch.reference is None and not watch.unsettled
    first = blocks(1)
    assert watch.feed(0.25, first) is False and watch.reference is first
    assert watch.feed(5.0, blocks(2, shape=(30, 30))) is False  # the screen changed its size: nothing to compare
    assert watch.reference.shape == (30, 30, 3) and not watch.unsettled
    # The same when what was cut from the selection's screenshot is not the size the looks have.
    watch = ContentWatch(0.0, blocks(1, shape=(30, 30)))
    assert watch.feed(0.25, first) is False and watch.reference is first
