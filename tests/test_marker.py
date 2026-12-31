"""The marker's size on a screen, and the decision that what it frames has been replaced: numbers and arrays only."""

import numpy as np
import pytest

from gazebox import marker
from gazebox.marker import ContentWatch
from gazebox.selection import Rect, marker_rect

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


# ---- small pictures of the inside of the frame ----------------------------------------------


def test_a_thumbnail_has_cells_of_about_four_px_whatever_the_grab_s_scale():
    for pixels_per_point in (1, 2):
        grab = np.zeros((360 * pixels_per_point, 300 * pixels_per_point, 3), dtype=np.uint8)
        assert marker.thumbnail(grab, 300, 360).shape == (90, 75, 3)
    # A large frame gets larger cells and a tiny one smaller ones, never more cells than pixels.
    assert marker.thumbnail(np.zeros((900, 1400, 3), dtype=np.uint8), 1400, 900).shape == (160, 160, 3)
    assert marker.thumbnail(np.zeros((12, 12, 3), dtype=np.uint8), 12, 12).shape == (8, 8, 3)
    assert marker.thumbnail(np.zeros((6, 5, 3), dtype=np.uint8), 5, 6).shape == (6, 5, 3)
    with pytest.raises(ValueError):
        marker.thumbnail(np.zeros((0, 40, 3), dtype=np.uint8), 40, 0)


def test_a_thumbnail_is_an_average_so_a_grab_at_twice_the_scale_gives_the_same_picture():
    rng = np.random.default_rng(0)
    points = rng.integers(0, 256, (120, 200, 3), dtype=np.uint8)
    retina = np.repeat(np.repeat(points, 2, axis=0), 2, axis=1)
    one, two = marker.thumbnail(points, 200, 120), marker.thumbnail(retina, 200, 120)
    assert one.shape == two.shape == (30, 50, 3)
    assert np.abs(one.astype(int) - two.astype(int)).max() <= 1
    assert marker.same(one, two) and not marker.replaced(one, two)


# ---- made-up screens --------------------------------------------------------------------------

LIGHT, DARK = (255, 255, 255), (30, 31, 36)
INK = {LIGHT: (30, 30, 30), DARK: (220, 223, 228)}
SIDE = 360  # a box of this many px
PITCH = 22  # from one line of text to the next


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


# ---- what counts as replaced ---------------------------------------------------------------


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
    assert marker.replaced(view(page, 200), view(text_page(1, other_background), 200))


@pytest.mark.parametrize("background", [LIGHT, DARK], ids=["light", "dark"])
def test_a_detail_that_changes_is_not_a_replacement(background):
    page = text_page(1, background)
    before = page[200 : 200 + SIDE].copy()
    ink = np.array(INK[background])

    def after(change) -> np.ndarray:
        now = before.copy()
        change(now)
        return marker.thumbnail(now, SIDE, SIDE)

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
    colour under the pointer when the marker frames that control alone."""
    page = text_page(1, background)[200 : 200 + SIDE]
    start = marker.thumbnail(page, SIDE, SIDE)
    for factor in (0.8, 0.6):
        dimmed = np.clip(page.astype(float) * factor + (0 if background == LIGHT else 60), 0, 255).astype(np.uint8)
        assert not marker.replaced(start, marker.thumbnail(dimmed, SIDE, SIDE)), factor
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
    under, menu = view(text_page(1), 200), blocks(3, shape=(90, 90))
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


def test_the_first_look_is_what_later_ones_are_compared_with_and_a_look_of_another_size_starts_over():
    watch = ContentWatch(0.0)
    assert watch.reference is None and not watch.unsettled
    first = blocks(1)
    assert watch.feed(0.25, first) is False and watch.reference is first
    assert watch.feed(5.0, blocks(2, shape=(30, 30))) is False  # the screen changed its size: nothing to compare
    assert watch.reference.shape == (30, 30, 3) and not watch.unsettled
