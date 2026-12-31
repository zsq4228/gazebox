import json
from pathlib import Path

import numpy as np
import pytest

from gaze_scenarios import (
    GLANCE_AND_GRAB,
    KEY_DOWN,
    KEY_FIRST,
    LEAVE_150,
    LEAVE_300,
    LOOK_THEN_RELEASE,
    QUICK_KEY_FIRST,
    hold_with_live_box,
    moves_under_a_still_gaze,
)
from gazebox import config, store
from gazebox.capture import crop
from gazebox.selection import (
    KEEP_SELECTIONS,
    LiveBox,
    Rect,
    box_around,
    box_dims,
    dead_zone_px,
    expected_coverage,
    latest_selection,
    make_latest,
    save_selection,
    settle_point,
    widen,
)

# The simulated user: eyes rest on START, the target is TARGET, and AFTER is
# where they go next. The box is 360 px, so a capture centred within 180 px of
# the target contains it.
START, TARGET, AFTER = (400.0, 400.0), (1000.0, 500.0), (300.0, 800.0)
BOX = 360
WINDOW, SKIP, LEAD = 0.35, 0.08, 0.14
TRIALS = 120


def off_target(point) -> float:
    return float(np.hypot(point[0] - TARGET[0], point[1] - TARGET[1]))


def test_settle_point_uses_median_and_skips_the_release_moment():
    history = [(t / 100, 500.0, 300.0) for t in range(0, 100)]
    history += [(1.0 + t / 100, 1400.0, 50.0) for t in range(0, 5)]  # eyes leave as key goes up
    history[90] = (0.90, 5000.0, 5000.0)  # one outlier
    assert settle_point(history, release_t=1.05, window=0.35, skip=0.08) == (500.0, 300.0)


def test_settle_point_falls_back_to_recent_samples():
    history = [(0.0, 10.0, 20.0)]
    assert settle_point(history, release_t=5.0, window=0.3, skip=0.1) == (10.0, 20.0)
    assert settle_point([], release_t=5.0, window=0.3, skip=0.1) is None


def test_settle_point_never_reads_gaze_from_before_the_hold():
    # A quick look, press, release: the key goes down at 1.0 and comes up at
    # 1.25. The eyes move from (100, 100) to (900, 500) as the key goes down,
    # which the camera shows from the frame stamped 1.07 on.
    history = [(i / 30, 100.0, 100.0) for i in range(32)]
    history += [(i / 30, 900.0, 500.0) for i in range(32, 39)]
    assert settle_point(history, release_t=1.25, window=0.35, skip=0.08) == (100.0, 100.0)  # unbounded
    assert settle_point(history, 1.25, 0.35, 0.08, not_before=1.0 + LEAD) == (900.0, 500.0)

    # The window proper is empty here (it would start after it ends), so the
    # last few frames are used, from two frames before `not_before` at most.
    assert settle_point(history, 1.19, 0.35, 0.08, not_before=1.0 + LEAD) == (900.0, 500.0)
    early = [(t, x, y) for t, x, y in history if t < 1.07]
    assert settle_point(early, 1.25, 0.35, 0.08, not_before=1.0 + LEAD) is None  # nothing from inside the hold
    assert settle_point(early, 1.25, 0.35, 0.08, not_before=1.0 + LEAD, fallback=False) is None
    assert settle_point(history, 1.19, 0.35, 0.08, not_before=1.0 + LEAD, fallback=False) is None


def test_settle_point_ignores_frames_that_arrive_after_the_release():
    history = [(1.0 + t / 30, 900.0, 500.0) for t in range(7)]  # up to 1.2
    history += [(1.22 + t / 30, 50.0, 50.0) for t in range(4)]  # the eyes have gone
    assert settle_point(history, 1.21, 0.35, 0.08, not_before=1.0 + LEAD) == (900.0, 500.0)


def test_settle_point_does_not_average_two_fixations():
    # Two frames on the old place and two on the new one. The plain median of
    # these is the point half way between, which nobody looked at.
    history = [(1.00, 100.0, 100.0), (1.03, 100.0, 100.0), (1.07, 900.0, 500.0), (1.10, 900.0, 500.0)]
    assert settle_point(history, release_t=1.10, window=0.35, skip=0.0) == (900.0, 500.0)


@pytest.mark.parametrize(
    "scenario", [GLANCE_AND_GRAB, KEY_FIRST, LOOK_THEN_RELEASE, LEAVE_150], ids=lambda s: s.name
)
def test_settle_point_inside_the_hold_lands_on_the_target(scenario):
    rng = np.random.default_rng(7)
    for _ in range(TRIALS):
        history = scenario.samples(rng, START, TARGET, AFTER)
        point = settle_point(history, scenario.release, WINDOW, SKIP, not_before=KEY_DOWN + LEAD)
        assert off_target(point) < BOX / 2


def test_without_the_bound_a_quick_hold_returns_the_previous_fixation():
    rng = np.random.default_rng(7)
    history = GLANCE_AND_GRAB.samples(rng, START, TARGET, AFTER)
    point = settle_point(history, GLANCE_AND_GRAB.release, WINDOW, SKIP)
    assert off_target(point) > BOX / 2


def live_box(follow="steady") -> LiveBox:
    return LiveBox(BOX * 0.25, WINDOW, SKIP, LEAD, follow)


def shown_at_release(painted, release):
    """The box the capture has to equal: the one on screen SKIP before release,
    or the one on screen at release if it had only just appeared."""
    if not painted:
        return None
    earlier = [centre for t, centre in painted if t <= release - SKIP]
    return earlier[-1] if earlier else painted[-1][1]


@pytest.mark.parametrize(
    "scenario", [GLANCE_AND_GRAB, KEY_FIRST, LOOK_THEN_RELEASE, LEAVE_150], ids=lambda s: s.name
)
def test_the_capture_is_the_box_that_was_on_screen_and_it_is_on_the_target(scenario):
    rng = np.random.default_rng(11)
    for _ in range(TRIALS):
        live = live_box()
        samples = scenario.samples(rng, START, TARGET, AFTER)
        painted, captured = hold_with_live_box(live, scenario, samples, phase=float(rng.uniform(0, 1 / 60)))
        shown = shown_at_release(painted, scenario.release)
        if shown is not None:
            assert captured == shown
        assert off_target(captured) < BOX / 2


def test_eyes_leaving_300_ms_early_still_capture_the_box_from_before_they_left():
    # This one sits on the edge of what a 0.35 s window and an 80 ms look-back
    # can do: by release the box has usually followed the eyes away, and what
    # saves the capture is that it is the box from 80 ms earlier. It holds most
    # of the time at 60 ms of camera latency, not always. The median alone, read
    # at release, does worse.
    rng = np.random.default_rng(11)
    on_target = median_alone = moved_away = 0
    for _ in range(TRIALS):
        samples = LEAVE_300.samples(rng, START, TARGET, AFTER)
        painted, captured = hold_with_live_box(live_box(), LEAVE_300, samples, phase=float(rng.uniform(0, 1 / 60)))
        assert captured == shown_at_release(painted, LEAVE_300.release)
        on_target += off_target(captured) < BOX / 2
        moved_away += off_target(painted[-1][1]) > BOX / 2
        alone = settle_point(samples, LEAVE_300.release, WINDOW, SKIP, not_before=KEY_DOWN + LEAD)
        median_alone += off_target(alone) < BOX / 2
    assert on_target >= 0.8 * TRIALS
    assert on_target > median_alone
    assert moved_away > 0.5 * TRIALS


def test_live_box_waits_for_frames_from_inside_the_hold():
    live = live_box()
    live.press(1.0)
    before = [(0.80 + i / 30, 100.0, 100.0) for i in range(11)]  # up to 1.13: before press + lead
    assert live.frame(1.18, before) is None
    two = before + [(1.15, 900.0, 500.0), (1.18, 900.0, 500.0)]
    assert live.frame(1.19, two) is None  # two frames are not enough to say where the eyes are
    three = two + [(1.21, 900.0, 500.0)]
    assert live.frame(1.22, three) == (900.0, 500.0)


def test_live_box_makes_do_with_a_slow_camera():
    # Five frames a second never puts three frames in one window. After a full
    # window has gone by the box appears anyway, and it still follows the eyes.
    live = live_box()
    live.press(1.0)
    history = [(1.1 + i / 5, 900.0, 500.0) for i in range(3)]  # 1.1, 1.3, 1.5
    assert live.frame(1.35, history[:2]) is None
    assert live.frame(1.52, history) == (900.0, 500.0)
    history += [(1.7 + i / 5, 300.0, 200.0) for i in range(4)]  # the eyes move on
    assert live.frame(2.35, history) == (300.0, 200.0)


def test_live_box_stays_put_when_frames_stop_coming():
    live = live_box()
    live.press(1.0)
    history = [(1.14 + i / 30, 900.0, 500.0) for i in range(6)]  # until 1.31, then the face is lost
    assert live.frame(1.32, history) == (900.0, 500.0)
    assert live.frame(2.50, history) == (900.0, 500.0)
    assert live.release(2.60, history) == (900.0, 500.0)


def test_release_before_any_box_was_painted_uses_the_median_inside_the_hold():
    live = live_box()
    live.press(1.0)
    history = [(0.5 + i / 30, 100.0, 100.0) for i in range(15)] + [(1.0 + i / 30, 900.0, 500.0) for i in range(7)]
    assert live.release(1.2, history) == (900.0, 500.0)
    assert live.release(1.2, history[:15]) is None  # nothing but gaze from before the press


def test_a_box_that_has_only_just_appeared_is_captured_as_it_stands():
    live = live_box()
    live.press(1.0)
    history = [(1.14 + i / 30, 900.0, 500.0) for i in range(4)]
    assert live.frame(1.25, history) == (900.0, 500.0)
    # 80 ms before this release there was no box yet.
    assert live.release(1.30, history) == (900.0, 500.0)


def test_a_quick_hold_with_a_slow_tracker_paints_no_box_and_still_captures_the_target():
    # The face tracker takes about 30 ms with a frame. A quarter-second hold is
    # then over before three frames from inside it have arrived, so most of
    # these holds never paint a box and the capture is the median inside the hold.
    rng = np.random.default_rng(11)
    no_box = 0
    for _ in range(TRIALS):
        samples = GLANCE_AND_GRAB.samples(rng, START, TARGET, AFTER)
        painted, captured = hold_with_live_box(
            live_box(), GLANCE_AND_GRAB, samples, phase=float(rng.uniform(0, 1 / 60)), delay=0.03
        )
        shown = shown_at_release(painted, GLANCE_AND_GRAB.release)
        if shown is None:
            no_box += 1
        else:
            assert captured == shown
        assert off_target(captured) < BOX / 2
    assert no_box > 0.5 * TRIALS


# ---- a steady box stays put under a still gaze -----------------------------------

# What calibration reports as jitter for Gaussian noise of 1 px on each axis:
# the median distance of single frames from their median.
JITTER_PER_NOISE = 1.177


def test_dead_zone_is_a_share_of_the_box_made_wider_for_a_jittery_gaze():
    assert dead_zone_px(360, 0.25) == 90
    assert dead_zone_px(360, 0.25, jitter_px=20.0) == 90  # a quiet signal changes nothing
    assert dead_zone_px(240, 0.25, jitter_px=47.0) == 94  # twice the jitter
    assert dead_zone_px(160, 0.25, jitter_px=47.0) == 64  # but no more than 0.4 of the side
    assert dead_zone_px(240, 0.25, jitter_px=47.0, jitter_scale=0.0) == 60  # switched off
    assert dead_zone_px(240, 0.5, jitter_px=47.0) == 120  # a share set wider than that is kept
    assert dead_zone_px(240, 0.25, jitter_px=0.0) == 60


@pytest.mark.parametrize(
    "box, noise, limit",
    [
        (360, 40.0, 0.15),
        (360, 60.0, 0.15),
        (240, 40.0, 0.15),
        (160, 27.0, 0.15),
        # Too much noise for so small a box: the dead zone stops at 0.4 of the
        # side, so the box still moves now and then. With a quarter of the side
        # it moved more than twice a second.
        (160, 40.0, 0.8),
    ],
)
def test_a_still_gaze_does_not_make_the_steady_box_hop(box, noise, limit):
    rng = np.random.default_rng(3)
    trials, seconds = 30, 4.0
    moves = 0
    for _ in range(trials):
        live = LiveBox(dead_zone_px(box, 0.25, JITTER_PER_NOISE * noise), WINDOW, SKIP, LEAD)
        moves += moves_under_a_still_gaze(live, rng, noise, seconds)
    assert moves / (trials * seconds) < limit  # moves per second


@pytest.mark.parametrize(
    "scenario", [GLANCE_AND_GRAB, KEY_FIRST, LOOK_THEN_RELEASE, LEAVE_150], ids=lambda s: s.name
)
def test_the_wider_dead_zone_costs_no_captures(scenario):
    # A 240 px box with the usual 40 px of noise: the dead zone goes from 60 to
    # 94 px. The same holds, run through both, must land on the target as often.
    box, half = 240, 120
    plain = wide = 0
    for seed in range(TRIALS):
        results = []
        for zone in (dead_zone_px(box, 0.25), dead_zone_px(box, 0.25, JITTER_PER_NOISE * 40.0)):
            rng = np.random.default_rng(seed)
            samples = scenario.samples(rng, START, TARGET, AFTER)
            live = LiveBox(zone, WINDOW, SKIP, LEAD)
            _, captured = hold_with_live_box(live, scenario, samples, phase=float(rng.uniform(0, 1 / 60)))
            results.append(off_target(captured) < half)
        plain += results[0]
        wide += results[1]
    assert wide >= plain - 1 and wide >= 0.97 * TRIALS


# ---- a dragged box --------------------------------------------------------------


def test_a_dragged_box_trails_the_gaze_and_the_capture_is_where_the_gaze_settled():
    live = live_box("drag")
    live.press(1.0)
    raw = [(0.5 + i / 30, 100.0, 100.0) for i in range(15)]  # before the press
    raw += [(1.0 + i / 30, 900.0, 500.0) for i in range(16)]  # the whole hold, 1.0 to 1.5
    assert live.frame(1.20, raw, smoothed=(500.0, 500.0)) == (500.0, 500.0)
    assert live.frame(1.30, raw, smoothed=(700.0, 500.0)) == (610.0, 500.0)  # trails by the dead zone (90)
    assert live.frame(1.45, raw, smoothed=(900.0, 500.0)) == (810.0, 500.0)
    # The capture is the median gaze inside the hold. The box on screen only
    # trails after it.
    assert live.release(1.50, raw) == (900.0, 500.0)
    assert live.release(1.50, raw[:15]) is None  # nothing but gaze from before the press


@pytest.mark.parametrize(
    "scenario, latency",
    [(LEAVE_150, 0.03), (LEAVE_300, 0.10), (QUICK_KEY_FIRST, 0.06)],
    ids=["eyes leave 150 ms early", "eyes leave 300 ms early, slow camera", "key first, quick"],
)
def test_a_dragged_box_that_was_off_the_target_is_not_what_gets_captured(scenario, latency):
    # A box that follows at once also follows the eyes away before the key is
    # up, and is still on its way to the target when the key went down first.
    rng = np.random.default_rng(11)
    box_was_off = 0
    for _ in range(TRIALS):
        samples = scenario.samples(rng, START, TARGET, AFTER, latency=latency)
        painted, captured = hold_with_live_box(
            live_box("drag"), scenario, samples, phase=float(rng.uniform(0, 1 / 60)), delay=0.02
        )
        box_was_off += off_target(shown_at_release(painted, scenario.release)) > BOX / 2
        assert off_target(captured) < BOX / 2
    assert box_was_off > 0.2 * TRIALS


def test_make_latest_points_back_at_an_earlier_selection():
    first = save_selection(b"one", {"kind": "region", "rect": [1, 2, 3, 4]})
    second = save_selection(b"two", {"kind": "target", "rect": [5, 6, 7, 8]})
    assert latest_selection()["id"] == second["id"]
    make_latest(first)
    latest = latest_selection()
    assert latest == first and Path(latest["image"]).read_bytes() == b"one"
    assert len(list(config.selections_dir().glob("*.json"))) == 2  # nothing new was written


# ---- a box that contains the target ---------------------------------------------


def share_inside(rng, w, h, rms_x, rms_y, trials=200_000) -> float:
    """How often a Gaussian gaze error lands inside a w x h box centred on the estimate."""
    error = rng.normal(0, (rms_x, rms_y), (trials, 2))
    return float(np.mean((np.abs(error[:, 0]) < w / 2) & (np.abs(error[:, 1]) < h / 2)))


def test_box_dims_is_2_24_rms_either_side_on_each_axis():
    assert box_dims(50.0, 80.0, 0.95, 160, 900, 900) == (224, 358)  # 2 x 2.2365 x the RMS
    assert box_dims(50.0, 50.0, 0.95, 160, 900, 900) == (224, 224)
    assert box_dims(20.0, 80.0, 0.95, 160, 900, 900) == (160, 358)  # never narrower than the minimum
    assert box_dims(50.0, 300.0, 0.95, 160, 900, 540) == (224, 540)  # nor taller than the cap
    assert box_dims(300.0, 50.0, 0.95, 160, 540, 900) == (540, 224)
    assert box_dims(50.0, 80.0, 0.80, 160, 900, 900) == (162, 259)  # less coverage, smaller box
    for bad in (0.0, 1.0, 1.5, -0.2):
        with pytest.raises(ValueError, match="box_coverage"):
            box_dims(50.0, 80.0, bad, 160, 900, 900)


def test_the_box_contains_the_point_looked_at_95_times_in_100():
    rng = np.random.default_rng(2)
    for rms_x, rms_y in [(80.0, 80.0), (60.0, 110.0), (120.0, 90.0)]:
        w, h = box_dims(rms_x, rms_y, 0.95, 1, 10_000, 10_000)
        assert share_inside(rng, w, h, rms_x, rms_y) == pytest.approx(0.95, abs=0.004)
        assert expected_coverage(w, h, rms_x, rms_y) == pytest.approx(0.95, abs=0.002)

    # A square box of three times the mean error contains it about 88 times in 100.
    rms = 80.0
    mean_error = rms * np.sqrt(np.pi / 2)
    assert share_inside(rng, 3 * mean_error, 3 * mean_error, rms, rms) == pytest.approx(0.88, abs=0.01)
    # And it is too narrow where it matters when the error is larger up and
    # down than across, as it usually is.
    rms_x, rms_y = 60.0, 110.0
    side = 3 * np.mean(np.hypot(*rng.normal(0, (rms_x, rms_y), (200_000, 2)).T))
    assert share_inside(rng, side, side, rms_x, rms_y) < 0.90


def test_expected_coverage_says_what_a_capped_box_still_delivers():
    rng = np.random.default_rng(3)
    rms_x, rms_y = 150.0, 190.0  # about 5 degrees: the box wants to be 671 x 850
    w, h = box_dims(rms_x, rms_y, 0.95, 160, 540, 540)
    assert (w, h) == (540, 540)
    covered = expected_coverage(w, h, rms_x, rms_y)
    assert covered == pytest.approx(share_inside(rng, w, h, rms_x, rms_y), abs=0.004)
    assert 0.75 < covered < 0.80
    # A box held at its minimum covers more than was asked for.
    assert expected_coverage(*box_dims(20.0, 25.0, 0.95, 160, 540, 540), 20.0, 25.0) > 0.99


def test_widen_scales_the_box_up_to_its_cap():
    assert widen((200, 300), 1.5, 540, 540) == (300, 450)
    assert widen((200, 400), 1.5, 540, 540) == (300, 540)  # within the cap
    assert widen((540, 540), 1.5, 540, 540) == (540, 540)
    assert widen((200, 300), 1.0, 540, 540) == (200, 300)
    assert widen((600, 300), 1.5, 540, 540) == (600, 450)  # a side already past the cap is left alone


def test_box_around_takes_width_and_height_and_stays_on_screen():
    assert box_around((10, 10), (300, 300), 1440, 900) == Rect(0, 0, 300, 300)
    assert box_around((1435, 895), (300, 300), 1440, 900) == Rect(1140, 600, 300, 300)
    assert box_around((720, 450), (2000, 2000), 1440, 900) == Rect(0, 0, 1440, 900)
    assert box_around((720, 450), (200, 360), 1440, 900) == Rect(620, 270, 200, 360)
    assert box_around((50, 880), (200, 360), 1440, 900) == Rect(0, 540, 200, 360)


def test_crop_maps_logical_to_physical_pixels():
    frame = np.zeros((1800, 2880, 3), dtype=np.uint8)
    frame[200:400, 100:300] = 255
    out = crop(frame, Rect(50, 100, 100, 100), scale=2.0)
    assert out.shape == (200, 200, 3) and out.min() == 255


def test_save_and_latest_roundtrip():
    record = save_selection(b"\x89PNG fake", {"kind": "region", "rect": [1, 2, 3, 4]})
    latest = latest_selection()
    assert latest["id"] == record["id"] and latest["rect"] == [1, 2, 3, 4]
    assert Path(latest["image"]).read_bytes() == b"\x89PNG fake"
    assert json.loads(config.latest_path().read_text())["kind"] == "region"


def test_old_selections_are_pruned():
    for i in range(KEEP_SELECTIONS + 5):
        save_selection(b"x", {"i": i})
    assert len(list(config.selections_dir().glob("*.json"))) == KEEP_SELECTIONS
    assert len(list(config.selections_dir().glob("*.png"))) == KEEP_SELECTIONS
    assert latest_selection()["i"] == KEEP_SELECTIONS + 4


# ---- a selection that is written again, and one that became a control ---------------------


def test_a_saved_selection_can_be_written_again_with_more_in_it():
    from gazebox.selection import rewrite_selection

    first = save_selection(b"one", {"kind": "region", "rect": [1, 2, 3, 4]})
    second = save_selection(b"two", {"kind": "region"})
    files = sorted(p.name for p in config.selections_dir().iterdir())

    first["window_title"] = "Invoice"
    rewrite_selection(first, latest=False)  # an earlier selection: latest.json is left where it points
    assert store.load_selection(first["id"]) == first and latest_selection() == second

    second["text_lines"] = ["退款金额"]
    rewrite_selection(second)
    assert store.load_selection(second["id"]) == second and latest_selection() == second
    assert "退款金额" in config.latest_path().read_text(encoding="utf-8")  # written as text, not as escapes
    # Nothing new in the folder, no half-written file left behind, and nothing pruned.
    assert sorted(p.name for p in config.selections_dir().iterdir()) == files
    assert sorted(p.name for p in config.home().iterdir()) == ["latest.json", "selections"]


def test_writing_a_selection_again_prunes_nothing():
    """A context image is written first and the record that points at it second; nothing may tidy it away between."""
    from gazebox.context_image import SUFFIX
    from gazebox.selection import rewrite_selection

    record = save_selection(b"one", {"kind": "region"})
    picture = config.selections_dir() / f"20270101-000000-000000{SUFFIX}"
    picture.write_bytes(b"jpeg")
    rewrite_selection({**record, "note": "no pointer to the picture yet"})
    assert picture.exists()
    rewrite_selection({**record, "context_image": str(picture)})
    save_selection(b"two", {"kind": "region"})  # this one prunes, and the picture is pointed at by now
    assert picture.exists()


def test_the_crop_of_a_control_gets_a_file_of_its_own_and_goes_with_its_selection():
    from gazebox.selection import ELEMENT_SUFFIX, save_element_crop

    record = save_selection(b"the box", {"kind": "region"})
    path = save_element_crop(record, b"the control")
    assert path == str(config.selections_dir() / f"{record['id']}{ELEMENT_SUFFIX}")
    assert Path(path).read_bytes() == b"the control" and Path(record["image"]).read_bytes() == b"the box"
    assert store.inside_store(path) and path.endswith(".png")  # a path the MCP server will open
    for i in range(KEEP_SELECTIONS):
        save_selection(b"x", {"i": i})
    assert not Path(path).exists() and not Path(record["image"]).exists()
    assert len(list(config.selections_dir().iterdir())) == 2 * KEEP_SELECTIONS


def test_a_control_frame_becomes_whole_pixels_on_the_screen():
    from gazebox.selection import element_rect

    assert element_rect([200.0, 300.0, 120.0, 32.0], 1440, 900) == Rect(200, 300, 120, 32)
    assert element_rect([200.4, 300.6, 120.2, 31.5], 1440, 900) == Rect(200, 300, 121, 33)  # outwards
    assert element_rect([-30, 880, 100, 50], 1440, 900) == Rect(0, 880, 70, 20)  # cut at the screen's edge
    assert element_rect([1400, 10, 100, 20], 1440, 900) == Rect(1400, 10, 40, 20)
    for off_screen in ([1440, 10, 50, 20], [-60, 10, 50, 20], [10, 900, 50, 20], [10, -40, 50, 20]):
        assert element_rect(off_screen, 1440, 900) is None
    for not_a_frame in (None, [], [1, 2, 3], "frame", [1, 2, "wide", 4], [1, 2, 0, 10], [1, 2, 10, -3],
                        [float("nan"), 2, 10, 10], [1, 2, float("inf"), 10]):  # fmt: skip
        assert element_rect(not_a_frame, 1440, 900) is None


def test_the_marker_around_a_control_stands_just_outside_it_and_is_never_too_small():
    from gazebox import marker
    from gazebox.selection import MARKER_MIN_REACHES, marker_rect

    # The frame's line reaches 6 px to either side on this screen, so that is how far out the frame stands.
    assert marker.reach_px(1440, 900) == 6 and MARKER_MIN_REACHES == 4
    assert marker_rect(Rect(200, 300, 120, 32), 1440, 900) == Rect(194, 294, 132, 44)
    # A checkbox, an icon: padded to a frame that can be seen, around the same centre.
    assert marker_rect(Rect(500, 400, 14, 14), 1440, 900) == Rect(494, 394, 26, 26)
    assert marker_rect(Rect(500, 400, 6, 6), 1440, 900) == Rect(491, 391, 24, 24)
    assert marker_rect(Rect(500, 400, 6, 60), 1440, 900) == Rect(491, 394, 24, 72)
    # At the edge of the screen it stays on the screen.
    assert marker_rect(Rect(0, 0, 10, 10), 1440, 900) == Rect(0, 0, 24, 24)
    assert marker_rect(Rect(1380, 880, 60, 20), 1440, 900) == Rect(1368, 868, 72, 32)
