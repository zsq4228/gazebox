import numpy as np
import pytest

import gaze_sim
from conftest import SCREEN, synthetic_features
from gazebox import __version__, config
from gazebox.calibration import (
    CALIBRATION_POINTS,
    COLLECT_S,
    MIN_FIT_POINTS,
    SETTLE_S,
    CalibrationError,
    CalibrationRecorder,
    CalibrationReport,
    CalibrationSession,
    RecenterSession,
    RecordingError,
    clean_samples,
    fit_dots,
    leave_one_dot_out,
    load_recording,
    px_to_cm_and_deg,
    recenter_look,
    recenter_offset,
    recording_text,
    refit,
    report_text,
)
from gazebox.features import HEAD_FEATURES
from gazebox.posture import PostureMonitor

N_DOTS = len(CALIBRATION_POINTS)
SLOT_S = SETTLE_S + COLLECT_S
T0 = 100.0


def run_session(face_visible=lambda t: True, noise=0.003, seed=0, eyes=None):
    """A whole session at 30 fps with the made-up feature map.

    `eyes(slot, t, target)` says where the eyes are while a dot is being
    collected; by default they are on the dot.
    """
    rng = np.random.default_rng(seed)
    s = CalibrationSession(*SCREEN)
    t = T0
    s.start(t)
    while not s.done:
        target = s.current_target()
        phase, _ = s.phase(t)
        if face_visible(t):
            # during "settle" the eyes are still travelling: feed garbage that must be ignored
            gx, gy = (0.0, 0.0) if phase == "settle" else (eyes(s.index, t, target) if eyes else target)
            s.feed(t, synthetic_features(gx, gy, rng, noise))
        t += 1 / 30
        s.tick(t)
    return s


def in_slot(t, *slots):
    return int((t - T0) // SLOT_S) in slots


def test_full_session_fits_every_dot_and_reports_the_error():
    s = run_session()
    model, report = s.finish()
    assert N_DOTS == 17
    assert report.dots_used == 17 and report.dots_total == 17 and report.dots_repeated == 0
    assert 500 <= report.samples <= sum(len(frames) for frames in s.samples) == 510
    assert report.error_px < 40
    assert model.error_px == report.error_px
    assert report.jitter_px > 0 and model.jitter_px == report.jitter_px
    # The error on each axis is what the box is sized from.
    assert 0 < report.rms_x_px < 40 and 0 < report.rms_y_px < 40
    assert (model.rms_x_px, model.rms_y_px) == (report.rms_x_px, report.rms_y_px)
    assert model.axis_rms() == (report.rms_x_px, report.rms_y_px)

    # The figures are the leave-one-dot-out results over the cleaned frames:
    # the mean distance, the RMS on each axis, and the median scatter.
    residuals, scatter = leave_one_dot_out([(p, clean_samples(f)) for p, f in zip(s.points, s.samples)], SCREEN)
    assert report.error_px == pytest.approx(np.mean(np.hypot(*residuals.T)))
    assert report.rms_x_px == pytest.approx(np.sqrt(np.mean(residuals[:, 0] ** 2)))
    assert report.rms_y_px == pytest.approx(np.sqrt(np.mean(residuals[:, 1] ** 2)))
    assert report.jitter_px == pytest.approx(np.median(scatter))
    assert report.error_px < np.hypot(report.rms_x_px, report.rms_y_px)  # a mean is below the RMS


def test_the_error_is_reported_for_each_axis():
    # Every look lands about 25 px to the side of its dot and 80 px above or below it.
    rng = np.random.default_rng(8)
    landing = {}

    def eyes(slot, t, target):
        if slot not in landing:
            landing[slot] = (target[0] + rng.normal(0, 25), target[1] + rng.normal(0, 80))
        return landing[slot]

    _, report = run_session(eyes=eyes).finish()
    assert 15 < report.rms_x_px < 50 and 60 < report.rms_y_px < 130
    assert report.rms_y_px > 1.5 * report.rms_x_px


def test_the_model_remembers_where_the_head_was():
    model, _ = run_session().finish()
    np.testing.assert_allclose(model.head_mean, (0.5, 0.45, 0.0, 0.6), atol=0.001)
    np.testing.assert_allclose(model.head_reference(), model.head_mean)
    assert model.head_std.shape == (4,) and np.all(model.head_std < 0.001)  # the head did not move between dots


def test_the_spread_of_the_head_is_how_far_it_moved_between_dots_not_the_frame_noise():
    rng = np.random.default_rng(9)
    dots = []
    for i, (fx, fy) in enumerate(CALIBRATION_POINTS):
        x, y = fx * SCREEN[0], fy * SCREEN[1]
        # The head sits a little further right on every other dot, and every
        # frame carries a good deal of landmark noise on top. Those dots also
        # lost most of their frames to blinks.
        shifted = i % 2 == 1
        head = np.array([0.5 + (0.02 if shifted else 0.0), 0.45, 0.0, 0.6])
        frames = [synthetic_features(x, y, head=tuple(head + rng.normal(0, 0.01, 4))) for _ in range(10 if shifted else 30)]
        dots.append(((x, y), np.array(frames)))
    model = fit_dots(dots, SCREEN)
    # Eight dots of seventeen, however many frames each of them kept.
    assert model.head_mean[0] == pytest.approx(0.5 + 0.02 * 8 / 17, abs=0.003)
    assert model.head_std[0] == pytest.approx(0.01, abs=0.003)  # half of the 0.02 it moved by
    assert np.all(model.head_std[1:] < 0.005)  # it did not move on the other three, whatever the noise


def test_session_fails_cleanly_without_a_face():
    s = run_session(face_visible=lambda t: False)
    with pytest.raises(CalibrationError, match="only 0 of 17 dots"):
        s.finish()
    # No dot is shown again: the camera has not seen a face at all, and another
    # half minute of dots would end the same way.
    assert s.repeated == 0 and len(s.slots) == N_DOTS


def test_settle_phase_samples_are_ignored():
    s = CalibrationSession(*SCREEN, settle=1.0, collect=1.0)
    s.start(0.0)
    s.feed(0.5, np.zeros(8))  # settling on dot 0
    s.feed(1.5, np.ones(8))  # collecting on dot 0
    s.feed(2.2, np.ones(8))  # settling on dot 1
    assert len(s.samples[0]) == 1 and len(s.samples[1]) == 0


# ---- every dot is fitted, and every dot is a test -------------------------------


def dots_with_noise(rng, noise=0.003, per_dot=25):
    dots = []
    for fx, fy in CALIBRATION_POINTS:
        x, y = fx * SCREEN[0], fy * SCREEN[1]
        dots.append(((x, y), np.array([synthetic_features(x, y, rng, noise) for _ in range(per_dot)])))
    return dots


def test_the_error_of_a_dot_comes_from_a_model_that_never_saw_it():
    rng = np.random.default_rng(4)
    dots = dots_with_noise(rng)
    # The user looked 250 px to the right of dot 12 instead of at it.
    (x, y), _ = dots[12]
    dots[12] = ((x, y), np.array([synthetic_features(x + 250, y, rng, 0.003) for _ in range(25)]))

    residuals, scatter = leave_one_dot_out(dots, SCREEN)
    assert residuals.shape == (N_DOTS, 2) and scatter.shape == (N_DOTS,)
    assert residuals[12][0] == pytest.approx(250, abs=25)  # seen in full by a model fitted without it
    # A model that was fitted on that dot too has bent towards it and hides part of the error.
    fitted_on_all = fit_dots(dots, SCREEN)
    in_sample = np.median(fitted_on_all.predict(dots[12][1]), axis=0)[0] - x
    assert in_sample < residuals[12][0] - 20
    assert np.all(scatter > 0)


def test_the_error_of_a_dot_is_measured_from_the_median_of_its_frames():
    rng = np.random.default_rng(6)
    dots = dots_with_noise(rng)
    # On the middle dot the eyes were on it for 25 frames and 400 px to the
    # right for another ten. Where they rested is the median; the mean of
    # those predictions is a place between the two that nobody looked at.
    (x, y), frames = dots[4]
    stray = np.array([synthetic_features(x + 400, y, rng, 0.003) for _ in range(10)])
    dots[4] = ((x, y), np.vstack([frames, stray]))
    residuals, _ = leave_one_dot_out(dots, SCREEN)
    assert abs(residuals[4][0]) < 30  # the mean would say about 115 px


def test_leave_one_dot_out_is_a_steadier_error_than_four_held_out_dots():
    # Each look lands about 60 px off its dot. That is the error a calibration
    # has to measure, and how well it measures it decides the box size.
    loo, four = [], []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        dots = []
        for fx, fy in CALIBRATION_POINTS:
            x, y = fx * SCREEN[0], fy * SCREEN[1]
            lx, ly = x + rng.normal(0, 60), y + rng.normal(0, 60)
            dots.append(((x, y), np.array([synthetic_features(lx, ly, rng, 0.003) for _ in range(12)])))
        residuals, _ = leave_one_dot_out(dots, SCREEN)
        loo.append(np.mean(np.hypot(*residuals.T)))
        held_out = fit_dots(dots[:13], SCREEN)
        four.append(np.mean([np.hypot(*(np.median(held_out.predict(f), axis=0) - p)) for p, f in dots[13:]]))
    spread_loo = np.std(loo) / np.mean(loo)
    spread_four = np.std(four) / np.mean(four)
    assert spread_four > 0.2  # a quarter up or down from one calibration to the next
    assert spread_loo < 0.6 * spread_four


# ---- frames that do not belong to their dot ------------------------------------


def test_clean_samples_drops_frames_far_from_the_median_of_their_dot():
    rng = np.random.default_rng(5)
    good = [synthetic_features(700, 400, rng, 0.003) for _ in range(26)]
    glance = [synthetic_features(1200, 700, rng, 0.003) for _ in range(4)]
    kept = clean_samples(good[:13] + glance + good[13:])
    assert 24 <= len(kept) <= 26
    assert np.abs(kept[:, 0] - np.median(kept[:, 0])).max() < 0.02  # none of the glance is left

    # Off to the side only, or up only: either is enough.
    for elsewhere in ((1200, 400), (700, 800)):
        kept = clean_samples(good + [synthetic_features(*elsewhere, rng, 0.003) for _ in range(4)])
        assert 24 <= len(kept) <= 26

    still = [synthetic_features(700, 400) for _ in range(10)]
    assert len(clean_samples(still)) == 10  # identical frames: no spread, and nothing to drop
    assert len(clean_samples(still + [synthetic_features(710, 404)])) == 11  # this close always stays
    assert clean_samples([]).shape == (0, 8)
    assert len(clean_samples(good[:2])) == 2  # too few to say which one is the odd one out


def test_a_glance_away_during_a_dot_does_not_bend_the_fit():
    def eyes(slot, t, target):
        # On every third dot the eyes leave for the bottom corner for a fifth of a second.
        away = slot % 3 == 0 and 0.3 <= (t - T0) % SLOT_S - SETTLE_S < 0.5
        return (1350.0, 850.0) if away else target

    s = run_session(eyes=eyes)
    _, report = s.finish()
    frames = sum(len(f) for f in s.samples)
    assert 30 <= frames - report.samples <= 45  # six dots, six frames each, and the odd outlier
    assert report.dots_used == 17 and report.dots_repeated == 0
    assert report.error_px < 40

    # The same frames fitted as they came are worse on the dots that had the glance.
    raw = [(p, np.array(f)) for p, f in zip(s.points, s.samples)]
    raw_residuals, _ = leave_one_dot_out(raw, SCREEN)
    assert np.mean(np.hypot(*raw_residuals.T)) > 1.5 * report.error_px


# ---- a dot that got too few frames is shown once more ----------------------------


def test_a_dot_with_too_few_frames_is_shown_once_more_at_the_end():
    s = run_session(face_visible=lambda t: not in_slot(t, 5))  # a long blink, or a look at the keyboard
    assert s.repeated == 1 and s.slots == list(range(N_DOTS)) + [5]
    assert len(s.samples[5]) == 30
    _, report = s.finish()
    assert report.dots_used == 17 and report.dots_repeated == 1
    assert report.error_px < 40


def test_the_repeated_dot_is_the_one_on_screen():
    s = CalibrationSession(*SCREEN)
    s.start(0.0)
    rng = np.random.default_rng(0)
    t = 0.0
    while t < N_DOTS * SLOT_S:
        if s.phase(t)[0] == "collect" and s.index != 3:
            s.feed(t, synthetic_features(*s.current_target(), rng, 0.003))
        t += 1 / 30
        s.tick(t)
    assert not s.done and s.index == N_DOTS
    assert s.current_target() == s.points[3]
    assert s.phase(N_DOTS * SLOT_S + 0.4) == ("settle", pytest.approx(0.5))
    s.tick((N_DOTS + 1) * SLOT_S + 0.01)
    assert s.done and s.current_target() is None


def test_both_showings_of_a_dot_are_used_together():
    def visible(t):
        # Dot 5 gets only its first few frames; its second showing is complete.
        return not (in_slot(t, 5) and (t - T0) % SLOT_S > SETTLE_S + 0.12)

    s = run_session(face_visible=visible)
    assert s.slots[-1] == 5 and s.repeated == 1
    assert 33 <= len(s.samples[5]) <= 34  # three or four frames, and then thirty
    _, report = s.finish()
    assert report.dots_used == 17


def test_a_dot_that_fails_twice_is_left_out_and_not_shown_a_third_time():
    s = run_session(face_visible=lambda t: not in_slot(t, 5, N_DOTS))
    assert s.slots == list(range(N_DOTS)) + [5]
    _, report = s.finish()
    assert report.dots_used == 16 and report.dots_total == 17 and report.dots_repeated == 1
    assert report.error_px < 40


def test_calibration_fails_only_when_too_few_dots_are_usable_after_the_repeats():
    assert MIN_FIT_POINTS == 9
    first_eight = tuple(range(8))
    # Eight good dots, nine shown again, and the face is back for those: all 17 are used.
    s = run_session(face_visible=lambda t: in_slot(t, *first_eight) or not in_slot(t, *range(N_DOTS)))
    assert s.repeated == 9
    assert s.finish()[1].dots_used == 17

    # The face stays away: eight dots are not enough.
    s = run_session(face_visible=lambda t: in_slot(t, *first_eight))
    assert s.repeated == 9
    with pytest.raises(CalibrationError, match="only 8 of 17 dots"):
        s.finish()

    # One of the nine comes back on its second showing: nine dots do.
    s = run_session(face_visible=lambda t: in_slot(t, *first_eight, N_DOTS + 2))
    assert s.finish()[1].dots_used == 9


def test_the_result_says_how_many_dots_were_used_and_how_many_were_repeated():
    report = CalibrationReport(
        error_px=96.4, rms_x_px=68.2, rms_y_px=91.7, jitter_px=31.0, samples=478, dots_used=17, dots_total=17, dots_repeated=2
    )
    text = report_text(report, mm_per_px=0.2)
    assert "Accuracy: 96 px  (~1.9 cm, ~1.8° at 60 cm)" in text
    assert "Typical error across: 68 px, up and down: 92 px" in text
    assert "17 of 17 dots used, 2 shown twice, 478 samples" in text
    assert "too few samples" not in text

    report.dots_used, report.dots_repeated = 15, 2
    text = report_text(report, mm_per_px=0.2)
    assert "15 of 17 dots used, 2 shown twice" in text
    assert "2 dots gave too few samples" in text and "calibrate again" in text

    report.dots_used, report.dots_repeated = 17, 0
    assert "17 of 17 dots used, 478 samples" in report_text(report, mm_per_px=0.2)


def test_unit_conversion():
    cm, deg = px_to_cm_and_deg(100, mm_per_px=0.2)
    assert cm == pytest.approx(2.0)
    assert deg == pytest.approx(1.909, abs=0.01)


# ---- re-centre from one dot --------------------------------------------------------

CENTRE = (SCREEN[0] / 2, SCREEN[1] / 2)


@pytest.fixture(scope="module")
def model():
    m, _ = run_session().finish()
    m.error_px, m.jitter_px = 80.0, 20.0  # a typical webcam calibration
    return m


def looking_at(x, y, n=30, seed=0, noise=0.003):
    rng = np.random.default_rng(seed)
    return [synthetic_features(x, y, rng, noise) for _ in range(n)]


def test_recenter_offset_is_the_target_minus_where_the_model_says_the_eyes_are(model):
    # The user looks at the dot, and the model puts the gaze 200 px to the
    # right of it and 150 px above.
    offset = recenter_offset(looking_at(CENTRE[0] + 200, CENTRE[1] - 150), CENTRE, model)
    # 250 px in all. The 40 px put down to the model's own error at one dot
    # (half its mean error) are taken off: 1 - (40 / 250)^2 of the offset is kept.
    keep = 1 - (40 / 250) ** 2
    assert offset == pytest.approx((-200 * keep, 150 * keep), abs=8)
    assert all(isinstance(v, float) for v in offset)

    # Applied to the predictions, it puts them back on the dot, to within that error.
    x, y = model.predict_point(synthetic_features(CENTRE[0] + 200, CENTRE[1] - 150), offset)
    assert np.hypot(x - CENTRE[0], y - CENTRE[1]) < 25


def test_an_offset_the_calibration_error_explains_is_not_applied(model):
    # Nothing has moved. What one dot measures here is the error the model has
    # at any dot, and adding that to every prediction would only do harm.
    # Offsets up to half the calibration error (40 px) are put down to it.
    assert recenter_offset(looking_at(*CENTRE), CENTRE, model) == (0.0, 0.0)
    assert recenter_offset(looking_at(CENTRE[0] + 30, CENTRE[1] + 20), CENTRE, model) == (0.0, 0.0)
    # A little over that, a little is applied; well over it, nearly all.
    small = recenter_offset(looking_at(CENTRE[0] + 50, CENTRE[1]), CENTRE, model)
    assert -30 < small[0] < -5
    large = recenter_offset(looking_at(CENTRE[0] + 230, CENTRE[1]), CENTRE, model)
    assert large[0] == pytest.approx(-230 * (1 - (40 / 230) ** 2), abs=8)


def test_recenter_offset_refuses_when_the_eyes_were_not_resting_on_the_dot(model):
    # Reading something: the eyes hop along a line.
    reading = []
    for i, x in enumerate((500, 580, 660, 740, 820)):
        reading += looking_at(x, 430, n=6, seed=i)
    assert recenter_offset(reading, CENTRE, model) is None
    # Looking back and forth between two places.
    there_and_back = looking_at(600, 400, n=15) + looking_at(900, 500, n=15, seed=1)
    assert recenter_offset(there_and_back, CENTRE, model) is None
    # A single glance away during a steady look is not that.
    steady = looking_at(CENTRE[0] + 200, CENTRE[1], n=26) + looking_at(200, 200, n=4, seed=1)
    assert recenter_offset(steady, CENTRE, model) is not None


def test_recenter_offset_refuses_an_offset_that_posture_cannot_explain(model):
    assert 3 * model.error_px == 240 and 0.3 * min(model.screen) == 270
    assert recenter_offset(looking_at(CENTRE[0] + 250, CENTRE[1]), CENTRE, model) is not None
    assert recenter_offset(looking_at(CENTRE[0] + 300, CENTRE[1]), CENTRE, model) is None  # time to recalibrate
    assert recenter_offset(looking_at(CENTRE[0] - 220, CENTRE[1] + 220), CENTRE, model) is None


def test_recenter_reaches_as_far_for_an_accurate_calibration_and_further_for_a_coarse_one(model):
    samples = looking_at(CENTRE[0] + 250, CENTRE[1])
    model.error_px, model.jitter_px = 30.0, 12.0
    try:
        # Sitting differently moves the estimate by the same 200 px or so
        # whatever the calibration error is. Three times a small error would
        # refuse exactly the re-centre that is needed.
        offset = recenter_offset(samples, CENTRE, model)
        assert offset is not None and offset[0] == pytest.approx(-250, abs=12)
        model.error_px, model.jitter_px = 140.0, 40.0
        assert recenter_offset(looking_at(CENTRE[0] + 400, CENTRE[1]), CENTRE, model) is not None  # within 3 x 140
        assert recenter_offset(looking_at(CENTRE[0] + 440, CENTRE[1]), CENTRE, model) is None
    finally:
        model.error_px, model.jitter_px = 80.0, 20.0


def test_recenter_offset_needs_a_few_frames(model):
    assert recenter_offset([], CENTRE, model) is None
    assert recenter_offset(looking_at(CENTRE[0] + 200, CENTRE[1], n=5), CENTRE, model) is None
    assert recenter_offset(looking_at(CENTRE[0] + 200, CENTRE[1], n=6), CENTRE, model) is not None


def test_recenter_offset_works_with_a_calibration_file_that_has_no_jitter_figure(model):
    model.jitter_px = None
    try:
        assert recenter_offset(looking_at(CENTRE[0] + 200, CENTRE[1]), CENTRE, model) is not None
        there_and_back = looking_at(600, 400, n=15) + looking_at(900, 500, n=15, seed=1)
        assert recenter_offset(there_and_back, CENTRE, model) is None  # judged against the error instead
    finally:
        model.jitter_px = 20.0


# ---- a look that would change a lot needs a reason ------------------------------


def test_a_gaze_resting_away_from_the_dot_is_not_taken_for_an_offset_while_the_head_is_where_it_was(model):
    # Nothing has changed since calibration, and the eyes rest 200 px below the
    # dot: on something the user is reading, say. To the model that looks the
    # same as eyes on the dot after a change of posture, so the head decides.
    resting = looking_at(CENTRE[0], CENTRE[1] + 200)
    look = recenter_look(resting, CENTRE, model, head_moved=False)
    assert look.offset is None and look.unsure
    assert look.measured == pytest.approx((0, -200), abs=8)  # kept, for a second look to be compared with

    moved = recenter_look(resting, CENTRE, model, head_moved=True)
    assert moved.offset == pytest.approx((0, -200 * (1 - (40 / 200) ** 2)), abs=8) and not moved.unsure
    assert moved.measured == pytest.approx((0, -200), abs=8)
    # recenter_offset knows nothing about the head and goes by the frames alone.
    assert recenter_offset(resting, CENTRE, model) == moved.offset


def test_what_the_calibration_error_can_explain_is_taken_from_one_look_whatever_the_head_did(model):
    assert 1.5 * model.error_px == 120
    near = recenter_look(looking_at(CENTRE[0] + 105, CENTRE[1]), CENTRE, model, head_moved=False)
    assert near.offset is not None and not near.unsure and -105 < near.offset[0] < -80
    far = recenter_look(looking_at(CENTRE[0] + 135, CENTRE[1]), CENTRE, model, head_moved=False)
    assert far.offset is None and far.unsure


def test_the_change_is_counted_from_the_offset_in_use(model):
    # A re-centre an hour ago found the estimate 190 px to the right. The same
    # again is no change at all, and the head need not have moved for it.
    samples = looking_at(CENTRE[0] + 200, CENTRE[1])
    again = recenter_look(samples, CENTRE, model, current=(-190.0, 0.0), head_moved=False)
    assert again.offset == pytest.approx((-200 * (1 - (40 / 200) ** 2), 0), abs=8)
    # With that offset in use, eyes that the model puts on the dot are 190 px from where they should be.
    back = recenter_look(looking_at(*CENTRE), CENTRE, model, current=(-190.0, 0.0), head_moved=False)
    assert back.offset is None and back.unsure
    assert recenter_look(looking_at(*CENTRE), CENTRE, model, current=(-190.0, 0.0), head_moved=True).offset == (0.0, 0.0)


def test_a_second_look_that_agrees_with_the_first_is_believed(model):
    first = recenter_look(looking_at(CENTRE[0] + 200, CENTRE[1] - 20), CENTRE, model, head_moved=False)
    assert first.unsure
    second = recenter_look(
        looking_at(CENTRE[0] + 180, CENTRE[1] + 20, seed=1), CENTRE, model, head_moved=False, earlier=first.measured
    )
    assert not second.unsure
    # Two looks are a better measure than one: the offset is taken from their mean.
    assert second.measured == pytest.approx((-190, 0), abs=8)
    assert second.offset == pytest.approx((-190 * (1 - (40 / 190) ** 2), 0), abs=8)

    # A second look somewhere else says only that the eyes were not on the dot both times.
    other = recenter_look(
        looking_at(CENTRE[0] - 150, CENTRE[1] + 150, seed=1), CENTRE, model, head_moved=False, earlier=first.measured
    )
    assert other.offset is None and other.unsure
    assert other.measured == pytest.approx((150, -150), abs=8)  # and this is the one a third look is compared with


def test_an_accurate_calibration_takes_little_on_trust_and_still_reaches_a_change_of_posture(model):
    model.error_px, model.jitter_px = 40.0, 12.0
    try:
        # Sitting differently moves the estimate by 200 px or so however good
        # the calibration is, so the reach stays at 0.3 of the screen (270 px).
        # What is taken from one look with the head where it was is 1.5 x 40 px.
        assert recenter_look(looking_at(CENTRE[0] + 250, CENTRE[1]), CENTRE, model, head_moved=True).offset is not None
        assert recenter_look(looking_at(CENTRE[0] + 250, CENTRE[1]), CENTRE, model, head_moved=False).unsure
        assert recenter_look(looking_at(CENTRE[0] + 75, CENTRE[1]), CENTRE, model, head_moved=False).unsure
        assert recenter_look(looking_at(CENTRE[0] + 50, CENTRE[1]), CENTRE, model, head_moved=False).offset is not None
    finally:
        model.error_px, model.jitter_px = 80.0, 20.0


def test_frames_that_cannot_be_used_are_refused_outright_not_asked_about(model):
    too_far = recenter_look(looking_at(CENTRE[0] + 300, CENTRE[1]), CENTRE, model, head_moved=False)
    assert too_far.offset is None and not too_far.unsure  # a second look would not make this calibration fit
    there_and_back = looking_at(600, 400, n=15) + looking_at(900, 500, n=15, seed=1)
    wandering = recenter_look(there_and_back, CENTRE, model, head_moved=False)
    assert wandering.offset is None and wandering.measured is None and not wandering.unsure
    few = recenter_look(looking_at(CENTRE[0] + 200, CENTRE[1], n=5), CENTRE, model, head_moved=False)
    assert few.offset is None and few.measured is None and not few.unsure
    # Agreeing with an earlier look does not make a look that is out of reach usable either.
    earlier = (-300.0, 0.0)
    assert recenter_look(looking_at(CENTRE[0] + 300, CENTRE[1]), CENTRE, model, head_moved=False, earlier=earlier).offset is None


def test_without_an_error_figure_there_is_nothing_to_call_a_large_change(model):
    model.error_px, model.jitter_px = None, None
    try:
        look = recenter_look(looking_at(CENTRE[0] + 200, CENTRE[1]), CENTRE, model, head_moved=False)
        assert look.offset == pytest.approx((-200, 0), abs=8) and not look.unsure
    finally:
        model.error_px, model.jitter_px = 80.0, 20.0


def test_recenter_session_lets_the_eyes_settle_and_then_collects_for_a_second():
    s = RecenterSession(CENTRE, now=10.0)
    assert not s.done(10.0) and s.progress(10.0) == 0.0
    s.feed(9.98, np.zeros(8))  # a frame from before the dot was up starts nothing
    assert s.start_t is None
    t = 10.02
    while t < 12.5:
        s.feed(t, np.full(8, t))
        t += 1 / 30
    assert s.start_t == 10.02
    times = [f[0] for f in s.samples]
    assert min(times) >= 10.02 + SETTLE_S and max(times) <= 10.02 + SETTLE_S + COLLECT_S
    assert 29 <= len(times) <= 31
    assert not s.done(11.8) and s.done(11.83)
    assert s.progress(10.92) == pytest.approx(0.5)


def test_recenter_session_waits_for_the_camera_and_gives_up_when_none_comes():
    s = RecenterSession(CENTRE, now=10.0, wait=8.0)
    assert not s.done(14.0) and s.progress(14.0) == 0.0  # the camera is still starting
    s.feed(14.5, np.zeros(8))
    assert not s.done(16.2) and s.done(16.31)  # the clock ran from the first frame
    assert len(s.samples) == 0  # that frame was the eyes on their way

    nothing = RecenterSession(CENTRE, now=10.0, wait=8.0)
    assert not nothing.done(17.9) and nothing.done(18.0)
    assert nothing.samples == [] and nothing.start_t is None


# ---- the same, with a head that really moves ---------------------------------------


@pytest.fixture(scope="module")
def sim_models():
    return [gaze_sim.calibrate(np.random.default_rng(seed)).finish()[0] for seed in range(4)]


def recentered_error(model, pose, seed):
    """Grid error in `pose` before and after a re-centre there, on the same looks."""
    before = gaze_sim.grid_error(model, pose, np.random.default_rng(seed))
    looks = gaze_sim.fixation(gaze_sim.CENTRE, pose, np.random.default_rng(1000 + seed))
    offset = recenter_offset(looks, gaze_sim.CENTRE, model)
    assert offset is not None
    return before, gaze_sim.grid_error(model, pose, np.random.default_rng(seed), offset=offset)


@pytest.mark.parametrize("pose", [gaze_sim.COMBINED, gaze_sim.YAW_6DEG], ids=["sat down differently", "head turned"])
def test_one_dot_undoes_most_of_a_change_of_posture(sim_models, pose):
    before, after = np.mean([recentered_error(m, pose, seed) for seed, m in enumerate(sim_models)], axis=0)
    same = np.mean([gaze_sim.grid_error(m, gaze_sim.SAME, np.random.default_rng(seed)) for seed, m in enumerate(sim_models)])
    assert before > 1.8 * same  # sitting differently about doubles the error
    assert after < 0.65 * before
    assert after < 1.45 * same  # and one dot brings it most of the way back


def test_a_recenter_in_the_same_posture_costs_next_to_nothing(sim_models):
    before, after = np.mean(
        [recentered_error(m, gaze_sim.SAME, seed) for seed, m in enumerate(sim_models)], axis=0
    )
    assert after < 1.08 * before
    # Without scaling the offset down, the error one look has anyway is added
    # to every prediction from then on.
    plain = []
    for seed, m in enumerate(sim_models):
        looks = gaze_sim.fixation(gaze_sim.CENTRE, gaze_sim.SAME, np.random.default_rng(1000 + seed))
        raw_offset = np.asarray(gaze_sim.CENTRE) - np.median(m.predict(looks), axis=0)
        plain.append(gaze_sim.grid_error(m, gaze_sim.SAME, np.random.default_rng(seed), offset=raw_offset))
    assert np.mean(plain) > 1.12 * before


def look_with_the_head_checked(model, where, pose, rng, **kw):
    """One look at `where` with the dot at the centre, judged the way the app judges it."""
    frames = gaze_sim.fixation(where, pose, rng)
    monitor = PostureMonitor(model.head_reference(), model.head_std)
    head = np.median(frames[:, HEAD_FEATURES], axis=0)
    return recenter_look(frames, gaze_sim.CENTRE, model, head_moved=monitor.has_shifted(head), **kw)


def test_in_an_unchanged_posture_eyes_resting_elsewhere_are_refused_and_eyes_on_the_dot_are_not(sim_models):
    on_the_dot, elsewhere, by_reach_alone, applied = [], [], 0, []
    for seed, m in enumerate(sim_models):
        rng = np.random.default_rng(2000 + seed)
        for _ in range(24):
            on_the_dot.append(look_with_the_head_checked(m, gaze_sim.CENTRE, gaze_sim.SAME, rng))
            angle = rng.uniform(0, 2 * np.pi)
            for distance in (200, 300):  # reading something this far from the dot
                where = (gaze_sim.CENTRE[0] + distance * np.cos(angle), gaze_sim.CENTRE[1] + distance * np.sin(angle))
                frames = gaze_sim.fixation(where, gaze_sim.SAME, rng)
                head = np.median(frames[:, HEAD_FEATURES], axis=0)
                monitor = PostureMonitor(m.head_reference(), m.head_std)
                look = recenter_look(frames, gaze_sim.CENTRE, m, head_moved=monitor.has_shifted(head))
                if look.offset is not None:
                    applied.append(np.hypot(*look.offset) / m.error_px)
                if distance == 300:
                    elsewhere.append(look)
                    by_reach_alone += recenter_offset(frames, gaze_sim.CENTRE, m) is not None
    assert np.mean([look.offset is not None for look in on_the_dot]) > 0.95
    # Going by steadiness and reach alone, most of the looks 300 px away pass for an offset.
    assert by_reach_alone > 0.6 * len(elsewhere)
    assert np.mean([look.offset is not None for look in elsewhere]) < 0.1
    # A gaze resting nearer the dot can still pass, within what the model's own
    # error at one dot could be. That bounds the harm it does.
    assert applied and max(applied) <= 1.5


def test_after_sitting_down_differently_one_look_is_still_enough(sim_models):
    looks = []
    for seed, m in enumerate(sim_models):
        rng = np.random.default_rng(3000 + seed)
        for pose in (gaze_sim.COMBINED, gaze_sim.YAW_6DEG, gaze_sim.PITCH_5DEG, gaze_sim.HEAD_RIGHT_30MM):
            looks += [look_with_the_head_checked(m, gaze_sim.CENTRE, pose, rng) for _ in range(6)]
    # The head is seen to have moved, so the offset is believed however large it is, up to the reach.
    assert not any(look.unsure for look in looks)
    assert np.mean([look.offset is not None for look in looks]) > 0.9


def test_a_shift_the_head_features_do_not_show_takes_a_second_look(sim_models):
    # Leaning back 10 cm barely moves the four head features and still moves
    # the estimate. Some first looks are then held back, and the second settles it.
    m = sim_models[0]
    pose = gaze_sim.Pose(z=660)
    rng = np.random.default_rng(7)
    firsts = [look_with_the_head_checked(m, gaze_sim.CENTRE, pose, rng) for _ in range(40)]
    held_back = [look for look in firsts if look.unsure]
    assert 2 <= len(held_back) <= 20
    seconds = [look_with_the_head_checked(m, gaze_sim.CENTRE, pose, rng, earlier=look.measured) for look in held_back]
    assert np.mean([look.offset is not None for look in seconds]) >= 0.7


# ---- recordings (gazebox calibrate --record, gazebox eval) ---------------------------

CAMERA = (1280, 720)


def raw_for(t):
    """What the tracker would queue for the frame taken at `t`: landmarks and a head matrix that can be told apart."""
    return (t, np.full((478, 3), t, dtype=np.float32), np.eye(4, dtype=np.float32) * t, CAMERA)


def record_session(raw=raw_for, face_visible=lambda t: True, seed=0):
    """A whole session at 30 fps, fed the way the calibration window feeds it, with a recorder listening.

    The camera is already running for a second before the first dot. Returns
    the session, the recorder and how many frames the camera gave while a dot
    was up.
    """
    rng = np.random.default_rng(seed)
    s = CalibrationSession(*SCREEN)
    r = CalibrationRecorder()
    t, under_a_dot = T0 - 1.0, 0
    while not s.done:
        if not s.started and t >= T0:
            s.start(T0)
        frames = []
        if face_visible(t):
            target = s.current_target() if s.started else None
            on_the_dot = target is not None and s.phase(t)[0] == "collect"
            frames = [(t, synthetic_features(*(target if on_the_dot else (0.0, 0.0)), rng, 0.003))]
            under_a_dot += s.frame_slot(t) is not None
        r.take(s, frames, [raw(t) for t, _ in frames] if raw else [])
        for stamp, f in frames:
            s.feed(stamp, f)
        t += 1 / 30
        s.tick(t)
    return s, r, under_a_dot


def test_a_recording_holds_every_frame_under_a_dot_with_its_dot_and_whether_it_counted():
    s, r, under_a_dot = record_session()
    rec = r.recording(s, screen_mm=(288.0, 180.0))
    n = len(rec.t)
    assert n == under_a_dot == round(N_DOTS * SLOT_S * 30)
    assert rec.t.min() >= T0 and np.all(np.diff(rec.t) > 0)  # nothing from before the first dot
    assert rec.features.shape == (n, 8) and rec.target.shape == (n, 2)
    assert rec.screen == SCREEN and rec.screen_mm == (288.0, 180.0) and rec.image_size == CAMERA
    assert rec.gazebox == __version__ and list(rec.slots) == list(range(N_DOTS))
    # A frame is filed under the dot that was up when it was taken ...
    assert all(tuple(rec.target[i]) == s.points[int((rec.t[i] - T0) // SLOT_S)] for i in range(n))
    # ... and the ones that count are exactly the ones the calibration was fitted on.
    for dot in range(N_DOTS):
        used = rec.features[(rec.dot == dot) & rec.collect]
        assert np.array_equal(used, np.array(s.samples[dot]))
    assert 0.4 < np.mean(~rec.collect) < 0.5  # the frames from while the eyes were travelling are there too
    # What MediaPipe measured is filed with the frame it was measured on.
    assert rec.landmarks.shape == (n, 478, 3) and rec.landmarks.dtype == np.float32
    assert rec.matrix.shape == (n, 4, 4) and rec.matrix.dtype == np.float32
    assert np.allclose(rec.landmarks[:, 0, 0], rec.t) and np.allclose(rec.matrix[:, 3, 3], rec.t)
    assert len(r._pending) == 0  # nothing piles up while the camera runs before the first dot


def test_raw_measurements_are_matched_to_their_frame_even_when_they_arrive_a_turn_early():
    s = CalibrationSession(*SCREEN)
    s.start(T0)
    r = CalibrationRecorder()
    f = synthetic_features(100.0, 100.0)
    r.take(s, [], [raw_for(T0 + 0.9)])  # the tracker had queued these, and not yet the features
    r.take(s, [(T0 + 0.9, f)], [])
    # Measurements whose frame never comes (it gave no features) are not kept.
    r.take(s, [], [raw_for(T0 + 0.93)])
    r.take(s, [(T0 + 0.96, f)], [raw_for(T0 + 0.96), raw_for(T0 + 1.0)])
    assert [row[0] for row in r.rows] == [T0 + 0.9, T0 + 0.96]
    assert [float(row[4][0][0, 0]) for row in r.rows] == pytest.approx([T0 + 0.9, T0 + 0.96])
    assert list(r._pending) == [T0 + 1.0]
    assert [row[3] for row in r.rows] == [True, True] and [row[2] for row in r.rows] == [0, 0]


def test_a_recording_goes_through_a_file_and_fits_to_the_same_error(tmp_path):
    s, r, _ = record_session()
    model, report = s.finish()
    made = r.recording(s, screen_mm=(288.0, 180.0))
    path = made.save(tmp_path / "recordings" / "one.npz")
    assert [p.name for p in path.parent.iterdir()] == ["one.npz"]

    with np.load(path, allow_pickle=False) as z:  # plain arrays: no pickles, and no image among them
        assert set(z.files) == {
            "recording_version", "gazebox", "created", "feature_names", "screen", "screen_mm", "image_size",
            "points", "slots", "t", "features", "target", "dot", "collect", "landmarks", "matrix",
        }  # fmt: skip
        assert z["target"].shape == (len(made.t), 2) and int(z["recording_version"]) == 1

    loaded = load_recording(path)
    for name in ("points", "slots", "t", "features", "dot", "collect", "landmarks", "matrix", "target"):
        assert np.array_equal(getattr(loaded, name), getattr(made, name)), name
    assert (loaded.screen, loaded.screen_mm, loaded.image_size) == (SCREEN, (288.0, 180.0), CAMERA)
    assert loaded.gazebox == __version__ and loaded.created == made.created

    again_model, again = refit(loaded)
    assert again == report  # the same frames through the same fit
    assert np.allclose(again_model.weights, model.weights) and again_model.error_px == model.error_px

    text = recording_text(loaded, again)
    assert f"{len(made.t)} frames, 17 dots, screen 1440 x 900 px" in text
    assert f"Face landmarks: in {len(made.t)} of {len(made.t)} frames." in text and "Head pose: in " in text
    assert f"Fitted again with gazebox {__version__}:" in text
    assert report_text(report, 288.0 / 1440) in text and "each dot tested with a fit that left it out" in text


def test_a_recording_without_what_the_tracker_could_not_give(tmp_path):
    s, r, _ = record_session(raw=None)
    rec = load_recording(r.recording(s).save(tmp_path / "bare.npz"))
    assert rec.landmarks is None and rec.matrix is None and rec.image_size == (0, 0)
    assert refit(rec)[1] == s.finish()[1]
    text = recording_text(rec, refit(rec)[1])
    assert "Face landmarks: none." in text and "Head pose: none." in text

    # MediaPipe gave landmarks on every frame and a head matrix on none but the early ones.
    def no_matrix_later(t):
        stamp, landmarks, matrix, size = raw_for(t)
        return (stamp, landmarks, matrix if t < T0 + 10 else None, size)

    s, r, _ = record_session(raw=no_matrix_later)
    rec = load_recording(r.recording(s).save(tmp_path / "partial.npz"))
    early = rec.t < T0 + 10
    assert not np.isnan(rec.landmarks).any()
    assert not np.isnan(rec.matrix[early]).any() and np.isnan(rec.matrix[~early]).all()
    assert f"Head pose: in {early.sum()} of {len(rec.t)} frames." in recording_text(rec, refit(rec)[1])


def test_a_recording_of_a_calibration_that_failed_can_still_be_looked_into(tmp_path):
    visible_for = 5 * SLOT_S  # the face left after five dots
    s, r, _ = record_session(face_visible=lambda t: t < T0 + visible_for)
    with pytest.raises(CalibrationError):
        s.finish()
    rec = load_recording(r.recording(s).save(tmp_path / "failed.npz"))
    assert set(rec.dot) == set(range(5)) and len(rec.slots) > N_DOTS  # the dots that got nothing were shown again
    with pytest.raises(CalibrationError, match="only 5 of 17 dots"):
        refit(rec)


def test_a_file_that_is_not_a_recording_is_refused_by_name(tmp_path):
    with pytest.raises(RecordingError, match="there is no file .*nowhere.npz"):
        load_recording(tmp_path / "nowhere.npz")
    for name, content in (("notes.npz", b"just some text"), ("calibration.json", b"{}")):
        (tmp_path / name).write_bytes(content)
        with pytest.raises(RecordingError, match=f"{name} is not a gazebox recording"):
            load_recording(tmp_path / name)
    np.save(tmp_path / "array.npy", np.zeros(3))
    np.savez(tmp_path / "other.npz", something=np.zeros(3))
    for name in ("array.npy", "other.npz"):
        with pytest.raises(RecordingError, match=f"{name} is not a gazebox recording"):
            load_recording(tmp_path / name)

    s, r, _ = record_session()
    path = r.recording(s).save(tmp_path / "newer.npz")
    with np.load(path) as z:
        arrays = dict(z)
    arrays["recording_version"] = np.array(2)
    np.savez(path, **arrays)
    with pytest.raises(RecordingError, match="newer.npz is a recording of format 2"):
        load_recording(path)
    assert config.recordings_dir().name == "recordings"
