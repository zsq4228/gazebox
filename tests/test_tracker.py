"""The tracker without a camera: the face model download, and what it queues when a calibration is recorded.

The download must not hang, must not leave a broken file, and must say how to get round it.
"""

import hashlib
import sys
import types
import urllib.error

import numpy as np
import pytest

import gaze_sim
from gazebox import cli, config, tracker
from gazebox.features import extract_features

PAYLOAD = bytes(range(256)) * 1000  # 256 kB, so it arrives in several chunks


class Response:
    """Stands in for what urlopen returns: read() hands out `payload`, then fails with `error` if there is one."""

    def __init__(self, payload, error=None):
        self.payload, self.error = payload, error

    def read(self, n):
        if not self.payload and self.error is not None:
            raise self.error
        chunk, self.payload = self.payload[:n], self.payload[n:]
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def pinned(monkeypatch):
    """Pin the size and hash of PAYLOAD, so that the tests need not carry the real 3.8 MB file."""
    monkeypatch.setattr(config, "FACE_MODEL_BYTES", len(PAYLOAD))
    monkeypatch.setattr(config, "FACE_MODEL_SHA256", hashlib.sha256(PAYLOAD).hexdigest())
    monkeypatch.delenv(config.FACE_MODEL_ENV, raising=False)


def serving(payload, error=None, calls=None):
    def opener(url, timeout=None):
        if calls is not None:
            calls.append((url, timeout))
        if isinstance(payload, Exception):
            raise payload
        return Response(payload, error)

    return opener


def nothing_left():
    folder = config.face_model_path().parent
    return not folder.exists() or list(folder.iterdir()) == []


def names_the_way_out(message):
    """The error has to say where the file comes from, where it goes and how to supply it by hand."""
    return (
        config.FACE_MODEL_URL in message
        and str(config.face_model_path()) in message
        and "GAZEBOX_FACE_MODEL=/path/to/face_landmarker.task" in message
    )


def test_the_real_file_is_pinned():
    assert config.FACE_MODEL_BYTES == 3_758_596
    assert len(config.FACE_MODEL_SHA256) == 64 and int(config.FACE_MODEL_SHA256, 16)


def test_download_arrives_in_chunks_with_a_timeout_and_progress_on_one_line(pinned, capsys):
    calls = []
    path = tracker.ensure_face_model(opener=serving(PAYLOAD, calls=calls), live=True)
    assert path == config.face_model_path() and path.read_bytes() == PAYLOAD
    assert [p.name for p in path.parent.iterdir()] == ["face_landmarker.task"]  # the .part file is gone
    assert calls == [(config.FACE_MODEL_URL, tracker.DOWNLOAD_TIMEOUT_S)] and tracker.DOWNLOAD_TIMEOUT_S > 0

    out = capsys.readouterr().out
    assert out.count("\n") == 1 and out.endswith("\n")  # one line, redrawn in place
    assert out.count("\r") >= 3 and "0.3 of 0.3 MB" in out and str(path) in out


def test_progress_is_two_plain_lines_when_the_output_is_not_a_terminal(pinned, capsys):
    path = tracker.ensure_face_model(opener=serving(PAYLOAD), live=False)
    out = capsys.readouterr().out
    assert "\r" not in out and out.count("\n") == 2 and str(path) in out


class Terminal:
    """Stands in for stdout on a terminal, where what is written shows at the end of a line, at a
    carriage return or on flush(), and not before."""

    def __init__(self):
        self.screen, self.waiting = "", ""

    def isatty(self):
        return True

    def write(self, text):
        self.waiting += text
        if "\n" in text or "\r" in text:
            self.flush()
        return len(text)

    def flush(self):
        self.screen, self.waiting = self.screen + self.waiting, ""


def test_on_a_terminal_the_line_is_on_screen_before_the_connection_is_made(pinned, monkeypatch):
    # Connecting is where a bad network keeps the user waiting, for as long as the timeout allows.
    terminal = Terminal()
    monkeypatch.setattr(sys, "stdout", terminal)
    on_screen = []

    def opener(url, timeout=None):
        on_screen.append(terminal.screen)
        return Response(PAYLOAD)

    path = tracker.ensure_face_model(opener=opener)  # `live` is not given: it follows the terminal
    assert len(on_screen) == 1
    first = on_screen[0]
    assert first.startswith("Downloading the face model") and "0.3 MB" in first
    assert "\n" not in first  # the line is still open, so the progress can be drawn over it

    draws = terminal.screen.split("\r")
    assert draws[0] == first and len(draws) >= 4
    assert all(len(draw) >= len(first) for draw in draws[1:])  # nothing of the first text is left showing
    assert terminal.screen.count("\n") == 1 and terminal.screen.endswith(f"Saved to {path}\n")


@pytest.mark.parametrize("live", [True, False])
def test_a_server_that_never_answers_leaves_one_finished_line_that_says_what_was_tried(pinned, capsys, live):
    silent = urllib.error.URLError(TimeoutError("timed out"))
    with pytest.raises(tracker.FaceModelError):
        tracker.ensure_face_model(opener=serving(silent), live=live)
    out = capsys.readouterr().out
    assert out.startswith("Downloading the face model (needed once): ") and "0.3 MB" in out
    assert out.count("\n") == 1 and out.endswith("\n")  # the error that follows starts on a line of its own


def test_the_file_is_built_under_another_name_and_gets_its_own_only_when_it_is_whole(pinned):
    # A download cut short by a crash or a power cut must not leave something
    # under the model's name: the next start would take it for the model.
    path = config.face_model_path()
    in_the_folder = []

    class Watched(Response):
        def read(self, n):
            in_the_folder.append([p.name for p in path.parent.iterdir()])
            return super().read(n)

    assert tracker.ensure_face_model(opener=lambda url, timeout=None: Watched(PAYLOAD)) == path
    assert len(in_the_folder) >= 4  # looked before every chunk, and once more when there was no more to come
    for names in in_the_folder:
        assert len(names) == 1 and names[0].endswith(".part") and names[0] != path.name
    assert [p.name for p in path.parent.iterdir()] == [path.name] and path.read_bytes() == PAYLOAD


def test_a_file_that_is_there_is_used_and_nothing_is_fetched(pinned):
    path = config.face_model_path()
    path.parent.mkdir(parents=True)
    path.write_bytes(b"already here")
    calls = []
    assert tracker.ensure_face_model(opener=serving(PAYLOAD, calls=calls)) == path
    assert calls == [] and path.read_bytes() == b"already here"


@pytest.mark.parametrize(
    "failure",
    [
        TimeoutError("timed out"),  # no answer at all
        urllib.error.URLError(TimeoutError("timed out")),  # the same, as urlopen reports it while connecting
        urllib.error.URLError("[Errno 8] nodename nor servname provided"),  # offline
    ],
    ids=["timeout", "timeout while connecting", "offline"],
)
def test_no_connection_ends_with_an_error_that_names_the_way_out(pinned, failure):
    with pytest.raises(tracker.FaceModelError) as e:
        tracker.ensure_face_model(opener=serving(failure))
    assert names_the_way_out(str(e.value)) and nothing_left()
    if "timeout" in repr(failure).lower() or "timed out" in repr(failure):
        assert f"{tracker.DOWNLOAD_TIMEOUT_S:.0f} s" in str(e.value)


def test_a_refusal_by_the_server_is_passed_on_with_its_status(pinned):
    gone = urllib.error.HTTPError(config.FACE_MODEL_URL, 404, "Not Found", None, None)
    with pytest.raises(tracker.FaceModelError) as e:
        tracker.ensure_face_model(opener=serving(gone))
    assert "could not download the face model: HTTP Error 404: Not Found." in str(e.value)
    assert names_the_way_out(str(e.value)) and nothing_left()


def test_a_connection_that_stalls_halfway_times_out_and_leaves_no_file(pinned, capsys):
    half = PAYLOAD[: len(PAYLOAD) // 2]
    with pytest.raises(tracker.FaceModelError) as e:
        tracker.ensure_face_model(opener=serving(half, error=TimeoutError("The read operation timed out")), live=True)
    assert names_the_way_out(str(e.value)) and nothing_left()
    assert capsys.readouterr().out.endswith("\n")  # the progress line is finished before the error is shown


@pytest.mark.parametrize("payload", [PAYLOAD[:1000], PAYLOAD + b"more", b"<html>log in to the wifi</html>"])
def test_a_download_of_the_wrong_size_is_refused(pinned, payload):
    with pytest.raises(tracker.FaceModelError) as e:
        tracker.ensure_face_model(opener=serving(payload))
    assert f"{len(PAYLOAD):,} bytes" in str(e.value)
    assert names_the_way_out(str(e.value)) and nothing_left()


def test_a_download_of_the_right_size_and_the_wrong_content_is_refused(pinned):
    with pytest.raises(tracker.FaceModelError) as e:
        tracker.ensure_face_model(opener=serving(PAYLOAD[::-1]))
    assert "SHA-256" in str(e.value) and names_the_way_out(str(e.value)) and nothing_left()


def test_a_download_that_trickles_is_given_up(pinned):
    ticks = iter(range(0, 100000, 120))  # every chunk takes two minutes
    with pytest.raises(tracker.FaceModelError) as e:
        tracker.ensure_face_model(opener=serving(PAYLOAD), clock=lambda: float(next(ticks)))
    assert f"{tracker.DOWNLOAD_LIMIT_S:.0f} s" in str(e.value) and names_the_way_out(str(e.value)) and nothing_left()


def test_a_model_the_user_already_has_is_used_as_it_is(pinned, monkeypatch, tmp_path):
    mine = tmp_path / "elsewhere" / "face_landmarker.task"
    mine.parent.mkdir()
    mine.write_bytes(b"my own copy")
    monkeypatch.setenv(config.FACE_MODEL_ENV, str(mine))
    calls = []
    assert tracker.ensure_face_model(opener=serving(PAYLOAD, calls=calls)) == mine
    assert calls == [] and nothing_left()  # not fetched, and not copied either

    monkeypatch.setenv(config.FACE_MODEL_ENV, str(tmp_path / "typo.task"))
    with pytest.raises(tracker.FaceModelError) as e:
        tracker.ensure_face_model(opener=serving(PAYLOAD, calls=calls))
    assert config.FACE_MODEL_ENV in str(e.value) and "typo.task" in str(e.value) and calls == []


def test_a_failed_download_ends_gazebox_with_the_message_and_no_traceback(pinned, monkeypatch, capsys):
    def no_model(settings):
        return tracker.ensure_face_model(opener=serving(TimeoutError("timed out")))

    monkeypatch.setattr("gazebox.app.run_app", no_model)
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("gazebox: could not download the face model") and names_the_way_out(err)


# ---- record mode ---------------------------------------------------------------------

CAMERA_W, CAMERA_H = gaze_sim.IMAGE_W, gaze_sim.IMAGE_H
HEAD_MATRIX = np.arange(16, dtype=np.float64).reshape(4, 4)


def face_result(rng, matrixes="one"):
    """What MediaPipe returns for one frame with a face in it, as far as the tracker reads it."""
    pixels = gaze_sim.landmarks((700.0, 400.0), gaze_sim.SAME, rng)
    landmarks = [
        types.SimpleNamespace(x=x / CAMERA_W, y=y / CAMERA_H, z=0.001 * i) for i, (x, y) in enumerate(pixels)
    ]
    result = types.SimpleNamespace(face_landmarks=[landmarks])
    if matrixes != "no such field":
        result.facial_transformation_matrixes = {"one": [HEAD_MATRIX], "none": [], "empty": [np.empty((0,))]}[matrixes]
    return result


def test_raw_measurements_are_the_landmarks_and_the_head_matrix_as_mediapipe_gave_them():
    result = face_result(np.random.default_rng(0))
    landmarks, matrix = tracker.raw_measurements(result)
    assert landmarks.shape == (478, 3) and landmarks.dtype == np.float32
    assert landmarks[5] == pytest.approx([result.face_landmarks[0][5].x, result.face_landmarks[0][5].y, 0.005])
    assert matrix.shape == (4, 4) and matrix.dtype == np.float32 and np.array_equal(matrix, HEAD_MATRIX)


@pytest.mark.parametrize("matrixes", ["none", "empty", "no such field"])
def test_a_frame_without_a_head_matrix_still_gives_its_landmarks(matrixes):
    landmarks, matrix = tracker.raw_measurements(face_result(np.random.default_rng(0), matrixes))
    assert landmarks.shape == (478, 3) and matrix is None


def run_the_loop(monkeypatch, record, frames=4):
    """GazeTracker._loop with a made-up camera and a made-up MediaPipe.

    Returns the tracker after `frames` camera frames, the options MediaPipe
    was created with and the results it gave.
    """
    rng = np.random.default_rng(0)
    seen = {"results": []}
    t = tracker.GazeTracker(0, model_path="/nowhere/face_landmarker.task", record=record)

    class Capture:
        def __init__(self, index):
            self.left = frames

        def isOpened(self):
            return True

        def set(self, prop, value):
            pass

        def read(self):
            if self.left == 0:
                t._stop.set()
                return False, None
            self.left -= 1
            return True, np.zeros((CAMERA_H, CAMERA_W, 3), dtype=np.uint8)

        def release(self):
            pass

    class Landmarker:
        @classmethod
        def create_from_options(cls, options):
            seen["options"] = options
            return cls()

        def detect_for_video(self, image, timestamp_ms):
            seen["results"].append(face_result(rng, "one" if record else "none"))
            return seen["results"][-1]

        def close(self):
            pass

    cv2 = types.SimpleNamespace(
        VideoCapture=Capture, CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4, COLOR_BGR2RGB=4,
        cvtColor=lambda frame, code: frame,
    )  # fmt: skip
    mediapipe = types.SimpleNamespace(
        Image=lambda image_format, data: data, ImageFormat=types.SimpleNamespace(SRGB="srgb")
    )
    tasks = types.SimpleNamespace(
        BaseOptions=lambda model_asset_path: model_asset_path,
        vision=types.SimpleNamespace(
            FaceLandmarkerOptions=lambda **options: options,
            RunningMode=types.SimpleNamespace(VIDEO="video"),
            FaceLandmarker=Landmarker,
        ),
    )
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(sys.modules, "mediapipe", mediapipe)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", types.SimpleNamespace(python=tasks))
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", tasks)
    t._loop()
    return t, seen["options"], seen["results"]


def test_the_tracker_asks_for_nothing_extra_and_queues_nothing_extra_unless_recording(monkeypatch):
    t, options, results = run_the_loop(monkeypatch, record=False)
    # MediaPipe is not asked for the head matrix: it would work one out on every frame for nobody.
    assert set(options) == {"base_options", "running_mode", "num_faces"}
    assert len(t.drain()) == len(results) == 4 and t.drain_raw() == []


def test_a_recording_tracker_queues_what_mediapipe_measured_beside_the_features(monkeypatch):
    t, options, results = run_the_loop(monkeypatch, record=True)
    assert options["output_facial_transformation_matrixes"] is True and options["num_faces"] == 1
    samples, raw = t.drain(), t.drain_raw()
    assert len(samples) == len(raw) == 4 and t.drain_raw() == []
    for (stamp, feats), (raw_stamp, landmarks, matrix, image_size), result in zip(samples, raw, results):
        assert raw_stamp == stamp and image_size == (CAMERA_W, CAMERA_H)
        assert landmarks.shape == (478, 3) and np.array_equal(matrix, HEAD_MATRIX)
        # The landmarks are enough to work the features out again later.
        pixels = landmarks[:, :2] * (CAMERA_W, CAMERA_H)
        assert extract_features(pixels, CAMERA_W, CAMERA_H) == pytest.approx(feats, abs=1e-4)
    # Numbers only: nothing the size of a camera image is queued.
    assert all(np.size(part) <= 478 * 3 for item in raw for part in item)
