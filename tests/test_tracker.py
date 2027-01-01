"""The tracker without a camera: the face model download, and what it queues when a calibration is recorded.

The download must not hang, must not leave a broken file, and must say how to get round it.
"""

import hashlib
import os
import sys
import threading
import time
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


def test_a_connection_that_never_comes_about_is_given_up_after_one_wait_and_not_one_for_each_address(
    pinned, monkeypatch
):
    """urllib gives every address of the host its whole timeout in turn, and the model's host has a dozen.
    Where the packets are dropped, as on a network that blocks the host, that is minutes on one line."""
    monkeypatch.setattr(tracker, "CONNECT_LIMIT_S", 0.2)
    let_go, closed = threading.Event(), threading.Event()

    class Late(Response):
        def close(self):
            closed.set()

    def trying_address_after_address(url, timeout=None):
        assert let_go.wait(30), "nobody let the connection attempt go"
        return Late(PAYLOAD)

    began = time.monotonic()
    with pytest.raises(tracker.FaceModelError) as e:
        tracker.ensure_face_model(opener=trying_address_after_address)
    assert time.monotonic() - began < 5.0
    assert "could not download the face model: there was no connection after " in str(e.value)
    assert names_the_way_out(str(e.value)) and nothing_left()
    # A connection that comes about after all, later, is let go of and nothing is made of it.
    let_go.set()
    assert closed.wait(10) and nothing_left()


def test_the_wait_for_a_connection_is_long_enough_for_a_slow_one_and_far_from_minutes():
    assert tracker.DOWNLOAD_TIMEOUT_S <= tracker.CONNECT_LIMIT_S <= 90.0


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


# ---- the camera: permission first, then open, and try again -------------------------------


class FakeAVFoundation(types.ModuleType):
    """Stands in for the AVFoundation framework: records the request and answers it when told to."""

    AVMediaTypeVideo = "vide"

    def __init__(self, answer_at_once=True):
        super().__init__("AVFoundation")
        self.requests = []
        self.handlers = []
        fake = self

        class AVCaptureDevice:
            @staticmethod
            def requestAccessForMediaType_completionHandler_(media_type, handler):
                fake.requests.append((media_type, threading.current_thread()))
                fake.handlers.append(handler)
                if answer_at_once:
                    handler(True)

        self.AVCaptureDevice = AVCaptureDevice


@pytest.fixture
def on_a_mac(monkeypatch):
    """macOS as far as the tracker can tell: a host app with a name, and nothing set for OpenCV yet."""
    from gazebox import macos, permissions

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(permissions, "host_app", lambda: {"name": "Terminal", "bundle_id": None, "pid": 1})
    monkeypatch.setattr(macos, "pump_run_loop", lambda seconds: pytest.fail("waited without being told to"))
    monkeypatch.setenv(tracker.OPENCV_SKIP_AUTH, "0")
    monkeypatch.delenv(tracker.OPENCV_SKIP_AUTH)  # absent now, and absent again when the test is over
    return permissions


def camera_says(monkeypatch, *answers):
    """permissions.camera() gives these answers in turn, the last one for ever after."""
    from gazebox import permissions

    left = list(answers)
    monkeypatch.setattr(permissions, "camera", lambda: left.pop(0) if len(left) > 1 else left[0])


def test_the_camera_request_is_made_with_a_handler_and_returns_when_it_is_answered(on_a_mac, monkeypatch):
    av = FakeAVFoundation()
    monkeypatch.setitem(sys.modules, "AVFoundation", av)
    assert tracker.request_camera_access(wait_s=60.0) is True  # answered at once, so no waiting
    assert [media for media, _ in av.requests] == ["vide"]


def test_an_unanswered_camera_request_is_waited_for_with_the_run_loop_turning(on_a_mac, monkeypatch):
    from gazebox import macos

    av = FakeAVFoundation(answer_at_once=False)
    monkeypatch.setitem(sys.modules, "AVFoundation", av)
    clock = types.SimpleNamespace(t=0.0, turns=0)

    def pump(seconds):
        clock.t += seconds
        clock.turns += 1
        if clock.turns == 5:
            av.handlers[0](True)  # the user clicks Allow
        return True

    monkeypatch.setattr(macos, "pump_run_loop", pump)
    assert tracker.request_camera_access(wait_s=60.0, clock=lambda: clock.t) is True
    assert clock.turns == 5

    # Nobody answers: it gives up when the time is over, and that is still "asked".
    clock.t, clock.turns = 0.0, 100
    assert tracker.request_camera_access(wait_s=2.0, clock=lambda: clock.t) is True
    assert 2.0 <= clock.t < 2.2


def test_where_the_run_loop_cannot_be_turned_the_wait_sleeps(on_a_mac, monkeypatch):
    from gazebox import macos

    monkeypatch.setitem(sys.modules, "AVFoundation", FakeAVFoundation(answer_at_once=False))
    monkeypatch.setattr(macos, "pump_run_loop", lambda seconds: False)
    clock = types.SimpleNamespace(t=0.0)
    monkeypatch.setattr(tracker.time, "sleep", lambda s: setattr(clock, "t", clock.t + s))
    assert tracker.request_camera_access(wait_s=0.5, clock=lambda: clock.t) is True and clock.t >= 0.5


def test_a_camera_request_that_cannot_be_made_says_so(on_a_mac, monkeypatch):
    monkeypatch.setitem(sys.modules, "AVFoundation", None)  # the framework is not installed
    assert tracker.request_camera_access(wait_s=60.0) is False
    broken = types.ModuleType("AVFoundation")  # installed, and without the call
    monkeypatch.setitem(sys.modules, "AVFoundation", broken)
    assert tracker.request_camera_access(wait_s=60.0) is False
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "AVFoundation", FakeAVFoundation())
    assert tracker.request_camera_access(wait_s=60.0) is False and sys.modules["AVFoundation"].requests == []


def test_a_granted_camera_is_not_asked_about_and_opencv_is_told_not_to_ask(on_a_mac, monkeypatch):
    camera_says(monkeypatch, "granted")
    monkeypatch.setattr(tracker, "request_camera_access", lambda *a, **k: pytest.fail("asked again"))
    said = []
    assert tracker.camera_access(say=said.append) == "granted" and said == []
    assert os.environ[tracker.OPENCV_SKIP_AUTH] == "1"


def test_a_camera_nobody_was_asked_about_is_asked_for_first(on_a_mac, monkeypatch):
    camera_says(monkeypatch, "not_asked", "granted")
    asked = []
    monkeypatch.setattr(tracker, "request_camera_access", lambda wait_s=0.0: asked.append(wait_s) or True)
    said = []
    assert tracker.camera_access(say=said.append) == "granted"
    assert asked == [tracker.CAMERA_PROMPT_WAIT_S]
    [text] = said  # the wait says what it is for
    assert text.startswith("macOS is asking whether Terminal may use the camera. Choose Allow")
    assert "no picture leaves this Mac" in text and "Waiting up to 60 s for your answer" in text
    assert os.environ[tracker.OPENCV_SKIP_AUTH] == "1"

    camera_says(monkeypatch, "not_asked", "denied")
    assert tracker.camera_access(say=said.append) == "denied"
    camera_says(monkeypatch, "not_asked")  # the prompt was left unanswered
    assert tracker.camera_access(wait_s=1.0, say=said.append) == "not_asked"


@pytest.mark.parametrize("status", ["unknown", "unsupported"])
def test_where_the_permission_cannot_be_read_opencv_is_left_to_ask_as_before(on_a_mac, monkeypatch, status):
    camera_says(monkeypatch, status)
    monkeypatch.setattr(tracker, "request_camera_access", lambda *a, **k: pytest.fail("asked"))
    assert tracker.camera_access(say=lambda text: None) == status
    assert tracker.OPENCV_SKIP_AUTH not in os.environ


def test_where_gazebox_cannot_ask_opencv_is_left_to_ask_as_before(on_a_mac, monkeypatch):
    camera_says(monkeypatch, "not_asked")
    monkeypatch.setattr(tracker, "request_camera_access", lambda wait_s=0.0: False)
    assert tracker.camera_access(say=lambda text: None) == "unknown"
    assert tracker.OPENCV_SKIP_AUTH not in os.environ


def a_tracker(tmp_path, monkeypatch, loops=None):
    """A GazeTracker with a face model on disk and a thread body that only notes that it ran."""
    model = tmp_path / "face_landmarker.task"
    model.write_bytes(b"model")
    t = tracker.GazeTracker(0, model_path=model)

    def body(stop=None):
        if loops is not None:
            loops.append((threading.current_thread(), stop))
        (stop or t._stop).wait(10)

    monkeypatch.setattr(t, "_loop", body)
    return t


def test_start_settles_the_permission_on_the_calling_thread_before_the_tracker_thread_exists(
    on_a_mac, monkeypatch, tmp_path, capsys
):
    av = FakeAVFoundation()
    monkeypatch.setitem(sys.modules, "AVFoundation", av)
    camera_says(monkeypatch, "not_asked", "granted")
    loops = []
    t = a_tracker(tmp_path, monkeypatch, loops)
    t.start()
    try:
        [(media, asked_on)] = av.requests
        assert asked_on is threading.current_thread()  # not the tracker's, where macOS cannot be waited for
        assert t.error is None and t._thread.is_alive() and t._thread is not asked_on
        assert "macOS is asking whether Terminal may use the camera" in capsys.readouterr().out
    finally:
        t.stop()
    assert not t._thread.is_alive()


@pytest.mark.parametrize(
    "answers, headline, remedy",
    [
        (
            ("denied",),
            "Camera access is off for Terminal.",
            "Turn it on in System Settings > Privacy & Security > Camera (`gazebox doctor --fix` opens the page), "
            "then start gazebox again.",
        ),
        (
            ("not_asked", "not_asked"),
            "macOS has not been told whether Terminal may use the camera.",
            "Start gazebox again and choose Allow when macOS asks.",
        ),
    ],
    ids=["denied", "prompt-not-answered"],
)
def test_without_the_permission_no_thread_starts_and_the_error_says_what_to_do(
    on_a_mac, monkeypatch, tmp_path, answers, headline, remedy
):
    camera_says(monkeypatch, *answers)
    monkeypatch.setattr(tracker, "request_camera_access", lambda wait_s=0.0: True)
    loops = []
    t = a_tracker(tmp_path, monkeypatch, loops)
    t.start()
    assert t._thread is None and loops == []
    assert t.error == f"{headline}\n{remedy}"
    t.stop()  # nothing to stop, and no error


class Cameras:
    """A cv2 whose camera opens on the attempt it is told to, and never before."""

    def __init__(self, opens_on=1):
        self.opens_on = opens_on
        self.attempts = []
        outer = self

        class VideoCapture:
            def __init__(self, index):
                outer.attempts.append(self)
                self.index = index
                self.opened = len(outer.attempts) >= outer.opens_on
                self.released = False

            def isOpened(self):
                return self.opened

            def release(self):
                self.released = True

            def set(self, prop, value):
                pass

            def read(self):
                return False, None

        self.VideoCapture = VideoCapture
        self.CAP_PROP_FRAME_WIDTH, self.CAP_PROP_FRAME_HEIGHT = 3, 4


def test_a_camera_that_is_not_ready_at_once_is_tried_again(monkeypatch):
    """Right after the permission was given the first attempts fail, and so they do while another app lets go."""
    cv2 = Cameras(opens_on=3)
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setattr(tracker, "CAMERA_RETRY_S", 0.001)
    cap = tracker.open_camera(1, wait_s=5.0)
    assert cap is cv2.attempts[2] and cap.index == 1 and len(cv2.attempts) == 3
    assert [c.released for c in cv2.attempts] == [True, True, False]  # the failed ones are let go of


def test_a_camera_that_never_opens_is_given_up_after_a_few_seconds(monkeypatch):
    cv2 = Cameras(opens_on=10**9)
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setattr(tracker, "CAMERA_RETRY_S", 0.01)
    began = time.monotonic()
    assert tracker.open_camera(0, wait_s=0.15) is None
    assert 0.15 <= time.monotonic() - began < 2.0 and len(cv2.attempts) >= 3
    assert all(c.released for c in cv2.attempts)
    assert tracker.CAMERA_OPEN_WAIT_S >= 3.0  # what the tracker itself waits

    # stop() during the wait ends it at once.
    stop = threading.Event()
    stop.set()
    cv2.attempts.clear()
    assert tracker.open_camera(0, wait_s=60.0, stop=stop) is None and len(cv2.attempts) == 1


@pytest.mark.parametrize(
    "status, says",
    [
        ("denied", "Camera access is off for Terminal.\nTurn it on in System Settings > Privacy & Security > Camera"),
        ("granted", "Camera 0 did not open: another app is using it, or there is no camera 0.\nClose the app that"),
        ("unknown", "Camera 0 did not open: another app is using it, or there is no camera 0."),
    ],
)
def test_the_error_says_whether_it_is_the_permission_or_the_camera(on_a_mac, monkeypatch, status, says):
    camera_says(monkeypatch, status)
    monkeypatch.setitem(sys.modules, "cv2", Cameras(opens_on=10**9))
    monkeypatch.setitem(sys.modules, "mediapipe", types.SimpleNamespace())
    tasks = types.SimpleNamespace(BaseOptions=None, vision=None)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", types.SimpleNamespace(python=tasks))
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", tasks)
    monkeypatch.setattr(tracker, "CAMERA_OPEN_WAIT_S", 0.05)
    monkeypatch.setattr(tracker, "CAMERA_RETRY_S", 0.01)
    t = tracker.GazeTracker(0, model_path="/nowhere/face_landmarker.task")
    began = time.monotonic()
    t._loop()
    assert t.error.startswith(says)
    assert time.monotonic() - began < 2.0  # the tracker waits as long as the constant says now, not when it loaded
    assert "--camera" in tracker.camera_error(2, "granted") and "camera 2" in tracker.camera_error(2, "granted")


def test_the_camera_errors_send_nobody_from_terminal_to_terminal_and_allow_for_a_prompt_that_is_still_up(
    on_a_mac, monkeypatch
):
    assert tracker.camera_error(0, "not_asked").endswith("Start gazebox again and choose Allow when macOS asks.")
    monkeypatch.setattr(on_a_mac, "host_app", lambda: {"name": "Zed", "bundle_id": None, "pid": 1})
    assert tracker.camera_error(0, "not_asked").endswith(
        "choose Allow when macOS asks. If no prompt appears, Zed cannot ask for the camera: start gazebox from "
        "Terminal instead."
    )
    # A permission that cannot be read is asked for by OpenCV, from the tracker's thread, which gives up on
    # the camera while the prompt is still on the screen.
    assert tracker.camera_error(0, "unknown").endswith(
        "pick another camera with --camera. If macOS is asking about the camera just now, choose Allow and start "
        "gazebox again."
    )
    assert "asking" not in tracker.camera_error(0, "granted")


def test_a_face_model_that_does_not_load_is_named_with_what_to_do_about_it(on_a_mac, monkeypatch, tmp_path):
    """A file that was put there by hand and is cut short, or is a web page: MediaPipe's own words for it
    are "Unable to open zip archive", and the remedy is to be rid of the file."""

    class Opened:
        released = False

        def set(self, prop, value):
            pass

        def release(self):
            Opened.released = True

    def broken(options):
        raise RuntimeError("Unable to open zip archive.")

    vision = types.SimpleNamespace(
        FaceLandmarkerOptions=lambda **options: options,
        RunningMode=types.SimpleNamespace(VIDEO="video"),
        FaceLandmarker=types.SimpleNamespace(create_from_options=broken),
    )
    tasks = types.SimpleNamespace(BaseOptions=lambda **options: options, vision=vision)
    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace(CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4))
    monkeypatch.setitem(sys.modules, "mediapipe", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", types.SimpleNamespace(python=tasks))
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", tasks)
    monkeypatch.setattr(tracker, "open_camera", lambda index, stop=None: Opened())
    path = config.face_model_path()
    t = tracker.GazeTracker(0, model_path=path)
    t._run(threading.Event())
    assert t.error == (
        f"The face model at {path} could not be loaded (Unable to open zip archive.).\n"
        "Delete that file and start gazebox again: it downloads the model afresh."
    )
    assert Opened.released  # the camera is let go of, and its light goes off
    # A file the user named is theirs to put right.
    own = tmp_path / "mine.task"
    monkeypatch.setenv(config.FACE_MODEL_ENV, str(own))
    t = tracker.GazeTracker(0, model_path=own)
    t._run(threading.Event())
    assert t.error.endswith(
        f"Point {config.FACE_MODEL_ENV} at a face_landmarker.task, or unset it and gazebox downloads the model itself."
    )


def test_a_tracker_stopped_while_the_camera_was_still_being_tried_reports_no_error(on_a_mac, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", Cameras(opens_on=10**9))
    monkeypatch.setitem(sys.modules, "mediapipe", types.SimpleNamespace())
    tasks = types.SimpleNamespace(BaseOptions=None, vision=None)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", types.SimpleNamespace(python=tasks))
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", tasks)
    t = tracker.GazeTracker(0, model_path="/nowhere/face_landmarker.task")
    t._stop.set()
    t._loop()
    assert t.error is None


def test_a_stopped_tracker_can_be_started_again(on_a_mac, monkeypatch, tmp_path):
    """Pause and resume from the menu: stop() lets go of the camera, start() takes it up afresh."""
    camera_says(monkeypatch, "granted")
    loops = []
    t = a_tracker(tmp_path, monkeypatch, loops)
    t.start()
    first = t._thread
    t.start()  # while it runs: nothing new
    assert t._thread is first and len(loops) == 1
    t.error = "left over"
    t.stop()
    assert not first.is_alive()

    t.start()
    try:
        second = t._thread
        assert second is not first and second.is_alive() and len(loops) == 2
        assert loops[0][1] is not loops[1][1]  # each thread has its own stop signal
        assert loops[0][1].is_set() and not loops[1][1].is_set()
        assert t.error is None and t.face_visible is False
    finally:
        t.stop()
