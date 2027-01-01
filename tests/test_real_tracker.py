"""The tracking pipeline with the real MediaPipe and the real face model: only the camera is made up.

Every other tracker test puts a stand-in where `mediapipe` is imported, so
none of them would notice a wheel that does not load on this platform, a
model file that has moved or changed, or a MediaPipe that no longer takes
the calls gazebox makes. This one would, in CI, on both systems, and before
the first run on anybody's Mac.

The model is fetched with gazebox's own download, from the pinned address,
and checked against the pinned size and hash. The tracker runs in a process
of its own: MediaPipe is native code, and a crash in it should fail one test
and not take the whole run down with it.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gazebox import config, tracker

ROOT = Path(__file__).resolve().parent.parent
FRAMES = 5  # how many camera frames the tracker has to get through
# Runs GazeTracker._run on frames of noise until FRAMES of them have been read, and prints what it saw.
SCRIPT = """
import json
import sys
import threading
import time

import numpy as np

from gazebox import tracker


class Camera:
    read_count, released = 0, False

    def set(self, prop, value):
        return True

    def read(self):
        Camera.read_count += 1
        rng = np.random.default_rng(Camera.read_count)
        return True, rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)

    def release(self):
        Camera.released = True


tracker.open_camera = lambda index, wait_s=None, stop=None: Camera()
t = tracker.GazeTracker(0, model_path=sys.argv[1], record=sys.argv[2] == "record")
stop = threading.Event()
thread = threading.Thread(target=t._run, args=(stop,), daemon=True)
thread.start()
give_up = time.monotonic() + 90
while Camera.read_count < int(sys.argv[3]) and t.error is None and thread.is_alive() and time.monotonic() < give_up:
    time.sleep(0.02)
stop.set()
thread.join(30)
import mediapipe

print(json.dumps({
    "error": t.error,
    "frames_read": Camera.read_count,
    "last_frame_t": t.last_frame_t,
    "face_visible": t.face_visible,
    "features_queued": len(t.drain()),
    "ended": not thread.is_alive(),
    "camera_released": Camera.released,
    "mediapipe": mediapipe.__version__,
}))
"""


@pytest.fixture(scope="module")
def face_model(tmp_path_factory) -> Path:
    """The real model, downloaded once for this module the way a first run downloads it."""
    path = tmp_path_factory.mktemp("face-model") / "face_landmarker.task"
    try:
        tracker.ensure_face_model(path, live=False)
    except tracker.FaceModelError as e:
        reason = f"the face model could not be downloaded here: {str(e).splitlines()[0]}"
        if os.environ.get("CI"):
            # In CI this is the only run the real pipeline gets, and a model that cannot be had is news.
            pytest.fail(reason)
        pytest.skip(reason)
    return path


def test_the_download_is_the_file_the_pins_describe(face_model):
    assert face_model.stat().st_size == config.FACE_MODEL_BYTES
    assert [p.name for p in face_model.parent.iterdir()] == [face_model.name]  # no .part file left beside it


@pytest.mark.parametrize("record", ["plain", "record"])
def test_the_real_mediapipe_loads_the_real_model_and_works_through_camera_frames(face_model, record):
    paths = [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(path for path in paths if path))
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(face_model), record, str(FRAMES)],
        capture_output=True, text=True, env=env, timeout=180,
    )  # fmt: skip
    assert done.returncode == 0, f"exit code {done.returncode}\n{done.stderr[-3000:]}"
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    # "tracker crashed: ..." is what a user would be shown if MediaPipe, the model or a call had changed.
    assert seen["error"] is None, seen
    assert seen["frames_read"] >= FRAMES and seen["last_frame_t"] > 0, seen  # frames went through the landmarker
    assert seen["ended"] is True and seen["camera_released"] is True, seen
    # Noise has no face in it, so there is nothing to track, and the tracker says so and queues nothing.
    assert seen["face_visible"] is False and seen["features_queued"] == 0, seen
