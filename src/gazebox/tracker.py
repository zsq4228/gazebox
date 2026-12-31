"""Camera + MediaPipe Face Landmarker on a background thread, producing gaze features."""

from __future__ import annotations

import hashlib
import http.client
import os
import queue
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from gazebox import config
from gazebox.features import extract_features

# The download gives up when the server is silent for this long ...
DOWNLOAD_TIMEOUT_S = 20.0
# ... and when the whole file has not arrived after this long, however steadily it trickles in.
DOWNLOAD_LIMIT_S = 300.0
DOWNLOAD_CHUNK = 64 * 1024


class FaceModelError(RuntimeError):
    """The face model is not on disk and could not be put there. The message says what to do."""


class _BadDownload(Exception):
    pass


def ensure_face_model(path: Path | None = None, opener=None, live: bool | None = None, clock=time.monotonic) -> Path:
    """Where MediaPipe's face landmark model is on disk, after downloading it (3.8 MB) on first use.

    GAZEBOX_FACE_MODEL names a copy the user already has; it is used where it
    is and nothing is fetched. Otherwise the file is fetched once into
    gazebox's folder. `opener` stands in for urllib.request.urlopen in the
    tests, `clock` for the time, and `live` says whether the progress line can
    be redrawn in place (by default: when the output is a terminal).
    """
    if path is None:
        own = os.environ.get(config.FACE_MODEL_ENV)
        if own:
            own_path = Path(own).expanduser()
            if not own_path.is_file():
                raise FaceModelError(
                    f"{config.FACE_MODEL_ENV} is set to {own_path}, and there is no such file. Point it at a "
                    "face_landmarker.task, or unset it and gazebox downloads the model itself."
                )
            return own_path
        path = config.face_model_path()
    if path.exists():
        return path
    _download_face_model(path, opener or urllib.request.urlopen, sys.stdout.isatty() if live is None else live, clock)
    return path


def _download_face_model(path: Path, opener, live: bool, clock) -> None:
    """Fetch the model to `path` through a .part file, so that `path` only ever holds the whole, checked file."""
    url, size = config.FACE_MODEL_URL, config.FACE_MODEL_BYTES
    part = path.with_suffix(".part")
    label = "Downloading the face model (needed once)"
    mb = size / 1e6
    done, digest, started, complete = 0, hashlib.sha256(), clock(), False
    try:
        # Said before anything is asked of the network: a connection that does
        # not come about keeps the user waiting right here, for as long as the
        # timeout allows. On a terminal the line stays open and is flushed, so
        # that it shows at once and each chunk can draw its progress over it.
        if live:
            print(f"{label}: 0.0 of {mb:.1f} MB", end="", flush=True)
        else:
            print(f"{label}: {mb:.1f} MB ...", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        with opener(url, timeout=DOWNLOAD_TIMEOUT_S) as response, open(part, "wb") as out:
            while True:
                chunk = response.read(DOWNLOAD_CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if live:
                    print(f"\r{label}: {min(done, size) / 1e6:.1f} of {mb:.1f} MB", end="", flush=True)
                if done > size:
                    raise _BadDownload(f"the server sent more than the {size:,} bytes of the model")
                if clock() - started > DOWNLOAD_LIMIT_S:
                    raise _BadDownload(f"it was not finished after {DOWNLOAD_LIMIT_S:.0f} s")
        if done != size:
            raise _BadDownload(f"it ended after {done:,} of the model's {size:,} bytes")
        if digest.hexdigest() != config.FACE_MODEL_SHA256:
            raise _BadDownload("what arrived is not the model gazebox expects (its SHA-256 differs)")
        part.replace(path)
        complete = True
        print(f". Saved to {path}" if live else f"Saved to {path}")
    except (OSError, http.client.HTTPException, _BadDownload) as e:
        # urllib wraps a connection that failed or timed out in URLError(reason);
        # a silence in the middle of the file is a bare TimeoutError. An HTTP
        # status is a URLError too, and says more as it is.
        reason = e
        if isinstance(e, urllib.error.URLError) and not isinstance(e, urllib.error.HTTPError):
            reason = e.reason
        if isinstance(reason, TimeoutError):
            reason = f"the server did not answer for {DOWNLOAD_TIMEOUT_S:.0f} s"
        raise FaceModelError(
            f"could not download the face model: {reason}.\n"
            f"  from  {url}\n"
            f"  to    {path}\n"
            "Check the connection and start gazebox again. Or get the file some other way and tell gazebox "
            "where it is:\n"
            f"  {config.FACE_MODEL_ENV}=/path/to/face_landmarker.task gazebox"
        ) from None
    finally:
        if not complete:
            if live:
                print()  # end the progress line, so that the error starts on its own
            try:
                part.unlink(missing_ok=True)
            except OSError:
                pass


def landmarks_to_pixels(landmarks, width: int, height: int) -> np.ndarray:
    return np.array([[p.x * width, p.y * height] for p in landmarks], dtype=float)


def raw_measurements(result) -> tuple[np.ndarray, np.ndarray | None]:
    """What MediaPipe measured for the first face, as it gave it, for a recording.

    The landmarks come back as (478, 3) float32: x and y as shares of the
    image width and height, z on the scale of x. The second value is
    MediaPipe's facial transformation matrix (4 x 4, the pose of the head in
    front of the camera), or None when the result carries none.
    """
    landmarks = np.array([[p.x, p.y, p.z] for p in result.face_landmarks[0]], dtype=np.float32)
    matrix = None
    try:
        matrixes = getattr(result, "facial_transformation_matrixes", None)
        if matrixes is not None and len(matrixes):
            matrix = np.asarray(matrixes[0], dtype=np.float32).reshape(4, 4)
    except (TypeError, ValueError, IndexError):
        matrix = None  # not the shape this code knows; the landmarks are still worth keeping
    return landmarks, matrix


class GazeTracker:
    """Reads the webcam, runs face landmarks, queues (monotonic_time, features).

    The camera and the face model never leave this process.

    With `record` it also queues, for every frame that gave features, what
    `raw_measurements` returns and the size of the camera image; `drain_raw`
    hands those out. `gazebox calibrate --record` saves them. Camera images
    are never kept in either case.
    """

    def __init__(self, camera_index: int = 0, model_path: Path | None = None, record: bool = False):
        self.camera_index = camera_index
        self.model_path = model_path
        self.record = record
        self.samples: "queue.SimpleQueue[tuple[float, np.ndarray]]" = queue.SimpleQueue()
        # (time, landmarks, head matrix or None, (image width, image height)), filled only with `record`.
        self.raw: "queue.SimpleQueue[tuple]" = queue.SimpleQueue()
        self.error: str | None = None
        self.face_visible = False
        self.last_frame_t = 0.0
        self.fps = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.model_path = ensure_face_model(self.model_path)
        self._thread = threading.Thread(target=self._run, name="gazebox-tracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def drain(self) -> list[tuple[float, np.ndarray]]:
        out = []
        while True:
            try:
                out.append(self.samples.get_nowait())
            except queue.Empty:
                return out

    def drain_raw(self) -> list[tuple]:
        """The raw measurements queued since the last call; always empty without `record`."""
        out = []
        while True:
            try:
                out.append(self.raw.get_nowait())
            except queue.Empty:
                return out

    def _run(self) -> None:
        try:
            self._loop()
        except Exception as e:  # surface it in the UI instead of dying silently
            self.error = f"tracker crashed: {e!r}"

    def _loop(self) -> None:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self.error = (
                f"cannot open camera {self.camera_index}. On macOS, allow Camera access for "
                "your terminal app in System Settings > Privacy & Security."
            )
            return
        # More pixels on the eyes means steadier iris landmarks; ignored if unsupported.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        # MediaPipe works the head matrix out only when asked, and that takes
        # time on every frame, so it is asked for only when it will be saved.
        recording = {"output_facial_transformation_matrixes": True} if self.record else {}
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            **recording,
        )
        landmarker = vision.FaceLandmarker.create_from_options(options)
        last_ts = -1
        frames, fps_t0 = 0, time.monotonic()
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                t = time.monotonic()
                ts = max(int(t * 1000), last_ts + 1)  # VIDEO mode needs increasing timestamps
                last_ts = ts
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts
                )
                self.last_frame_t = t
                frames += 1
                if t - fps_t0 >= 1.0:
                    self.fps, frames, fps_t0 = frames / (t - fps_t0), 0, t
                if not result.face_landmarks:
                    self.face_visible = False
                    continue
                self.face_visible = True
                h, w = rgb.shape[:2]
                feats = extract_features(landmarks_to_pixels(result.face_landmarks[0], w, h), w, h)
                if feats is not None:
                    if self.record:
                        # Before the features, so that whoever reads a frame's
                        # features finds its raw measurements already there.
                        self.raw.put((t, *raw_measurements(result), (w, h)))
                    self.samples.put((t, feats))
        finally:
            landmarker.close()
            cap.release()
