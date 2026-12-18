"""Camera + MediaPipe Face Landmarker on a background thread, producing gaze features."""

from __future__ import annotations

import queue
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from gazebox import config
from gazebox.features import extract_features


def ensure_face_model(path: Path | None = None) -> Path:
    """Download MediaPipe's face landmarker model (about 4 MB) on first use."""
    path = path or config.face_model_path()
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading face landmark model to {path} ...")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(config.FACE_MODEL_URL, tmp)
    tmp.replace(path)
    return path


def landmarks_to_pixels(landmarks, width: int, height: int) -> np.ndarray:
    return np.array([[p.x * width, p.y * height] for p in landmarks], dtype=float)


class GazeTracker:
    """Reads the webcam, runs face landmarks, queues (monotonic_time, features).

    The camera and the face model never leave this process.
    """

    def __init__(self, camera_index: int = 0, model_path: Path | None = None):
        self.camera_index = camera_index
        self.model_path = model_path
        self.samples: "queue.SimpleQueue[tuple[float, np.ndarray]]" = queue.SimpleQueue()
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
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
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
                    self.samples.put((t, feats))
        finally:
            landmarker.close()
            cap.release()
