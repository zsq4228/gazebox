"""Ridge regression from gaze features to screen coordinates."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
EYE_COLS = 5  # h, v, h^2, v^2, h*v
HEAD_COLS = 4  # face_x, face_y, yaw, pitch
# Head features barely move during calibration, so standardising them by their own
# spread would blow small head movements up into huge prediction jumps. They get a
# fixed scale (a 0.05 change counts as one unit) and a heavier penalty instead.
HEAD_SCALE = 0.05


def design(features: np.ndarray) -> np.ndarray:
    """Expand (n, 8) raw features into the regression's columns."""
    f = np.atleast_2d(np.asarray(features, dtype=float))
    h = (f[:, 0] + f[:, 2]) / 2
    v = (f[:, 1] + f[:, 3]) / 2
    return np.column_stack([h, v, h * h, v * v, h * v, f[:, 4], f[:, 5], f[:, 6], f[:, 7]])


@dataclass
class GazeModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray  # (9, 2)
    y_mean: np.ndarray  # (2,)
    screen: tuple[int, int]
    error_px: float | None = None
    jitter_px: float | None = None
    meta: dict = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        targets: np.ndarray,
        screen: tuple[int, int],
        alpha: float = 1.0,
        head_penalty: float = 50.0,
    ) -> "GazeModel":
        x = design(features)
        y = np.asarray(targets, dtype=float)
        if len(x) != len(y) or len(x) < 10:
            raise ValueError("need at least 10 samples with matching targets")
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[:EYE_COLS] = np.maximum(scale[:EYE_COLS], 1e-4)
        scale[EYE_COLS:] = HEAD_SCALE
        xs = (x - mean) / scale
        y_mean = y.mean(axis=0)
        penalty = np.array([alpha] * EYE_COLS + [alpha * head_penalty] * HEAD_COLS)
        weights = np.linalg.solve(xs.T @ xs + np.diag(penalty), xs.T @ (y - y_mean))
        return cls(mean=mean, scale=scale, weights=weights, y_mean=y_mean, screen=tuple(screen))

    def predict(self, features: np.ndarray) -> np.ndarray:
        """(n, 8) features -> (n, 2) screen points in logical pixels (unclamped)."""
        xs = (design(features) - self.mean) / self.scale
        return xs @ self.weights + self.y_mean

    def predict_point(self, feature: np.ndarray) -> tuple[float, float]:
        """One feature vector -> one point, clamped to the screen."""
        x, y = self.predict(feature)[0]
        w, h = self.screen
        return float(np.clip(x, 0, w - 1)), float(np.clip(y, 0, h - 1))

    def to_dict(self) -> dict:
        return {
            "version": FORMAT_VERSION,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "weights": self.weights.tolist(),
            "y_mean": self.y_mean.tolist(),
            "screen": list(self.screen),
            "error_px": self.error_px,
            "jitter_px": self.jitter_px,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GazeModel":
        if d.get("version") != FORMAT_VERSION:
            raise ValueError("calibration file is from another gazebox version; recalibrate")
        return cls(
            mean=np.array(d["mean"]),
            scale=np.array(d["scale"]),
            weights=np.array(d["weights"]),
            y_mean=np.array(d["y_mean"]),
            screen=tuple(d["screen"]),
            error_px=d.get("error_px"),
            jitter_px=d.get("jitter_px"),
            meta=d.get("meta", {}),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "GazeModel":
        return cls.from_dict(json.loads(Path(path).read_text()))
