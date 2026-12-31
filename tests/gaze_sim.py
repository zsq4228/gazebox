"""A small 3D model of a head in front of a laptop camera, for tests about posture.

`conftest.synthetic_features` has no geometry: its head features are constants,
so it cannot show what happens when the user sits differently. Here a pinhole
camera sits at the top centre of the screen and looks at a rigid head with two
eyeballs, eye corners, lids and a nose tip. The landmarks it sees go through
gazebox's own `extract_features`.

All numbers are synthetic. They show relative effects (sitting differently
roughly doubles the error, one offset undoes most of that), not what a real
camera measures.
"""

from __future__ import annotations

import numpy as np

from gazebox.calibration import CalibrationSession
from gazebox.features import EYES, IRIS_CENTERS, N_LANDMARKS, NOSE_TIP, extract_features

SCREEN = (1440, 900)  # logical px
MM_PER_PX = 0.2  # a 288 x 180 mm panel
CAMERA_ABOVE_MM = 8.0  # the camera sits this far above the top edge of the panel
FOCAL_PX, IMAGE_W, IMAGE_H = 950.0, 1280, 720
EYE_RADIUS_MM = 12.0
HALF_EYE_DISTANCE_MM = 32.0
HALF_EYE_WIDTH_MM = 14.0
KAPPA = np.radians(4.0)  # the line of sight is off the eyeball's axis by this much, mirrored per eye
SWAY_MM, SWAY_ANGLE = 1.5, np.radians(0.4)  # nobody holds perfectly still
FPS = 30.0
# Landmark noise that leaves about 2 degrees (100 px) of error after calibration.
NOISE = 2.5

GRID = [(fx * SCREEN[0], fy * SCREEN[1]) for fy in (0.12, 0.37, 0.63, 0.88) for fx in (0.1, 0.3, 0.5, 0.7, 0.9)]
CENTRE = (SCREEN[0] / 2, SCREEN[1] / 2)


class Pose:
    """Where the head is (mm from the camera; x right, y down, z away from the screen) and how it is turned."""

    def __init__(self, x=0.0, y=-60.0, z=560.0, yaw=0.0, pitch=0.0):
        self.t = np.array([x, y, z], dtype=float)
        self.yaw, self.pitch = yaw, pitch
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        self.r = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])

    def swayed(self, rng) -> "Pose":
        """The same posture a moment later."""
        x, y, z = self.t + rng.normal(0, SWAY_MM, 3)
        return Pose(x, y, z, self.yaw + rng.normal(0, SWAY_ANGLE), self.pitch + rng.normal(0, SWAY_ANGLE))

    def seen(self, in_head) -> np.ndarray:
        """Where the camera sees a point given in head coordinates, in image pixels."""
        return _project(self.t + self.r @ np.asarray(in_head, dtype=float))


SAME = Pose()
# The posture changes the accuracy research measured.
HEAD_RIGHT_30MM = Pose(x=30)
YAW_6DEG = Pose(yaw=np.radians(6))
PITCH_5DEG = Pose(pitch=np.radians(5))
COMBINED = Pose(x=25, y=-75, z=520, yaw=np.radians(4), pitch=np.radians(-3))
# Ordinary shifting about in the chair.
HEAD_RIGHT_10MM = Pose(x=10)
LEAN_IN_30MM = Pose(z=530)


def _to_world(point) -> np.ndarray:
    return np.array([(point[0] - SCREEN[0] / 2) * MM_PER_PX, CAMERA_ABOVE_MM + point[1] * MM_PER_PX, 0.0])


def _project(world) -> np.ndarray:
    return np.array([IMAGE_W / 2 - FOCAL_PX * world[0] / world[2], IMAGE_H / 2 + FOCAL_PX * world[1] / world[2]])


def landmarks(target, pose: Pose, rng, noise=NOISE, iris_bias=(0.0, 0.0)) -> np.ndarray:
    """The (478, 2) landmark pixels of one camera frame while the eyes are on `target`."""
    iris_sd, landmark_sd = 0.35 * noise, 0.45 * noise
    looked_at = _to_world(target)
    pts = np.zeros((N_LANDMARKS, 2))
    for k, (eye, side) in enumerate(zip(EYES, (-1.0, 1.0))):
        eye_in_head = np.array([side * HALF_EYE_DISTANCE_MM, 0.0, 0.0])
        eyeball = pose.t + pose.r @ eye_in_head
        sight = pose.r.T @ ((looked_at - eyeball) / np.linalg.norm(looked_at - eyeball))
        ck, sk = np.cos(side * KAPPA), np.sin(side * KAPPA)
        axis = np.array([ck * sight[0] + sk * sight[2], sight[1], -sk * sight[0] + ck * sight[2]])
        around_the_eye = {
            eye["corners"][0]: [-HALF_EYE_WIDTH_MM, 0.0, -9.0],
            eye["corners"][1]: [HALF_EYE_WIDTH_MM, 0.0, -9.0],
            eye["lids"][0]: [0.0, -5.5 + 8.0 * axis[1], -11.0],
            eye["lids"][1]: [0.0, 4.5 + 2.0 * axis[1], -11.0],
        }
        for index, offset in around_the_eye.items():
            pts[index] = pose.seen(eye_in_head + offset) + rng.normal(0, landmark_sd, 2)
        iris = pose.seen(eye_in_head + EYE_RADIUS_MM * axis)
        pts[IRIS_CENTERS[k]] = iris + rng.normal(0, iris_sd, 2) + np.asarray(iris_bias)
    pts[NOSE_TIP] = pose.seen([0.0, 30.0, -30.0]) + rng.normal(0, landmark_sd, 2)
    return pts


def fixation(target, pose: Pose, rng, frames=30, noise=NOISE) -> np.ndarray:
    """Feature vectors for `frames` camera frames of one look at `target`.

    Each look lands a little off (the same small error on every frame of it),
    which is what keeps a real calibration from being as good as its frame
    noise alone would allow.
    """
    bias = rng.normal(0, 0.15 * noise, 2)
    out = []
    for _ in range(frames):
        f = extract_features(landmarks(target, pose.swayed(rng), rng, noise, bias), IMAGE_W, IMAGE_H)
        if f is not None:
            out.append(f)
    return np.array(out)


def calibrate(rng, pose: Pose = SAME, noise=NOISE) -> CalibrationSession:
    """Run a whole calibration session at 30 fps with the head in `pose`."""
    session = CalibrationSession(*SCREEN)
    t = 50.0
    session.start(t)
    slot, bias = -1, np.zeros(2)
    while not session.done:
        target = session.current_target()
        if session.index != slot:  # the eyes land on a new dot
            slot, bias = session.index, rng.normal(0, 0.15 * noise, 2)
        if session.phase(t)[0] == "collect":
            f = extract_features(landmarks(target, pose.swayed(rng), rng, noise, bias), IMAGE_W, IMAGE_H)
            if f is not None:
                session.feed(t, f)
        t += 1 / FPS
        session.tick(t)
    return session


def grid_error(model, pose: Pose, rng, offset=(0.0, 0.0), noise=NOISE) -> float:
    """Mean distance from each point of a 5 x 4 grid to the median prediction of a short look at it."""
    errors = []
    for target in GRID:
        predicted = np.median(model.predict(fixation(target, pose, rng, 10, noise)), axis=0) + offset
        errors.append(float(np.hypot(*(predicted - target))))
    return float(np.mean(errors))
