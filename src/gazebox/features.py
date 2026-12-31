"""Turn MediaPipe face landmarks into a small gaze feature vector.

Features per frame (all scale free):
  h_a, v_a, h_b, v_b  iris offset from each eye's centre, in eye widths, along the
                      eye axis (h) and perpendicular to it (v)
  face_x, face_y      where the face sits in the camera image (0..1)
  yaw, pitch          nose tip offset from the eyes' midpoint, in inter-eye distances

The regression in model.py maps these to screen coordinates.
"""

from __future__ import annotations

import numpy as np

# Indices in MediaPipe's 478-point face mesh (468-477 are the irises).
EYES = (
    {"corners": (33, 133), "lids": (159, 145)},
    {"corners": (362, 263), "lids": (386, 374)},
)
IRIS_CENTERS = (468, 473)
NOSE_TIP = 1
N_LANDMARKS = 478
FEATURE_NAMES = ("h_a", "v_a", "h_b", "v_b", "face_x", "face_y", "yaw", "pitch")
HEAD_FEATURES = slice(4, 8)  # where the head is and how it is turned
# Lid gap / eye width below this counts as a blink and the frame is dropped.
BLINK_OPENNESS = 0.12


def _axis(p1: np.ndarray, p2: np.ndarray):
    """Unit axis from p1 to p2, always pointing right in the image, plus its normal."""
    if p2[0] < p1[0]:
        p1, p2 = p2, p1
    d = p2 - p1
    length = float(np.hypot(d[0], d[1]))
    if length < 1e-6:
        return None
    u = d / length
    n = np.array([-u[1], u[0]])  # points down in image coordinates
    return u, n, length


def extract_features(pts: np.ndarray, image_w: int, image_h: int) -> np.ndarray | None:
    """pts: (478, 2) landmark positions in image pixels. Returns None for unusable frames."""
    if pts.ndim != 2 or pts.shape[0] < N_LANDMARKS:
        return None

    eyes = []
    for eye in EYES:
        c1, c2 = pts[eye["corners"][0]], pts[eye["corners"][1]]
        ax = _axis(c1, c2)
        if ax is None:
            return None
        u, n, width = ax
        top, bottom = pts[eye["lids"][0]], pts[eye["lids"][1]]
        if float(np.hypot(*(top - bottom))) / width < BLINK_OPENNESS:
            return None
        eyes.append(((c1 + c2) / 2, u, n, width))

    # Pair each iris with the nearest eye, so the index convention doesn't matter.
    iris = [pts[i] for i in IRIS_CENTERS]
    straight = np.hypot(*(iris[0] - eyes[0][0])) + np.hypot(*(iris[1] - eyes[1][0]))
    crossed = np.hypot(*(iris[0] - eyes[1][0])) + np.hypot(*(iris[1] - eyes[0][0]))
    if crossed < straight:
        iris.reverse()

    feats: list[float] = []
    for (mid, u, n, width), c in zip(eyes, iris):
        d = c - mid
        feats += [float(d @ u) / width, float(d @ n) / width]

    head = _axis(eyes[0][0], eyes[1][0])
    if head is None:
        return None
    u, n, iod = head
    centre = (eyes[0][0] + eyes[1][0]) / 2
    nose = pts[NOSE_TIP] - centre
    feats += [
        float(centre[0]) / image_w,
        float(centre[1]) / image_h,
        float(nose @ u) / iod,
        float(nose @ n) / iod,
    ]
    return np.array(feats, dtype=float)
