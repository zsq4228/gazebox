"""Screen capture and image helpers."""

from __future__ import annotations

import numpy as np

from gazebox.selection import Rect


def grab_primary() -> np.ndarray:
    """Full screenshot of the primary display as an (H, W, 3) RGB array in physical pixels.

    On macOS the terminal running gazebox needs Screen Recording permission;
    without it the capture comes back as wallpaper only.
    """
    import mss

    with mss.MSS() as sct:
        shot = sct.grab(sct.monitors[1])
        bgra = np.asarray(shot)
    return np.ascontiguousarray(bgra[:, :, 2::-1])


def grab_part(rect: Rect) -> np.ndarray:
    """What the primary display shows in `rect` now, as an RGB array: the pixels `crop` cuts from `grab_primary()`.

    `rect` is in logical pixels from the display's top left corner. Only
    that part is asked for, so what a grab costs goes with the size of the
    part and not with the size of the screen: copying the pixels and
    putting them in order is most of that cost, and a look under a marker
    needs a few hundredths of them. What hangs over the edge of the display
    is left out, as `crop` leaves it out. ValueError when nothing of `rect`
    is on the display.
    """
    import mss

    with mss.MSS() as sct:
        display = sct.monitors[1]
        x0, y0 = max(0, int(rect.x)), max(0, int(rect.y))
        x1 = min(int(display["width"]), int(rect.x + rect.w))
        y1 = min(int(display["height"]), int(rect.y + rect.h))
        if x1 <= x0 or y1 <= y0:
            raise ValueError("that part of the screen is not on the display")
        area = {"left": display["left"] + x0, "top": display["top"] + y0, "width": x1 - x0, "height": y1 - y0}
        bgra = np.asarray(sct.grab(area))
    return np.ascontiguousarray(bgra[:, :, 2::-1])


def crop(frame: np.ndarray, rect: Rect, scale: float) -> np.ndarray:
    """Cut a logical-pixel rect out of a physical-pixel frame (Retina scale is usually 2)."""
    h, w = frame.shape[:2]
    x0 = int(np.clip(round(rect.x * scale), 0, w))
    y0 = int(np.clip(round(rect.y * scale), 0, h))
    x1 = int(np.clip(round((rect.x + rect.w) * scale), x0, w))
    y1 = int(np.clip(round((rect.y + rect.h) * scale), y0, h))
    return np.ascontiguousarray(frame[y0:y1, x0:x1])


def encode_png(rgb: np.ndarray) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def encode_jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    """JPEG bytes: a fraction of a PNG's size, for images kept to be looked at and not to be exact."""
    import cv2

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def resize_to_fit(rgb: np.ndarray, max_edge: int) -> tuple[np.ndarray, float]:
    """Downscale so the long edge is at most max_edge. Returns (image, factor <= 1)."""
    h, w = rgb.shape[:2]
    factor = min(1.0, max_edge / max(h, w))
    if factor >= 1.0:
        return rgb, 1.0
    import cv2

    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), factor
