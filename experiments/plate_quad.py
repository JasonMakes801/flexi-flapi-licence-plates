"""Fit a plate's four corners inside a detector box, with OpenCV.

The detector gives an axis-aligned box. A plate seen at an angle is a
trapezoid inside it, so to occlude just the plate (and pixelate it in its own
perspective) we fit the quadrilateral: threshold the bright plate against its
surroundings, take the component under the box centre, then reduce its convex
hull to four corners. If nothing plate-like is found, the caller falls back to
the padded box, so a plate is never left uncovered.

Deterministic, no model, about a millisecond per plate.
"""

from __future__ import annotations

import cv2
import numpy as np

PAD = 0.15                 # search area around the box, as a fraction of its size
ASPECT = (1.2, 7.0)        # plate width/height range (square bike plates to long EU ones)
FILL = (0.35, 1.6)         # fitted area relative to the detector box
RECT = 0.75                # contour area / its min-area rectangle: how rectangular


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Return corners as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])


def _four_corners(hull: np.ndarray) -> np.ndarray:
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.04, 0.06, 0.08, 0.1):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)   # rotated rectangle


def fit_quad(frame: np.ndarray, box) -> tuple[np.ndarray | None, str]:
    """frame: HxWx3 uint8 RGB. box: x0, y0, x1, y1 in pixels.
    Returns (4x2 corners in frame pixels, "fit") or (None, reason)."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    H, W = frame.shape[:2]
    cx0, cy0 = int(max(0, x0 - PAD * bw)), int(max(0, y0 - PAD * bh))
    cx1, cy1 = int(min(W, x1 + PAD * bw)), int(min(H, y1 + PAD * bh))
    crop = frame[cy0:cy1, cx0:cx1]
    if crop.size == 0 or bw < 8 or bh < 4:
        return None, "too small"
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    k = max(3, int(min(bw, bh) * 0.12) | 1)            # closes the gaps the characters leave
    centre = np.array([(x0 + x1) / 2 - cx0, (y0 + y1) / 2 - cy0])
    best, best_score = None, -1.0
    for invert in (False, True):                        # light plates, then dark plates
        _, th = cv2.threshold(gray, 0, 255,
                              (cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY) | cv2.THRESH_OTSU)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.pointPolygonTest(c, tuple(map(float, centre)), False) < 0:
                continue                                # must sit under the box centre
            hull = cv2.convexHull(c)
            (_, _), (rw, rh), _ = cv2.minAreaRect(hull)
            if rw < 2 or rh < 2:
                continue
            area = cv2.contourArea(hull)
            aspect = max(rw, rh) / min(rw, rh)
            fill = area / (bw * bh)
            rect = area / (rw * rh)
            if not (ASPECT[0] <= aspect <= ASPECT[1] and FILL[0] <= fill <= FILL[1] and rect >= RECT):
                continue
            score = rect - abs(1 - fill) * 0.5          # rectangular, and about the box's size
            if score > best_score:
                best, best_score = hull, score
    if best is None:
        return None, "no plate-like shape"
    quad = order_corners(_four_corners(best)) + np.array([cx0, cy0], dtype=np.float32)
    return quad, "fit"
