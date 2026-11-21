"""Perspective mosaic: pixelate a plate in its own plane.

Flatten the plate (corners -> upright rectangle), pixelate it there, warp the
result back and composite it inside the plate's outline. The mosaic squares
follow the plate's angle, as if printed on it.
"""

from __future__ import annotations

import cv2
import numpy as np

BLOCKS_ACROSS = 9      # mosaic squares across the plate's width
GROW = 0.08            # enlarge the outline so plate edges are fully covered
SEAM = 0.35            # darken the edges between squares (0 = no seams), so it reads as tiles


def _grow(quad: np.ndarray, f: float) -> np.ndarray:
    c = quad.mean(0)
    return c + (quad - c) * (1 + f)


def mosaic_plate(frame: np.ndarray, quad: np.ndarray,
                 blocks: int = BLOCKS_ACROSS, grow: float = GROW) -> np.ndarray:
    """frame: HxWx3 uint8. quad: corners TL, TR, BR, BL in pixels. Returns a new frame."""
    q = _grow(quad.astype(np.float32), grow)
    w = int(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))
    h = int(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])))
    if w < 4 or h < 2 or cv2.contourArea(q) < 0.25 * w * h or not cv2.isContourConvex(q.astype(np.int32)):
        return frame                     # collapsed or twisted outline: leave the frame alone
    flat = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(q, flat)
    plate = cv2.warpPerspective(frame, M, (w, h), flags=cv2.INTER_AREA)
    bx = max(1, blocks)
    by = max(1, round(blocks * h / w))
    small = cv2.resize(plate, (bx, by), interpolation=cv2.INTER_AREA)
    pix = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    if SEAM > 0:                                       # thin dark lines between squares
        xs = (np.arange(w) * bx // w)
        ys = (np.arange(h) * by // h)
        edge_x = np.r_[False, xs[1:] != xs[:-1]]
        edge_y = np.r_[False, ys[1:] != ys[:-1]]
        lw = max(1, w // (bx * 14))
        for e, axis in ((edge_x, 1), (edge_y, 0)):
            idx = np.flatnonzero(e)
            for i in idx:
                sl = slice(max(0, i - lw), i + lw)
                if axis == 1:
                    pix[:, sl] *= 1 - SEAM
                else:
                    pix[sl, :] *= 1 - SEAM
    pix = pix.clip(0, 255).astype(np.uint8)
    H, W = frame.shape[:2]
    back = cv2.warpPerspective(pix, cv2.getPerspectiveTransform(flat, q), (W, H), flags=cv2.INTER_LINEAR)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(mask, q.astype(np.int32), 255)
    out = frame.copy()
    out[mask > 0] = back[mask > 0]
    return out
