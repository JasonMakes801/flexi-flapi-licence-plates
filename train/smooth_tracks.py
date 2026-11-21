"""Smooth plate corners over a shot: the FLAPI side's tracking step.

Per frame we have four fitted corners (often with one corner jumping on a
single frame). Over the whole shot, per corner coordinate:
  1. fill short gaps (missed frames) by linear interpolation,
  2. centred moving median (removes one-frame jumps without smearing them),
  3. centred moving average (takes out the remaining wobble).
Centred windows look both ways, which only an offline pass over the whole shot
can do. That is FLAPI's job here, not the effect's.
"""

from __future__ import annotations

import numpy as np

MEDIAN_WIN = 7
MEAN_WIN = 5
MAX_GAP = 6        # frames: longer gaps stay empty (plate really gone)


def _fill_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    x = x.copy()
    ok = ~np.isnan(x)
    idx = np.arange(len(x))
    if ok.sum() < 2:
        return x
    filled = np.interp(idx, idx[ok], x[ok])
    run = 0
    for i in range(len(x)):                      # only fill gaps inside the track, and short ones
        if ok[i]:
            if 0 < run <= max_gap and i - run - 1 >= 0:
                x[i - run:i] = filled[i - run:i]
            run = 0
        else:
            run += 1
    return x


def _centred(x: np.ndarray, win: int, fn) -> np.ndarray:
    out = np.full_like(x, np.nan)
    h = win // 2
    for i in range(len(x)):
        if np.isnan(x[i]):
            continue
        w = x[max(0, i - h):i + h + 1]
        w = w[~np.isnan(w)]
        out[i] = fn(w)
    return out


def smooth_track(quads: list[np.ndarray | None]) -> list[np.ndarray | None]:
    """quads: per frame a 4x2 array of corners, or None. Same shape out."""
    a = np.full((len(quads), 4, 2), np.nan, dtype=np.float64)
    for i, q in enumerate(quads):
        if q is not None:
            a[i] = q
    for c in range(4):
        for k in range(2):
            s = _fill_gaps(a[:, c, k], MAX_GAP)
            s = _centred(s, MEDIAN_WIN, np.median)
            a[:, c, k] = _centred(s, MEAN_WIN, np.mean)
    return [None if np.isnan(f).any() else f for f in a]
