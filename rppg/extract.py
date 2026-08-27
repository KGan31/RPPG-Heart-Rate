"""Spatial pooling: frames plus masks to a (T, 3) RGB trace.

This is the bridge between the image-processing front end and the temporal back
end. The pooling rule is itself an experimental variable — the plain mean is the
universal default, but the quality-weighted variants are what the ROI study
compares it against.
"""

from __future__ import annotations

import numpy as np


def spatial_mean(bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Mean RGB over the masked pixels. Returns [R, G, B].

    Averaging over thousands of pixels is what makes rPPG possible at all: the
    per-pixel colour change from blood volume is far below the sensor's noise
    floor, and the mean suppresses that independent noise by roughly sqrt(N)
    while the pulse, being common to every skin pixel, survives intact.
    """
    if mask is None:
        mean_bgr = bgr.reshape(-1, 3).mean(axis=0)
    else:
        selected = bgr[mask > 0]
        if selected.size == 0:
            return np.array([np.nan, np.nan, np.nan])
        mean_bgr = selected.mean(axis=0)
    return mean_bgr[::-1].astype(float)      # BGR -> RGB


def spatial_median(bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Median RGB over masked pixels.

    More robust than the mean to a few extreme pixels (a specular glint, a stray
    hair crossing the ROI), at the cost of being a less efficient estimator when
    the mask is already clean.
    """
    if mask is None:
        selected = bgr.reshape(-1, 3)
    else:
        selected = bgr[mask > 0]
    if selected.size == 0:
        return np.array([np.nan, np.nan, np.nan])
    return np.median(selected, axis=0)[::-1].astype(float)


def interpolate_gaps(trace: np.ndarray) -> np.ndarray:
    """Fill NaN rows (frames where detection or segmentation failed).

    Dropped frames must be filled rather than removed: deleting them would
    silently compress the time axis and bias every frequency estimate upward.
    Short gaps interpolate cleanly; long ones are reported by `gap_fraction`.
    """
    trace = np.asarray(trace, dtype=float).copy()
    n, channels = trace.shape
    index = np.arange(n)

    for c in range(channels):
        column = trace[:, c]
        valid = ~np.isnan(column)
        if valid.sum() == 0:
            raise ValueError(f"channel {c} has no valid frames; cannot interpolate")
        if valid.sum() < n:
            column[~valid] = np.interp(index[~valid], index[valid], column[valid])
            trace[:, c] = column
    return trace


def gap_fraction(trace: np.ndarray) -> float:
    """Fraction of frames that needed interpolation — a per-video quality flag."""
    if trace.size == 0:
        return 1.0
    return float(np.isnan(trace).any(axis=1).mean())
