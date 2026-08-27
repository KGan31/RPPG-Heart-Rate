"""Frame-level image preprocessing.

Each operation here is an independently toggleable stage in the ablation study.
They act on the frame before spatial pooling, and every one targets a specific
physical nuisance that competes with the pulse signal.
"""

from __future__ import annotations

import cv2
import numpy as np


def gray_world(bgr: np.ndarray) -> np.ndarray:
    """Gray-world white balance.

    Assumes the average of a scene is achromatic and rescales each channel to
    enforce it. This removes slow global colour casts — a cloud passing the
    window, someone's monitor changing — that would otherwise appear in all
    three channels and be mistaken for a physiological signal.

    Note this is a *global* correction and cannot fix the spatially varying
    illumination that side-lighting produces; that is what makes the side-lit
    condition in the dataset a genuinely harder case.
    """
    frame = bgr.astype(np.float32)
    means = frame.reshape(-1, 3).mean(axis=0)
    means[means < 1e-6] = 1e-6
    gain = means.mean() / means
    return np.clip(frame * gain, 0, 255).astype(np.uint8)


def illumination_normalize(bgr: np.ndarray, ksize: int = 51) -> np.ndarray:
    """Divide out a large-scale illumination estimate (homomorphic-style).

    A heavy Gaussian blur approximates the illumination field; dividing by it
    leaves reflectance, which is where the blood-volume information lives. The
    kernel must be much larger than any skin feature, otherwise it starts
    removing the signal along with the shading.
    """
    if ksize % 2 == 0:
        ksize += 1
    frame = bgr.astype(np.float32) + 1.0
    illumination = cv2.GaussianBlur(frame, (ksize, ksize), 0)
    illumination[illumination < 1e-6] = 1e-6
    reflectance = frame / illumination
    return np.clip(reflectance * 128.0, 0, 255).astype(np.uint8)


def clahe_luminance(bgr: np.ndarray, clip_limit: float = 2.0,
                    tile_grid: int = 8) -> np.ndarray:
    """CLAHE on the luminance channel only.

    Applied in LAB so contrast is enhanced without touching chrominance — the
    chrominance is the signal, and equalizing it would distort the very ratios
    CHROM and POS depend on.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    return cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)


def apply_chain(bgr: np.ndarray, steps: list[str]) -> np.ndarray:
    """Apply named preprocessing steps in order, driven by the config file."""
    out = bgr
    for step in steps:
        if step == "gray_world":
            out = gray_world(out)
        elif step == "illumination":
            out = illumination_normalize(out)
        elif step == "clahe":
            out = clahe_luminance(out)
        elif step == "none":
            continue
        else:
            raise ValueError(f"unknown preprocessing step {step!r}")
    return out


def motion_magnitude(prev_gray: np.ndarray, gray: np.ndarray,
                     max_corners: int = 100) -> float:
    """Median optical-flow displacement between two frames, in pixels.

    Not a correction but a *measurement*: logging motion per frame lets the
    report plot error against how much the subject actually moved, which turns
    "POS is more motion-robust" from a claim into a curve.
    """
    corners = cv2.goodFeaturesToTrack(prev_gray, maxCorners=max_corners,
                                      qualityLevel=0.01, minDistance=5)
    if corners is None or len(corners) == 0:
        return 0.0

    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, corners, None)
    if nxt is None or status is None:
        return 0.0

    ok = status.ravel() == 1
    if ok.sum() == 0:
        return 0.0
    displacement = np.linalg.norm(nxt[ok] - corners[ok], axis=-1)
    return float(np.median(displacement))
