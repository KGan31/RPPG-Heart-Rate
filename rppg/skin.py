"""Skin segmentation and per-pixel quality masking.

Classic image-domain work, and a real accuracy lever rather than a formality: a
face-bounding ROI includes eyebrows, nostrils, lips and background at its edges,
none of which carry a pulse, and all of which dilute the spatial mean. The
ablation study measures exactly how much that dilution costs.

Two colour-space rules are provided so the report can compare them, plus a
quality mask that discards pixels the sensor has rendered unusable.
"""

from __future__ import annotations

import cv2
import numpy as np


def skin_mask_ycrcb(
    bgr: np.ndarray,
    cr_range: tuple[int, int] = (133, 173),
    cb_range: tuple[int, int] = (77, 127),
) -> np.ndarray:
    """Threshold in YCrCb — the standard rule from Chai & Ngan (1999).

    Chrominance is separated from luminance in this space, so the rule is
    largely invariant to how brightly the face is lit, and the same thresholds
    hold across a usefully wide range of skin tones.
    """
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    _, cr, cb = cv2.split(ycrcb)
    mask = (
        (cr >= cr_range[0]) & (cr <= cr_range[1])
        & (cb >= cb_range[0]) & (cb <= cb_range[1])
    )
    return mask.astype(np.uint8) * 255


def skin_mask_hsv(
    bgr: np.ndarray,
    hue_range: tuple[int, int] = (0, 25),
    sat_range: tuple[int, int] = (40, 255),
    val_range: tuple[int, int] = (60, 255),
) -> np.ndarray:
    """Threshold in HSV. Included as the comparison arm for the segmentation study.

    Generally the weaker rule of the two: skin hue wraps around the red end of
    the circle, and the saturation floor tends to reject highlights on lighter
    skin and shadowed regions on darker skin.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lower = np.array([hue_range[0], sat_range[0], val_range[0]], dtype=np.uint8)
    upper = np.array([hue_range[1], sat_range[1], val_range[1]], dtype=np.uint8)
    return cv2.inRange(hsv, lower, upper)


def clean_mask(mask: np.ndarray, kernel_size: int = 5, iterations: int = 2) -> np.ndarray:
    """Morphological open then close.

    Opening removes isolated speckle (stray pixels that pass the colour rule);
    closing fills small holes left by specular highlights and facial hair. Order
    matters: closing first would grow the speckle before it could be removed.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=iterations)


def quality_mask(
    bgr: np.ndarray,
    low: int = 15,
    high: int = 240,
) -> np.ndarray:
    """Reject pixels that are clipped in any channel.

    A saturated pixel is pinned at the sensor's ceiling and physically cannot
    vary with blood volume, so it contributes a flat line to the spatial mean —
    pure dilution. Under-exposed pixels are dominated by sensor noise. Both are
    common on the forehead under a bright overhead light.
    """
    channel_ok = (bgr > low) & (bgr < high)
    return (channel_ok.all(axis=2).astype(np.uint8)) * 255


def combined_mask(
    bgr: np.ndarray,
    roi_mask: np.ndarray | None = None,
    method: str = "ycrcb",
    morphology: bool = True,
    quality: bool = True,
) -> np.ndarray:
    """Build the final per-pixel mask used for spatial pooling.

    Each stage is a separate flag so `scripts/run_benchmark.py` can ablate them
    independently, which is the point of the preprocessing study.
    """
    if method == "ycrcb":
        mask = skin_mask_ycrcb(bgr)
    elif method == "hsv":
        mask = skin_mask_hsv(bgr)
    elif method == "none":
        mask = np.full(bgr.shape[:2], 255, dtype=np.uint8)
    else:
        raise ValueError(f"unknown skin method {method!r}; expected ycrcb, hsv or none")

    if morphology and method != "none":
        mask = clean_mask(mask)
    if quality:
        mask = cv2.bitwise_and(mask, quality_mask(bgr))
    if roi_mask is not None:
        mask = cv2.bitwise_and(mask, roi_mask)
    return mask


def mask_coverage(mask: np.ndarray) -> float:
    """Fraction of the frame retained. Logged per video as a sanity check —
    a coverage collapse means segmentation failed, not that the pulse vanished."""
    if mask.size == 0:
        return 0.0
    return float(np.count_nonzero(mask) / mask.size)
