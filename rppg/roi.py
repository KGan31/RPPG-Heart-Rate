"""Region-of-interest definition.

The choice of ROI is one of the two variables the original-research component
studies (the other is preprocessing), so several definitions are provided behind
a common interface and selected by name from the config.

Landmark indices are MediaPipe FaceMesh's 468-point topology (the iris
refinement adds ten further points that these regions do not use). Regions were
chosen for perfusion and stability: the forehead and the malar (upper cheek)
areas are the standard choices in the literature because they are well
vascularized, comparatively flat, and free of the deformation that talking
introduces around the mouth.
"""

from __future__ import annotations

import cv2
import numpy as np

# MediaPipe FaceMesh landmark groups bounding each region.
_FOREHEAD = [10, 67, 69, 104, 108, 151, 337, 333, 299, 297, 338]
_LEFT_CHEEK = [117, 118, 119, 120, 100, 142, 205, 206, 207, 187, 123]
_RIGHT_CHEEK = [346, 347, 348, 349, 329, 371, 425, 426, 427, 411, 352]
_NOSE = [1, 2, 98, 327, 168, 6, 195, 5, 4]

LANDMARK_REGIONS = {
    "forehead": _FOREHEAD,
    "left_cheek": _LEFT_CHEEK,
    "right_cheek": _RIGHT_CHEEK,
    "nose": _NOSE,
    "cheeks": _LEFT_CHEEK + _RIGHT_CHEEK,
}


def bbox_roi(
    bbox: tuple[int, int, int, int],
    shape: tuple[int, int],
    region: str = "forehead",
) -> np.ndarray:
    """Rectangular ROI as fractions of the face bounding box.

    The coarse fallback used when only a bounding box is available. Fractions
    follow the common convention in the rPPG literature (e.g. Poh 2010 uses the
    middle 60% of the box width to avoid including background at the edges).
    """
    x, y, w, h = bbox
    height, width = shape[:2]

    if region == "forehead":
        rx, ry, rw, rh = x + 0.25 * w, y + 0.08 * h, 0.5 * w, 0.18 * h
    elif region == "cheeks":
        rx, ry, rw, rh = x + 0.15 * w, y + 0.45 * h, 0.7 * w, 0.25 * h
    elif region == "full":
        rx, ry, rw, rh = x + 0.2 * w, y + 0.1 * h, 0.6 * w, 0.8 * h
    else:
        raise ValueError(f"unknown bbox region {region!r}")

    mask = np.zeros((height, width), dtype=np.uint8)
    x0, y0 = max(0, int(rx)), max(0, int(ry))
    x1, y1 = min(width, int(rx + rw)), min(height, int(ry + rh))
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = 255
    return mask


def landmark_roi(
    landmarks: np.ndarray,
    shape: tuple[int, int],
    region: str = "forehead",
) -> np.ndarray:
    """Polygonal ROI from FaceMesh landmarks.

    A convex hull of the region's landmarks is filled. Because the polygon is
    defined in face-relative terms it deforms with the face, which keeps the
    sampled skin patch consistent under rotation — the property that rectangular
    ROIs lack and the reason they degrade under head motion.
    """
    if region not in LANDMARK_REGIONS:
        raise ValueError(
            f"unknown landmark region {region!r}; "
            f"expected one of {sorted(LANDMARK_REGIONS)}"
        )

    height, width = shape[:2]
    points = landmarks[LANDMARK_REGIONS[region]].astype(np.int32)
    hull = cv2.convexHull(points)

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    return mask


def build_roi_mask(
    face,
    shape: tuple[int, int],
    region: str = "forehead",
) -> np.ndarray | None:
    """Dispatch to the landmark ROI when available, else the bbox ROI."""
    if not face.found:
        return None
    if face.landmarks is not None and region in LANDMARK_REGIONS:
        return landmark_roi(face.landmarks, shape, region)
    if face.bbox is not None:
        bbox_region = region if region in ("forehead", "cheeks", "full") else "full"
        return bbox_roi(face.bbox, shape, bbox_region)
    return None


def grid_subrois(
    mask: np.ndarray,
    rows: int = 5,
    cols: int = 5,
    min_pixels: int = 30,
) -> list[tuple[int, np.ndarray]]:
    """Split an ROI mask into a grid of sub-regions.

    This is the basis of the quality-weighted pooling experiment and of the
    per-region SNR map: extracting a trace per cell lets us ask which parts of
    the face actually carry the pulse, instead of assuming a single mean over
    the whole region is optimal.

    Returns (cell_index, cell_mask) for cells with enough pixels to be worth
    averaging; sparse cells are dropped because their means are dominated by noise.
    """
    height, width = mask.shape[:2]
    ys = np.nonzero(mask.any(axis=1))[0]
    xs = np.nonzero(mask.any(axis=0))[0]
    if ys.size == 0 or xs.size == 0:
        return []

    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1

    cells: list[tuple[int, np.ndarray]] = []
    row_edges = np.linspace(y0, y1, rows + 1).astype(int)
    col_edges = np.linspace(x0, x1, cols + 1).astype(int)

    for r in range(rows):
        for c in range(cols):
            cell = np.zeros((height, width), dtype=np.uint8)
            cell[row_edges[r]:row_edges[r + 1], col_edges[c]:col_edges[c + 1]] = 255
            cell = cv2.bitwise_and(cell, mask)
            if np.count_nonzero(cell) >= min_pixels:
                cells.append((r * cols + c, cell))
    return cells
