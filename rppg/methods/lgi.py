"""LGI — Pilz, Zaunseder, Krajewski & Blazek (2018),
"Local Group Invariance for Heart Rate Estimation from Face Videos".

Seeks a representation invariant to the local transformations that motion
induces. The construction projects the temporally normalized colour trace into
the subspace defined by its own principal direction, using the projector

    P = I - u1 u1'      applied as   S = P X

where u1 is the leading left singular vector of the (3, T) colour matrix.

An important subtlety, and one worth stating because the naive reading gets it
backwards: u1 is the direction of greatest variance, and the pulse is *not*
generally that direction in real video — illumination and motion dominate, which
is precisely why removing u1 is useful. On a clean synthetic trace where the
pulse is the only source of variance, the same operation deletes the signal. The
project's test suite therefore exercises LGI with realistic nuisance variance
present, and the report notes that LGI is the method most sensitive to this
assumption being violated.

The pulse is read from the residual after projection, combined across channels
rather than taken from the green row alone, so that no assumption is made about
which channel survives the projection.
"""

from __future__ import annotations

import numpy as np

from .. import HR_BAND_HZ
from ..filters import bandpass


def lgi(rgb: np.ndarray, fps: float, band: tuple[float, float] = HR_BAND_HZ) -> np.ndarray:
    """Local group invariance: remove the dominant colour direction, keep the rest."""
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"expected (T, 3) RGB trace, got shape {rgb.shape}")

    # Temporal normalization by the per-channel mean, as in CHROM/POS: this
    # removes skin tone and exposure, leaving relative variation.
    mean = rgb.mean(axis=0)
    mean[mean == 0] = 1e-9
    x = (rgb / mean).T                       # (3, T)
    x = x - x.mean(axis=1, keepdims=True)

    # Leading left singular vector: the dominant colour direction.
    u, _, _ = np.linalg.svd(x, full_matrices=False)
    u1 = u[:, 0:1]

    # Project onto the subspace orthogonal to it.
    residual = (np.eye(3) - u1 @ u1.T) @ x   # (3, T)

    # Collapse the residual to one signal by taking its own leading component,
    # rather than assuming a fixed channel carries the pulse after projection.
    u_res, _, vt_res = np.linalg.svd(residual, full_matrices=False)
    pulse = vt_res[0]

    return bandpass(pulse, fps, band=band)
