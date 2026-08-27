"""PBV — de Haan & van Leest (2014),
"Improved motion robustness of remote-PPG by using the blood volume pulse
signature".

Uses the fact that the pulse changes RGB along a *known, fixed* direction — the
blood-volume-pulse signature, an empirically measured property of haemoglobin
absorption under typical illuminants. Motion and lighting move the signal along
other directions, so constraining the solution to the signature direction
rejects them.

Solving for the weights that make the mixture align with that signature is a
small least-squares problem, which is why the whole method is a few lines.
"""

from __future__ import annotations

import numpy as np

from .. import HR_BAND_HZ
from ..filters import bandpass

# Normalized blood-volume pulse signature for typical broadband illumination,
# as reported in the paper.
_PBV_SIGNATURE = np.array([0.5123, 0.6017, 0.6120])


def pbv(rgb: np.ndarray, fps: float, band: tuple[float, float] = HR_BAND_HZ) -> np.ndarray:
    """Extract the pulse constrained to the blood-volume-pulse direction."""
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"expected (T, 3) RGB trace, got shape {rgb.shape}")

    # Temporal normalization, then zero-mean per channel.
    mean = rgb.mean(axis=0)
    mean[mean == 0] = 1e-9
    x = (rgb / mean).T          # (3, T)
    x = x - x.mean(axis=1, keepdims=True)

    # Weights w such that w' X aligns with the signature: solve (X X') w = pbv.
    covariance = x @ x.T
    try:
        weights = np.linalg.solve(covariance, _PBV_SIGNATURE)
    except np.linalg.LinAlgError:
        weights = np.linalg.pinv(covariance) @ _PBV_SIGNATURE

    pulse = weights @ x
    return bandpass(pulse, fps, band=band)
