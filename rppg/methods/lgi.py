"""LGI — Pilz, Zaunseder, Krajewski & Blazek (2018),
"Local Group Invariance for Heart Rate Estimation from Face Videos in the Wild",
CVPR Workshops 2018.

The feature-space transform of the paper:

1. ``x(t)``: the raw spatial expectation of the skin pixels' RGB values (eq. 2).
   No temporal normalisation and no mean removal.
2. ``C = (1/l) Σ xᵢ xᵢᵀ``: the second-moment matrix of the observations (eq. 7),
   and its eigen-decomposition (eq. 8). It is *not* mean-centred: the paper's
   Fig. 3 notes that its plotted features were "centered for visualization
   purpose" only.
3. ``P = I − V Vᵀ`` with corank 1, where V is the leading eigenvector (eq. 9),
   estimated over the whole observation (``lim l→∞``), and ``x̃ = P·x`` (eq. 10).

Why no centring matters: for uncentred raw RGB the leading eigenvector is the
mean skin-colour direction. Brightness changes from shading, head motion and
illumination scale the whole colour vector, so they move ``x`` along that
direction and ``P`` removes them, which is the paper's stated purpose ("the
major load of nuisance factors", Fig. 3). Centring the data first would instead
make V the direction of largest *temporal* variance, which on a still subject is
the pulse itself.

Pulse read-out: the green row of ``x̃``. The paper goes on to an SE(3)
normalisation (eq. 12–22) that places ``x̃`` on the unit circle for its
stochastic-oscillator HR model (eq. 23–31). That model is an HR tracker, not a
pulse extractor, and the paper leaves its parameters (window intervals,
frequency grid, transition matrix) unspecified, so neither part is implemented
here. The green-row read-out matches the widely used reference implementation
(pyVHR ``cpu_LGI``, which cites this paper). The authors' public repository
contains only the dataset. HR is then estimated by the same spectral peak as for
every other method, so results are "LGI feature transform" results and are not
directly comparable to the paper's Table 1.
"""

from __future__ import annotations

import numpy as np

from .. import HR_BAND_HZ
from ..filters import bandpass


def lgi_projection(rgb: np.ndarray) -> np.ndarray:
    """Eq. 7–10: return ``x̃ = P·x`` with shape (3, T) for a raw (T, 3) RGB trace."""
    x = np.asarray(rgb, dtype=float).T                # (3, T), raw: eq. 2
    c = (x @ x.T) / x.shape[1]                         # eq. 7, uncentred
    _, eigvecs = np.linalg.eigh(c)                     # eq. 8, ascending order
    v = eigvecs[:, -1:]                                # leading eigenvector
    p = np.eye(3) - v @ v.T                            # eq. 9, corank 1
    return p @ x                                       # eq. 10


def lgi(rgb: np.ndarray, fps: float, band: tuple[float, float] = HR_BAND_HZ) -> np.ndarray:
    """Local group invariance pulse signal: the green row of the projected trace."""
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"expected (T, 3) RGB trace, got shape {rgb.shape}")

    projected = lgi_projection(rgb)
    # The paper band-filters every method's output before spectral analysis (§4).
    return bandpass(projected[1], fps, band=band)
