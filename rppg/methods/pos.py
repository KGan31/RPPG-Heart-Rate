"""POS — Wang, den Brinker, Stuijk & de Haan (2017),
"Algorithmic principles of remote PPG".

POS defines a *plane orthogonal to the skin-tone direction* in temporally
normalized RGB space and projects onto it. Where CHROM fixes its projection
coefficients in advance, POS derives them from the skin-tone model, which makes
it the better-conditioned method in practice and the usual top performer among
the hand-designed algorithms.

    S1 = 0*Rn + 1*Gn - 1*Bn
    S2 = -2*Rn + 1*Gn + 1*Bn
    h  = S1 + (std(S1)/std(S2)) * S2

The alpha-tuned combination plays the same role as in CHROM: it cancels the
residual intensity/specular component shared by the two projections.
"""
# Verified this code implementation

from __future__ import annotations

import numpy as np

from .. import HR_BAND_HZ
from ..filters import bandpass

# Projection onto the plane orthogonal to the standardized skin-tone vector.
_PROJECTION = np.array([[0.0, 1.0, -1.0],
                        [-2.0, 1.0, 1.0]])


def pos(
    rgb: np.ndarray,
    fps: float,
    band: tuple[float, float] = HR_BAND_HZ,
    window_s: float = 1.6,
    apply_bandpass: bool = True,
) -> np.ndarray:
    """POS with the paper's sliding-window overlap-add construction.

    Unlike CHROM this slides one sample at a time and adds only the mean-removed
    window, which is the formulation given in the paper's Algorithm 1.
    """
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"expected (T, 3) RGB trace, got shape {rgb.shape}")

    n = rgb.shape[0]
    win_len = int(round(window_s * fps))
    if win_len < 2:
        raise ValueError(f"window_s={window_s} is too short at fps={fps}")

    out = np.zeros(n)
    if win_len > n:
        win_len = n

    for end in range(win_len, n + 1):
        start = end - win_len
        window = rgb[start:end]

        # Temporal normalization: divide by the window mean per channel.
        mean = np.mean(window, axis=0)
        mean[mean == 0] = 1e-9
        rgb_n = window / mean

        # Project onto the two-dimensional plane. (2, win_len)
        s = _PROJECTION @ rgb_n.T
        s1, s2 = s[0], s[1]

        std2 = float(np.std(s2))
        alpha = (float(np.std(s1)) / std2) if std2 > 1e-9 else 0.0
        h = s1 + alpha * s2

        # Overlap-add the mean-removed window.
        out[start:end] += h - np.mean(h)

    if apply_bandpass:
        out = bandpass(out, fps, band=band)
    return out
