"""CHROM — de Haan & Jeanne (2013), "Robust pulse rate from chrominance-based rPPG".

The key idea: specular reflection (glare, motion-induced lighting change) is
white, so it moves all three channels together. Two chrominance signals built to
be orthogonal to that white direction therefore carry the pulse while cancelling
much of the motion artefact.

    Xs = 3R - 2G
    Ys = 1.5R + G - 1.5B

Both are bandpassed, then combined as S = Xs - alpha*Ys with
alpha = std(Xs)/std(Ys). The alpha tuning is what removes the residual specular
component: it scales Ys so the shared distortion cancels in the subtraction.

Processing is windowed with overlap-add because alpha is only stationary over a
short interval — lighting and pose change over a minute-long recording, so a
single global alpha would be wrong nearly everywhere.
"""
# Verified this file implementation


from __future__ import annotations

import numpy as np

from .. import HR_BAND_HZ
from ..filters import bandpass


def _chrom_window(rgb_win: np.ndarray, fps: float, band: tuple[float, float]) -> np.ndarray:
    """CHROM applied to a single window, returning an unwindowed pulse signal."""
    # Temporal normalization by the per-channel mean. This removes skin tone and
    # exposure, leaving relative variation, which is what the projection assumes.
    mean = np.mean(rgb_win, axis=0)
    mean[mean == 0] = 1e-9
    rgb_n = rgb_win / mean

    r, g, b = rgb_n[:, 0], rgb_n[:, 1], rgb_n[:, 2]
    x_s = 3.0 * r - 2.0 * g
    y_s = 1.5 * r + g - 1.5 * b

    x_f = bandpass(x_s, fps, band=band)
    y_f = bandpass(y_s, fps, band=band)

    std_y = float(np.std(y_f))
    alpha = (float(np.std(x_f)) / std_y) if std_y > 1e-9 else 0.0
    return x_f - alpha * y_f


def chrom(
    rgb: np.ndarray,
    fps: float,
    band: tuple[float, float] = HR_BAND_HZ,
    window_s: float = 1.6,
    overlap: float = 0.5,
) -> np.ndarray:
    """Windowed CHROM with Hanning-weighted overlap-add.

    The 1.6 s window is the value used in the original paper; it is roughly two
    cardiac cycles, long enough to estimate alpha but short enough that the
    lighting conditions it assumes still hold.
    """
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"expected (T, 3) RGB trace, got shape {rgb.shape}")

    n = rgb.shape[0]
    win_len = int(round(window_s * fps))
    step = max(1, int(round(win_len * (1.0 - overlap))))

    # Too short to window: fall back to treating the whole trace as one window.
    if win_len >= n:
        return _chrom_window(rgb, fps, band)

    out = np.zeros(n)
    weight = np.zeros(n)
    hann = np.hanning(win_len)

    for start in range(0, n - win_len + 1, step):
        end = start + win_len
        pulse = _chrom_window(rgb[start:end], fps, band)
        # Normalizing each window before adding prevents a loud window (a motion
        # burst) from dominating the reconstruction of its quiet neighbours.
        std = float(np.std(pulse))
        if std > 1e-9:
            pulse = pulse / std
        out[start:end] += pulse * hann
        weight[start:end] += hann

    weight[weight < 1e-9] = 1.0
    return out / weight
