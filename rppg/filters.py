"""Temporal filtering of raw RGB traces.

Every rPPG method in this project consumes a (T, 3) array of per-frame spatial
means and produces a 1-D pulse signal. The operations here are shared by all of
them, so keeping them in one place means an ablation only has to toggle a flag
rather than edit six method implementations.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from . import HR_BAND_HZ


def detrend(x: np.ndarray, lambda_: float = 100.0) -> np.ndarray:
    """Remove slow drift with the smoothness-priors method.

    Tarvainen et al. (2002), "An advanced detrending method with application to
    HRV analysis". Preferred over polynomial detrending in the rPPG literature
    because it has a flat passband and does not need an order chosen per video.

    Drift comes from the subject slowly shifting position and from lighting
    changing over the recording; both live well below the heart-rate band.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"detrend expects a 1-D signal, got shape {x.shape}")

    t = x.size
    if t < 3:
        return x - x.mean()

    identity = np.eye(t)
    # Second-order difference matrix (t-2, t).
    d2 = np.diff(identity, n=2, axis=0)
    # (I + lambda^2 D2' D2)^-1 applied as a high-pass residual.
    smooth = np.linalg.solve(identity + (lambda_ ** 2) * (d2.T @ d2), x)
    return x - smooth


def normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-9) -> np.ndarray:
    """Zero-mean, unit-variance along `axis`.

    CHROM and POS both assume zero-mean inputs before projection, and the
    per-channel scale is meaningless (it encodes skin tone and exposure, not
    pulse), so removing it is part of the algorithms rather than a convenience.
    """
    x = np.asarray(x, dtype=float)
    mean = np.mean(x, axis=axis, keepdims=True)
    std = np.std(x, axis=axis, keepdims=True)
    return (x - mean) / (std + eps)


def bandpass(
    x: np.ndarray,
    fps: float,
    band: tuple[float, float] = HR_BAND_HZ,
    order: int = 4,
    axis: int = -1,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass restricted to the plausible HR band.

    filtfilt is used rather than lfilter because a one-directional IIR filter
    introduces a frequency-dependent group delay, which would shift the pulse
    waveform and corrupt any later peak-to-peak timing analysis.
    """
    x = np.asarray(x, dtype=float)
    nyquist = 0.5 * fps
    low, high = band[0] / nyquist, band[1] / nyquist

    if not 0 < low < high < 1:
        raise ValueError(
            f"band {band} Hz is not realizable at fps={fps} "
            f"(Nyquist={nyquist:.2f} Hz); need 0 < low < high < Nyquist"
        )

    # filtfilt needs more samples than its padding length.
    min_len = 3 * (2 * order + 1)
    if x.shape[axis] <= min_len:
        raise ValueError(
            f"signal of length {x.shape[axis]} is too short to bandpass; "
            f"need > {min_len} samples (~{min_len / fps:.1f}s at {fps} fps)"
        )

    sos = signal.butter(order, [low, high], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, x, axis=axis)


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Simple boxcar smoother, length-preserving via edge padding."""
    if window <= 1:
        return np.asarray(x, dtype=float)
    kernel = np.ones(window) / window
    padded = np.pad(np.asarray(x, dtype=float), window // 2, mode="edge")
    return np.convolve(padded, kernel, mode="same")[window // 2 : window // 2 + len(x)]


def standard_preprocess(
    rgb: np.ndarray,
    fps: float,
    do_detrend: bool = True,
    do_bandpass: bool = True,
    band: tuple[float, float] = HR_BAND_HZ,
) -> np.ndarray:
    """Detrend + normalize + bandpass each channel of a (T, 3) RGB trace.

    A convenience for experiments; no method calls it. ICA in particular must
    not: Poh et al. (2010) normalise each window by eq. 3 only, with no
    detrending or filtering before the unmixing. CHROM and POS do their own
    internal filtering on projected signals, so they take the raw trace too —
    passing pre-bandpassed data into them changes the variance ratio their alpha
    tuning depends on.
    """
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"expected (T, 3) RGB trace, got shape {rgb.shape}")

    out = rgb.copy()
    if do_detrend:
        out = np.stack([detrend(out[:, c]) for c in range(3)], axis=1)
    out = normalize(out, axis=0)
    if do_bandpass:
        out = bandpass(out, fps, band=band, axis=0)
    return out
