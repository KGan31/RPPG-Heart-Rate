"""PBV — de Haan & van Leest (2014),
"Improved motion robustness of remote-PPG by using the blood volume pulse
signature", Physiol. Meas. 35, 1913–1926.

Blood-volume changes alter the normalised RGB channels in a fixed relative
proportion, the blood-volume pulse signature ``Pbv`` (eq. 7). Motion and
lighting distortions have other colour signatures. PBV looks for the weights
whose output correlates with the colour channels exactly in the proportion
``Pbv`` (eq. 9), which gives the closed form (eq. 10)

    W = k · Pbv · Q⁻¹,    Q = Cn · Cnᵀ,    ‖W‖ = 1,    S = W · Cn   (eq. 1)

Per analysis window of N frames, as the paper specifies:

1. ``Cn``: each channel divided by its temporal mean over the window, minus 1 (eq. 2).
2. Band-limit ``Cn`` by setting every Fourier coefficient outside the pulse
   band to zero (p.1916: "the best results are obtained if band-passed filtered
   versions of Rn, Gn and Bn are used"). This makes ``Q`` measure only in-band
   distortions, the ones that compete with the pulse.
3. Solve eq. 10 for unit-length ``W`` and form the window's pulse ``S = W·Cn``.
4. Combine windows by Hann-weighted overlap-add, "as in de Haan and Jeanne
   (2013)" (p.1920). The paper's optimum is about 64 frames ≈ 3 s (p.1924).

The signature depends on the camera, the illuminant and the skin (eq. 8), and
the paper does not tabulate a universal value. The default below is the value
the authors measured for their setup, as quoted by Wang et al., "Algorithmic
principles of remote PPG", IEEE TBME 64(7), 2017, footnote 3: "As specified in
[5], u_pbv used by PBV is measured as [0.33, 0.77, 0.53] for RGB channels, based
on the condition of a halogen lamp and the optical RGB-filters of an UI-2220SE-C
camera." It is green-dominant, as the paper predicts (p.1918). For a different
camera, use `estimate_signature` (eq. 7) on a clean, still recording made with
it, and pass the result as ``signature=``.

Not implemented: the paper's four guided-BSS variants (ICA/PCA guided by PBV or
CHROM, eq. 11–13).
"""

from __future__ import annotations

import numpy as np

from .. import HR_BAND_HZ
from ..filters import bandpass

# de Haan & van Leest's measured signature (halogen lamp, IDS UI-2220SE-C camera),
# RGB order, scaled to unit length as eq. 7 defines it.
PBV_SIGNATURE = np.array([0.33, 0.77, 0.53])
PBV_SIGNATURE = PBV_SIGNATURE / np.linalg.norm(PBV_SIGNATURE)

# "The optimal length [...] is around 64 frames (3 s) for all methods" (p.1924).
DEFAULT_WINDOW_S = 3.0

# The paper requires N > 32 so that the Fourier band-limiting is meaningful (p.1916).
_MIN_WINDOW_FRAMES = 33


def _normalized_channels(rgb: np.ndarray) -> np.ndarray:
    """Eq. 2: mean-centred normalised colour channels, shape (3, N)."""
    mean = rgb.mean(axis=0)
    mean[mean == 0] = 1e-9
    return (rgb / mean).T - 1.0


def _fft_bandlimit(x: np.ndarray, fps: float, band: tuple[float, float]) -> np.ndarray:
    """Zero every Fourier coefficient outside `band`, along the last axis (p.1916)."""
    n = x.shape[-1]
    spectrum = np.fft.rfft(x, axis=-1)
    freqs = np.fft.rfftfreq(n, d=1.0 / fps)
    spectrum[..., (freqs < band[0]) | (freqs > band[1])] = 0.0
    return np.fft.irfft(spectrum, n=n, axis=-1)


def estimate_signature(
    rgb: np.ndarray, fps: float, band: tuple[float, float] = HR_BAND_HZ
) -> np.ndarray:
    """Measure ``Pbv`` from a recording, as defined by eq. 7.

    ``Pbv = [σ(Rn), σ(Gn), σ(Bn)] / sqrt(σ²(Rn) + σ²(Gn) + σ²(Bn))`` on the
    band-passed normalised channels. The paper takes this measurement on a
    *stationary* subject, where the in-band variation is pulse. On a recording
    with motion or heavy compression noise the result mostly describes the
    noise, so calibrate on a clean, still clip from the same camera and light.
    """
    rgb = _validate(rgb)
    cn = _fft_bandlimit(_normalized_channels(rgb), fps, band)
    sigma = cn.std(axis=1)
    norm = np.linalg.norm(sigma)
    if norm <= 0:
        raise ValueError("trace has no in-band variation to measure a signature from")
    return sigma / norm


def _pbv_window(
    rgb_win: np.ndarray, fps: float, band: tuple[float, float], signature: np.ndarray
) -> np.ndarray:
    """Eq. 1, 2, 10 on one analysis window; returns that window's pulse."""
    cn = _fft_bandlimit(_normalized_channels(rgb_win), fps, band)
    q = cn @ cn.T
    try:
        w = np.linalg.solve(q, signature)
    except np.linalg.LinAlgError:
        w = np.linalg.pinv(q) @ signature
    norm = np.linalg.norm(w)
    if norm <= 1e-12:
        return np.zeros(rgb_win.shape[0])
    return (w / norm) @ cn          # k chosen so that ‖W‖ = 1 (eq. 10)


def _validate(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"expected (T, 3) RGB trace, got shape {rgb.shape}")
    return rgb


def pbv(
    rgb: np.ndarray,
    fps: float,
    band: tuple[float, float] = HR_BAND_HZ,
    window_s: float = DEFAULT_WINDOW_S,
    overlap: float = 0.5,
    signature: np.ndarray | None = None,
) -> np.ndarray:
    """PBV pulse signal from a (T, 3) RGB trace, windowed with overlap-add."""
    rgb = _validate(rgb)
    sig = PBV_SIGNATURE if signature is None else np.asarray(signature, dtype=float)
    if sig.shape != (3,) or not np.linalg.norm(sig) > 0:
        raise ValueError(f"signature must be a non-zero 3-vector, got {sig!r}")
    sig = sig / np.linalg.norm(sig)

    n = rgb.shape[0]
    win_len = max(_MIN_WINDOW_FRAMES, int(round(window_s * fps)))
    if win_len >= n:
        return bandpass(_pbv_window(rgb, fps, band, sig), fps, band=band)

    step = max(1, int(round(win_len * (1.0 - overlap))))
    hann = np.hanning(win_len)
    out = np.zeros(n)
    weight = np.zeros(n)
    starts = list(range(0, n - win_len + 1, step))
    if starts[-1] != n - win_len:
        starts.append(n - win_len)          # cover the tail of the trace
    for start in starts:
        end = start + win_len
        out[start:end] += _pbv_window(rgb[start:end], fps, band, sig) * hann
        weight[start:end] += hann

    # Hann windows at 50% overlap sum to ~1 in the interior; dividing by the
    # summed weight only corrects the first and last half-window.
    weight[weight < 1e-9] = 1.0
    # Output pre-filter used in the paper's evaluation (§2.3); a Butterworth here
    # as for every other method, so all methods share the same post-processing.
    return bandpass(out / weight, fps, band=band)
