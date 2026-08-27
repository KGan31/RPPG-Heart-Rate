"""Heart-rate estimation from a 1-D pulse signal.

Two independent estimators are provided. The spectral one is the standard in the
rPPG literature and is what the benchmark reports; the peak-detection one is
kept because it is the only route to inter-beat intervals, and disagreement
between the two is a useful signal-quality warning.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from . import HR_BAND_HZ


def welch_psd(
    x: np.ndarray,
    fps: float,
    band: tuple[float, float] = HR_BAND_HZ,
    nfft_factor: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Power spectral density restricted to the HR band.

    The FFT is zero-padded by `nfft_factor` because the raw bin spacing is too
    coarse for this task: a 10 s window gives 0.1 Hz bins, i.e. 6 bpm of
    quantization, which would dominate the error we are trying to measure.
    Zero-padding interpolates the spectrum and recovers sub-bin resolution.
    """
    x = np.asarray(x, dtype=float).ravel()
    nperseg = min(len(x), max(64, int(fps * 8)))
    nfft = int(2 ** np.ceil(np.log2(nperseg * nfft_factor)))

    freqs, psd = signal.welch(x, fs=fps, nperseg=nperseg, nfft=nfft, detrend="constant")
    mask = (freqs >= band[0]) & (freqs <= band[1])
    return freqs[mask], psd[mask]


def hr_from_spectrum(
    x: np.ndarray,
    fps: float,
    band: tuple[float, float] = HR_BAND_HZ,
) -> float:
    """Heart rate in bpm from the dominant spectral peak."""
    freqs, psd = welch_psd(x, fps, band=band)
    if freqs.size == 0:
        return float("nan")
    return float(freqs[int(np.argmax(psd))] * 60.0)


def hr_from_peaks(
    x: np.ndarray,
    fps: float,
    band: tuple[float, float] = HR_BAND_HZ,
) -> float:
    """Heart rate in bpm from the median inter-beat interval.

    Less robust than the spectral estimate under noise, but it does not assume
    the pulse is narrowband, so it degrades differently. Used as a cross-check.
    """
    x = np.asarray(x, dtype=float).ravel()
    # Enforce the same physiological prior as the band: beats cannot be closer
    # together than the fastest plausible heart rate.
    min_distance = max(1, int(fps / band[1]))
    peaks, _ = signal.find_peaks(x, distance=min_distance)

    if peaks.size < 2:
        return float("nan")
    median_ibi = float(np.median(np.diff(peaks))) / fps
    if median_ibi <= 0:
        return float("nan")
    return 60.0 / median_ibi


def signal_to_noise(
    x: np.ndarray,
    fps: float,
    hr_bpm: float,
    band: tuple[float, float] = HR_BAND_HZ,
    halfwidth_hz: float = 0.2,
) -> float:
    """Pulse SNR in dB, following de Haan & Jeanne (2013).

    Signal power is the energy within +/- `halfwidth_hz` of the reference heart
    rate and of its first harmonic; noise is everything else in the band. The
    harmonic is included because a genuine pulse waveform is not sinusoidal, so
    a real signal deposits meaningful energy at 2f.

    `hr_bpm` should be the ground-truth rate, not the estimated one: scoring
    against the estimate would reward a method for being confidently wrong.
    """
    freqs, psd = welch_psd(x, fps, band=band)
    if freqs.size == 0 or not np.isfinite(hr_bpm):
        return float("nan")

    f0 = hr_bpm / 60.0
    mask = np.zeros_like(freqs, dtype=bool)
    for harmonic in (f0, 2.0 * f0):
        mask |= np.abs(freqs - harmonic) <= halfwidth_hz

    signal_power = float(psd[mask].sum())
    noise_power = float(psd[~mask].sum())
    if noise_power <= 0 or signal_power <= 0:
        return float("nan")
    return float(10.0 * np.log10(signal_power / noise_power))


def sliding_windows(
    n_samples: int,
    fps: float,
    window_s: float = 10.0,
    stride_s: float = 1.0,
):
    """Yield (start, end) sample indices for the benchmark's sliding windows.

    10 s / 1 s is the convention in the rPPG literature; matching it is what
    makes our numbers comparable to published ones.
    """
    window = int(round(window_s * fps))
    stride = max(1, int(round(stride_s * fps)))
    if window > n_samples:
        return
    for start in range(0, n_samples - window + 1, stride):
        yield start, start + window


def windowed_hr(
    x: np.ndarray,
    fps: float,
    window_s: float = 10.0,
    stride_s: float = 1.0,
    band: tuple[float, float] = HR_BAND_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-window heart rate. Returns (window_centre_times_s, hr_bpm)."""
    x = np.asarray(x, dtype=float).ravel()
    times, rates = [], []
    for start, end in sliding_windows(x.size, fps, window_s, stride_s):
        rates.append(hr_from_spectrum(x[start:end], fps, band=band))
        times.append((start + end) / 2.0 / fps)
    return np.asarray(times), np.asarray(rates)
