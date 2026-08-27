"""Tests for the shared temporal filtering stage."""

import numpy as np
import pytest

from rppg import filters


def test_bandpass_keeps_in_band_and_rejects_out_of_band():
    fps = 30.0
    t = np.arange(int(30 * fps)) / fps
    in_band = np.sin(2 * np.pi * 1.2 * t)      # 72 bpm
    out_of_band = np.sin(2 * np.pi * 0.1 * t)  # 6 bpm, below the band

    kept = filters.bandpass(in_band, fps)
    removed = filters.bandpass(out_of_band, fps)

    assert kept.std() > 0.5 * in_band.std()
    assert removed.std() < 0.1 * out_of_band.std()


def test_detrend_removes_linear_drift_but_keeps_oscillation():
    fps = 30.0
    t = np.arange(int(20 * fps)) / fps
    signal = np.sin(2 * np.pi * 1.2 * t)

    detrended = filters.detrend(signal + 0.5 * t)

    assert abs(detrended.mean()) < 0.05
    assert np.corrcoef(detrended, signal)[0, 1] > 0.9


def test_bandpass_rejects_impossible_band_for_fps():
    # 4 Hz is above Nyquist at 5 fps, so the filter cannot be built. Failing
    # loudly beats silently returning garbage heart rates.
    with pytest.raises(ValueError, match="not realizable"):
        filters.bandpass(np.random.randn(500), fps=5.0)


def test_bandpass_rejects_too_short_signal():
    with pytest.raises(ValueError, match="too short"):
        filters.bandpass(np.random.randn(10), fps=30.0)


def test_standard_preprocess_rejects_wrong_shape():
    with pytest.raises(ValueError, match=r"\(T, 3\)"):
        filters.standard_preprocess(np.random.randn(100), fps=30.0)
