"""Tests for heart-rate estimation and the evaluation metrics."""

import numpy as np
import pytest

from rppg import hr, metrics


def _sine(hr_bpm, fps=30.0, duration_s=30.0):
    t = np.arange(int(duration_s * fps)) / fps
    return np.sin(2 * np.pi * (hr_bpm / 60.0) * t)


@pytest.mark.parametrize("true_hr", [48.0, 72.0, 120.0, 180.0])
def test_spectral_and_peak_estimators_agree_on_clean_sine(true_hr):
    fps = 30.0
    signal = _sine(true_hr, fps)
    assert abs(hr.hr_from_spectrum(signal, fps) - true_hr) < 1.5
    assert abs(hr.hr_from_peaks(signal, fps) - true_hr) < 1.5


def test_snr_is_higher_for_cleaner_signal():
    fps = 30.0
    clean = _sine(72.0, fps)
    noisy = clean + 3.0 * np.random.default_rng(0).normal(size=clean.size)
    assert hr.signal_to_noise(clean, fps, 72.0) > hr.signal_to_noise(noisy, fps, 72.0)


def test_windowed_hr_tracks_a_rate_change():
    """A signal that speeds up halfway must show it in the windowed estimates."""
    fps = 30.0
    first = _sine(60.0, fps, duration_s=30.0)
    second = _sine(100.0, fps, duration_s=30.0)
    times, rates = hr.windowed_hr(np.concatenate([first, second]), fps)

    assert np.nanmedian(rates[times < 25]) < 70
    assert np.nanmedian(rates[times > 35]) > 90


def test_metrics_on_perfect_agreement():
    reference = np.array([60.0, 70.0, 80.0, 90.0])
    summary = metrics.summarize(reference.copy(), reference)
    assert summary["MAE"] == pytest.approx(0.0)
    assert summary["RMSE"] == pytest.approx(0.0)
    assert summary["Acc@2.5bpm"] == pytest.approx(1.0)
    assert summary["Bias"] == pytest.approx(0.0)


def test_metrics_ignore_nan_pairs():
    reference = np.array([60.0, 70.0, 80.0])
    estimate = np.array([61.0, np.nan, 79.0])
    assert metrics.mae(estimate, reference) == pytest.approx(1.0)
    assert metrics.summarize(estimate, reference)["n_windows"] == 2


def test_bland_altman_detects_constant_bias():
    reference = np.array([60.0, 70.0, 80.0, 90.0])
    result = metrics.bland_altman(reference + 5.0, reference)
    assert result["bias"] == pytest.approx(5.0)
    assert result["sd"] == pytest.approx(0.0, abs=1e-9)


def test_metrics_reject_mismatched_lengths():
    with pytest.raises(ValueError, match="shape"):
        metrics.mae(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
