"""ICA against Poh, McDuff & Picard (2010), §2.3, step by step.

The generic recovery tests in test_methods.py cover ICA's output. These pin the
parts of the paper's procedure that a recovery test cannot see: the JADE
separation and its output convention (which is what makes "the second
component" well defined), the per-window normalisation of eq. 3, the 30 s /
1 s windowing, and the 12 bpm outlier rule.
"""

import numpy as np
import pytest

from rppg.methods.ica import (
    MAX_JUMP_BPM,
    choose_rate,
    ica_poh,
    jade,
    poh_heart_rate,
    window_sources,
)

from .synthetic import make_rgb_trace


def _mixture(seed=1, n=3000):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 30.0
    sources = np.vstack([
        np.sign(np.sin(2 * np.pi * 0.7 * t)),          # sub-Gaussian square wave
        rng.uniform(-1.0, 1.0, n),                      # uniform noise
        np.sin(2 * np.pi * 1.3 * t) ** 3,               # non-Gaussian periodic
    ])
    mixing = rng.normal(size=(3, 3))
    return sources, mixing, mixing @ sources


def test_jade_separates_independent_sources():
    sources, _, mixed = _mixture()
    unmixing = jade(mixed)
    estimated = unmixing @ (mixed - mixed.mean(axis=1, keepdims=True))

    corr = np.abs(np.corrcoef(np.vstack([estimated, sources]))[:3, 3:])
    # Each estimated component matches exactly one true source.
    assert np.all(corr.max(axis=1) > 0.99)
    assert sorted(np.argmax(corr, axis=1)) == [0, 1, 2]


def test_jade_follows_the_reference_output_convention():
    """Cardoso's jadeR: most energetic mixing column first, first entry >= 0.

    This ordering is what "we always selected the second component" refers to.
    """
    _, _, mixed = _mixture(seed=2)
    unmixing = jade(mixed)
    mixing_est = np.linalg.pinv(unmixing)

    energy = np.sum(mixing_est ** 2, axis=0)
    assert np.all(np.diff(energy) <= 1e-9), f"not in decreasing order: {energy}"
    assert np.all(unmixing[:, 0] >= 0)


def test_each_window_is_normalised_as_in_eq3():
    """Eq. 3 removes each channel's mean and scale, so per-channel gain and
    offset changes (exposure, skin tone) cannot change the separated sources."""
    trace, _ = make_rgb_trace(duration_s=30.0, noise_std=0.2, drift_amplitude=4.0)
    rescaled = trace * np.array([2.0, 0.5, 3.0]) + np.array([10.0, -5.0, 40.0])

    np.testing.assert_allclose(window_sources(trace), window_sources(rescaled), atol=1e-8)


def test_hr_is_estimated_on_30s_windows_at_1s_steps():
    trace, fps = make_rgb_trace(hr_bpm=72.0, duration_s=60.0, noise_std=0.2,
                                drift_amplitude=4.0)
    times, rates = poh_heart_rate(trace, fps)

    assert times.size == 31                      # (60 - 30) / 1 + 1 windows
    np.testing.assert_allclose(times[[0, -1]], [15.0, 45.0])
    assert np.all(np.abs(rates - 72.0) < 3.0)


@pytest.mark.parametrize("true_hr", [60.0, 75.0, 110.0])
def test_paper_protocol_recovers_known_hr(true_hr):
    trace, fps = make_rgb_trace(hr_bpm=true_hr, duration_s=45.0, noise_std=0.2,
                                drift_amplitude=4.0)
    _, rates = poh_heart_rate(trace, fps)
    assert np.all(np.abs(rates - true_hr) < 3.0)


def test_12_bpm_rule():
    assert MAX_JUMP_BPM == 12.0
    # First estimate: the highest peak.
    assert choose_rate(np.array([100.0, 74.0]), None) == 100.0
    # Highest peak jumps too far: take the next highest within the limit.
    assert choose_rate(np.array([100.0, 74.0]), 72.0) == 74.0
    # No peak within the limit: keep the previous estimate.
    assert choose_rate(np.array([100.0, 90.0]), 72.0) == 72.0
    # Exactly at the limit is allowed.
    assert choose_rate(np.array([84.0]), 72.0) == 84.0


def test_selection_rule_is_validated():
    trace, fps = make_rgb_trace(duration_s=30.0)
    with pytest.raises(ValueError):
        ica_poh(trace, fps, selection="third")
