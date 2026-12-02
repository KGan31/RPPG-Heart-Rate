"""Every method must recover a known heart rate from a synthetic trace.

This is the project's primary regression guard. Sign errors in a projection
matrix, off-by-one windowing and bad overlap-add all survive casual inspection
but fail here immediately.
"""

import numpy as np
import pytest

from rppg import hr
from rppg.methods import METHODS

from rppg.methods.lgi import lgi_projection
from rppg.methods.pbv import estimate_signature

from .synthetic import FLAT_DIRECTION, OPTICAL_DIRECTION, PBV_SIGNATURE, make_rgb_trace

TOLERANCE_BPM = 3.0


@pytest.mark.parametrize("name", sorted(METHODS))
@pytest.mark.parametrize("true_hr", [60.0, 75.0, 110.0])
def test_method_recovers_known_hr(name, true_hr):
    """Each algorithm finds the injected rate under realistic conditions.

    The pulse is injected along the green-dominant optical direction, and a
    slow illumination drift is present, as in every real recording.
    """
    trace, fps = make_rgb_trace(
        hr_bpm=true_hr, duration_s=30.0, noise_std=0.2, drift_amplitude=4.0,
    )
    pulse = METHODS[name](trace, fps)

    estimate = hr.hr_from_spectrum(pulse, fps)
    assert abs(estimate - true_hr) < TOLERANCE_BPM, (
        f"{name} estimated {estimate:.1f} bpm, expected {true_hr:.1f}"
    )


@pytest.mark.parametrize("name", sorted(METHODS))
def test_method_survives_illumination_drift(name):
    """A slow brightness drift must not capture the estimate.

    Drift is the single most common real-world nuisance, and the reason
    detrending and the chrominance projections exist at all.
    """
    trace, fps = make_rgb_trace(
        hr_bpm=72.0, duration_s=30.0, noise_std=0.2, drift_amplitude=4.0,
    )
    estimate = hr.hr_from_spectrum(METHODS[name](trace, fps), fps)
    assert abs(estimate - 72.0) < TOLERANCE_BPM


@pytest.mark.parametrize("name", sorted(METHODS))
def test_method_output_shape_and_finiteness(name):
    trace, fps = make_rgb_trace(duration_s=20.0)
    pulse = METHODS[name](trace, fps)

    assert pulse.ndim == 1
    assert pulse.shape[0] == trace.shape[0], "methods must preserve trace length"
    assert np.all(np.isfinite(pulse)), "methods must not emit NaN or inf"


@pytest.mark.parametrize("name", sorted(METHODS))
def test_method_rejects_malformed_input(name):
    with pytest.raises(ValueError):
        METHODS[name](np.random.randn(300), 30.0)      # 1-D, not (T, 3)


def test_pbv_signature_is_the_papers_measured_vector():
    """Default signature: de Haan & van Leest's measurement, unit length, green-dominant.

    The paper (p.1918) says the pulse is strongest in green, with red and blue
    "smaller than the green channel". Wang et al. 2017 (footnote 3) quote the
    measured vector as [0.33, 0.77, 0.53].
    """
    expected = np.array([0.33, 0.77, 0.53])
    np.testing.assert_allclose(PBV_SIGNATURE, expected / np.linalg.norm(expected))
    assert int(np.argmax(PBV_SIGNATURE)) == 1


def test_pbv_estimate_signature_follows_eq7():
    """Eq. 7 on a clean, still trace recovers the direction the pulse was injected along."""
    trace, fps = make_rgb_trace(
        hr_bpm=72.0, duration_s=30.0, noise_std=0.01, pulse_direction=PBV_SIGNATURE,
    )
    measured = estimate_signature(trace, fps)
    angle = np.degrees(np.arccos(np.clip(measured @ PBV_SIGNATURE, -1.0, 1.0)))
    assert angle < 2.0, f"estimated signature is {angle:.1f} deg off"


def test_pbv_suppresses_in_band_distortion():
    """PBV's premise: a distortion with a different colour signature is rejected.

    A periodic intensity change (all channels scaled together, as motion under
    a point light does) at 100 bpm is stronger than the 72 bpm pulse. GREEN,
    which has no colour model, locks to the distortion. PBV must not, because
    Q⁻¹ weights against any in-band variation that does not follow Pbv. This
    only holds if Q is computed from the band-passed channels (p.1916).
    """
    trace, fps = make_rgb_trace(hr_bpm=72.0, duration_s=30.0, noise_std=0.2)
    t = np.arange(len(trace)) / fps
    trace = trace * (1.0 + 0.02 * np.sin(2 * np.pi * (100.0 / 60.0) * t))[:, None]

    assert abs(hr.hr_from_spectrum(METHODS["GREEN"](trace, fps), fps) - 100.0) < TOLERANCE_BPM
    assert abs(hr.hr_from_spectrum(METHODS["PBV"](trace, fps), fps) - 72.0) < TOLERANCE_BPM


def test_chrom_needs_channels_to_differ():
    """CHROM subtracts two chrominance projections, so it needs them to differ.

    Under a pulse that moves all three normalised channels equally, both
    projections carry the same signal and the alpha-tuned subtraction cancels
    the pulse along with the noise. With the realistic green-dominant response,
    CHROM recovers the rate correctly.

    Recorded as a test because it is the failure mode most likely to be
    misdiagnosed as a coding error in the projection matrix.
    """
    flat, fps = make_rgb_trace(
        hr_bpm=72.0, duration_s=30.0, noise_std=0.2, drift_amplitude=4.0,
        pulse_direction=FLAT_DIRECTION,
    )
    differentiated, _ = make_rgb_trace(
        hr_bpm=72.0, duration_s=30.0, noise_std=0.2, drift_amplitude=4.0,
        pulse_direction=np.array([0.35, 1.0, 0.45]),
    )

    assert abs(hr.hr_from_spectrum(METHODS["CHROM"](differentiated, fps), fps) - 72.0) < TOLERANCE_BPM
    assert abs(hr.hr_from_spectrum(METHODS["CHROM"](flat, fps), fps) - 72.0) > TOLERANCE_BPM


def test_lgi_works_on_a_still_clean_trace():
    """With no nuisance at all, LGI must still find the pulse.

    The projector is built from the *uncentred* second-moment matrix (eq. 7),
    whose leading eigenvector is the mean skin colour, not the pulse. A
    mean-centred implementation would project the pulse out here.
    """
    trace, fps = make_rgb_trace(hr_bpm=72.0, duration_s=30.0, noise_std=0.2)
    assert abs(hr.hr_from_spectrum(METHODS["LGI"](trace, fps), fps) - 72.0) < TOLERANCE_BPM


def test_lgi_projection_removes_brightness_changes():
    """P = I − VVᵀ annihilates changes that scale the whole colour vector (eq. 9–10).

    A multiplicative brightness change moves x along the mean skin-colour
    direction, which is V for raw RGB, so the projected trace must not contain it.
    """
    trace, fps = make_rgb_trace(hr_bpm=72.0, duration_s=30.0, noise_std=0.0,
                                pulse_amplitude=0.0)
    t = np.arange(len(trace)) / fps
    flicker = trace * (1.0 + 0.1 * np.sin(2 * np.pi * 1.7 * t))[:, None]

    assert np.max(np.abs(lgi_projection(flicker))) < 1e-6 * np.max(flicker)

    pulsed, _ = make_rgb_trace(hr_bpm=72.0, duration_s=30.0, noise_std=0.2)
    pulsed = pulsed * (1.0 + 0.1 * np.sin(2 * np.pi * 1.7 * t))[:, None]
    assert abs(hr.hr_from_spectrum(METHODS["LGI"](pulsed, fps), fps) - 72.0) < TOLERANCE_BPM


def test_synthetic_generator_uses_the_optical_direction_by_default():
    """The default pulse is green-dominant, matching real skin optics.

    Compared as *relative* modulation per channel, not absolute standard
    deviation: absolute variation also scales with the base skin colour, so the
    red channel would appear largest simply because skin is reddest.
    """
    trace, _ = make_rgb_trace(noise_std=0.0, drift_amplitude=0.0)
    relative_variation = trace.std(axis=0) / trace.mean(axis=0)
    assert int(np.argmax(relative_variation)) == 1, "green should be modulated most"


def test_evm_isolates_chrominance_pulse():
    """EVM isolates chrominance variations and rejects luminance modulation.

    As shown by Wu et al. (2012), blood volume changes manifest in the I and Q
    chrominance channels. Multiplicative lighting flicker affects Y and cancels
    upon chrominance projection, leaving the cardiac estimate intact.
    """
    trace, fps = make_rgb_trace(
        hr_bpm=72.0, duration_s=30.0, noise_std=0.2, drift_amplitude=4.0
    )
    # Inject in-band luminance modulation across all three channels.
    t = np.arange(len(trace)) / fps
    flicker = 1.0 + 0.1 * np.sin(2 * np.pi * 2.0 * t)[:, None]
    flickered_trace = trace * flicker

    pulse = METHODS["EVM"](flickered_trace, fps)
    estimate = hr.hr_from_spectrum(pulse, fps)
    assert abs(estimate - 72.0) < TOLERANCE_BPM, (
        f"EVM estimated {estimate:.1f} bpm under luminance flicker, expected 72.0"
    )
    assert hr.signal_to_noise(pulse, fps, 72.0) > 10.0

