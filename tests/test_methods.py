"""Every method must recover a known heart rate from a synthetic trace.

This is the project's primary regression guard. Sign errors in a projection
matrix, off-by-one windowing and bad overlap-add all survive casual inspection
but fail here immediately.
"""

import numpy as np
import pytest

from rppg import hr
from rppg.methods import METHODS

from .synthetic import OPTICAL_DIRECTION, PBV_SIGNATURE, make_rgb_trace

TOLERANCE_BPM = 3.0


@pytest.mark.parametrize("name", sorted(METHODS))
@pytest.mark.parametrize("true_hr", [60.0, 75.0, 110.0])
def test_method_recovers_known_hr(name, true_hr):
    """Each algorithm finds the injected rate under realistic conditions.

    The pulse is injected along the blood-volume signature -- the physically
    correct direction, and the only one PBV can detect by construction.

    A slow illumination drift is always present, because a trace whose *only*
    varying component is the pulse is not physically realistic and breaks the
    assumption LGI is built on (see `test_lgi_requires_nuisance_variance`).
    Every real recording contains such drift.
    """
    # PBV is defined by the blood-volume signature and can only see pulses
    # aligned with it; every other method is tested on the realistic
    # green-dominant optical direction. See tests/synthetic.py.
    direction = PBV_SIGNATURE if name == "PBV" else None
    trace, fps = make_rgb_trace(
        hr_bpm=true_hr, duration_s=30.0, noise_std=0.2, drift_amplitude=4.0,
        pulse_direction=direction,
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
    direction = PBV_SIGNATURE if name == "PBV" else None
    trace, fps = make_rgb_trace(
        hr_bpm=72.0, duration_s=30.0, noise_std=0.2, drift_amplitude=4.0,
        pulse_direction=direction,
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


def test_pbv_needs_the_signature_direction():
    """PBV detects the signature-aligned pulse and misses the green-dominant one.

    This is the algorithm working as designed, not a defect: PBV's whole premise
    is constraining the solution to the known blood-volume direction, which is
    what buys its motion robustness on real video.
    """
    aligned, fps = make_rgb_trace(
        hr_bpm=72.0, duration_s=30.0, noise_std=0.2, drift_amplitude=4.0,
        pulse_direction=PBV_SIGNATURE,
    )
    off_direction, _ = make_rgb_trace(
        hr_bpm=72.0, duration_s=30.0, noise_std=0.2, drift_amplitude=4.0,
        pulse_direction=np.array([0.35, 1.0, 0.45]),
    )

    assert abs(hr.hr_from_spectrum(METHODS["PBV"](aligned, fps), fps) - 72.0) < TOLERANCE_BPM
    assert abs(hr.hr_from_spectrum(METHODS["PBV"](off_direction, fps), fps) - 72.0) > TOLERANCE_BPM


def test_chrom_needs_channels_to_differ():
    """CHROM subtracts two chrominance projections, so it needs them to differ.

    Under a pulse that moves all three channels near-equally (the blood-volume
    signature is close to flat), both projections carry the same signal and the
    alpha-tuned subtraction cancels the pulse along with the noise. With the
    realistic green-dominant response, CHROM recovers the rate correctly.

    Recorded as a test because it is the failure mode most likely to be
    misdiagnosed as a coding error in the projection matrix, and because it is
    the reason the report cannot rank methods on synthetic data: the ranking
    would be decided by the generator's colour direction, not by the algorithms.
    """
    flat, fps = make_rgb_trace(
        hr_bpm=72.0, duration_s=30.0, noise_std=0.2, drift_amplitude=4.0,
        pulse_direction=PBV_SIGNATURE,
    )
    differentiated, _ = make_rgb_trace(
        hr_bpm=72.0, duration_s=30.0, noise_std=0.2, drift_amplitude=4.0,
        pulse_direction=np.array([0.35, 1.0, 0.45]),
    )

    assert abs(hr.hr_from_spectrum(METHODS["CHROM"](differentiated, fps), fps) - 72.0) < TOLERANCE_BPM
    assert abs(hr.hr_from_spectrum(METHODS["CHROM"](flat, fps), fps) - 72.0) > TOLERANCE_BPM


def test_lgi_requires_nuisance_variance():
    """LGI removes the dominant colour direction, so it needs one to remove.

    Documented as a test because it looks like a bug and is not: with no drift
    or motion, the pulse itself is the dominant direction, and projecting it out
    destroys the signal. With realistic drift present, LGI recovers the rate
    correctly. The report states the methodological consequence -- synthetic
    traces must include nuisance variance or they will mis-rank the methods.
    """
    without_drift, fps = make_rgb_trace(
        hr_bpm=72.0, duration_s=30.0, noise_std=0.2, drift_amplitude=0.0
    )
    with_drift, _ = make_rgb_trace(
        hr_bpm=72.0, duration_s=30.0, noise_std=0.2, drift_amplitude=4.0
    )

    assert abs(hr.hr_from_spectrum(METHODS["LGI"](with_drift, fps), fps) - 72.0) < TOLERANCE_BPM
    assert abs(hr.hr_from_spectrum(METHODS["LGI"](without_drift, fps), fps) - 72.0) > TOLERANCE_BPM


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

