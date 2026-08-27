"""Synthetic rPPG signal generator shared by the tests.

Having a ground truth we control is what makes the algorithm implementations
testable at all: on real video an error could come from the camera, the face
tracker, the lighting or the algorithm, whereas here only the algorithm can be
at fault.
"""

from __future__ import annotations

import numpy as np

# Empirically measured blood-volume pulse signature (de Haan & van Leest 2014).
# Using the physically correct direction matters: PBV is *defined* by it, and a
# pulse injected along an arbitrary direction is invisible to that method.
PBV_SIGNATURE = np.array([0.5123, 0.6017, 0.6120])

# Mean skin colour in **RGB** order: R > G > B, which is what makes it skin.
# Stored as RGB (not BGR) because every trace in this project is RGB; convert
# explicitly at the OpenCV boundary. Getting this order wrong produces a blue
# "face" that the YCrCb skin rule correctly rejects, which looks like a
# segmentation bug and is not one.
SKIN_BASE_RGB = np.array([190.0, 140.0, 110.0])

# Relative pulse strength per RGB channel under real skin optics: haemoglobin
# absorbs green far more strongly than red or blue (Verkruysse et al. 2008).
# This is the direction a real camera sees, and the default for tests of the
# chrominance methods, which *depend* on the channels responding differently --
# their projections cancel if every channel carries the same pulse.
OPTICAL_DIRECTION = np.array([0.35, 1.0, 0.45])


def make_rgb_trace(
    hr_bpm: float = 72.0,
    duration_s: float = 30.0,
    fps: float = 30.0,
    pulse_amplitude: float = 0.01,
    noise_std: float = 0.3,
    drift_amplitude: float = 0.0,
    drift_hz: float = 0.15,
    pulse_direction: np.ndarray | None = None,
    harmonic_ratio: float = 0.35,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Build a synthetic (T, 3) RGB trace containing a known heart rate.

    The pulse is injected along `pulse_direction` in RGB space, defaulting to
    `OPTICAL_DIRECTION` -- the green-dominant response a real camera sees.

    No single direction suits every method, which is a real and reportable
    property of this family of algorithms rather than a limitation of the
    generator. CHROM and POS build two chrominance projections and subtract
    them, so they need the channels to respond *differently*; a pulse that moves
    all three channels together cancels in the subtraction. PBV, conversely, is
    defined by the blood-volume signature and only detects pulses aligned with
    it -- and that signature is nearly flat across channels, exactly the case
    CHROM cannot see. Tests therefore pass `PBV_SIGNATURE` explicitly when
    exercising PBV.

    A second harmonic is included because a real pulse waveform is not
    sinusoidal, and the SNR metric explicitly scores the first harmonic.

    Returns (trace, fps).
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * fps))
    t = np.arange(n) / fps

    f0 = hr_bpm / 60.0
    pulse = np.sin(2 * np.pi * f0 * t) + harmonic_ratio * np.sin(2 * np.pi * 2 * f0 * t)
    pulse /= np.abs(pulse).max()

    direction = (
        OPTICAL_DIRECTION if pulse_direction is None
        else np.asarray(pulse_direction, dtype=float)
    )

    # Base skin colour modulated by the pulse along `direction`.
    trace = SKIN_BASE_RGB * (1.0 + pulse_amplitude * direction * pulse[:, None])

    if drift_amplitude > 0:
        # Slow illumination drift, common to all channels — the nuisance that
        # detrending and the chrominance projections are meant to remove.
        drift = drift_amplitude * np.sin(2 * np.pi * drift_hz * t)
        trace = trace + drift[:, None]

    trace = trace + rng.normal(0.0, noise_std, trace.shape)
    return trace, fps
