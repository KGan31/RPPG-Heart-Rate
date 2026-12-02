"""Synthetic rPPG signal generator shared by the tests.

Having a ground truth we control is what makes the algorithm implementations
testable at all: on real video an error could come from the camera, the face
tracker, the lighting or the algorithm, whereas here only the algorithm can be
at fault.
"""

from __future__ import annotations

import numpy as np

# de Haan & van Leest's measured blood-volume pulse signature, re-exported so
# that tests and scripts share the single definition in the method module.
from rppg.methods.pbv import PBV_SIGNATURE  # noqa: F401

# Mean skin colour in **RGB** order: R > G > B, which is what makes it skin.
# Stored as RGB (not BGR) because every trace in this project is RGB; convert
# explicitly at the OpenCV boundary. Getting this order wrong produces a blue
# "face" that the YCrCb skin rule correctly rejects, which looks like a
# segmentation bug and is not one.
SKIN_BASE_RGB = np.array([190.0, 140.0, 110.0])

# Relative pulse strength per RGB channel under real skin optics: haemoglobin
# absorbs green far more strongly than red or blue (Verkruysse et al. 2008).
# This is the direction a real camera sees and the default for every test.
OPTICAL_DIRECTION = np.array([0.35, 1.0, 0.45])

# A pulse that changes every normalised channel by the same fraction. Not
# physical; used only to show that CHROM's chrominance subtraction cancels a
# signal its two projections see identically.
FLAT_DIRECTION = np.ones(3) / np.sqrt(3.0)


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

    The pulse is injected along `pulse_direction` in normalised RGB space,
    defaulting to `OPTICAL_DIRECTION`, the green-dominant response a real camera
    sees. Every method is tested on that same direction.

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
