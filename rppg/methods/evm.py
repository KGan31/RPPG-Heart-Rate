"""EVM — Wu, Rubinstein, Shih, Guttag, Durand & Freeman (SIGGRAPH 2012),
"Eulerian Video Magnification for Revealing Subtle Changes in the World".

The Eulerian approach inspects pixel values at fixed spatial coordinates over
time rather than explicitly tracking feature trajectories. For pulse recovery:

1. Spatial low-pass filtering: Spatial pooling over the skin region (equivalent
   to the coarsest level of a Gaussian pyramid) reduces uncorrelated sensor
   noise by averaging across thousands of pixels.
2. Color transform: Conversion from RGB to the YIQ color space isolates
   luminance (Y) from chrominance (I: in-phase orange-cyan; Q: quadrature
   magenta-green). Hemoglobin absorption modulates primarily the chrominance
   channels, while illumination drift and specular glints fall heavily into Y.
3. Temporal bandpass filtering: Bandpassing I and Q in the cardiac band
   isolates cardiac harmonics.
4. Amplification & readout: Amplifying chrominance by alpha while suppressing Y
   yields the pulse waveform, recovered here as the inverted green variation
   -Delta G (or chrominance contrast) from the reconstructed RGB perturbation:
       Delta G = -0.272 * Delta I - 0.647 * Delta Q
"""

from __future__ import annotations

import numpy as np

from .. import HR_BAND_HZ
from ..filters import bandpass, normalize

# RGB to YIQ transformation matrix (NTSC standard).
_RGB_TO_YIQ = np.array([
    [0.299, 0.587, 0.114],
    [0.596, -0.274, -0.322],
    [0.211, -0.523, 0.312],
])


def evm(
    rgb: np.ndarray,
    fps: float,
    band: tuple[float, float] = HR_BAND_HZ,
    alpha: float = 50.0,
    **kwargs,
) -> np.ndarray:
    """Eulerian pulse extraction from spatial RGB means via YIQ chrominance filtering.

    Parameters
    ----------
    rgb : np.ndarray
        (T, 3) spatial RGB mean trace over the skin ROI.
    fps : float
        Video frame rate in Hz.
    band : tuple[float, float]
        Passband in Hz (default: HR_BAND_HZ = (0.7, 4.0)).
    alpha : float
        Amplification factor for chrominance variations (default: 50.0).

    Returns
    -------
    np.ndarray
        1-D pulse signal of length T.
    """
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"expected (T, 3) RGB trace, got shape {rgb.shape}")

    t = rgb.shape[0]
    if t == 0:
        return np.empty(0, dtype=float)

    # Temporal normalization by per-channel mean to obtain relative variations.
    mean = np.mean(rgb, axis=0)
    mean[mean == 0] = 1e-9
    rgb_n = rgb / mean

    # Transform normalized RGB to YIQ space.
    yiq = (rgb_n @ _RGB_TO_YIQ.T)
    i = yiq[:, 1]
    q = yiq[:, 2]

    # Temporal bandpass filtering of the chrominance channels in the cardiac band.
    i_bp = bandpass(i, fps, band=band)
    q_bp = bandpass(q, fps, band=band)

    # Magnify chrominance variations by alpha.
    i_amp = alpha * i_bp
    q_amp = alpha * q_bp

    # Reconstruct the cardiac color perturbation in RGB space with Delta Y = 0:
    #   Delta G = -0.272 * Delta I - 0.647 * Delta Q
    # Inverted because hemoglobin absorption causes green reflectance to dip
    # during systolic peaks.
    pulse = -(-0.272 * i_amp - 0.647 * q_amp)

    return normalize(pulse)
