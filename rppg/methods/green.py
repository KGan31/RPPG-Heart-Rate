"""GREEN — Verkruysse, Svaasand & Nelson (2008).

The original observation that started the field: haemoglobin absorbs green light
far more strongly than red or infrared, so the green channel of an ordinary
camera already contains a pulse signal. No projection, no unmixing — the channel
itself is the estimate.

It is the weakest method under motion (any brightness change enters the signal
undefended) which is exactly why it belongs in the comparison as the floor.
"""

from __future__ import annotations

import numpy as np

from .. import HR_BAND_HZ
from ..filters import bandpass, detrend, normalize


def green(rgb: np.ndarray, fps: float, band: tuple[float, float] = HR_BAND_HZ) -> np.ndarray:
    """Extract the pulse as the detrended, bandpassed green channel."""
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"expected (T, 3) RGB trace, got shape {rgb.shape}")

    g = rgb[:, 1]
    return bandpass(normalize(detrend(g)), fps, band=band)
