"""ICA — Poh, McDuff & Picard (2010).

Treats the three colour channels as linear mixtures of underlying sources, one of
which is the blood-volume pulse, and unmixes them with independent component
analysis. Historically important as the first method to make rPPG work on a
consumer webcam with motion.

Its weakness is the one shared by all blind source separation: nothing tells you
which recovered component is the pulse. The paper picks by hand; we select the
component whose spectrum is most concentrated in the heart-rate band, which is
the standard automated criterion and keeps the benchmark honest.
"""

from __future__ import annotations

import numpy as np

from .. import HR_BAND_HZ
from ..filters import bandpass, standard_preprocess
from ..hr import welch_psd


def _fastica(x: np.ndarray, n_components: int = 3, max_iter: int = 300,
             tol: float = 1e-5, seed: int = 0) -> np.ndarray:
    """Minimal FastICA with the log-cosh contrast, on (n_features, n_samples).

    Implemented here rather than pulled from scikit-learn so the project has no
    hard dependency on it for a core algorithm, and so the deflation and
    whitening steps are visible in the report.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    x = x - x.mean(axis=1, keepdims=True)

    # Whitening via eigendecomposition of the covariance.
    cov = np.cov(x)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1][:n_components]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    eigvals = np.maximum(eigvals, 1e-12)
    whiten = (eigvecs / np.sqrt(eigvals)).T
    x_w = whiten @ x

    w_matrix = np.zeros((n_components, n_components))
    for i in range(n_components):
        w = rng.normal(size=n_components)
        w /= np.linalg.norm(w)
        for _ in range(max_iter):
            wx = w @ x_w
            g = np.tanh(wx)
            g_prime = 1.0 - g ** 2
            w_new = (x_w * g).mean(axis=1) - g_prime.mean() * w
            # Gram-Schmidt deflation against already-found components.
            w_new -= w_matrix[:i].T @ (w_matrix[:i] @ w_new)
            norm = np.linalg.norm(w_new)
            if norm < 1e-12:
                break
            w_new /= norm
            if np.abs(np.abs(w_new @ w) - 1.0) < tol:
                w = w_new
                break
            w = w_new
        w_matrix[i] = w

    return w_matrix @ x_w


def ica_poh(
    rgb: np.ndarray,
    fps: float,
    band: tuple[float, float] = HR_BAND_HZ,
    seed: int = 0,
) -> np.ndarray:
    """Unmix RGB with ICA and return the most pulse-like component."""
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"expected (T, 3) RGB trace, got shape {rgb.shape}")

    pre = standard_preprocess(rgb, fps, band=band)
    try:
        sources = _fastica(pre.T, n_components=3, seed=seed)
    except np.linalg.LinAlgError:
        # Degenerate covariance (e.g. a constant channel): fall back to green.
        return bandpass(pre[:, 1], fps, band=band)

    # Choose the component whose spectrum is most peaked inside the HR band:
    # ratio of the dominant peak's power to total in-band power.
    best_score, best = -np.inf, sources[0]
    for component in sources:
        freqs, psd = welch_psd(component, fps, band=band)
        total = float(psd.sum())
        if freqs.size == 0 or total <= 0:
            continue
        score = float(psd.max()) / total
        if score > best_score:
            best_score, best = score, component

    return bandpass(best, fps, band=band)
