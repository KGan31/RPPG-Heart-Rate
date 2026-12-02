"""ICA — Poh, McDuff & Picard (2010), "Non-contact, automated cardiac pulse
measurements using video imaging and blind source separation", Optics Express
18(10), 10762–10774.

The colour channels are treated as linear mixtures of underlying sources, one of
which is the blood-volume pulse (eq. 1–2), and are unmixed with independent
component analysis. The paper's procedure (§2.3), followed here step by step:

1. Raw traces x1(t), x2(t), x3(t): the R, G, B spatial means over the ROI
   (done by the shared front end).
2. A 30 s moving window with a 1 s increment ("96.7% overlap").
3. In each window, every trace is normalised to zero mean and unit variance,
   x'_i(t) = (x_i(t) - mu_i) / sigma_i (eq. 3). No detrending and no filtering
   are applied before ICA.
4. ICA by JADE, the "joint approximate diagonalization of eigenmatrices
   algorithm developed by Cardoso", into three components.
5. "We always selected the second component as the desired source signal."
   JADE's output order is fixed by Cardoso's reference code, which sorts the
   components by decreasing energy of their mixing-matrix columns and fixes
   each sign. `jade()` reproduces that ordering and sign convention, so "the
   second component" means the same thing here as in the authors' MATLAB setup.
6. The pulse frequency is the highest power-spectrum peak in [0.75, 4] Hz.
   When it differs by more than 12 bpm from the estimate 1 s earlier, the next
   highest peak meeting that limit is taken; if none does, the previous
   estimate is kept.

Two entry points:

- `ica_poh(rgb, fps)` returns a continuous pulse signal, so ICA can share the
  benchmark's common HR estimator with the other five methods. Each window's
  selected component is sign-aligned with its predecessor and combined by
  Hann-weighted overlap-add (the paper estimates HR per window and so never
  needs a continuous signal; this assembly step is ours).
- `poh_heart_rate(rgb, fps)` is the paper's complete HR procedure (steps 2–6,
  including the 12 bpm rule), returning one estimate per 1 s step.

`selection="peak"` keeps this project's earlier, non-paper rule (the component
whose spectrum is most concentrated in the HR band) for comparison.
"""

from __future__ import annotations

import numpy as np

from .. import HR_BAND_HZ

# §2.3: "a 30 s moving window with 96.7% overlap (1 s increment)".
WINDOW_S = 30.0
STEP_S = 1.0
# §2.3: the pulse frequency is searched in [0.75, 4] Hz ([45, 240] bpm).
POH_BAND_HZ = (0.75, 4.0)
# §2.3: the largest allowed change between estimates taken 1 s apart.
MAX_JUMP_BPM = 12.0
# Zero-padding factor for the FFT. It only interpolates the spectrum (a 30 s
# window has 2 bpm bins) and does not change which peak is the largest.
_NFFT_FACTOR = 8


# ---------------------------------------------------------------------------
# JADE
# ---------------------------------------------------------------------------

def jade(x: np.ndarray, n_components: int | None = None) -> np.ndarray:
    """Cardoso's JADE for real signals; returns the (m, n) unmixing matrix B.

    A port of Cardoso's reference implementation `jadeR`, step for step:
    whitening, the m(m+1)/2 fourth-order cumulant matrices, their joint
    diagonalisation by Givens rotations, then the reference code's output
    convention: rows sorted by decreasing energy of the corresponding
    mixing-matrix column, and each row's sign chosen so that its first entry is
    non-negative. Sources are ``B @ (x - mean)``.

    `x` has shape (n_signals, n_samples).
    """
    x = np.asarray(x, dtype=float)
    n, t = x.shape
    m = n if n_components is None else n_components
    x = x - x.mean(axis=1, keepdims=True)

    # Whitening onto the m largest principal directions.
    eigvals, eigvecs = np.linalg.eigh((x @ x.T) / t)
    order = np.argsort(eigvals)[::-1][:m]
    scales = np.sqrt(np.maximum(eigvals[order], 1e-12))
    u = eigvecs[:, order]
    whiten = (u / scales).T          # (m, n)
    dewhiten = u * scales            # (n, m), its pseudo-inverse
    z = whiten @ x                   # (m, t), identity covariance

    # Fourth-order cumulant matrices Q(E_ij) of the whitened data.
    eye = np.eye(m)
    blocks = []
    for i in range(m):
        zi = z[i]
        qii = ((zi * zi) * z) @ z.T / t - eye - 2.0 * np.outer(eye[:, i], eye[:, i])
        blocks.append(qii)
        for j in range(i):
            qij = (np.sqrt(2.0) * (zi * z[j]) * z) @ z.T / t \
                - np.outer(eye[:, i], eye[:, j]) - np.outer(eye[:, j], eye[:, i])
            blocks.append(qij)
    cm = np.hstack(blocks)           # (m, m * n_matrices)
    n_matrices = len(blocks)

    # Joint approximate diagonalisation by Givens rotations.
    v = np.eye(m)
    threshold = 1.0 / np.sqrt(t) / 100.0
    rotated = True
    sweeps = 0
    while rotated and sweeps < 1000:
        rotated = False
        sweeps += 1
        for p in range(m - 1):
            for q in range(p + 1, m):
                ip = np.arange(p, m * n_matrices, m)
                iq = np.arange(q, m * n_matrices, m)
                g = np.vstack([cm[p, ip] - cm[q, iq], cm[p, iq] + cm[q, ip]])
                gg = g @ g.T
                ton = gg[0, 0] - gg[1, 1]
                toff = gg[0, 1] + gg[1, 0]
                theta = 0.5 * np.arctan2(toff, ton + np.sqrt(ton * ton + toff * toff))
                if abs(theta) > threshold:
                    rotated = True
                    c, s = np.cos(theta), np.sin(theta)
                    rot = np.array([[c, -s], [s, c]])
                    pair = [p, q]
                    v[:, pair] = v[:, pair] @ rot
                    cm[pair, :] = rot.T @ cm[pair, :]
                    cp, cq = cm[:, ip].copy(), cm[:, iq].copy()
                    cm[:, ip] = c * cp + s * cq
                    cm[:, iq] = -s * cp + c * cq

    b = v.T @ whiten                 # (m, n) unmixing matrix

    # Reference-code ordering: most energetic mixing column first.
    a = dewhiten @ v                 # (n, m) mixing matrix
    energy = np.sum(a * a, axis=0)
    b = b[np.argsort(energy)[::-1]]
    # Reference-code sign convention: first entry of each row non-negative.
    signs = np.sign(np.sign(b[:, 0]) + 0.1)
    return signs[:, None] * b


# ---------------------------------------------------------------------------
# Per-window ICA (§2.3)
# ---------------------------------------------------------------------------

def _zscore(rgb_win: np.ndarray) -> np.ndarray:
    """Eq. 3: each channel to zero mean and unit variance over the window."""
    mean = rgb_win.mean(axis=0)
    std = rgb_win.std(axis=0)
    std[std < 1e-12] = 1.0
    return (rgb_win - mean) / std


def _power_spectrum(x: np.ndarray, fps: float, band: tuple[float, float]):
    """FFT power spectrum of one window, restricted to `band`."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    nfft = int(2 ** np.ceil(np.log2(x.size * _NFFT_FACTOR)))
    power = np.abs(np.fft.rfft(x, n=nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fps)
    keep = (freqs >= band[0]) & (freqs <= band[1])
    return freqs[keep], power[keep]


def _peak_concentration(component: np.ndarray, fps: float, band) -> float:
    """Dominant-peak power over total in-band power (the non-paper rule)."""
    _, power = _power_spectrum(component, fps, band)
    total = float(power.sum())
    return float(power.max()) / total if total > 0 else -np.inf


def window_sources(rgb_win: np.ndarray) -> np.ndarray:
    """Steps 3–4 for one window: normalise, then unmix; returns (3, N) sources."""
    z = _zscore(np.asarray(rgb_win, dtype=float)).T
    return jade(z) @ (z - z.mean(axis=1, keepdims=True))


def _select(sources: np.ndarray, fps: float, selection: str, band) -> np.ndarray:
    if selection == "second":
        return sources[1]
    if selection == "peak":
        scores = [_peak_concentration(s, fps, band) for s in sources]
        return sources[int(np.argmax(scores))]
    raise ValueError(f"unknown selection {selection!r}; use 'second' or 'peak'")


def _windows(n: int, fps: float, window_s: float, step_s: float):
    """(start, end) of each analysis window; one window if the clip is shorter."""
    win = int(round(window_s * fps))
    step = max(1, int(round(step_s * fps)))
    if win >= n:
        return [(0, n)]
    starts = list(range(0, n - win + 1, step))
    if starts[-1] + win < n:
        starts.append(n - win)       # cover the tail of the recording
    return [(s, s + win) for s in starts]


def _check(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"expected (T, 3) RGB trace, got shape {rgb.shape}")
    return rgb


def ica_poh(
    rgb: np.ndarray,
    fps: float,
    band: tuple[float, float] = HR_BAND_HZ,
    window_s: float = WINDOW_S,
    step_s: float = STEP_S,
    selection: str = "second",
) -> np.ndarray:
    """Per-window ICA pulse signal, assembled by overlap-add.

    Each 30 s window (1 s step) is z-scored and unmixed by JADE, and the second
    component is taken, as in the paper. The selected components are scaled to
    unit variance, sign-aligned with the signal assembled so far, and combined
    by Hann-weighted overlap-add. `band` is used only by ``selection="peak"``.
    """
    rgb = _check(rgb)
    n = rgb.shape[0]
    out = np.zeros(n)
    weight = np.zeros(n)

    for start, end in _windows(n, fps, window_s, step_s):
        component = _select(window_sources(rgb[start:end]), fps, selection, band)
        component = component / (np.std(component) + 1e-12)

        # ICA leaves each component's sign arbitrary: align with the overlap.
        overlap = weight[start:end] > 0
        if overlap.sum() > 1:
            assembled = out[start:end][overlap] / weight[start:end][overlap]
            if np.dot(assembled, component[overlap]) < 0:
                component = -component

        hann = np.hanning(end - start + 2)[1:-1]   # strictly positive weights
        out[start:end] += hann * component
        weight[start:end] += hann

    return out / np.maximum(weight, 1e-12)


def _peaks_by_power(freqs: np.ndarray, power: np.ndarray) -> np.ndarray:
    """Frequencies of the spectrum's local maxima, highest power first."""
    if power.size < 3:
        return freqs[np.argsort(power)[::-1]]
    interior = np.flatnonzero((power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])) + 1
    edges = [i for i in (0, power.size - 1)
             if (i == 0 and power[0] > power[1]) or (i > 0 and power[i] > power[i - 1])]
    idx = np.concatenate([interior, np.asarray(edges, dtype=int)])
    return freqs[idx[np.argsort(power[idx])[::-1]]]


def choose_rate(
    candidates_bpm: np.ndarray,
    previous_bpm: float | None,
    max_jump_bpm: float = MAX_JUMP_BPM,
) -> float:
    """§2.3's outlier rule, given spectral peaks ordered by decreasing power.

    The highest peak, unless it is more than `max_jump_bpm` from the previous
    estimate; then the next highest peak within that limit; if none is, the
    previous estimate is kept.
    """
    candidates = np.asarray(candidates_bpm, dtype=float)
    if previous_bpm is None:
        return float(candidates[0]) if candidates.size else float("nan")
    allowed = candidates[np.abs(candidates - previous_bpm) <= max_jump_bpm]
    return float(allowed[0]) if allowed.size else float(previous_bpm)


def poh_heart_rate(
    rgb: np.ndarray,
    fps: float,
    window_s: float = WINDOW_S,
    step_s: float = STEP_S,
    band: tuple[float, float] = POH_BAND_HZ,
    max_jump_bpm: float = MAX_JUMP_BPM,
    selection: str = "second",
) -> tuple[np.ndarray, np.ndarray]:
    """The paper's full HR procedure. Returns (window_centre_times_s, hr_bpm).

    Per window: z-score, JADE, the second component, its FFT power spectrum,
    and the highest peak in [0.75, 4] Hz, subject to the 12 bpm rule against
    the previous estimate.
    """
    rgb = _check(rgb)
    times, rates = [], []
    previous = None
    for start, end in _windows(rgb.shape[0], fps, window_s, step_s):
        component = _select(window_sources(rgb[start:end]), fps, selection, band)
        freqs, power = _power_spectrum(component, fps, band)
        estimate = choose_rate(_peaks_by_power(freqs, power) * 60.0, previous, max_jump_bpm)
        previous = estimate
        times.append((start + end) / 2.0 / fps)
        rates.append(estimate)
    return np.asarray(times), np.asarray(rates)
