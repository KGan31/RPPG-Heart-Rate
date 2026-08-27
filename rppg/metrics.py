"""Evaluation metrics for estimated versus reference heart rate.

These are the standard rPPG reporting metrics; using the conventional
definitions is what makes our numbers comparable to published results.
"""

from __future__ import annotations

import numpy as np


def _paired(estimate: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Align and drop pairs where either value is missing."""
    estimate = np.asarray(estimate, dtype=float).ravel()
    reference = np.asarray(reference, dtype=float).ravel()
    if estimate.shape != reference.shape:
        raise ValueError(
            f"estimate has shape {estimate.shape} but reference has {reference.shape}"
        )
    valid = np.isfinite(estimate) & np.isfinite(reference)
    return estimate[valid], reference[valid]


def mae(estimate, reference) -> float:
    """Mean absolute error in bpm — the headline rPPG metric."""
    e, r = _paired(estimate, reference)
    return float(np.mean(np.abs(e - r))) if e.size else float("nan")


def rmse(estimate, reference) -> float:
    """Root mean squared error in bpm; penalizes the large failures MAE softens."""
    e, r = _paired(estimate, reference)
    return float(np.sqrt(np.mean((e - r) ** 2))) if e.size else float("nan")


def mape(estimate, reference) -> float:
    """Mean absolute percentage error."""
    e, r = _paired(estimate, reference)
    nonzero = r != 0
    if not nonzero.any():
        return float("nan")
    return float(np.mean(np.abs((e[nonzero] - r[nonzero]) / r[nonzero])) * 100.0)


def pearson_r(estimate, reference) -> float:
    """Pearson correlation. Reported alongside MAE because it answers a different
    question: whether the method tracks changes in heart rate, not just whether
    its absolute value is close."""
    e, r = _paired(estimate, reference)
    if e.size < 2 or np.std(e) == 0 or np.std(r) == 0:
        return float("nan")
    return float(np.corrcoef(e, r)[0, 1])


def accuracy_within(estimate, reference, threshold: float = 2.5) -> float:
    """Fraction of estimates within `threshold` bpm.

    2.5 bpm is the tolerance used by several rPPG benchmarks; it is a more
    interpretable summary than MAE for a presentation slide.
    """
    e, r = _paired(estimate, reference)
    return float(np.mean(np.abs(e - r) <= threshold)) if e.size else float("nan")


def bland_altman(estimate, reference) -> dict:
    """Bland-Altman agreement statistics.

    The standard analysis for comparing two measurement methods in the
    physiological literature, and expected by anyone reading this as a
    measurement paper. Correlation can look excellent while a constant bias
    makes the method clinically useless; this separates bias from spread.
    """
    e, r = _paired(estimate, reference)
    if e.size == 0:
        return {"mean": np.array([]), "diff": np.array([]), "bias": float("nan"),
                "sd": float("nan"), "loa_lower": float("nan"), "loa_upper": float("nan")}

    mean_values = (e + r) / 2.0
    differences = e - r
    bias = float(np.mean(differences))
    sd = float(np.std(differences, ddof=1)) if differences.size > 1 else 0.0
    return {
        "mean": mean_values,
        "diff": differences,
        "bias": bias,
        "sd": sd,
        "loa_lower": bias - 1.96 * sd,
        "loa_upper": bias + 1.96 * sd,
    }


def summarize(estimate, reference, snr: float | None = None) -> dict:
    """All headline metrics as one row for the benchmark table."""
    ba = bland_altman(estimate, reference)
    row = {
        "MAE": mae(estimate, reference),
        "RMSE": rmse(estimate, reference),
        "MAPE": mape(estimate, reference),
        "PearsonR": pearson_r(estimate, reference),
        "Acc@2.5bpm": accuracy_within(estimate, reference, 2.5),
        "Bias": ba["bias"],
        "LoA_lower": ba["loa_lower"],
        "LoA_upper": ba["loa_upper"],
        "n_windows": int(np.isfinite(np.asarray(estimate, dtype=float)).sum()),
    }
    if snr is not None:
        row["SNR_dB"] = snr
    return row
