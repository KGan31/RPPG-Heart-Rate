#!/usr/bin/env python3
"""Render the report figures from a benchmark CSV.

Usage:
    python scripts/make_figures.py results/benchmark.csv --out figures/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import matplotlib
    matplotlib.use("Agg")           # headless: write files, never open a window
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib is required (pip install matplotlib)", file=sys.stderr)
    raise SystemExit(1)

try:
    import pandas as pd
except ImportError:
    print("pandas is required (pip install pandas)", file=sys.stderr)
    raise SystemExit(1)


def plot_method_comparison(df: pd.DataFrame, out_dir: Path) -> None:
    """Grouped bar chart of MAE per method — the headline result."""
    if "MAE" not in df.columns:
        print("  skipping method comparison: no ground truth in results", file=sys.stderr)
        return

    summary = df.groupby("method")["MAE"].agg(["mean", "std"]).sort_values("mean")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(summary.index, summary["mean"], yerr=summary["std"].fillna(0),
           capsize=4, color="#4C72B0", edgecolor="black", linewidth=0.6)
    ax.set_ylabel("MAE (bpm)")
    ax.set_xlabel("Method")
    ax.set_title("Heart-rate error by algorithm (lower is better)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "method_comparison.png", dpi=200)
    plt.close(fig)


def plot_ablation_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    """Method x configuration MAE grid — the preprocessing ablation."""
    if "MAE" not in df.columns or df["config"].nunique() < 2:
        print("  skipping ablation heatmap: needs >1 config with ground truth", file=sys.stderr)
        return

    table = df.pivot_table(index="config", columns="method", values="MAE", aggfunc="mean")

    fig, ax = plt.subplots(figsize=(1.4 * len(table.columns) + 4, 0.4 * len(table) + 2))
    image = ax.imshow(table.values, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(table.index)), table.index, fontsize=7)
    ax.set_title("MAE (bpm) by pipeline configuration")

    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.values[i, j]
            if np.isfinite(value):
                ax.text(j, i, f"{value:.1f}", ha="center", va="center",
                        color="white", fontsize=7)

    fig.colorbar(image, ax=ax, label="MAE (bpm)")
    fig.tight_layout()
    fig.savefig(out_dir / "ablation_heatmap.png", dpi=200)
    plt.close(fig)


def plot_bland_altman(df: pd.DataFrame, out_dir: Path) -> None:
    """Bland-Altman-style bias plot from the per-row aggregate statistics."""
    if "Bias" not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, group in df.groupby("method"):
        ax.scatter(group["hr_overall"], group["Bias"], label=method, alpha=0.7, s=30)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Estimated heart rate (bpm)")
    ax.set_ylabel("Bias vs. reference (bpm)")
    ax.set_title("Agreement with contact reference")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "bland_altman.png", dpi=200)
    plt.close(fig)


def write_summary_table(df: pd.DataFrame, out_dir: Path) -> None:
    """LaTeX + Markdown tables ready to paste into the report."""
    columns = [c for c in ["MAE", "RMSE", "MAPE", "PearsonR", "Acc@2.5bpm", "SNR_dB"]
               if c in df.columns]
    if not columns:
        return

    summary = df.groupby("method")[columns].mean().sort_values(columns[0]).round(3)

    # Markdown is written directly rather than via DataFrame.to_markdown(),
    # which needs the optional `tabulate` package; one table is not worth an
    # extra dependency in requirements.txt.
    header = "| method | " + " | ".join(summary.columns) + " |"
    divider = "|---" * (len(summary.columns) + 1) + "|"
    lines = [header, divider]
    for method, row in summary.iterrows():
        lines.append(f"| {method} | " + " | ".join(f"{v:g}" for v in row) + " |")
    (out_dir / "summary_table.md").write_text("\n".join(lines) + "\n")

    (out_dir / "summary_table.tex").write_text(summary.to_latex())
    print(summary.to_string())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()

    if not args.results.exists():
        parser.error(f"results file not found: {args.results}")

    df = pd.read_csv(args.results)
    args.out.mkdir(parents=True, exist_ok=True)

    plot_method_comparison(df, args.out)
    plot_ablation_heatmap(df, args.out)
    plot_bland_altman(df, args.out)
    write_summary_table(df, args.out)

    print(f"\nfigures written to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
