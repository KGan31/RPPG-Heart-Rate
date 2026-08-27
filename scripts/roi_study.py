#!/usr/bin/env python3
"""Per-region pulse-strength map: where on the face is the signal strongest?

The original-research component. A single spatial mean over one ROI assumes that
every skin pixel in that region contributes equally, which is not obviously true:
perfusion varies across the face, and some regions deform far more than others
when the subject talks or moves.

This script extracts a separate trace per cell of a grid over the face, scores
each cell by pulse SNR against the reference heart rate, and renders the result
as a heat map. That map is the basis of both questions the study asks: which
region is genuinely best, and whether a quality-weighted combination of cells
beats a single mean.

Usage:
    python scripts/roi_study.py data/subject01_rest.mp4 \
        --ground-truth data/subject01_rest_gt.csv --out figures/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rppg import extract, hr as hr_mod
from rppg.methods import METHODS
from rppg.pipeline import PipelineConfig, extract_traces


def load_ground_truth(path: Path) -> float:
    """Median reference heart rate over the recording."""
    data = np.genfromtxt(path, delimiter=",", skip_header=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return float(np.median(data[:, 1]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--ground-truth", type=Path, default=None)
    parser.add_argument("--method", default="POS", choices=sorted(METHODS))
    parser.add_argument("--roi", default="full",
                        help="region to subdivide; 'full' covers the whole face")
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--cols", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()

    if not args.video.exists():
        parser.error(f"video not found: {args.video}")

    config = PipelineConfig(roi=args.roi, grid=(args.rows, args.cols))
    traces = extract_traces(args.video, config, verbose=True)
    print(traces.report(), file=sys.stderr)

    if not traces.grid_traces:
        print("error: no sub-region traces were produced (was a face detected?)",
              file=sys.stderr)
        return 1

    method = METHODS[args.method]
    reference_hr = (
        load_ground_truth(args.ground_truth) if args.ground_truth
        else hr_mod.hr_from_spectrum(method(traces.rgb, traces.fps), traces.fps)
    )
    source = "reference" if args.ground_truth else "whole-ROI estimate"
    print(f"scoring against {reference_hr:.1f} bpm ({source})", file=sys.stderr)

    # Score each cell by how cleanly it carries the pulse.
    snr_map = np.full((args.rows, args.cols), np.nan)
    for cell_id, cell_trace in traces.grid_traces.items():
        if cell_trace.shape[0] < traces.rgb.shape[0] * 0.8:
            continue        # cell was masked out for too much of the recording
        try:
            pulse = method(extract.interpolate_gaps(cell_trace), traces.fps)
        except ValueError:
            continue
        snr_map[cell_id // args.cols, cell_id % args.cols] = hr_mod.signal_to_noise(
            pulse, traces.fps, reference_hr
        )

    finite = np.isfinite(snr_map)
    if not finite.any():
        print("error: no cell produced a usable signal", file=sys.stderr)
        return 1

    best = np.unravel_index(np.nanargmax(snr_map), snr_map.shape)
    print(f"\nbest cell: row {best[0]}, col {best[1]} "
          f"at {snr_map[best]:.2f} dB", file=sys.stderr)
    print(f"cells scored: {finite.sum()}/{snr_map.size}", file=sys.stderr)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping the figure", file=sys.stderr)
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(snr_map, cmap="magma")
    for r in range(args.rows):
        for c in range(args.cols):
            if np.isfinite(snr_map[r, c]):
                ax.text(c, r, f"{snr_map[r, c]:.1f}", ha="center", va="center",
                        color="white", fontsize=8)
    ax.set_title(f"Pulse SNR by face region ({args.method})")
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    fig.colorbar(image, ax=ax, label="SNR (dB)")
    fig.tight_layout()

    output = args.out / f"roi_snr_map_{args.video.stem}.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"wrote {output}", file=sys.stderr)

    np.savetxt(args.out / f"roi_snr_map_{args.video.stem}.csv", snr_map, delimiter=",")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
