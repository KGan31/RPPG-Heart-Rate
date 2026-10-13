#!/usr/bin/env python3
"""Estimate heart rate from a single video with one or more methods.

Usage:
    python scripts/run_pipeline.py data/subject01_rest.mp4
    python scripts/run_pipeline.py video.mp4 --methods CHROM POS --roi cheeks
    python scripts/run_pipeline.py video.mp4 --ground-truth data/subject01_gt.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rppg import hr as hr_mod, io as vio, metrics
from rppg.methods import METHODS
from rppg.pipeline import PipelineConfig, extract_traces


def load_ground_truth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load reference HR from a two-column CSV: time_seconds,hr_bpm."""
    data = np.genfromtxt(path, delimiter=",", skip_header=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] < 2:
        raise ValueError(f"{path} must have columns: time_seconds,hr_bpm")
    return data[:, 0], data[:, 1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--methods", nargs="+", default=["CHROM", "POS"],
                        choices=sorted(METHODS))
    parser.add_argument("--roi", default="forehead")
    parser.add_argument("--skin", default="ycrcb", choices=["ycrcb", "hsv", "none"])
    parser.add_argument("--no-morphology", action="store_true")
    parser.add_argument("--no-quality-mask", action="store_true")
    parser.add_argument("--preprocess", nargs="*", default=[],
                        choices=["gray_world", "illumination", "clahe"])
    parser.add_argument("--pooling", default="mean", choices=["mean", "median"])
    parser.add_argument("--backend", default="auto", choices=["auto", "mediapipe", "haar"])
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--window", type=float, default=10.0, help="window length (s)")
    parser.add_argument("--stride", type=float, default=1.0, help="window stride (s)")
    parser.add_argument("--ground-truth", type=Path, default=None)
    parser.add_argument("--save-trace", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    args = parser.parse_args()

    if not args.video.exists():
        parser.error(f"video not found: {args.video}")

    print(vio.probe(args.video), file=sys.stderr)

    config = PipelineConfig(
        roi=args.roi,
        skin_method=args.skin,
        morphology=not args.no_morphology,
        quality_mask=not args.no_quality_mask,
        preprocess_steps=list(args.preprocess),
        pooling=args.pooling,
        backend=args.backend,
    )

    traces = extract_traces(args.video, config, max_frames=args.max_frames, verbose=True)
    print(traces.report(), file=sys.stderr)

    if args.save_trace:
        args.save_trace.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save_trace, rgb=traces.rgb, timestamps=traces.timestamps,
                 fps=traces.fps)

    reference_times = reference_hr = None
    if args.ground_truth:
        reference_times, reference_hr = load_ground_truth(args.ground_truth)

    results = {}
    for name in args.methods:
        pulse = METHODS[name](traces.rgb, traces.fps)
        overall = hr_mod.hr_from_spectrum(pulse, traces.fps)
        times, rates = hr_mod.windowed_hr(pulse, traces.fps, args.window, args.stride)

        row = {
            "hr_overall_bpm": round(float(overall), 2),
            "hr_windowed_median_bpm": round(float(np.nanmedian(rates)), 2) if rates.size else None,
            "n_windows": int(rates.size),
        }

        if reference_hr is not None and rates.size:
            # Sample the reference at our window centres so the series align.
            aligned = np.interp(times, reference_times, reference_hr)
            row.update({
                k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in metrics.summarize(
                    rates, aligned,
                    snr=hr_mod.signal_to_noise(pulse, traces.fps, float(np.median(aligned))),
                ).items()
            })

        results[name] = row

    if args.json:
        print(json.dumps({"video": str(args.video), "config": config.label(),
                          "fps": traces.fps, "results": results}, indent=2))
    else:
        print(f"\n{'method':8s} {'HR (bpm)':>10s} {'windowed':>10s}", end="")
        if reference_hr is not None:
            print(f" {'MAE':>8s} {'RMSE':>8s} {'r':>7s} {'SNR dB':>8s}", end="")
        print()
        for name, row in results.items():
            print(f"{name:8s} {row['hr_overall_bpm']:>10.2f} "
                  f"{row['hr_windowed_median_bpm'] or float('nan'):>10.2f}", end="")
            if reference_hr is not None:
                print(f" {row['MAE']:>8.2f} {row['RMSE']:>8.2f} "
                      f"{row['PearsonR']:>7.3f} {row['SNR_dB']:>8.2f}", end="")
            print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
