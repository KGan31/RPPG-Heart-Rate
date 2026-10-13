#!/usr/bin/env python3
"""Sweep methods x pipeline configurations over a dataset.

This is the engine behind both the algorithm comparison and the preprocessing
ablation. Traces are extracted once per configuration and reused across all
methods, because decoding dominates runtime.

Usage:
    python scripts/run_benchmark.py --config configs/ablation.yaml
    python scripts/run_benchmark.py --data data/ --out results/benchmark.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rppg import hr as hr_mod, metrics
from rppg.methods import METHODS
from rppg.pipeline import PipelineConfig, extract_traces

try:
    import yaml
except ImportError:
    yaml = None

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}


def find_videos(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)


def ground_truth_for(video: Path) -> Path | None:
    """Ground truth lives beside the video as <stem>_gt.csv."""
    candidate = video.with_name(f"{video.stem}_gt.csv")
    return candidate if candidate.exists() else None


def load_ground_truth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", skip_header=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data[:, 0], data[:, 1]


def expand_configs(spec: dict) -> list[PipelineConfig]:
    """Cartesian product over the lists in a config file's `grid` section."""
    grid = spec.get("grid", {})
    if not grid:
        return [PipelineConfig(**spec.get("defaults", {}))]

    defaults = spec.get("defaults", {})
    keys = sorted(grid)
    configs = []
    for combination in itertools.product(*(grid[k] for k in keys)):
        params = dict(defaults)
        params.update(dict(zip(keys, combination)))
        configs.append(PipelineConfig(**params))
    return configs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("results/benchmark.csv"))
    parser.add_argument("--methods", nargs="+", default=sorted(METHODS), choices=sorted(METHODS))
    parser.add_argument("--window", type=float, default=10.0)
    parser.add_argument("--stride", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    if args.config:
        if yaml is None:
            parser.error("PyYAML is required for --config (pip install pyyaml)")
        spec = yaml.safe_load(args.config.read_text()) or {}
        configs = expand_configs(spec)
        args.methods = spec.get("methods", args.methods)
    else:
        configs = [PipelineConfig()]

    videos = find_videos(args.data)
    if not videos:
        parser.error(f"no videos found under {args.data}")

    print(f"{len(videos)} video(s) x {len(configs)} config(s) x {len(args.methods)} method(s)",
          file=sys.stderr)

    rows = []
    for video in videos:
        gt_path = ground_truth_for(video)
        reference = load_ground_truth(gt_path) if gt_path else None
        if reference is None:
            print(f"  {video.name}: no ground truth, reporting HR only", file=sys.stderr)

        for config in configs:
            started = time.perf_counter()
            try:
                traces = extract_traces(video, config, max_frames=args.max_frames)
            except Exception as exc:                       # noqa: BLE001
                print(f"  FAILED {video.name} [{config.label()}]: {exc}", file=sys.stderr)
                continue
            extraction_s = time.perf_counter() - started

            for name in args.methods:
                pulse = METHODS[name](traces.rgb, traces.fps)
                times, rates = hr_mod.windowed_hr(pulse, traces.fps, args.window, args.stride)

                row = {
                    "video": video.name,
                    "config": config.label(),
                    "method": name,
                    "fps": round(traces.fps, 3),
                    "detection_rate": round(traces.detection_rate, 4),
                    "gap_fraction": round(traces.gap_fraction, 4),
                    "mask_coverage": round(traces.mean_coverage, 4),
                    "hr_overall": round(hr_mod.hr_from_spectrum(pulse, traces.fps), 2),
                    "extract_s": round(extraction_s, 2),
                }

                if reference is not None and rates.size:
                    aligned = np.interp(times, reference[0], reference[1])
                    summary = metrics.summarize(
                        rates, aligned,
                        snr=hr_mod.signal_to_noise(pulse, traces.fps, float(np.median(aligned))),
                    )
                    row.update({k: (round(v, 4) if isinstance(v, float) else v)
                                for k, v in summary.items()})

                rows.append(row)
                print(f"  {video.name:28s} {config.label():34s} {name:6s} "
                      f"HR={row['hr_overall']:6.2f}"
                      + (f"  MAE={row.get('MAE', float('nan')):6.2f}" if reference is not None else ""),
                      file=sys.stderr)

    if not rows:
        print("no results produced", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nwrote {len(rows)} rows to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
