#!/usr/bin/env python3
"""Run a benchmark config with a single decoding pass per video.

Same stages and metrics as run_benchmark.py, but the face is tracked once per
frame and shared by every ROI / mask setting, which is far faster for grids.
Supports grids over roi, skin_method, morphology and quality_mask.

Usage:
    python scripts/fast_ablation.py videos/qasim_scenario_1.mp4 \
        --config configs/ablation.yaml --seconds 30 --out results/x.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rppg import extract, hr as hr_mod, io as vio, metrics, roi as roi_mod, skin
from rppg.face import FaceTracker
from rppg.methods import METHODS
from run_benchmark import expand_configs, ground_truth_for, load_ground_truth


def traces_for_all(video: Path, configs, max_frames: int):
    """One pass over the video; returns {label: (rgb, fps)}."""
    meta = vio.probe(video)
    rows = {c.label(): [] for c in configs}
    times = []
    first = configs[0]
    with FaceTracker(backend=first.backend, smoothing=first.smoothing) as tracker:
        for _, timestamp, frame in vio.read_frames(video, max_frames):
            face = tracker.process(frame)
            times.append(timestamp)
            rois, masks = {}, {}
            for config in configs:
                if config.roi not in rois:
                    region = roi_mod.build_roi_mask(face, frame.shape[:2], config.roi)
                    box = None
                    if region is not None and region.any():
                        ys, xs = np.nonzero(region)
                        box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
                    rois[config.roi] = (region, box)
                region, box = rois[config.roi]
                if box is None:
                    rows[config.label()].append(np.full(3, np.nan))
                    continue
                key = (config.skin_method, config.morphology, config.quality_mask)
                if key not in masks:
                    masks[key] = skin.combined_mask(
                        frame, method=key[0], morphology=key[1], quality=key[2])
                # Crop to the ROI's bounding box: same pixels, much less work.
                mask = masks[key][box] & region[box]
                rows[config.label()].append(extract.spatial_mean(frame[box], mask))

    times = np.asarray(times, dtype=float)
    fps = vio.effective_fps(times, meta.fps)
    out = {}
    for label, values in rows.items():
        trace = extract.interpolate_gaps(np.vstack(values))
        if np.all(np.diff(times) > 0):
            trace, _ = vio.resample_uniform(trace, times, fps)
        out[label] = (trace, fps)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--window", type=float, default=10.0)
    parser.add_argument("--stride", type=float, default=1.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    spec = yaml.safe_load(args.config.read_text())
    configs = expand_configs(spec)
    gt = ground_truth_for(args.video)
    if gt is None:
        parser.error(f"no ground truth beside {args.video}")
    ref_t, ref_hr = load_ground_truth(gt)

    max_frames = int(round(args.seconds * vio.probe(args.video).fps))
    traces = traces_for_all(args.video, configs, max_frames)

    results = []
    for config in configs:
        rgb, fps = traces[config.label()]
        for name in spec["methods"]:
            pulse = METHODS[name](rgb, fps)
            times, rates = hr_mod.windowed_hr(pulse, fps, args.window, args.stride)
            aligned = np.interp(times, ref_t, ref_hr)
            summary = metrics.summarize(
                rates, aligned,
                snr=hr_mod.signal_to_noise(pulse, fps, float(np.median(aligned))))
            results.append({"video": args.video.name, "config": config.label(), "method": name,
                            "hr_overall": round(hr_mod.hr_from_spectrum(pulse, fps), 2), **summary})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"wrote {len(results)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
