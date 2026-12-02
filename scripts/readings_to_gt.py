#!/usr/bin/env python3
"""Turn hand-logged oximeter readings into per-video ground-truth CSVs.

Input is a text file of the form used in videos/ground_truth.md:

    QASIM:
    S1: 82 85 83 88 ...
    S2: 137 136 139 ...

Readings may be separated by spaces or commas; values outside 30-220 bpm are
dropped as typos. Each `S<n>` line holds the readings noted down during
`<name>_scenario_<n>.mp4` or `<name>_S<n>.mp4`,
in order but without times. They are therefore placed **evenly across the
clip**: reading i of n sits at the centre of the i-th of n equal intervals,
t_i = (i + 0.5) * duration / n. If readings were actually taken at a fixed
interval from the start, pass --interval to use t_i = i * interval instead.

Writes `<video stem>_gt.csv` (time_seconds,hr_bpm) beside each video, which is
where run_benchmark.py looks for it.

Usage:
    python scripts/readings_to_gt.py videos/ground_truth.md --videos videos/
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rppg import io as vio


def parse_readings(path: Path) -> dict[tuple[str, int], list[float]]:
    readings: dict[tuple[str, int], list[float]] = {}
    subject = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        header = re.fullmatch(r"([A-Za-z][\w-]*)\s*:", line)
        if header and not re.fullmatch(r"S\d+\s*:", line):
            subject = header.group(1).lower()
            continue
        row = re.fullmatch(r"S(\d+)\s*:\s*(.*)", line)
        if row:
            if subject is None:
                raise ValueError(f"scenario line before any subject name: {raw!r}")
            values = [float(v) for v in re.split(r"[,\s]+", row.group(2).strip()) if v]
            bad = [v for v in values if not 30 <= v <= 220]
            if bad:
                print(f"  {subject} S{row.group(1)}: dropped implausible reading(s) {bad}",
                      file=sys.stderr)
            readings[(subject, int(row.group(1)))] = [v for v in values if 30 <= v <= 220]
    return readings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("readings", type=Path)
    parser.add_argument("--videos", type=Path, default=Path("videos"))
    parser.add_argument("--interval", type=float, default=None,
                        help="seconds between readings, if known (default: spread evenly)")
    args = parser.parse_args()

    readings = parse_readings(args.readings)
    written = 0
    for video in sorted(args.videos.glob("*_*.*")):
        if video.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
            continue
        match = re.fullmatch(r"(.+?)_(?:scenario_|S)(\d+)", video.stem, flags=re.IGNORECASE)
        key = (match.group(1).lower(), int(match.group(2))) if match else None
        if key not in readings:
            print(f"  {video.name}: no readings found, skipped", file=sys.stderr)
            continue

        values = np.asarray(readings[key])
        meta = vio.probe(video)
        duration = meta.n_frames / meta.fps if meta.fps > 0 else 0.0
        if args.interval:
            times = np.arange(values.size) * args.interval
        else:
            times = (np.arange(values.size) + 0.5) * duration / values.size

        out = video.with_name(f"{video.stem}_gt.csv")
        np.savetxt(out, np.c_[times, values], delimiter=",", fmt="%.2f",
                   header="time_seconds,hr_bpm", comments="")
        print(f"  {out.name}: {values.size} readings over {duration:.1f} s", file=sys.stderr)
        written += 1

    print(f"wrote {written} ground-truth file(s)", file=sys.stderr)
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
