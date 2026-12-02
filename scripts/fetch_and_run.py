#!/usr/bin/env python3
"""Download the dataset from Google Drive and run the benchmark on every video.

Usage (from the repository root):
    python scripts/fetch_and_run.py                  # download, then run all
    python scripts/fetch_and_run.py --skip-download  # run on files already there
    python scripts/fetch_and_run.py --dry-run        # download and list only

The Drive folder must be shared as "Anyone with the link". Ground truth is read
from <video>_gt.csv beside each video; if the download has none, the copy in
this repository's videos/ or videos2/ folder with the same name is used.
Each video gets its own result file, so an interrupted run resumes where it
stopped.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVE_URL = "https://drive.google.com/drive/folders/1EAV6i1Vo2Ly78KANXLMJ2OlAr5GIWqax"
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}


def download(url: str, dest: Path) -> None:
    try:
        import gdown
    except ImportError:
        sys.exit("gdown is not installed: pip install gdown")
    dest.mkdir(parents=True, exist_ok=True)
    if gdown.download_folder(url=url, output=str(dest), quiet=False) is None:
        sys.exit("download failed: check the folder is shared as 'Anyone with the link'")


def add_ground_truth(video: Path) -> bool:
    target = video.with_name(f"{video.stem}_gt.csv")
    if target.exists():
        return True
    for folder in ("videos", "videos2"):
        source = ROOT / folder / target.name
        if source.exists():
            shutil.copy(source, target)
            return True
    return False


def combine(files: list[Path], out: Path) -> None:
    rows = []
    for path in files:
        with path.open(newline="") as handle:
            rows.extend(csv.DictReader(handle))
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=DRIVE_URL)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "drive")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "drive")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "baseline.yaml")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.skip_download:
        download(args.url, args.data)

    videos = sorted(p for p in args.data.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)
    if not videos:
        sys.exit(f"no videos found under {args.data}")

    # Separate result folders per config, so one run never reuses another's files.
    out_dir = args.out / args.config.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    done, failed = [], []
    for number, video in enumerate(videos, 1):
        has_gt = add_ground_truth(video)
        relative = video.relative_to(args.data)
        result = out_dir / ("__".join(relative.with_suffix("").parts) + ".csv")
        note = "" if has_gt else "  (no ground truth: heart rate only)"
        print(f"[{number}/{len(videos)}] {relative}{note}", flush=True)
        if args.dry_run:
            continue
        if not result.exists():
            code = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "run_benchmark.py"),
                 "--config", str(args.config), "--data", str(video), "--out", str(result)],
                cwd=ROOT,
            ).returncode
            if code != 0 or not result.exists():
                failed.append(str(relative))
                continue
        done.append(result)

    if not args.dry_run:
        combine(done, args.out / f"{args.config.stem}_all.csv")
    if failed:
        print("failed:", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
