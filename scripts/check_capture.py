#!/usr/bin/env python3
"""Pre-flight check: is this camera and lighting good enough to measure a pulse?

Run this before recording anything. rPPG fails silently -- a bad recording still
produces a confident-looking number -- so the failure modes are worth catching
in ten seconds rather than after an hour of filming.

Usage:
    python scripts/check_capture.py                 # webcam
    python scripts/check_capture.py --video clip.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rppg import extract, roi, skin
from rppg.face import FaceTracker

# Face pixels below this mean brightness sit near the sensor noise floor, and
# their chrominance drifts out of the range the skin rule accepts.
MIN_FACE_BRIGHTNESS = 60
MAX_FACE_BRIGHTNESS = 235
# Per-channel relative variation. A real pulse is a fraction of a percent;
# several percent means motion or lighting is dominating the trace.
MAX_RELATIVE_VARIATION = 3.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--roi", default="forehead")
    args = parser.parse_args()

    capture = cv2.VideoCapture(str(args.video) if args.video else args.camera)
    if not capture.isOpened():
        print(f"FAIL: cannot open {'video' if args.video else 'camera'}", file=sys.stderr)
        return 1

    if not args.video:
        time.sleep(2.0)     # let auto-exposure settle before judging it

    rows, brightness = [], []
    detected = total = 0
    skin_kept = skin_total = 0

    with FaceTracker() as tracker:
        start = time.time()
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if not args.video and time.time() - start > args.seconds:
                break
            total += 1

            face = tracker.process(frame)
            if not face.found:
                rows.append(np.array([np.nan] * 3))
                continue

            detected += 1
            roi_mask = roi.build_roi_mask(face, frame.shape[:2], args.roi)
            if roi_mask is None:
                rows.append(np.array([np.nan] * 3))
                continue

            brightness.append(float(frame[roi_mask > 0].mean()))
            mask = skin.combined_mask(frame, roi_mask=roi_mask, method="ycrcb")
            skin_kept += int(np.count_nonzero(mask))
            skin_total += int(np.count_nonzero(roi_mask))
            rows.append(extract.spatial_mean(frame, mask))

    capture.release()

    if total == 0:
        print("FAIL: no frames captured", file=sys.stderr)
        return 1

    trace = np.vstack(rows)
    detection_rate = detected / total
    gap_rate = extract.gap_fraction(trace)
    mean_brightness = float(np.mean(brightness)) if brightness else 0.0
    skin_rate = (skin_kept / skin_total) if skin_total else 0.0

    print(f"frames                 {total}")
    print(f"face detected          {detection_rate:.0%}")
    print(f"usable ROI samples     {1 - gap_rate:.0%}")
    print(f"face brightness        {mean_brightness:.0f} / 255")
    print(f"skin pixels kept       {skin_rate:.0%} of ROI")

    problems: list[str] = []

    if detection_rate < 0.9:
        problems.append(
            f"Face found in only {detection_rate:.0%} of frames. MediaPipe needs a "
            "roughly frontal view -- face the camera squarely and keep the head "
            "upright; a profile or strongly tilted pose is not detected."
        )

    if mean_brightness < MIN_FACE_BRIGHTNESS:
        problems.append(
            f"Face is underexposed (mean {mean_brightness:.0f}). This is the most "
            "common cause of a silent failure: a bright wall or a lamp in frame "
            "makes the camera expose for the background, leaving skin near the "
            "noise floor and its chrominance below the skin-detection threshold. "
            "Put the light source BEHIND the camera, facing you -- never in frame."
        )
    elif mean_brightness > MAX_FACE_BRIGHTNESS:
        problems.append(
            f"Face is overexposed (mean {mean_brightness:.0f}). Clipped pixels are "
            "pinned at the sensor ceiling and cannot vary with blood volume."
        )

    if skin_rate < 0.5 and mean_brightness >= MIN_FACE_BRIGHTNESS:
        problems.append(
            f"Only {skin_rate:.0%} of ROI pixels pass the skin rule. Check for "
            "strong colour casts, or try --skin hsv / --skin none."
        )

    if not np.isnan(trace).all():
        filled = extract.interpolate_gaps(trace) if gap_rate < 1.0 else trace
        variation = float(np.max(filled.std(axis=0) / np.maximum(filled.mean(axis=0), 1e-6)) * 100)
        print(f"trace variation        {variation:.2f}% per channel")
        if variation > MAX_RELATIVE_VARIATION:
            problems.append(
                f"Trace varies by {variation:.1f}% per channel. A real pulse is a "
                "fraction of one percent, so motion or changing light is dominating "
                "the signal. Sit still, and avoid mains-powered fluorescent or LED "
                "lighting (it flickers at 100/120Hz, which aliases into the "
                "heart-rate band)."
            )

    print()
    if problems:
        print("NOT READY TO RECORD:\n")
        for i, problem in enumerate(problems, 1):
            print(f"  {i}. {problem}\n")
        return 1

    print("Capture looks usable. Lock auto-exposure and auto-white-balance if")
    print("your camera app allows it, then record.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
