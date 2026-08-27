#!/usr/bin/env python3
"""Real-time heart rate from a webcam — the presentation demo.

Maintains a rolling buffer of RGB means and re-estimates the heart rate roughly
once a second from the trailing window. The displayed rate is deliberately
withheld until the buffer is full: an estimate from three seconds of video is
meaningless, and showing a confident wrong number is worse than showing nothing.

Usage:
    python scripts/live_demo.py
    python scripts/live_demo.py --method POS --window 8
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rppg import extract, hr as hr_mod, skin
from rppg.face import FaceTracker
from rppg.methods import METHODS
from rppg.roi import build_roi_mask


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--method", default="POS", choices=sorted(METHODS))
    parser.add_argument("--roi", default="forehead")
    parser.add_argument("--window", type=float, default=10.0, help="analysis window (s)")
    parser.add_argument("--fps", type=float, default=30.0, help="assumed capture rate")
    args = parser.parse_args()

    if not hasattr(cv2, "imshow"):
        print("error: this OpenCV build has no GUI support (headless wheel).\n"
              "       Install opencv-python instead of opencv-python-headless.",
              file=sys.stderr)
        return 1

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        print(f"error: cannot open camera {args.camera}", file=sys.stderr)
        return 1

    # Auto-exposure and auto-white-balance vary the image at a magnitude
    # comparable to the pulse itself, so disable them where the driver allows.
    capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    capture.set(cv2.CAP_PROP_AUTO_WB, 0)

    buffer_length = int(args.window * args.fps)
    trace: deque[np.ndarray] = deque(maxlen=buffer_length)
    method = METHODS[args.method]

    current_hr = None
    frame_index = 0

    print("press q to quit", file=sys.stderr)
    with FaceTracker() as tracker:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1

            face = tracker.process(frame)
            roi_mask = build_roi_mask(face, frame.shape[:2], args.roi)

            if roi_mask is not None:
                mask = skin.combined_mask(frame, roi_mask=roi_mask)
                trace.append(extract.spatial_mean(frame, mask))

                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(frame, contours, -1, (0, 255, 0), 1)
            else:
                trace.append(np.array([np.nan, np.nan, np.nan]))

            # Re-estimate about once a second, once there is a full window.
            if len(trace) == buffer_length and frame_index % int(args.fps) == 0:
                window = np.vstack(trace)
                if np.isnan(window).any(axis=1).mean() < 0.2:
                    try:
                        pulse = method(extract.interpolate_gaps(window), args.fps)
                        current_hr = hr_mod.hr_from_spectrum(pulse, args.fps)
                    except ValueError:
                        current_hr = None

            if current_hr is not None:
                label, colour = f"{current_hr:.1f} bpm", (0, 255, 0)
            else:
                filled = len(trace) / buffer_length
                label, colour = f"buffering {filled:.0%}", (0, 165, 255)

            cv2.putText(frame, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, colour, 2)
            cv2.putText(frame, f"{args.method} / {args.roi}", (20, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            if not face.found:
                cv2.putText(frame, "no face", (20, 115), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 0, 255), 2)

            cv2.imshow("rPPG live", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    capture.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
