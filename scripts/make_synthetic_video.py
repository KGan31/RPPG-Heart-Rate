#!/usr/bin/env python3
"""Generate a synthetic face video with a known heart rate.

Not a substitute for real data -- it has no real skin, no real optics and no
real motion. Its purpose is to give the pipeline an end-to-end test with a known
answer, so that the plumbing (decode, mask, pool, filter, FFT) can be verified
before any recordings exist, and to keep CI runnable without committing video.

Usage:
    python scripts/make_synthetic_video.py out.mp4 --hr 72 --duration 30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.synthetic import OPTICAL_DIRECTION, PBV_SIGNATURE, SKIN_BASE_RGB


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hr", type=float, default=72.0)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--size", type=int, nargs=2, default=[480, 640], metavar=("H", "W"))
    parser.add_argument("--amplitude", type=float, default=0.02)
    parser.add_argument("--noise", type=float, default=2.0)
    parser.add_argument("--drift", type=float, default=4.0)
    parser.add_argument("--motion", type=float, default=0.0,
                        help="peak sinusoidal face displacement in pixels")
    parser.add_argument("--pulse-direction", default="optical",
                        choices=["optical", "pbv"],
                        help="colour direction the pulse is injected along; "
                             "'optical' is the realistic green-dominant response, "
                             "'pbv' is the flat blood-volume signature that only "
                             "PBV can detect (see tests/synthetic.py)")
    args = parser.parse_args()

    direction = OPTICAL_DIRECTION if args.pulse_direction == "optical" else PBV_SIGNATURE

    height, width = args.size
    n_frames = int(round(args.duration * args.fps))
    rng = np.random.default_rng(0)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (width, height))
    if not writer.isOpened():
        print(f"error: cannot open writer for {args.output}", file=sys.stderr)
        return 1

    # A filled ellipse standing in for a face, on a static background.
    centre = np.array([width // 2, height // 2])
    axes = (width // 5, height // 3)

    for i in range(n_frames):
        t = i / args.fps
        pulse = np.sin(2 * np.pi * (args.hr / 60.0) * t)
        drift = args.drift * np.sin(2 * np.pi * 0.15 * t)

        frame = np.full((height, width, 3), 40, dtype=np.float32)
        # Convert RGB -> BGR once, here at the OpenCV boundary.
        skin_colour = (SKIN_BASE_RGB * (1.0 + args.amplitude * direction * pulse))[::-1]

        offset = np.array([args.motion * np.sin(2 * np.pi * 0.3 * t), 0.0])
        face_centre = tuple((centre + offset).astype(int))

        cv2.ellipse(frame, face_centre, axes, 0, 0, 360,
                    tuple(float(c) for c in skin_colour), -1)
        frame += drift + rng.normal(0.0, args.noise, frame.shape)
        writer.write(np.clip(frame, 0, 255).astype(np.uint8))

    writer.release()
    print(f"wrote {args.output}: {n_frames} frames, {args.hr} bpm, {args.fps} fps, "
          f"pulse direction={args.pulse_direction}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
