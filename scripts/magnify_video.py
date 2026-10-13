#!/usr/bin/env python3
"""Magnify subtle color/pulse changes in video using Eulerian Video Magnification (EVM).

Implements the Wu et al. (SIGGRAPH 2012) framework to amplify imperceptible
skin color variations caused by the cardiac pulse, writes the magnified video,
and estimates the subject's heart rate.

Usage:
    python scripts/magnify_video.py input.mp4 --out amplified.mp4
    python scripts/magnify_video.py input.mp4 --alpha 60 --plot figures/evm_result.png
    python scripts/magnify_video.py input.mp4 --band 0.8 2.5 --levels 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rppg import HR_BAND_HZ, evm, hr as hr_mod, io as vio
from rppg.face import FaceTracker
from rppg.pipeline import PipelineConfig
from rppg import roi as roi_mod
from rppg.skin import combined_mask



def plot_evm_diagnostics(
    time_sec: np.ndarray,
    raw_pulse: np.ndarray,
    mag_pulse: np.ndarray,
    fps: float,
    hr_bpm: float,
    snr_db: float,
    band: tuple[float, float],
    out_path: Path,
) -> None:
    """Plot pulse waveform and Welch power spectral density."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("warning: matplotlib not installed; skipping plot", file=sys.stderr)
        return

    freqs, psd = hr_mod.welch_psd(mag_pulse, fps=fps, band=band)

    fig, (ax_time, ax_freq) = plt.subplots(2, 1, figsize=(9, 6), sharex=False)

    # Time-domain waveform (zoom to up to 12 seconds for clear wave visualization)
    max_t = min(time_sec[-1], 12.0)
    idx = time_sec <= max_t

    t_plot = time_sec[idx]
    raw_norm = (raw_pulse[idx] - np.mean(raw_pulse[idx])) / (np.std(raw_pulse[idx]) + 1e-9)
    mag_norm = (mag_pulse[idx] - np.mean(mag_pulse[idx])) / (np.std(mag_pulse[idx]) + 1e-9)

    ax_time.plot(t_plot, raw_norm, label="Raw skin trace", color="#888888", alpha=0.7, linestyle="--")
    ax_time.plot(t_plot, mag_norm, label="EVM magnified pulse", color="#d62728", linewidth=1.8)
    ax_time.set_xlabel("Time (seconds)")
    ax_time.set_ylabel("Normalized amplitude")
    ax_time.set_title("Eulerian Video Magnification — Cardiac Waveform")
    ax_time.legend(loc="upper right", frameon=True)
    ax_time.grid(alpha=0.3)

    # Frequency-domain PSD
    freqs_bpm = freqs * 60.0
    ax_freq.plot(freqs_bpm, psd, color="#1f77b4", linewidth=1.8)
    if np.isfinite(hr_bpm):
        ax_freq.axvline(hr_bpm, color="#d62728", linestyle=":", linewidth=2.0,
                        label=f"Peak HR: {hr_bpm:.1f} bpm ({hr_bpm/60.0:.2f} Hz)")
        # Plot harmonic if within band
        harmonic_bpm = 2.0 * hr_bpm
        if band[0] * 60.0 <= harmonic_bpm <= band[1] * 60.0:
            ax_freq.axvline(harmonic_bpm, color="#ff7f0e", linestyle="--", alpha=0.7,
                            label=f"2nd harmonic: {harmonic_bpm:.1f} bpm")

    ax_freq.set_xlabel("Frequency (beats per minute / bpm)")
    ax_freq.set_ylabel("Power Spectral Density")
    ax_freq.set_title(f"Welch PSD — SNR: {snr_db:.2f} dB")
    ax_freq.legend(loc="upper right", frameon=True)
    ax_freq.grid(alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved diagnostic plot to: {out_path}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("video", type=Path, help="input video path")
    parser.add_argument("--out", "-o", type=Path, default=None,
                        help="path to write magnified video (default: <name>_magnified.mp4)")
    parser.add_argument("--alpha", type=float, default=50.0,
                        help="chrominance magnification factor (default: 50.0)")
    parser.add_argument("--alpha-y", type=float, default=0.0,
                        help="luminance magnification factor (default: 0.0)")
    parser.add_argument("--band", type=float, nargs=2, default=list(HR_BAND_HZ),
                        metavar=("LOW", "HIGH"),
                        help="cardiac frequency passband in Hz (default: 0.7 4.0)")
    parser.add_argument("--levels", type=int, default=4,
                        help="Gaussian pyramid downsampling levels (default: 4)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="maximum number of frames to process")
    parser.add_argument("--plot", type=Path, default=None,
                        help="path to save pulse & PSD figure (.png)")
    parser.add_argument("--roi", default="forehead",
                        choices=["forehead", "cheeks", "nose", "full", "none"],
                        help="face ROI for pulse extraction (default: forehead)")
    parser.add_argument("--json", action="store_true",
                        help="emit JSON metrics output to stdout")
    args = parser.parse_args()

    if not args.video.exists():
        parser.error(f"video not found: {args.video}")

    meta = vio.probe(args.video)
    print(f"Loaded: {meta}", file=sys.stderr)

    band = (float(args.band[0]), float(args.band[1]))
    out_video_path = args.out or args.video.with_name(f"{args.video.stem}_magnified.mp4")

    # Read frames
    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    for _, t_sec, frame in vio.read_frames(args.video, max_frames=args.max_frames):
        frames.append(frame)
        timestamps.append(t_sec)

    n_frames = len(frames)
    if n_frames < 10:
        print(f"error: video has too few frames ({n_frames})", file=sys.stderr)
        return 1

    fps = vio.effective_fps(np.asarray(timestamps), meta.fps)
    time_axis = np.asarray(timestamps)

    print(f"Running EVM (alpha={args.alpha}, levels={args.levels}, band={band} Hz)...",
          file=sys.stderr)

    # 1. Magnify video frames
    mag_frames = evm.magnify_video_sequence(
        frames=frames,
        fps=fps,
        band=band,
        alpha=args.alpha,
        alpha_y=args.alpha_y,
        levels=args.levels,
    )

    # 2. Write magnified video
    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = mag_frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        print(f"error: failed to open writer for {out_video_path}", file=sys.stderr)
        return 1

    try:
        for f in mag_frames:
            writer.write(f)
    finally:
        writer.release()
    print(f"Wrote magnified video to: {out_video_path}", file=sys.stderr)

    # 3. Extract pulse signal using face ROI tracking
    raw_means: list[float] = []
    mag_means: list[float] = []

    if args.roi == "none":
        for raw_f, mag_f in zip(frames, mag_frames):
            raw_means.append(float(raw_f[..., 1].mean()))
            mag_means.append(float(mag_f[..., 1].mean()))
    else:
        with FaceTracker(backend="auto") as tracker:
            for raw_f, mag_f in zip(frames, mag_frames):
                face = tracker.process(raw_f)
                roi_mask = roi_mod.build_roi_mask(face, raw_f.shape[:2], args.roi)
                mask = combined_mask(raw_f, roi_mask=roi_mask, method="ycrcb")

                skin_m = mask > 0
                if np.any(skin_m):
                    raw_means.append(float(raw_f[skin_m, 1].mean()))
                    mag_means.append(float(mag_f[skin_m, 1].mean()))
                else:
                    raw_means.append(float(raw_f[..., 1].mean()))
                    mag_means.append(float(mag_f[..., 1].mean()))

    raw_arr = np.asarray(raw_means, dtype=float)
    mag_arr = np.asarray(mag_means, dtype=float)

    # Cardiac pulse: inverted green reflectance
    raw_pulse = -evm.bandpass(evm.normalize(raw_arr), fps=fps, band=band)
    mag_pulse = -evm.bandpass(evm.normalize(mag_arr), fps=fps, band=band)

    hr_spectral = hr_mod.hr_from_spectrum(mag_pulse, fps=fps, band=band)
    hr_peaks = hr_mod.hr_from_peaks(mag_pulse, fps=fps, band=band)
    snr_db = hr_mod.signal_to_noise(mag_pulse, fps=fps, hr_bpm=hr_spectral, band=band)

    results = {
        "video": str(args.video),
        "output_video": str(out_video_path),
        "frames": n_frames,
        "fps": fps,
        "alpha": args.alpha,
        "band_hz": band,
        "hr_bpm_spectral": round(hr_spectral, 2),
        "hr_bpm_peaks": round(hr_peaks, 2) if np.isfinite(hr_peaks) else None,
        "snr_db": round(snr_db, 2),
    }

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print("—" * 50)
        print("Eulerian Video Magnification — Results")
        print("—" * 50)
        print(f"Frames processed : {n_frames} ({n_frames/fps:.1f} s @ {fps:.2f} fps)")
        print(f"Magnification    : alpha={args.alpha}, levels={args.levels}")
        print(f"Passband         : {band[0]:.2f} - {band[1]:.2f} Hz ({band[0]*60:.0f} - {band[1]*60:.0f} bpm)")
        print(f"Estimated HR     : {hr_spectral:.1f} bpm (spectral peak)")
        if np.isfinite(hr_peaks):
            print(f"Inter-beat HR    : {hr_peaks:.1f} bpm (peak intervals)")
        print(f"Pulse SNR        : {snr_db:.2f} dB")
        print(f"Output video     : {out_video_path}")
        print("—" * 50)

    # 4. Optional diagnostic plot
    if args.plot:
        plot_evm_diagnostics(
            time_sec=time_axis,
            raw_pulse=raw_pulse,
            mag_pulse=mag_pulse,
            fps=fps,
            hr_bpm=hr_spectral,
            snr_db=snr_db,
            band=band,
            out_path=args.plot,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
