#!/usr/bin/env python3
"""Capture face video from camera, apply EVM, and measure heart rate.

Records a live webcam clip, applies Eulerian Video Magnification to reveal
sub-perceptual vascular flush, outputs both the raw and magnified video,
extracts the photoplethysmographic pulse signal, and estimates the heart rate.

Usage:
    python scripts/record_and_magnify.py
    python scripts/record_and_magnify.py --duration 12 --alpha 60
    python scripts/record_and_magnify.py --no-preview
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rppg import HR_BAND_HZ, evm, hr as hr_mod, io as vio, skin
from rppg.face import FaceTracker
from rppg import roi as roi_mod


def capture_webcam(
    camera_index: int = 0,
    duration_s: float = 10.0,
    countdown_s: float = 3.0,
    show_preview: bool = True,
    width: int = 640,
    height: int = 480,
) -> tuple[list[np.ndarray], list[float], float]:
    """Capture frames and precise timestamps from webcam with interactive preview."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open camera {camera_index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    window_name = "EVM Pulse Capture — Stay Still & Face Camera"
    if show_preview and hasattr(cv2, "namedWindow"):
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        except Exception:
            show_preview = False

    # 1. Countdown phase (allows auto-exposure to settle and user to position face)
    start_countdown = time.time()
    with FaceTracker(backend="auto") as tracker:
        while show_preview and (time.time() - start_countdown < countdown_s):
            ret, frame = cap.read()
            if not ret:
                break
            remaining = countdown_s - (time.time() - start_countdown)

            display = frame.copy()
            face = tracker.process(frame)
            if face.bbox is not None:
                x, y, w, h = face.bbox
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(display, "Face Detected", (x, max(20, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            text = f"Recording in: {remaining:.1f}s — Look at camera & stay still"
            cv2.putText(display, text, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(window_name, display)
            if cv2.waitKey(30) & 0xFF == ord("q"):
                cap.release()
                cv2.destroyAllWindows()
                sys.exit(0)

        # 2. Recording phase
        frames: list[np.ndarray] = []
        timestamps: list[float] = []

        start_time = time.perf_counter()
        elapsed = 0.0

        while elapsed < duration_s:
            ret, frame = cap.read()
            if not ret:
                break
            now = time.perf_counter()
            elapsed = now - start_time

            frames.append(frame)
            timestamps.append(elapsed)

            if show_preview:
                display = frame.copy()
                progress = elapsed / duration_s
                bar_w = int(display.shape[1] * 0.8)
                cv2.rectangle(display, (40, display.shape[0] - 40),
                              (40 + bar_w, display.shape[0] - 25), (50, 50, 50), -1)
                cv2.rectangle(display, (40, display.shape[0] - 40),
                              (40 + int(bar_w * progress), display.shape[0] - 25), (0, 0, 255), -1)

                cv2.putText(display, f"Recording: {elapsed:.1f}s / {duration_s:.1f}s (Stay Still)",
                            (40, display.shape[0] - 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.imshow(window_name, display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    cap.release()
    if show_preview and hasattr(cv2, "destroyAllWindows"):
        cv2.destroyAllWindows()

    if not frames:
        raise RuntimeError("no frames captured from camera")

    time_arr = np.asarray(timestamps)
    effective_fps = float(len(frames) / (time_arr[-1] - time_arr[0])) if len(frames) > 1 else 30.0

    return frames, timestamps, effective_fps


def plot_results(
    time_sec: np.ndarray,
    raw_pulse: np.ndarray,
    mag_pulse: np.ndarray,
    fps: float,
    hr_bpm: float,
    snr_db: float,
    band: tuple[float, float],
    out_path: Path,
) -> None:
    """Plot time-domain cardiac waveform and Welch PSD spectrum."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("warning: matplotlib not installed; skipping plot", file=sys.stderr)
        return

    freqs, psd = hr_mod.welch_psd(mag_pulse, fps=fps, band=band)

    fig, (ax_time, ax_freq) = plt.subplots(2, 1, figsize=(10, 6.5))

    # Time-domain waveform
    t_plot = time_sec
    raw_norm = (raw_pulse - np.mean(raw_pulse)) / (np.std(raw_pulse) + 1e-9)
    mag_norm = (mag_pulse - np.mean(mag_pulse)) / (np.std(mag_pulse) + 1e-9)

    ax_time.plot(t_plot, raw_norm, label="Raw skin trace", color="#7f7f7f", alpha=0.6, linestyle="--")
    ax_time.plot(t_plot, mag_norm, label="EVM magnified pulse signal", color="#d62728", linewidth=2.0)
    ax_time.set_xlabel("Time (seconds)", fontsize=11)
    ax_time.set_ylabel("Normalized Amplitude", fontsize=11)
    ax_time.set_title("Eulerian Video Magnification — Recovered Cardiac Waveform", fontsize=12, fontweight="bold")
    ax_time.legend(loc="upper right", frameon=True)
    ax_time.grid(alpha=0.3)

    # Frequency-domain PSD
    freqs_bpm = freqs * 60.0
    ax_freq.plot(freqs_bpm, psd, color="#1f77b4", linewidth=2.0)
    if np.isfinite(hr_bpm):
        ax_freq.axvline(hr_bpm, color="#d62728", linestyle=":", linewidth=2.2,
                        label=f"Detected HR: {hr_bpm:.1f} BPM ({hr_bpm/60.0:.2f} Hz)")
        harmonic = 2.0 * hr_bpm
        if band[0] * 60.0 <= harmonic <= band[1] * 60.0:
            ax_freq.axvline(harmonic, color="#ff7f0e", linestyle="--", alpha=0.7,
                            label=f"2nd harmonic: {harmonic:.1f} BPM")

    ax_freq.set_xlabel("Heart Rate (Beats Per Minute / BPM)", fontsize=11)
    ax_freq.set_ylabel("Power Spectral Density", fontsize=11)
    ax_freq.set_title(f"Welch Spectral Density — Pulse SNR: {snr_db:.2f} dB", fontsize=12, fontweight="bold")
    ax_freq.legend(loc="upper right", frameon=True)
    ax_freq.grid(alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved diagnostic figure to: {out_path}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--camera", type=int, default=0, help="camera device index (default: 0)")
    parser.add_argument("--duration", type=float, default=10.0,
                        help="recording duration in seconds (default: 10.0)")
    parser.add_argument("--countdown", type=float, default=3.0,
                        help="countdown duration in seconds (default: 3.0)")
    parser.add_argument("--alpha", type=float, default=50.0,
                        help="chrominance magnification factor (default: 50.0)")
    parser.add_argument("--band", type=float, nargs=2, default=list(HR_BAND_HZ),
                        metavar=("LOW", "HIGH"),
                        help="cardiac frequency band in Hz (default: 0.7 4.0)")
    parser.add_argument("--roi", default="forehead",
                        choices=["forehead", "cheeks", "nose", "full", "none"],
                        help="face ROI for pulse extraction (default: forehead)")
    parser.add_argument("--out-raw", type=Path, default=Path("data/webcam_raw.mp4"),
                        help="path to save raw recording (default: data/webcam_raw.mp4)")
    parser.add_argument("--out-mag", type=Path, default=Path("data/webcam_amplified.mp4"),
                        help="path to save magnified video (default: data/webcam_amplified.mp4)")
    parser.add_argument("--plot", type=Path, default=Path("figures/webcam_heartbeat.png"),
                        help="path to save waveform plot (default: figures/webcam_heartbeat.png)")
    parser.add_argument("--no-preview", action="store_true",
                        help="disable interactive GUI preview window")
    args = parser.parse_args()

    band = (float(args.band[0]), float(args.band[1]))

    print("=" * 60)
    print("Remote Photoplethysmography via Eulerian Video Magnification")
    print("=" * 60)
    print(f"Camera index      : {args.camera}")
    print(f"Capture duration  : {args.duration:.1f} s (with {args.countdown:.1f} s countdown)")
    print(f"Magnification     : alpha={args.alpha}, band={band[0]}-{band[1]} Hz")
    print("Starting webcam capture... Please face the camera and remain still.")

    # 1. Capture from webcam
    frames, timestamps, effective_fps = capture_webcam(
        camera_index=args.camera,
        duration_s=args.duration,
        countdown_s=args.countdown,
        show_preview=not args.no_preview,
    )

    n_frames = len(frames)
    h, w = frames[0].shape[:2]
    print(f"Captured {n_frames} frames ({w}x{h}) @ {effective_fps:.2f} fps.", file=sys.stderr)

    # 2. Save raw video
    args.out_raw.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    raw_writer = cv2.VideoWriter(str(args.out_raw), fourcc, effective_fps, (w, h))
    if raw_writer.isOpened():
        for f in frames:
            raw_writer.write(f)
        raw_writer.release()
        print(f"Wrote raw video to: {args.out_raw}", file=sys.stderr)

    # 3. Apply Eulerian Video Magnification
    print(f"Running Eulerian Video Magnification (alpha={args.alpha})...", file=sys.stderr)
    mag_frames = evm.magnify_video_sequence(
        frames=frames,
        fps=effective_fps,
        band=band,
        alpha=args.alpha,
        alpha_y=0.0,
        levels=4,
    )

    # 4. Save magnified video
    args.out_mag.parent.mkdir(parents=True, exist_ok=True)
    mag_writer = cv2.VideoWriter(str(args.out_mag), fourcc, effective_fps, (w, h))
    if mag_writer.isOpened():
        for f in mag_frames:
            mag_writer.write(f)
        mag_writer.release()
        print(f"Wrote amplified video to: {args.out_mag}", file=sys.stderr)

    # 5. Extract cardiac pulse using FaceTracker & skin masking
    print("Extracting pulse from skin ROI...", file=sys.stderr)
    raw_means: list[float] = []
    mag_means: list[float] = []

    with FaceTracker(backend="auto") as tracker:
        for raw_f, mag_f in zip(frames, mag_frames):
            face = tracker.process(raw_f)
            roi_mask = roi_mod.build_roi_mask(face, raw_f.shape[:2], args.roi)
            mask = skin.combined_mask(raw_f, roi_mask=roi_mask, method="ycrcb")

            skin_m = mask > 0
            if np.any(skin_m):
                raw_means.append(float(raw_f[skin_m, 1].mean()))
                mag_means.append(float(mag_f[skin_m, 1].mean()))
            else:
                raw_means.append(float(raw_f[..., 1].mean()))
                mag_means.append(float(mag_f[..., 1].mean()))

    raw_arr = np.asarray(raw_means, dtype=float)
    mag_arr = np.asarray(mag_means, dtype=float)
    time_arr = np.asarray(timestamps)

    # Cardiac pulse: inverted green reflectance
    raw_pulse = -evm.bandpass(evm.normalize(raw_arr), fps=effective_fps, band=band)
    mag_pulse = -evm.bandpass(evm.normalize(mag_arr), fps=effective_fps, band=band)

    hr_spectral = hr_mod.hr_from_spectrum(mag_pulse, fps=effective_fps, band=band)
    hr_peaks = hr_mod.hr_from_peaks(mag_pulse, fps=effective_fps, band=band)
    snr_db = hr_mod.signal_to_noise(mag_pulse, fps=effective_fps, hr_bpm=hr_spectral, band=band)

    # 6. Display results
    print("\n" + "=" * 60)
    print("HEART RATE MEASUREMENT RESULTS (Eulerian Video Magnification)")
    print("=" * 60)
    print(f"Estimated Heart Rate : {hr_spectral:.1f} BPM  ({hr_spectral/60.0:.2f} Hz)")
    if np.isfinite(hr_peaks):
        print(f"Peak-to-Peak (IBI)   : {hr_peaks:.1f} BPM")
    print(f"Signal-to-Noise Ratio: {snr_db:.2f} dB")
    print(f"Effective Frame Rate : {effective_fps:.2f} fps")
    print(f"Total Frames         : {n_frames} ({n_frames/effective_fps:.1f} s)")
    print("-" * 60)
    print(f"Raw Video Saved To   : {args.out_raw.resolve()}")
    print(f"Amplified Video Saved: {args.out_mag.resolve()}")
    print(f"Diagnostic Plot Saved: {args.plot.resolve()}")
    print("=" * 60)

    # 7. Render plot
    plot_results(
        time_sec=time_arr,
        raw_pulse=raw_pulse,
        mag_pulse=mag_pulse,
        fps=effective_fps,
        hr_bpm=hr_spectral,
        snr_db=snr_db,
        band=band,
        out_path=args.plot,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
