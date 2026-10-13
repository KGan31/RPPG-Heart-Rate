"""Eulerian Video Magnification (EVM) for subtle color and pulse magnification.

Implements the color-magnification pipeline from Wu et al. (SIGGRAPH 2012),
"Eulerian Video Magnification for Revealing Subtle Changes in the World":

1. Multi-scale spatial decomposition via Gaussian pyramid: spatial low-pass
   filtering averages independent sensor noise while retaining spatially coherent
   color changes across skin tissue.
2. Color transformation: converts frames from RGB to YIQ space to separate
   luminance (Y) from chrominance (I, Q).
3. Temporal bandpass filtering: zero-phase Butterworth filtering in the
   cardiac frequency band [0.7, 4.0] Hz along the temporal dimension.
4. Chrominance amplification: multiplies filtered I and Q variations by alpha,
   leaving Y unmagnified (or attenuated) to prevent amplifying illumination drift.
5. Reconstruction: upsamples the magnified perturbation back to full frame
   dimensions, adds it to the original frames, and clips to valid pixel range.
"""

from __future__ import annotations

from pathlib import Path
from typing import Generator, Sequence

import cv2
import numpy as np
from scipy import signal

from . import HR_BAND_HZ
from . import hr, io as vio, skin
from .face import FaceTracker
from .filters import bandpass, normalize

# RGB <-> YIQ transformation matrices (NTSC standard).
_RGB_TO_YIQ = np.array([
    [0.299, 0.587, 0.114],
    [0.596, -0.274, -0.322],
    [0.211, -0.523, 0.312],
], dtype=np.float32)

_YIQ_TO_RGB = np.linalg.inv(_RGB_TO_YIQ)


def rgb_to_yiq(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB image or video array (..., 3) to YIQ color space."""
    return (rgb.astype(np.float32) @ _RGB_TO_YIQ.T)


def yiq_to_rgb(yiq: np.ndarray) -> np.ndarray:
    """Convert a YIQ image or video array (..., 3) to RGB color space."""
    return (yiq.astype(np.float32) @ _YIQ_TO_RGB.T)


def bgr_to_yiq(bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR image or video array (..., 3) to YIQ color space."""
    # BGR -> RGB is equivalent to reversing the last channel axis.
    return rgb_to_yiq(bgr[..., ::-1])


def yiq_to_bgr(yiq: np.ndarray) -> np.ndarray:
    """Convert a YIQ image or video array (..., 3) to BGR color space."""
    rgb = yiq_to_rgb(yiq)
    return rgb[..., ::-1]


def build_gaussian_pyramid(image: np.ndarray, levels: int = 4) -> list[np.ndarray]:
    """Build a Gaussian pyramid with `levels` downsampling stages.

    Returns a list [G0, G1, ..., G_levels] where G0 is the input image and
    G_levels is downsampled by 2^levels along each spatial dimension.
    """
    if levels < 0:
        raise ValueError(f"levels must be non-negative, got {levels}")

    pyramid = [image.astype(np.float32)]
    curr = image.astype(np.float32)
    for _ in range(levels):
        curr = cv2.pyrDown(curr)
        pyramid.append(curr)
    return pyramid


def upsample_to_shape_chain(
    image: np.ndarray,
    shape_chain: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Upsample an image along a sequence of intermediate (height, width) shapes.

    `shape_chain` should list shapes from coarsest down to finest target.
    """
    curr = image.astype(np.float32)
    for target_h, target_w in shape_chain:
        curr = cv2.pyrUp(curr, dstsize=(target_w, target_h))
    return curr


def temporal_bandpass(
    stack: np.ndarray,
    fps: float,
    band: tuple[float, float] = HR_BAND_HZ,
    order: int = 2,
    axis: int = 0,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter along specified temporal axis."""
    nyquist = 0.5 * fps
    low, high = band[0] / nyquist, band[1] / nyquist

    if not 0 < low < high < 1:
        raise ValueError(
            f"band {band} Hz not realizable at fps={fps} (Nyquist={nyquist:.2f} Hz)"
        )

    t_len = stack.shape[axis]
    min_len = 3 * (2 * order + 1)
    if t_len <= min_len:
        raise ValueError(
            f"signal of length {t_len} too short for filtering; need > {min_len}"
        )

    sos = signal.butter(order, [low, high], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, stack, axis=axis)


def magnify_video_sequence(
    frames: Sequence[np.ndarray] | np.ndarray,
    fps: float,
    band: tuple[float, float] = HR_BAND_HZ,
    alpha: float = 50.0,
    alpha_y: float = 0.0,
    levels: int = 4,
    filter_order: int = 2,
) -> list[np.ndarray]:
    """Apply Eulerian color magnification to a sequence of BGR video frames.

    Parameters
    ----------
    frames : Sequence[np.ndarray]
        Input frames in BGR uint8 format.
    fps : float
        Frame rate in Hz.
    band : tuple[float, float]
        Temporal cardiac frequency band in Hz (default: [0.7, 4.0] Hz).
    alpha : float
        Amplification factor for chrominance (I, Q) variations.
    alpha_y : float
        Amplification factor for luminance (Y) variations (default: 0.0 to reject flicker).
    levels : int
        Number of Gaussian pyramid downsampling stages (default: 4).
    filter_order : int
        Order of the Butterworth bandpass filter.

    Returns
    -------
    list[np.ndarray]
        Magnified BGR frames in uint8 format.
    """
    n_frames = len(frames)
    if n_frames < 10:
        raise ValueError(f"too few frames to magnify (got {n_frames}, need >= 10)")

    # 1. Build Gaussian pyramid down to coarsest level for every frame.
    coarse_frames: list[np.ndarray] = []
    pyramid_shapes: list[tuple[int, int]] = []

    for idx, frame in enumerate(frames):
        curr = frame.astype(np.float32) / 255.0
        shapes: list[tuple[int, int]] = [(curr.shape[0], curr.shape[1])]
        for _ in range(levels):
            curr = cv2.pyrDown(curr)
            shapes.append((curr.shape[0], curr.shape[1]))
        coarse_frames.append(curr)
        if idx == 0:
            pyramid_shapes = shapes

    # (T, H_coarse, W_coarse, 3) in BGR
    coarse_stack = np.stack(coarse_frames, axis=0)

    # 2. Convert coarsest level to YIQ space.
    yiq_stack = bgr_to_yiq(coarse_stack)

    # 3. Temporal bandpass filtering in the cardiac band along the time axis.
    yiq_bp = temporal_bandpass(
        yiq_stack, fps=fps, band=band, order=filter_order, axis=0
    )

    # 4. Magnify chrominance (I, Q) and attenuate luminance (Y).
    yiq_bp[..., 0] *= alpha_y
    yiq_bp[..., 1] *= alpha
    yiq_bp[..., 2] *= alpha

    # 5. Convert amplified perturbation back to BGR space.
    bgr_perturbation = yiq_to_bgr(yiq_bp) * 255.0

    # Intermediate shapes to upsample through: from level L-1 down to level 0.
    upsample_shapes = list(reversed(pyramid_shapes[:-1]))

    # 6. Upsample perturbation frame-by-frame and blend into original frames.
    magnified_frames: list[np.ndarray] = []
    for i in range(n_frames):
        delta = bgr_perturbation[i]
        delta_upsampled = upsample_to_shape_chain(delta, upsample_shapes)
        orig = frames[i].astype(np.float32)
        blended = np.clip(orig + delta_upsampled, 0.0, 255.0).astype(np.uint8)
        magnified_frames.append(blended)

    return magnified_frames


def extract_pulse_from_coarse(
    coarse_bgr_stack: np.ndarray,
    fps: float,
    band: tuple[float, float] = HR_BAND_HZ,
) -> np.ndarray:
    """Extract 1-D pulse signal from spatially downsampled Gaussian pyramid frames.

    Converts to YIQ, bandpasses chrominance, and reads out cardiac variations.
    """
    yiq = bgr_to_yiq(coarse_bgr_stack)
    yiq_bp = temporal_bandpass(yiq, fps=fps, band=band, axis=0)

    # Pulse from chrominance: -Delta G variation
    # Delta G = -0.272 * Delta I - 0.647 * Delta Q
    i_bp = yiq_bp[..., 1].mean(axis=(1, 2))
    q_bp = yiq_bp[..., 2].mean(axis=(1, 2))
    pulse = -(-0.272 * i_bp - 0.647 * q_bp)
    return normalize(pulse)


def magnify_video_file(
    input_path: str | Path,
    output_path: str | Path,
    fps_override: float | None = None,
    alpha: float = 50.0,
    alpha_y: float = 0.0,
    band: tuple[float, float] = HR_BAND_HZ,
    levels: int = 4,
    max_frames: int | None = None,
) -> dict:
    """Read a video, apply Eulerian color magnification, save output, and measure HR.

    Returns a dictionary of diagnostics and measurements:
        - 'fps': frame rate
        - 'n_frames': frame count
        - 'hr_bpm': estimated heart rate in BPM
        - 'snr_db': pulse signal-to-noise ratio in dB
        - 'output_path': path to the saved magnified video
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    meta = vio.probe(input_path)
    fps = fps_override or meta.fps

    frames: list[np.ndarray] = []
    for _, _, frame in vio.read_frames(input_path, max_frames=max_frames):
        frames.append(frame)

    if not frames:
        raise ValueError(f"no frames read from {input_path}")

    # Magnify video frames
    mag_frames = magnify_video_sequence(
        frames=frames,
        fps=fps,
        band=band,
        alpha=alpha,
        alpha_y=alpha_y,
        levels=levels,
    )

    # Write magnified video to output file
    h, w = mag_frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"failed to open VideoWriter for {output_path}")

    try:
        for f in mag_frames:
            writer.write(f)
    finally:
        writer.release()

    # Extract pulse signal from magnified frames
    # Use average Green channel difference or spatial mean
    means = np.array([f.mean(axis=(0, 1)) for f in mag_frames])  # BGR
    # Inverted green channel
    pulse = bandpass(normalize(means[:, 1]), fps=fps, band=band)
    pulse = -pulse

    hr_bpm = hr.hr_from_spectrum(pulse, fps=fps, band=band)
    snr_db = hr.signal_to_noise(pulse, fps=fps, hr_bpm=hr_bpm, band=band)

    return {
        "fps": fps,
        "n_frames": len(mag_frames),
        "hr_bpm": hr_bpm,
        "snr_db": snr_db,
        "output_path": str(output_path),
        "pulse": pulse,
    }
