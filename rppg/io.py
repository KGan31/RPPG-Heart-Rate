"""Video reading with explicit, trustworthy timing.

Phone and webcam captures are frequently variable-frame-rate, and the nominal
fps in the container metadata can be wrong. Since every downstream frequency
estimate is scaled by fps, a 5% timing error is a 5% heart-rate error — so the
reader exposes what it actually measured rather than trusting the header.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class VideoMeta:
    path: Path
    fps: float
    n_frames: int
    width: int
    height: int
    fourcc: str

    def __str__(self) -> str:
        return (
            f"{self.path.name}: {self.width}x{self.height} @ {self.fps:.3f} fps, "
            f"{self.n_frames} frames ({self.n_frames / self.fps:.1f}s), codec={self.fourcc}"
        )


def probe(path: str | Path) -> VideoMeta:
    """Read container metadata without decoding the whole file."""
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    try:
        raw_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((raw_fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip()
        return VideoMeta(
            path=path,
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fourcc=fourcc or "unknown",
        )
    finally:
        cap.release()


def read_frames(path: str | Path, max_frames: int | None = None):
    """Yield (frame_index, timestamp_seconds, bgr_frame).

    The timestamp comes from the decoder (CAP_PROP_POS_MSEC) rather than being
    computed as index/fps, so variable frame rate is recorded rather than
    silently assumed away.
    """
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")

    try:
        index = 0
        while True:
            if max_frames is not None and index >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            # Must be queried after read(): before it, POS_MSEC still holds the
            # previous frame's time, which shifts every timestamp by one frame
            # and gives frames 0 and 1 the same time.
            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            yield index, timestamp_ms / 1000.0, frame
            index += 1
    finally:
        cap.release()


def effective_fps(timestamps: np.ndarray, nominal_fps: float) -> float:
    """Best estimate of the true average sampling rate: frames over elapsed time.

    Deliberately not the median interval. Phone cameras often capture at a
    slightly higher internal rate and drop frames to hit the nominal one (e.g.
    mostly 32 ms gaps with occasional 48 ms ones). The median then reports the
    internal rate -- 31.2 fps for a 30 fps file -- and every heart rate comes
    out ~4% high. The span-based rate is what a uniform resampling grid needs.
    Falls back to the nominal rate when timestamps are unusable (some codecs
    report all zeros).
    """
    timestamps = np.asarray(timestamps, dtype=float)
    if timestamps.size < 2 or not np.all(np.isfinite(timestamps)):
        return float(nominal_fps)

    span = float(timestamps[-1] - timestamps[0])
    if span <= 0:
        return float(nominal_fps)
    return (timestamps.size - 1) / span


def resample_uniform(
    trace: np.ndarray, timestamps: np.ndarray, target_fps: float
) -> tuple[np.ndarray, float]:
    """Resample a (T, C) trace onto a uniform grid by linear interpolation.

    Required for genuinely variable-frame-rate captures: the FFT assumes evenly
    spaced samples, and irregular spacing smears the pulse peak.
    """
    trace = np.asarray(trace, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)
    if trace.shape[0] != timestamps.shape[0]:
        raise ValueError(
            f"trace has {trace.shape[0]} rows but {timestamps.shape[0]} timestamps"
        )

    duration = timestamps[-1] - timestamps[0]
    if duration <= 0:
        return trace, target_fps

    # +1 so the grid includes both endpoints: N frames span N-1 intervals.
    n_out = int(np.floor(duration * target_fps + 1e-6)) + 1
    grid = timestamps[0] + np.arange(n_out) / target_fps

    if trace.ndim == 1:
        return np.interp(grid, timestamps, trace), target_fps
    out = np.stack(
        [np.interp(grid, timestamps, trace[:, c]) for c in range(trace.shape[1])], axis=1
    )
    return out, target_fps
