"""End-to-end pipeline: video file to RGB traces.

Kept separate from the methods so that one expensive pass over the video
produces traces that every algorithm can then be run against. Decoding is by far
the slowest stage, so re-reading the video once per method would dominate the
benchmark's runtime for no reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import io as vio
from . import extract, preprocess, roi as roi_mod, skin
from .face import FaceTracker


@dataclass
class PipelineConfig:
    """One row of the ablation grid."""
    roi: str = "forehead"
    skin_method: str = "ycrcb"          # ycrcb | hsv | none
    morphology: bool = True
    quality_mask: bool = True
    preprocess_steps: list[str] = field(default_factory=list)
    pooling: str = "mean"               # mean | median
    backend: str = "auto"
    smoothing: float = 0.7
    grid: tuple[int, int] | None = None  # e.g. (5, 5) for the per-cell study
    track_motion: bool = False

    def label(self) -> str:
        """Compact identifier used as the results-table key."""
        parts = [self.roi, f"skin-{self.skin_method}"]
        if not self.morphology:
            parts.append("nomorph")
        if not self.quality_mask:
            parts.append("noqc")
        if self.preprocess_steps:
            parts.append("+".join(self.preprocess_steps))
        if self.pooling != "mean":
            parts.append(self.pooling)
        return "_".join(parts)


@dataclass
class TraceResult:
    rgb: np.ndarray                     # (T, 3)
    timestamps: np.ndarray              # (T,)
    fps: float
    gap_fraction: float
    mean_coverage: float
    frames_processed: int
    detection_rate: float
    backend: str
    motion: np.ndarray | None = None
    grid_traces: dict[int, np.ndarray] | None = None

    def report(self) -> str:
        lines = [
            f"frames={self.frames_processed}  fps={self.fps:.3f}  backend={self.backend}",
            f"detection_rate={self.detection_rate:.1%}  gap_fraction={self.gap_fraction:.1%}",
            f"mean_mask_coverage={self.mean_coverage:.1%}",
        ]
        if self.detection_rate < 0.9:
            lines.append("WARNING: face lost in >10% of frames; results unreliable")
        if self.gap_fraction > 0.2:
            lines.append("WARNING: >20% of frames interpolated; results unreliable")
        return "\n".join(lines)


def extract_traces(
    video_path: str | Path,
    config: PipelineConfig | None = None,
    max_frames: int | None = None,
    verbose: bool = False,
) -> TraceResult:
    """Run the image-processing front end over a video.

    Returns the per-frame RGB trace plus the diagnostics needed to judge whether
    a downstream heart-rate estimate is trustworthy at all.
    """
    config = config or PipelineConfig()
    meta = vio.probe(video_path)

    rows: list[np.ndarray] = []
    timestamps: list[float] = []
    coverages: list[float] = []
    motions: list[float] = []
    grid_rows: dict[int, list[np.ndarray]] = {}
    detections = 0
    prev_gray = None

    pool = extract.spatial_mean if config.pooling == "mean" else extract.spatial_median

    with FaceTracker(backend=config.backend, smoothing=config.smoothing) as tracker:
        resolved_backend = tracker.backend
        for index, timestamp, frame in vio.read_frames(video_path, max_frames):
            if config.preprocess_steps:
                frame = preprocess.apply_chain(frame, config.preprocess_steps)

            if config.track_motion:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                motions.append(
                    0.0 if prev_gray is None else preprocess.motion_magnitude(prev_gray, gray)
                )
                prev_gray = gray

            face = tracker.process(frame)
            roi_mask = roi_mod.build_roi_mask(face, frame.shape[:2], config.roi)

            if roi_mask is None:
                # Face lost: record a gap rather than a wrong value, so the
                # frame is interpolated later and counted in the diagnostics.
                rows.append(np.array([np.nan, np.nan, np.nan]))
                coverages.append(0.0)
                timestamps.append(timestamp)
                continue

            detections += 1
            mask = skin.combined_mask(
                frame,
                roi_mask=roi_mask,
                method=config.skin_method,
                morphology=config.morphology,
                quality=config.quality_mask,
            )
            coverages.append(skin.mask_coverage(mask))
            rows.append(pool(frame, mask))
            timestamps.append(timestamp)

            if config.grid is not None:
                for cell_id, cell_mask in roi_mod.grid_subrois(mask, *config.grid):
                    grid_rows.setdefault(cell_id, []).append((timestamp, pool(frame, cell_mask)))

            if verbose and index % 100 == 0:
                print(f"  frame {index}", flush=True)

    if not rows:
        raise RuntimeError(f"no frames decoded from {video_path}")

    trace = np.vstack(rows)
    gaps = extract.gap_fraction(trace)
    trace = extract.interpolate_gaps(trace)
    times = np.asarray(timestamps, dtype=float)

    # Prefer measured timing over the container's nominal fps.
    fps = vio.effective_fps(times, meta.fps)
    if not np.isfinite(fps) or fps <= 0:
        fps = meta.fps

    # Every method and the FFT assume evenly spaced samples. Phone video is
    # often variable-frame-rate, so put all traces on one uniform grid at the
    # measured average rate. Skipped when the decoder gave no usable timing.
    motion = np.asarray(motions) if motions else None
    timing_ok = times.size >= 2 and np.all(np.diff(times) > 0)
    if timing_ok:
        grid_times = times[0] + np.arange(
            int(np.floor((times[-1] - times[0]) * fps + 1e-6)) + 1
        ) / fps
        trace, _ = vio.resample_uniform(trace, times, fps)
        if motion is not None:
            motion, _ = vio.resample_uniform(motion, times, fps)
        times = grid_times

    grid_traces = None
    if config.grid is not None and grid_rows:
        grid_traces = {}
        for cell_id, entries in grid_rows.items():
            cell_times = np.array([t for t, _ in entries], dtype=float)
            cell_trace = np.vstack([value for _, value in entries])
            if timing_ok and cell_times.size >= 2:
                # Onto the same grid as the main trace, which also fills the
                # frames where the face was lost.
                cell_trace = np.stack(
                    [np.interp(times, cell_times, cell_trace[:, c]) for c in range(3)],
                    axis=1,
                )
            grid_traces[cell_id] = cell_trace

    return TraceResult(
        rgb=trace,
        timestamps=times,
        fps=fps,
        gap_fraction=gaps,
        mean_coverage=float(np.mean(coverages)) if coverages else 0.0,
        frames_processed=len(rows),
        detection_rate=detections / len(rows),
        backend=resolved_backend,
        motion=motion,
        grid_traces=grid_traces,
    )
