#!/usr/bin/env python3
"""Real-time multi-method heart rate dashboard from a webcam or video file.

Maintains a rolling buffer of RGB means and re-estimates the heart rate roughly
once a second across all 6 rPPG methods (GREEN, ICA, CHROM, POS, LGI, PBV).
The OpenCV dashboard displays:
- Top-left: live video feed with skin/ROI overlay
- Bottom-left: 6 boxes showing the current predicted BPM per method
- Right: 6 scrolling time-series graphs (HR on Y-axis, time on X-axis)

Usage:
    python scripts/live_demo.py
    python scripts/live_demo.py --video path/to/video.mp4
    python scripts/live_demo.py --window 8 --roi forehead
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

# Layout constants (1280x720 fits standard displays without scaling)
CANVAS_W = 1280
CANVAS_H = 720
LEFT_W = 480
PAD = 12
VIDEO_RECT = (PAD, PAD, LEFT_W - 2 * PAD, 342)  # x, y, w, h
BOX_AREA_RECT = (PAD, 366, LEFT_W - 2 * PAD, CANVAS_H - 366 - PAD)
GRAPH_AREA_RECT = (LEFT_W + PAD, PAD, CANVAS_W - LEFT_W - 2 * PAD, CANVAS_H - 2 * PAD)

# Graph axis bounds
HR_MIN_BPM = 40.0
HR_MAX_BPM = 180.0
HR_TICKS = (60, 90, 120, 150)

# Distinct BGR colours for the 6 methods
METHOD_COLORS: dict[str, tuple[int, int, int]] = {
    "GREEN": (80, 220, 100),
    "ICA": (240, 180, 60),
    "CHROM": (80, 140, 255),
    "POS": (220, 100, 240),
    "LGI": (255, 220, 80),
    "PBV": (100, 220, 240),
}

BG_COLOR = (22, 24, 28)
PANEL_COLOR = (34, 37, 43)
BORDER_COLOR = (62, 67, 77)
GRID_COLOR = (52, 56, 64)
TEXT_COLOR = (235, 238, 242)
MUTED_COLOR = (155, 162, 175)


def _fit_frame(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize `frame` to fit inside `(target_w, target_h)` with letterboxing."""
    h, w = frame.shape[:2]
    scale = min(target_w / max(1, w), target_h / max(1, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    out = np.full((target_h, target_w, 3), 14, dtype=np.uint8)
    x_off = (target_w - new_w) // 2
    y_off = (target_h - new_h) // 2
    out[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return out


def _draw_method_boxes(
    canvas: np.ndarray,
    method_names: list[str],
    current_hrs: dict[str, float | None],
    fill_ratio: float,
    highlight_method: str | None = None,
) -> None:
    """Draw the 3x2 grid of BPM readout boxes in the bottom-left area."""
    ax, ay, aw, ah = BOX_AREA_RECT
    cols, rows = 2, 3
    gap = 10
    box_w = (aw - gap * (cols - 1)) // cols
    box_h = (ah - gap * (rows - 1)) // rows

    for idx, name in enumerate(method_names):
        r, c = divmod(idx, cols)
        x = ax + c * (box_w + gap)
        y = ay + r * (box_h + gap)
        color = METHOD_COLORS.get(name, (200, 200, 200))

        cv2.rectangle(canvas, (x, y), (x + box_w, y + box_h), PANEL_COLOR, -1)
        border = color if name == highlight_method else BORDER_COLOR
        thickness = 2 if name == highlight_method else 1
        cv2.rectangle(canvas, (x, y), (x + box_w, y + box_h), border, thickness)
        # Accent bar on left edge
        cv2.rectangle(canvas, (x, y), (x + 5, y + box_h), color, -1)

        cv2.putText(
            canvas, name, (x + 14, y + 26),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA,
        )

        hr_val = current_hrs.get(name)
        if hr_val is not None and np.isfinite(hr_val):
            val_text = f"{hr_val:.1f}"
            unit_text = "bpm"
            val_color = TEXT_COLOR
        elif fill_ratio < 1.0:
            val_text = f"{fill_ratio:.0%}"
            unit_text = "buffering"
            val_color = (0, 165, 255)
        else:
            val_text = "--"
            unit_text = "no signal"
            val_color = MUTED_COLOR

        cv2.putText(
            canvas, val_text, (x + 14, y + 68),
            cv2.FONT_HERSHEY_SIMPLEX, 1.05, val_color, 2, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, unit_text, (x + 14, y + 92),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, MUTED_COLOR, 1, cv2.LINE_AA,
        )


def _draw_hr_graphs(
    canvas: np.ndarray,
    method_names: list[str],
    histories: dict[str, deque[tuple[float, float | None]]],
    current_time_s: float,
    history_window_s: float,
) -> None:
    """Draw the 3x2 grid of HR-vs-time plots on the right side of the canvas."""
    gx, gy, gw, gh = GRAPH_AREA_RECT
    cols, rows = 2, 3
    gap = 12
    plot_w = (gw - gap * (cols - 1)) // cols
    plot_h = (gh - gap * (rows - 1)) // rows

    t_max = max(history_window_s, current_time_s)
    t_min = max(0.0, t_max - history_window_s)

    for idx, name in enumerate(method_names):
        r, c = divmod(idx, cols)
        px = gx + c * (plot_w + gap)
        py = gy + r * (plot_h + gap)
        color = METHOD_COLORS.get(name, (200, 200, 200))

        cv2.rectangle(canvas, (px, py), (px + plot_w, py + plot_h), PANEL_COLOR, -1)
        cv2.rectangle(canvas, (px, py), (px + plot_w, py + plot_h), BORDER_COLOR, 1)

        # Inner plot margins
        m_left, m_right, m_top, m_bottom = 42, 14, 30, 26
        ix0, iy0 = px + m_left, py + m_top
        ix1, iy1 = px + plot_w - m_right, py + plot_h - m_bottom
        iw, ih = max(1, ix1 - ix0), max(1, iy1 - iy0)

        # Title + latest BPM
        pts = histories.get(name, ())
        latest_hr = next((v for _, v in reversed(pts) if v is not None and np.isfinite(v)), None)
        title = f"{name}  ({latest_hr:.1f} bpm)" if latest_hr is not None else name
        cv2.putText(
            canvas, title, (px + 12, py + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 1, cv2.LINE_AA,
        )

        # Horizontal gridlines + Y-axis labels (BPM)
        for tick in HR_TICKS:
            frac = (tick - HR_MIN_BPM) / (HR_MAX_BPM - HR_MIN_BPM)
            ty = int(round(iy1 - frac * ih))
            cv2.line(canvas, (ix0, ty), (ix1, ty), GRID_COLOR, 1)
            cv2.putText(
                canvas, str(tick), (px + 6, ty + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, MUTED_COLOR, 1, cv2.LINE_AA,
            )

        # Axes border
        cv2.line(canvas, (ix0, iy0), (ix0, iy1), BORDER_COLOR, 1)
        cv2.line(canvas, (ix0, iy1), (ix1, iy1), BORDER_COLOR, 1)

        # X-axis labels (Time in seconds)
        t_mid = 0.5 * (t_min + t_max)
        for frac, t_val in ((0.0, t_min), (0.5, t_mid), (1.0, t_max)):
            tx = int(round(ix0 + frac * iw))
            cv2.line(canvas, (tx, iy1), (tx, iy1 + 3), BORDER_COLOR, 1)
            label = f"{t_val:.0f}s"
            x_text = min(px + plot_w - 30, max(ix0 - 8, tx - 10))
            cv2.putText(
                canvas, label, (x_text, py + plot_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, MUTED_COLOR, 1, cv2.LINE_AA,
            )

        # Plot HR polyline, breaking segments on None/NaN
        segment: list[tuple[int, int]] = []
        last_pt: tuple[int, int] | None = None
        t_span = max(1e-6, t_max - t_min)

        for t_s, hr_val in pts:
            if t_s < t_min or hr_val is None or not np.isfinite(hr_val):
                if len(segment) >= 2:
                    cv2.polylines(canvas, [np.array(segment, dtype=np.int32)], False, color, 2, cv2.LINE_AA)
                segment = []
                continue
            clamped = float(np.clip(hr_val, HR_MIN_BPM, HR_MAX_BPM))
            x_px = int(round(ix0 + ((t_s - t_min) / t_span) * iw))
            y_px = int(round(iy1 - ((clamped - HR_MIN_BPM) / (HR_MAX_BPM - HR_MIN_BPM)) * ih))
            segment.append((x_px, y_px))
            last_pt = (x_px, y_px)

        if len(segment) >= 2:
            cv2.polylines(canvas, [np.array(segment, dtype=np.int32)], False, color, 2, cv2.LINE_AA)
        if last_pt is not None:
            cv2.circle(canvas, last_pt, 4, color, -1, cv2.LINE_AA)


def render_dashboard(
    frame: np.ndarray,
    method_names: list[str],
    current_hrs: dict[str, float | None],
    histories: dict[str, deque[tuple[float, float | None]]],
    fill_ratio: float,
    current_time_s: float,
    history_window_s: float,
    roi_name: str,
    face_found: bool,
    highlight_method: str | None = None,
    status_note: str | None = None,
) -> np.ndarray:
    """Compose the full 1280x720 multi-method rPPG dashboard image."""
    canvas = np.full((CANVAS_H, CANVAS_W, 3), BG_COLOR, dtype=np.uint8)

    vx, vy, vw, vh = VIDEO_RECT
    video_tile = _fit_frame(frame, vw, vh)
    cv2.putText(
        video_tile, f"ROI: {roi_name}  |  t = {current_time_s:.1f}s", (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, TEXT_COLOR, 1, cv2.LINE_AA,
    )
    if not face_found:
        cv2.putText(
            video_tile, "no face detected", (10, 46),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 255), 2, cv2.LINE_AA,
        )
    if status_note:
        cv2.putText(
            video_tile, status_note, (10, vh - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 215, 255), 1, cv2.LINE_AA,
        )

    canvas[vy : vy + vh, vx : vx + vw] = video_tile
    cv2.rectangle(canvas, (vx, vy), (vx + vw, vy + vh), BORDER_COLOR, 1)

    _draw_method_boxes(canvas, method_names, current_hrs, fill_ratio, highlight_method)
    _draw_hr_graphs(canvas, method_names, histories, current_time_s, history_window_s)
    return canvas


def estimate_all_methods(
    window: np.ndarray,
    fps: float,
    method_names: list[str],
) -> dict[str, float | None]:
    """Estimate HR (bpm) for each method from a `(T, 3)` RGB window."""
    if np.isnan(window).any(axis=1).mean() >= 0.2:
        return {name: None for name in method_names}

    clean_rgb = extract.interpolate_gaps(window)
    results: dict[str, float | None] = {}
    for name in method_names:
        try:
            pulse = METHODS[name](clean_rgb, fps)
            hr_val = hr_mod.hr_from_spectrum(pulse, fps)
            results[name] = hr_val if np.isfinite(hr_val) else None
        except ValueError:
            results[name] = None
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--camera", type=int, default=0, help="webcam index (ignored if --video is set)")
    parser.add_argument("--video", type=str, default=None, help="optional path to a video file")
    parser.add_argument("--method", default=None, choices=sorted(METHODS), help="optional method to highlight")
    parser.add_argument("--roi", default="forehead")
    parser.add_argument("--window", type=float, default=10.0, help="analysis window (s)")
    parser.add_argument("--history", type=float, default=60.0, help="graph time span (s)")
    parser.add_argument("--fps", type=float, default=None, help="override capture frame rate")
    args = parser.parse_args()

    if not hasattr(cv2, "imshow"):
        print(
            "error: this OpenCV build has no GUI support (headless wheel).\n"
            "       Install opencv-python instead of opencv-python-headless.",
            file=sys.stderr,
        )
        return 1

    if args.video is not None:
        video_path = Path(args.video)
        if not video_path.exists():
            print(f"error: video file not found: {video_path}", file=sys.stderr)
            return 1
        capture = cv2.VideoCapture(str(video_path))
        source_desc = str(video_path)
    else:
        capture = cv2.VideoCapture(args.camera)
        source_desc = f"camera {args.camera}"
        # Auto-exposure and auto-white-balance vary the image at a magnitude
        # comparable to the pulse itself, so disable them where the driver allows.
        capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        capture.set(cv2.CAP_PROP_AUTO_WB, 0)

    if not capture.isOpened():
        print(f"error: cannot open {source_desc}", file=sys.stderr)
        return 1

    reported_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = args.fps if args.fps is not None else (reported_fps if reported_fps > 1.0 else 30.0)
    stride_frames = max(1, int(round(fps)))

    method_names = list(METHODS.keys())
    buffer_length = max(2, int(round(args.window * fps)))
    trace: deque[np.ndarray] = deque(maxlen=buffer_length)

    current_hrs: dict[str, float | None] = {name: None for name in method_names}
    max_hist_points = max(10, int(round(args.history * 2)))
    histories: dict[str, deque[tuple[float, float | None]]] = {
        name: deque(maxlen=max_hist_points) for name in method_names
    }

    frame_index = 0
    last_dashboard: np.ndarray | None = None
    user_quit = False

    print(f"running on {source_desc} at {fps:.1f} fps — press q to quit", file=sys.stderr)
    with FaceTracker() as tracker:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            current_time_s = frame_index / fps

            face = tracker.process(frame)
            roi_mask = build_roi_mask(face, frame.shape[:2], args.roi)

            if roi_mask is not None:
                mask = skin.combined_mask(frame, roi_mask=roi_mask)
                trace.append(extract.spatial_mean(frame, mask))

                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(frame, contours, -1, (0, 255, 0), 1)
            else:
                trace.append(np.array([np.nan, np.nan, np.nan]))

            # Re-estimate all 6 methods about once a second once the buffer is full.
            if len(trace) == buffer_length and frame_index % stride_frames == 0:
                window = np.vstack(trace)
                current_hrs = estimate_all_methods(window, fps, method_names)
                for name in method_names:
                    histories[name].append((current_time_s, current_hrs[name]))

            last_dashboard = render_dashboard(
                frame=frame,
                method_names=method_names,
                current_hrs=current_hrs,
                histories=histories,
                fill_ratio=len(trace) / buffer_length,
                current_time_s=current_time_s,
                history_window_s=args.history,
                roi_name=args.roi,
                face_found=face.found,
                highlight_method=args.method,
            )
            cv2.imshow("rPPG live", last_dashboard)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                user_quit = True
                break

    # If a video file finished naturally, keep the final dashboard visible until 'q'.
    if args.video is not None and not user_quit and last_dashboard is not None:
        cv2.putText(
            last_dashboard, "Video ended — press q to quit", (VIDEO_RECT[0] + 10, VIDEO_RECT[1] + VIDEO_RECT[3] - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 215, 255), 1, cv2.LINE_AA,
        )
        cv2.imshow("rPPG live", last_dashboard)
        while (cv2.waitKey(30) & 0xFF) != ord("q"):
            if cv2.getWindowProperty("rPPG live", cv2.WND_PROP_VISIBLE) < 1:
                break

    capture.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
