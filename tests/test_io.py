"""Video timing: the stage where a silent error becomes a proportional HR error.

Every frequency estimate is scaled by fps, so a 4% timing mistake is a 4% heart
rate mistake that no downstream test would notice. These tests pin down the
two failure modes found on real phone video.
"""

import cv2
import numpy as np
import pytest

from rppg import hr, io as vio


def phone_vfr_timestamps(duration_s: float = 60.0) -> np.ndarray:
    """Timing pattern measured on a real phone capture: a ~31.2 fps sensor
    (32 ms gaps) that drops a frame now and then (48 ms gaps) to average 30 fps.
    11 x 32 ms + 1 x 48 ms = 400 ms per 12 frames = exactly 30 fps."""
    pattern = [0.032] * 11 + [0.048]
    n_cycles = int(np.ceil(duration_s / 0.4))
    return np.concatenate([[0.0], np.cumsum(pattern * n_cycles)])


def test_effective_fps_is_average_rate_not_median_interval():
    ts = phone_vfr_timestamps()
    median_rate = 1.0 / np.median(np.diff(ts))
    assert median_rate == pytest.approx(31.25, abs=0.01)  # the trap
    assert vio.effective_fps(ts, 30.0) == pytest.approx(30.0, abs=0.2)


def test_effective_fps_falls_back_on_unusable_timestamps():
    assert vio.effective_fps(np.zeros(100), 29.97) == 29.97
    assert vio.effective_fps(np.array([0.0]), 25.0) == 25.0


def test_resample_uniform_keeps_both_endpoints():
    ts = np.arange(301) / 30.0                       # exactly 10 s, 301 frames
    trace = np.column_stack([ts, ts, ts])
    out, fps = vio.resample_uniform(trace, ts, 30.0)
    assert fps == 30.0
    assert out.shape == (301, 3)                     # previously lost the last sample
    np.testing.assert_allclose(out[[0, -1], 0], [0.0, 10.0])


def test_vfr_pulse_recovers_true_rate_after_resampling():
    """A 72 bpm pulse sampled on the phone's irregular clock."""
    ts = phone_vfr_timestamps()
    pulse = np.sin(2 * np.pi * (72.0 / 60.0) * ts)

    naive_fps = 1.0 / np.median(np.diff(ts))
    naive = hr.hr_from_spectrum(pulse, naive_fps)
    assert naive > 74.0                              # the ~4% overestimate

    fps = vio.effective_fps(ts, 30.0)
    uniform, fps = vio.resample_uniform(pulse, ts, fps)
    assert hr.hr_from_spectrum(uniform, fps) == pytest.approx(72.0, abs=1.0)


def test_read_frames_timestamps_belong_to_their_frame(tmp_path):
    path = tmp_path / "clock.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("no MJPG encoder available")
    for _ in range(20):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()

    ts = np.array([t for _, t, _ in vio.read_frames(path)])
    assert ts.size == 20
    assert ts[0] == pytest.approx(0.0)
    # Reading the clock before decoding gave frames 0 and 1 the same time.
    assert np.all(np.diff(ts) > 0)
    assert ts[1] == pytest.approx(1 / 25.0, abs=1e-3)
