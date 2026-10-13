"""End-to-end regression: a real encoded video file in, a heart rate out.

The unit tests exercise the algorithms on in-memory traces. This test covers
everything between a file on disk and a number: decoding, colour conversion,
skin segmentation, spatial pooling, gap interpolation, timing recovery, and the
spectral estimate. Those stages fail in ways that in-memory tests cannot see --
channel-order mistakes and codec timing problems in particular.

The video is generated into a temporary directory, so the suite stays runnable
in CI with no data committed to the repository.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rppg import extract, hr, io as vio, skin
from rppg.methods import METHODS

REPO_ROOT = Path(__file__).resolve().parents[1]
TRUE_HR = 72.0

# PBV is excluded: it only detects the flat blood-volume signature, while the
# video is generated with the realistic green-dominant response. This is
# characterized in test_methods.py rather than hidden here.
PIPELINE_METHODS = ["GREEN", "ICA", "CHROM", "POS", "LGI", "EVM"]


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory):
    """Render a short synthetic face video with a known heart rate."""
    output = tmp_path_factory.mktemp("video") / "synthetic.mp4"
    try:
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "make_synthetic_video.py"),
             str(output), "--hr", str(TRUE_HR), "--duration", "25"],
            capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        if result.returncode != 0 or not output.exists():
            pytest.skip(f"could not render synthetic video: {result.stderr.strip()}")
    except OSError as e:
        pytest.skip(f"could not run make_synthetic_video subprocess: {e}")
    return output



def _trace_from_video(path):
    rows, timestamps = [], []
    for _, timestamp, frame in vio.read_frames(path):
        mask = skin.combined_mask(frame, method="ycrcb")
        rows.append(extract.spatial_mean(frame, mask))
        timestamps.append(timestamp)

    trace = np.vstack(rows)
    times = np.asarray(timestamps)
    return trace, vio.effective_fps(times, 30.0)


def test_video_probe_reports_sane_metadata(synthetic_video):
    meta = vio.probe(synthetic_video)
    assert meta.n_frames > 0
    assert 25 < meta.fps < 35
    assert meta.width > 0 and meta.height > 0


def test_skin_segmentation_finds_the_face(synthetic_video):
    """A total segmentation failure would silently produce a NaN trace.

    Guarding this explicitly because it is exactly what an RGB/BGR channel-order
    mistake causes: the synthetic face comes out blue, the YCrCb rule correctly
    rejects every pixel, and the failure surfaces much later as an unrelated
    interpolation error.
    """
    trace, _ = _trace_from_video(synthetic_video)
    assert extract.gap_fraction(trace) < 0.05, "skin mask rejected nearly every frame"


def test_recovered_timing_matches_the_container(synthetic_video):
    _, fps = _trace_from_video(synthetic_video)
    assert 29.0 < fps < 31.0, f"timing recovery gave {fps:.2f} fps, expected ~30"


@pytest.mark.parametrize("name", PIPELINE_METHODS)
def test_method_recovers_hr_from_encoded_video(synthetic_video, name):
    trace, fps = _trace_from_video(synthetic_video)
    trace = extract.interpolate_gaps(trace)

    estimate = hr.hr_from_spectrum(METHODS[name](trace, fps), fps)
    assert abs(estimate - TRUE_HR) < 3.0, (
        f"{name} recovered {estimate:.1f} bpm from video, expected {TRUE_HR}"
    )


def test_pulse_snr_is_positive_for_chrominance_methods(synthetic_video):
    """A positive SNR means real pulse energy, not just a lucky spectral peak."""
    trace, fps = _trace_from_video(synthetic_video)
    trace = extract.interpolate_gaps(trace)

    for name in ("CHROM", "POS", "EVM"):
        snr = hr.signal_to_noise(METHODS[name](trace, fps), fps, TRUE_HR)
        assert snr > 0, f"{name} produced SNR {snr:.2f} dB"
