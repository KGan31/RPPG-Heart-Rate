"""Tests for Eulerian Video Magnification (rppg.evm)."""

from pathlib import Path
import numpy as np
import pytest

from rppg import evm, hr
from tests.synthetic import make_rgb_trace


def test_yiq_color_conversions_invertible():
    """RGB <-> YIQ and BGR <-> YIQ roundtrips must match to float precision."""
    rng = np.random.default_rng(42)
    rgb = rng.uniform(0.0, 1.0, size=(16, 16, 3)).astype(np.float32)

    yiq = evm.rgb_to_yiq(rgb)
    rgb_rec = evm.yiq_to_rgb(yiq)
    assert np.allclose(rgb, rgb_rec, atol=1e-5)

    bgr = rng.uniform(0.0, 255.0, size=(16, 16, 3)).astype(np.float32)
    yiq_bgr = evm.bgr_to_yiq(bgr)
    bgr_rec = evm.yiq_to_bgr(yiq_bgr)
    assert np.allclose(bgr, bgr_rec, atol=1e-5)


def test_gaussian_pyramid_shapes():
    """Gaussian pyramid levels must halve spatial resolution at each step."""
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    pyramid = evm.build_gaussian_pyramid(img, levels=3)

    assert len(pyramid) == 4
    assert pyramid[0].shape == (120, 160, 3)
    assert pyramid[1].shape == (60, 80, 3)
    assert pyramid[2].shape == (30, 40, 3)
    assert pyramid[3].shape == (15, 20, 3)


def test_upsample_to_shape_chain_restores_dimensions():
    """Upsampling through recorded shapes must recover the original dimensions."""
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    pyramid = evm.build_gaussian_pyramid(img, levels=2)
    shapes = [(p.shape[0], p.shape[1]) for p in pyramid]

    coarse = pyramid[-1]
    upsample_shapes = list(reversed(shapes[:-1]))
    restored = evm.upsample_to_shape_chain(coarse, upsample_shapes)

    assert restored.shape == (120, 160, 3)


def test_magnify_video_sequence_amplifies_pulse_and_recovers_hr():
    """EVM video sequence processing must amplify cardiac variation and recover HR."""
    fps = 30.0
    n_frames = 150
    true_hr = 72.0
    t = np.arange(n_frames) / fps
    cardiac_wave = 0.02 * np.sin(2 * np.pi * (true_hr / 60.0) * t)

    base_bgr = np.array([110.0, 140.0, 190.0], dtype=np.float32)
    opt_response = np.array([0.45, 1.0, 0.35], dtype=np.float32)

    frames = []
    for i in range(n_frames):
        frame = np.tile(base_bgr - opt_response * cardiac_wave[i] * 40.0, (60, 80, 1))
        noise = np.random.randn(60, 80, 3) * 1.0
        frames.append(np.clip(frame + noise, 0, 255).astype(np.uint8))

    mag_frames = evm.magnify_video_sequence(
        frames=frames,
        fps=fps,
        alpha=40.0,
        alpha_y=0.0,
        levels=2,
    )

    assert len(mag_frames) == n_frames
    assert mag_frames[0].shape == (60, 80, 3)
    assert mag_frames[0].dtype == np.uint8

    # Check that green variation amplitude has been magnified
    raw_green_std = np.std([f[..., 1].mean() for f in frames])
    mag_green_std = np.std([f[..., 1].mean() for f in mag_frames])
    assert mag_green_std > 2.0 * raw_green_std, "cardiac color variation must be amplified"

    # Extract pulse from magnified frames
    pulse = -np.array([f[..., 1].mean() for f in mag_frames])
    est_hr = hr.hr_from_spectrum(pulse, fps)
    assert abs(est_hr - true_hr) < 3.0, f"estimated {est_hr:.1f} bpm, expected {true_hr}"
