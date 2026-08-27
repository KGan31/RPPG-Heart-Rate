"""Tests for the image-processing front end: skin, ROI, pooling, preprocessing."""

import numpy as np
import pytest

from rppg import extract, preprocess, roi, skin

SKIN_BGR = (110, 140, 190)      # a plausible skin colour in BGR


def _skin_patch(h=120, w=160):
    frame = np.zeros((h, w, 3), np.uint8)
    frame[:, :] = SKIN_BGR
    return frame


def test_ycrcb_accepts_skin_and_rejects_pure_green():
    frame = _skin_patch()
    assert skin.mask_coverage(skin.skin_mask_ycrcb(frame)) > 0.9

    not_skin = np.zeros((120, 160, 3), np.uint8)
    not_skin[:, :] = (0, 255, 0)
    assert skin.mask_coverage(skin.skin_mask_ycrcb(not_skin)) < 0.1


def test_quality_mask_rejects_clipped_pixels():
    frame = _skin_patch()
    frame[0:30, 0:30] = 255       # blown-out highlight
    frame[30:60, 0:30] = 0        # crushed shadow

    mask = skin.quality_mask(frame)
    assert mask[10, 10] == 0
    assert mask[45, 10] == 0
    assert mask[100, 100] == 255


def test_morphology_removes_isolated_speckle():
    mask = np.zeros((100, 100), np.uint8)
    mask[50, 50] = 255            # single stray pixel
    assert np.count_nonzero(skin.clean_mask(mask)) == 0


def test_grid_subrois_partition_the_mask():
    mask = np.zeros((100, 100), np.uint8)
    mask[20:80, 20:80] = 255
    cells = roi.grid_subrois(mask, rows=4, cols=4)

    assert len(cells) == 16
    # Cells must be disjoint and together cover the original mask.
    total = sum(np.count_nonzero(cell) for _, cell in cells)
    assert total == np.count_nonzero(mask)


def test_grid_subrois_drops_sparse_cells():
    mask = np.zeros((100, 100), np.uint8)
    mask[0:100, 0:5] = 255        # thin strip: most cells will be empty
    assert len(roi.grid_subrois(mask, rows=4, cols=4, min_pixels=200)) < 16


def test_spatial_mean_returns_rgb_not_bgr():
    frame = _skin_patch()
    r, g, b = extract.spatial_mean(frame)
    assert (r, g, b) == pytest.approx((190.0, 140.0, 110.0))


def test_spatial_mean_of_empty_mask_is_nan():
    frame = _skin_patch()
    assert np.all(np.isnan(extract.spatial_mean(frame, np.zeros((120, 160), np.uint8))))


def test_interpolate_gaps_fills_dropped_frames():
    trace = np.array([[1.0, 2.0, 3.0], [np.nan] * 3, [3.0, 4.0, 5.0]])
    assert extract.gap_fraction(trace) == pytest.approx(1 / 3)
    filled = extract.interpolate_gaps(trace)
    assert filled[1] == pytest.approx([2.0, 3.0, 4.0])
    assert np.all(np.isfinite(filled))


def test_interpolate_gaps_raises_when_channel_is_entirely_missing():
    trace = np.full((5, 3), np.nan)
    with pytest.raises(ValueError, match="no valid frames"):
        extract.interpolate_gaps(trace)


def test_gray_world_neutralizes_a_colour_cast():
    frame = _skin_patch()
    corrected = preprocess.gray_world(frame).reshape(-1, 3).mean(axis=0)
    # After gray-world the channel means should be far closer together.
    assert corrected.std() < np.array(SKIN_BGR, dtype=float).std()


def test_motion_magnitude_measures_a_known_shift():
    first = np.zeros((120, 160), np.uint8)
    first[40:80, 60:100] = 255
    shifted = np.roll(first, 3, axis=1)
    assert preprocess.motion_magnitude(first, shifted) == pytest.approx(3.0, abs=1.0)


def test_unknown_preprocessing_step_is_rejected():
    with pytest.raises(ValueError, match="unknown preprocessing step"):
        preprocess.apply_chain(_skin_patch(), ["not_a_real_step"])


def test_unknown_skin_method_is_rejected():
    with pytest.raises(ValueError, match="unknown skin method"):
        skin.combined_mask(_skin_patch(), method="magic")
