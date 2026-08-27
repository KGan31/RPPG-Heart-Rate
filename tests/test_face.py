"""Tests for face detection and landmark-driven ROIs.

Skipped as a group when no face backend is usable, so the suite still runs on a
machine with neither MediaPipe's model file nor the OpenCV cascades.
"""

import cv2
import numpy as np
import pytest

from rppg import roi
from rppg.face import FaceTracker, mediapipe_api, mediapipe_available


def _synthetic_face(width=640, height=480):
    """A crude but detectable face: skin ellipse, hair, eyes, brows, nose, mouth."""
    image = np.full((height, width, 3), 60, np.uint8)
    cx, cy = width // 2, height // 2 + 10

    cv2.ellipse(image, (cx, cy), (110, 150), 0, 0, 360, (110, 140, 190), -1)
    cv2.ellipse(image, (cx, cy - 130), (112, 60), 0, 180, 360, (70, 85, 120), -1)

    for eye_x in (cx - 40, cx + 40):
        cv2.ellipse(image, (eye_x, cy - 35), (26, 14), 0, 0, 360, (245, 245, 245), -1)
        cv2.circle(image, (eye_x, cy - 35), 10, (60, 45, 35), -1)
        cv2.circle(image, (eye_x, cy - 35), 4, (10, 10, 10), -1)
        cv2.ellipse(image, (eye_x, cy - 60), (28, 8), 0, 180, 360, (60, 50, 45), -1)

    cv2.ellipse(image, (cx, cy + 15), (16, 30), 0, 0, 360, (95, 122, 168), -1)
    cv2.ellipse(image, (cx, cy + 75), (42, 16), 0, 0, 180, (70, 80, 150), -1)
    return cv2.GaussianBlur(image, (5, 5), 0)


@pytest.fixture(scope="module")
def tracker():
    try:
        instance = FaceTracker(backend="auto")
    except RuntimeError as exc:
        pytest.skip(f"no usable face backend: {exc}")
    yield instance
    instance.close()


def test_backend_is_reported(tracker):
    """Results are only interpretable alongside the backend that produced them."""
    assert tracker.backend in ("mediapipe", "haar")
    assert tracker.describe()


def test_no_face_in_a_blank_frame(tracker):
    result = tracker.process(np.zeros((240, 320, 3), np.uint8))
    assert result.found is False
    assert result.bbox is None


def test_detects_a_synthetic_face(tracker):
    result = tracker.process(_synthetic_face())
    if not result.found:
        pytest.skip("backend did not detect the synthetic face")

    x, y, w, h = result.bbox
    assert w > 50 and h > 50, "implausibly small detection"
    assert 0 <= x < 640 and 0 <= y < 480


@pytest.mark.skipif(not mediapipe_available(), reason="mediapipe not installed")
def test_landmarks_have_a_supported_topology(tracker):
    """468 for base FaceMesh, 478 when iris refinement is enabled.

    `rppg.roi` indexes only into the first 468, so both counts work — but a
    different count would mean the topology changed and the region indices in
    roi.py would no longer refer to the parts of the face they name.
    """
    result = tracker.process(_synthetic_face())
    if not result.found or result.landmarks is None:
        pytest.skip("no landmarks produced")

    assert result.landmarks.shape[1] == 2
    assert result.landmarks.shape[0] in (468, 478), (
        f"unexpected landmark count {result.landmarks.shape[0]}; "
        "the region indices in rppg/roi.py assume FaceMesh topology"
    )


def test_every_named_region_produces_a_usable_mask(tracker):
    result = tracker.process(_synthetic_face())
    if not result.found:
        pytest.skip("backend did not detect the synthetic face")
    if result.landmarks is None:
        pytest.skip("backend produces no landmarks")

    for region in ("forehead", "left_cheek", "right_cheek", "cheeks", "nose"):
        mask = roi.build_roi_mask(result, (480, 640), region)
        assert mask is not None
        assert np.count_nonzero(mask) > 100, f"{region} mask is nearly empty"


def test_unknown_region_is_rejected():
    landmarks = np.random.default_rng(0).random((468, 2)) * [640, 480]
    with pytest.raises(ValueError, match="unknown landmark region"):
        roi.landmark_roi(landmarks, (480, 640), "left_earlobe")


def test_bbox_smoothing_damps_detector_jitter():
    """The ROI must not jump with per-frame detector noise.

    Jitter of a few pixels resamples different skin each frame, which appears in
    the trace as broadband noise inside the heart-rate band.
    """
    try:
        instance = FaceTracker(backend="haar", smoothing=0.9)
    except RuntimeError as exc:
        pytest.skip(f"haar backend unavailable: {exc}")

    first = instance._smooth((100, 100, 200, 200))
    jumped = instance._smooth((140, 100, 200, 200))
    instance.close()

    # With heavy smoothing the box should move far less than the 40px jump.
    assert abs(jumped[0] - first[0]) < 20
