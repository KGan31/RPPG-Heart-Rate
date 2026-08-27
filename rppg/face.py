"""Face detection and landmark tracking.

MediaPipe FaceMesh is the primary backend: its 468 landmarks let ROIs be defined
as polygons that follow the face through pose changes, which is what makes the
region stable enough to average over time.

A Haar-cascade backend is kept as a fallback so the pipeline runs on a machine
without MediaPipe installed. It only produces a bounding box, so landmark-based
ROIs are unavailable and the coarser rectangular ROIs are used instead — the
benchmark records which backend produced each result.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    import mediapipe as mp
    _MEDIAPIPE_AVAILABLE = True
except ImportError:
    _MEDIAPIPE_AVAILABLE = False


def mediapipe_available() -> bool:
    return _MEDIAPIPE_AVAILABLE


def _cascade_search_paths() -> list[str]:
    """Candidate locations for the frontal-face Haar cascade XML.

    cv2.data is absent from headless and OpenCV 5 wheels, and distributions
    install the cascades outside the Python package, so the file is searched for
    rather than assumed.
    """
    candidates: list[str] = []
    data = getattr(cv2, "data", None)
    if data is not None and hasattr(data, "haarcascades"):
        candidates.append(data.haarcascades + "haarcascade_frontalface_default.xml")
    candidates += [
        "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
        "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
        "/usr/local/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
    ]
    return candidates


def _load_frontal_face_cascade():
    """Load the Haar cascade, or explain precisely what to install.

    OpenCV 5 moved CascadeClassifier into the `objdetect` module, which the
    headless wheel omits entirely; there is no fallback we can synthesize, so the
    error names the fix instead of failing obscurely deeper in the pipeline.
    """
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    if cascade_cls is None:
        cascade_cls = getattr(getattr(cv2, "objdetect", None), "CascadeClassifier", None)
    if cascade_cls is None:
        raise RuntimeError(
            f"this OpenCV build ({cv2.__version__}) has no CascadeClassifier, so the "
            "Haar fallback is unavailable. Install MediaPipe for the primary backend "
            "(pip install mediapipe) -- it is the recommended path and gives landmark "
            "ROIs -- or install a full OpenCV build (pip install opencv-python)."
        )

    for path in _cascade_search_paths():
        if Path(path).exists():
            cascade = cascade_cls(path)
            if not cascade.empty():
                return cascade

    raise RuntimeError(
        "could not find haarcascade_frontalface_default.xml in any of: "
        + ", ".join(_cascade_search_paths())
    )


@dataclass
class FaceResult:
    """One frame's detection. `landmarks` is (468, 2) in pixels, or None."""
    found: bool
    bbox: tuple[int, int, int, int] | None      # x, y, w, h
    landmarks: np.ndarray | None
    backend: str


class FaceTracker:
    """Per-frame face detection with temporal smoothing.

    Smoothing matters more than it looks: detector jitter of a few pixels moves
    the ROI onto slightly different skin each frame, and that shows up in the
    spatial mean as broadband noise directly inside the heart-rate band. An
    exponential moving average on the box removes most of it.
    """

    def __init__(
        self,
        backend: str = "auto",
        smoothing: float = 0.7,
        detection_confidence: float = 0.5,
    ):
        if backend == "auto":
            backend = "mediapipe" if _MEDIAPIPE_AVAILABLE else "haar"
        if backend == "mediapipe" and not _MEDIAPIPE_AVAILABLE:
            raise RuntimeError(
                "backend='mediapipe' requested but mediapipe is not installed; "
                "pip install mediapipe, or use backend='haar'"
            )
        if backend not in ("mediapipe", "haar"):
            raise ValueError(f"unknown backend {backend!r}")

        self.backend = backend
        self.smoothing = smoothing
        self._smoothed_bbox: np.ndarray | None = None

        if backend == "mediapipe":
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=detection_confidence,
                min_tracking_confidence=detection_confidence,
            )
        else:
            self._cascade = _load_frontal_face_cascade()

    def _smooth(self, bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        current = np.array(bbox, dtype=float)
        if self._smoothed_bbox is None:
            self._smoothed_bbox = current
        else:
            a = self.smoothing
            self._smoothed_bbox = a * self._smoothed_bbox + (1.0 - a) * current
        return tuple(int(round(v)) for v in self._smoothed_bbox)

    def process(self, bgr: np.ndarray) -> FaceResult:
        if self.backend == "mediapipe":
            return self._process_mediapipe(bgr)
        return self._process_haar(bgr)

    def _process_mediapipe(self, bgr: np.ndarray) -> FaceResult:
        h, w = bgr.shape[:2]
        result = self._mesh.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not result.multi_face_landmarks:
            return FaceResult(False, None, None, self.backend)

        landmarks = np.array(
            [(lm.x * w, lm.y * h) for lm in result.multi_face_landmarks[0].landmark],
            dtype=np.float32,
        )
        x0, y0 = landmarks.min(axis=0)
        x1, y1 = landmarks.max(axis=0)
        bbox = self._smooth((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
        return FaceResult(True, bbox, landmarks, self.backend)

    def _process_haar(self, bgr: np.ndarray) -> FaceResult:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                               minSize=(80, 80))
        if len(faces) == 0:
            return FaceResult(False, None, None, self.backend)

        # Largest detection is the subject; smaller ones are false positives.
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return FaceResult(True, self._smooth((x, y, w, h)), None, self.backend)

    def close(self) -> None:
        if self.backend == "mediapipe":
            self._mesh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
