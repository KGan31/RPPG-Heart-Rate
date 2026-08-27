"""Face detection and landmark tracking.

MediaPipe is the primary backend: its face landmarks (468, or 478 when iris
refinement is on) let ROIs be defined as
polygons that follow the face through pose changes, which is what makes the
sampled region stable enough to average over time.

Two MediaPipe generations are supported, because they are not compatible and
both are in wide use:

* the legacy Solutions API (`mp.solutions.face_mesh`), used by essentially every
  rPPG tutorial written before 2025; and
* the Tasks API (`FaceLandmarker`), which replaced it — `mp.solutions` was
  removed outright in MediaPipe 1.0, so tutorial code raises AttributeError there.

The Tasks API needs a model file (`face_landmarker.task`) that is not bundled
with the wheel. It is looked for in the usual places and its absence is reported
with the command needed to fetch it, rather than failing obscurely later.

A Haar-cascade backend is the last resort so the pipeline runs without MediaPipe
at all. It yields only a bounding box, so landmark ROIs are unavailable and the
coarser rectangles are used instead — the benchmark records which backend
produced each result.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    import mediapipe as mp
    _MEDIAPIPE_AVAILABLE = True
    # `mp.solutions` was removed in MediaPipe 1.0; its presence identifies the
    # generation of the API we are running against.
    _MEDIAPIPE_API = "solutions" if hasattr(mp, "solutions") else "tasks"
except ImportError:
    mp = None
    _MEDIAPIPE_AVAILABLE = False
    _MEDIAPIPE_API = None

# Where the Tasks API model is looked for, and where to get it.
_TASK_MODEL_NAME = "face_landmarker.task"
_TASK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def mediapipe_available() -> bool:
    return _MEDIAPIPE_AVAILABLE


def mediapipe_api() -> str | None:
    """Which MediaPipe generation is installed: 'solutions', 'tasks', or None."""
    return _MEDIAPIPE_API


def _find_task_model() -> Path | None:
    """Locate face_landmarker.task, or return None if it has not been fetched."""
    for candidate in (
        Path(__file__).resolve().parents[1] / "models" / _TASK_MODEL_NAME,
        Path.cwd() / _TASK_MODEL_NAME,
        Path.cwd() / "models" / _TASK_MODEL_NAME,
        Path.home() / ".cache" / "mediapipe" / _TASK_MODEL_NAME,
    ):
        if candidate.exists():
            return candidate
    return None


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
    """One frame's detection.

    `landmarks` is (N, 2) in pixels, or None when no face was found. N is 468 for
    the base FaceMesh topology and 478 when iris refinement adds ten more points;
    the regions in `rppg.roi` index only into the first 468, so both are usable.
    """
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
        self._api: str | None = None
        self._frame_index = 0

        if backend == "mediapipe":
            self._api = _MEDIAPIPE_API
            if self._api == "solutions":
                self._mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=detection_confidence,
                    min_tracking_confidence=detection_confidence,
                )
            else:
                self._mesh = self._build_task_landmarker(detection_confidence)
        else:
            self._cascade = _load_frontal_face_cascade()

    @staticmethod
    def _build_task_landmarker(detection_confidence: float):
        """Construct a Tasks-API FaceLandmarker in video mode."""
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        model_path = _find_task_model()
        if model_path is None:
            raise RuntimeError(
                f"MediaPipe {mp.__version__} uses the Tasks API, which needs the "
                f"{_TASK_MODEL_NAME} model file. It is not bundled with the wheel. "
                f"Fetch it with:\n\n"
                f"    mkdir -p models && curl -o models/{_TASK_MODEL_NAME} \\\n"
                f"        {_TASK_MODEL_URL}\n\n"
                f"or use backend='haar' for bounding-box-only detection."
            )

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=detection_confidence,
            min_tracking_confidence=detection_confidence,
        )
        return vision.FaceLandmarker.create_from_options(options)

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
            if self._api == "solutions":
                return self._process_mediapipe_solutions(bgr)
            return self._process_mediapipe_tasks(bgr)
        return self._process_haar(bgr)

    def _result_from_landmarks(self, landmarks: np.ndarray) -> FaceResult:
        """Build a FaceResult from pixel landmarks, shared by both APIs."""
        x0, y0 = landmarks.min(axis=0)
        x1, y1 = landmarks.max(axis=0)
        bbox = self._smooth((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
        return FaceResult(True, bbox, landmarks, self.backend)

    def _process_mediapipe_solutions(self, bgr: np.ndarray) -> FaceResult:
        """Legacy Solutions API (MediaPipe < 1.0)."""
        h, w = bgr.shape[:2]
        result = self._mesh.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not result.multi_face_landmarks:
            return FaceResult(False, None, None, self.backend)

        landmarks = np.array(
            [(lm.x * w, lm.y * h) for lm in result.multi_face_landmarks[0].landmark],
            dtype=np.float32,
        )
        return self._result_from_landmarks(landmarks)

    def _process_mediapipe_tasks(self, bgr: np.ndarray) -> FaceResult:
        """Tasks API (MediaPipe >= 1.0).

        Video mode requires a monotonically increasing timestamp per frame; a
        frame counter at the nominal rate satisfies it, since the landmarker
        only uses it to order frames for tracking.
        """
        h, w = bgr.shape[:2]
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
        )
        self._frame_index += 1
        result = self._mesh.detect_for_video(image, self._frame_index * 33)

        if not result.face_landmarks:
            return FaceResult(False, None, None, self.backend)

        landmarks = np.array(
            [(lm.x * w, lm.y * h) for lm in result.face_landmarks[0]],
            dtype=np.float32,
        )
        return self._result_from_landmarks(landmarks)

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

    def describe(self) -> str:
        """Human-readable backend identity, recorded alongside results."""
        if self.backend != "mediapipe":
            return "haar (bounding box only)"
        count = "478" if self._api == "tasks" else "468"
        return f"mediapipe/{self._api} ({count} landmarks)"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
