#!/usr/bin/env bash
# Fetch the MediaPipe Tasks face-landmarker model.
#
# MediaPipe >= 1.0 removed the legacy `mp.solutions` API and does not bundle
# model weights in the wheel, so the model must be downloaded separately. It is
# gitignored: 3.7MB of weights do not belong in the repository.
set -euo pipefail

MODEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/models"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

mkdir -p "$MODEL_DIR"
if [[ -f "$MODEL_DIR/face_landmarker.task" ]]; then
    echo "already present: $MODEL_DIR/face_landmarker.task"
    exit 0
fi

echo "downloading face_landmarker.task ..."
curl -fSL -o "$MODEL_DIR/face_landmarker.task" "$MODEL_URL"
echo "wrote $MODEL_DIR/face_landmarker.task"
