#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if [[ -f .env ]]; then
    set -a
    source .env
    set +a
fi

if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    VENV_PYTHON="$VIRTUAL_ENV/bin/python"
    echo "[OK] 현재 활성 가상환경 사용: $VIRTUAL_ENV"
elif [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.venv/bin/activate"
    VENV_PYTHON="$PROJECT_DIR/.venv/bin/python"
    echo "[OK] 프로젝트 가상환경 사용: $PROJECT_DIR/.venv"
elif [[ -x "$PROJECT_DIR/venv/bin/python" ]]; then
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/venv/bin/activate"
    VENV_PYTHON="$PROJECT_DIR/venv/bin/python"
    echo "[OK] 프로젝트 가상환경 사용: $PROJECT_DIR/venv"
else
    echo "[FAIL] 활성 가상환경, .venv, venv 중 사용 가능한 Python을 찾지 못했습니다."
    echo "먼저 가상환경을 활성화한 뒤 다시 실행하세요: source venv/bin/activate"
    exit 1
fi

echo "=================================="
echo " LUMI SKIN Jetson TensorRT"
echo "=================================="

"$VENV_PYTHON" check_jetson_gpu.py

FACE_MODEL_PATH="${FACE_MODEL_PATH:-models/facebeat_yolo26s_best.engine}"

if [[ ! -f "$FACE_MODEL_PATH" ]]; then
    echo
    echo "[FAIL] TensorRT engine 파일이 없습니다."
    echo "$FACE_MODEL_PATH"
    echo
    echo "ONNX → engine 변환을 먼저 완료하세요."
    exit 1
fi

"$VENV_PYTHON" - <<'PY'
import cv2
import numpy
import pycuda.driver
import tensorrt

print()
print("[OK] OpenCV   :", cv2.__version__)
print("[OK] NumPy    :", numpy.__version__)
print("[OK] TensorRT :", tensorrt.__version__)
print("[OK] PyCUDA")
PY

echo
echo "[OK] FACE BEAT engine:"
echo "$FACE_MODEL_PATH"

echo
echo "LUMI SKIN AI 실행"
echo "http://0.0.0.0:${PORT:-5000}"
echo

exec "$VENV_PYTHON" app.py
