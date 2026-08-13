#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ ! -d .venv ]]; then
  "$PYTHON_BIN" -m venv --system-site-packages .venv
fi

VENV_PYTHON="$PROJECT_DIR/.venv/bin/python"
FACEBEAT_REQUIRE_CUDA="${FACEBEAT_REQUIRE_CUDA:-1}"

if [[ "$FACEBEAT_REQUIRE_CUDA" == "1" ]]; then
  echo "Jetson CUDA/TensorRT 사전 검사를 실행합니다..."
  if ! "$VENV_PYTHON" check_jetson_gpu.py; then
    echo "CUDA 환경을 먼저 복구해야 합니다. 일반 pip torch가 아니라 JetPack 버전에 맞는 PyTorch를 설치하세요." >&2
    echo "이미 잘못 만든 .venv라면 ./recover_jetson_venv.sh 로 안전하게 보관·재생성하세요." >&2
    exit 1
  fi
fi

"$VENV_PYTHON" -m pip install -r requirements-jetson.txt
"$VENV_PYTHON" -m pip install --no-deps "ultralytics==8.4.118" "ultralytics-thop==2.1.6"

# 의존성 설치가 Jetson용 CUDA PyTorch를 바꾸지 않았는지 다시 확인합니다.
if [[ "$FACEBEAT_REQUIRE_CUDA" == "1" ]]; then
  "$VENV_PYTHON" check_jetson_gpu.py
fi

# Pillow 파일이 서로 다른 버전으로 섞였을 때 발생하는 PIL._typing/_Ink 오류를 복구합니다.
if ! "$VENV_PYTHON" -c "import PIL; from PIL import Image, ImageFont, ImageText; print('Pillow:', PIL.__version__)"; then
  echo "Pillow 설치가 손상되어 재설치합니다..." >&2
  "$VENV_PYTHON" -m pip install --force-reinstall --no-cache-dir "Pillow>=10.4.0"
fi

if ! "$VENV_PYTHON" -c "from ultralytics import YOLO; print('Ultralytics: OK')"; then
  echo "Ultralytics를 불러올 수 없습니다. Jetson용 PyTorch 설치 상태를 확인하세요." >&2
  exit 1
fi

FACE_MODEL_PATH="${FACE_MODEL_PATH:-models/facebeat_yolo26s_best.pt}"
if [[ ! -f "$FACE_MODEL_PATH" ]]; then
  echo "FACE BEAT 모델을 찾을 수 없습니다: $FACE_MODEL_PATH" >&2
  exit 1
fi

if ! "$VENV_PYTHON" -c "import cv2; print('OpenCV:', cv2.__version__)"; then
  echo "OpenCV를 불러올 수 없습니다. 젯슨용 OpenCV가 설치된 Python 환경을 PYTHON_BIN으로 지정하세요." >&2
  echo "예: PYTHON_BIN=/usr/bin/python3 ./run_jetson.sh" >&2
  exit 1
fi

echo "LUMI SKIN AI: http://0.0.0.0:${PORT:-5000}"
exec "$VENV_PYTHON" app.py
