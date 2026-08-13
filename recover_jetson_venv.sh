#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[1/5] 시스템 Python CUDA 확인"
"$PYTHON_BIN" check_jetson_gpu.py

if [[ -d .venv ]]; then
  BACKUP=".venv_cu13_bad_$(date +%Y%m%d_%H%M%S)"
  echo "[2/5] 기존 .venv를 $BACKUP 으로 보관"
  mv .venv "$BACKUP"
else
  echo "[2/5] 기존 .venv 없음"
fi

echo "[3/5] Jetson 시스템 패키지를 상속하는 가상환경 생성"
"$PYTHON_BIN" -m venv --system-site-packages .venv
VENV_PYTHON="$PROJECT_DIR/.venv/bin/python"
"$VENV_PYTHON" check_jetson_gpu.py

echo "[4/5] torch/torchvision/OpenCV를 건드리지 않는 앱 의존성 설치"
"$VENV_PYTHON" -m pip install -r requirements-jetson.txt
"$VENV_PYTHON" -m pip install --no-deps "ultralytics==8.4.118" "ultralytics-thop==2.1.6"

echo "[5/5] 설치 후 CUDA와 Ultralytics 재검증"
"$VENV_PYTHON" check_jetson_gpu.py
"$VENV_PYTHON" -c "from ultralytics import YOLO; import torch; print('Ultralytics: OK'); print('torch:', torch.__version__, 'CUDA:', torch.version.cuda, torch.cuda.is_available())"

echo
echo "[OK] 복구 완료"
echo "다음 명령:"
echo "  source .venv/bin/activate"
echo "  python export_facebeat_engine.py"
