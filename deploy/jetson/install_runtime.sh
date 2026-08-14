#!/usr/bin/env bash
set -eu

# Run from the copied repository on Jetson.  JetPack owns CUDA, TensorRT,
# OpenCV and TensorRT; the venv deliberately reuses those system packages.
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
VENV_DIR="$PROJECT_DIR/.venv-jetson"

cd "$PROJECT_DIR"

python3 -c 'import sys; assert sys.version_info[:3] == (3, 10, 12), sys.version'
python3 -c 'import cv2, mediapipe, numpy, tensorrt; from PIL import Image; print("JetPack/CV imports: OK"); print("cv2", getattr(cv2,"__version__","unknown"), "mediapipe", getattr(mediapipe,"__version__","unknown"), "numpy", getattr(numpy,"__version__","unknown"), "tensorrt", getattr(tensorrt,"__version__","unknown"))'

if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv --system-site-packages "$VENV_DIR"
fi

"$VENV_DIR/bin/python" -m pip install \
    'pip==25.2' 'setuptools==80.9.0' 'wheel==0.45.1'
"$VENV_DIR/bin/python" -m pip install -r requirements-jetson.txt
"$VENV_DIR/bin/python" -m pip install --no-build-isolation --no-deps -e .
"$VENV_DIR/bin/python" -m pip check

echo "Install complete. Next: ./deploy/jetson/run_runtime.sh --check"
