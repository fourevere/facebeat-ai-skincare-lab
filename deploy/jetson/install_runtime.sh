#!/usr/bin/env bash
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
SYSTEM_PYTHON=${SYSTEM_PYTHON:-/usr/bin/python3}
VENV_DIR="$PROJECT_DIR/.venv-jetson"
PYTHON="$VENV_DIR/bin/python"

cd "$PROJECT_DIR"
export PIP_DISABLE_PIP_VERSION_CHECK=1

if [ ! -x "$SYSTEM_PYTHON" ]; then
    echo "[FAIL] System Python not found: $SYSTEM_PYTHON" >&2
    exit 1
fi

if [ -n "${VIRTUAL_ENV:-}" ]; then
    echo "[INFO] Active venv is ignored: $VIRTUAL_ENV"
fi

"$SYSTEM_PYTHON" -c '
import sys
if sys.version_info[:2] != (3, 10):
    raise SystemExit(f"[FAIL] Jetson Python 3.10 required: {sys.version}")
import cv2
import tensorrt
print("[OK] JetPack imports:", "cv2", cv2.__version__, "TensorRT", tensorrt.__version__)
'

if [ ! -d "$VENV_DIR" ]; then
    "$SYSTEM_PYTHON" -m venv --system-site-packages "$VENV_DIR"
elif [ ! -x "$PYTHON" ]; then
    echo "[FAIL] Broken venv: $VENV_DIR" >&2
    echo "Move that directory aside, then run this script again." >&2
    exit 1
fi

BASE_PREFIX=$($PYTHON -c 'import sys; print(sys.base_prefix)')
case "$BASE_PREFIX" in
    /usr|/usr/*) ;;
    *)
        echo "[FAIL] Existing venv was not created from /usr/bin/python3: $BASE_PREFIX" >&2
        echo "Move $VENV_DIR aside, then run this script again." >&2
        exit 1
        ;;
esac

"$PYTHON" -m pip install \
    'pip==25.2' 'setuptools==80.9.0' 'wheel==0.45.1' 'packaging==25.0'
"$PYTHON" -m pip install --no-build-isolation --no-deps -r requirements.txt

"$PYTHON" -c '
import sys
sys.path.insert(0, "runtime_assets/skin_project")
import cv2
import numpy
import tensorrt
from PIL import Image
import photo_producer
import cosmetic.runtime.server
print(
    "[OK] Runtime imports:",
    "cv2", cv2.__version__,
    "numpy", numpy.__version__,
    "TensorRT", tensorrt.__version__,
    "MediaPipe", photo_producer.mp.__version__,
)
'

echo "[OK] Install complete: $VENV_DIR"
echo "[NEXT] ./deploy/jetson/run_runtime.sh --check"