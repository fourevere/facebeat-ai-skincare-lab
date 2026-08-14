#!/usr/bin/env bash
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
PYTHON="$PROJECT_DIR/.venv-jetson/bin/python"

if [ ! -x "$PYTHON" ]; then
    echo "Missing .venv-jetson. Run deploy/jetson/install_runtime.sh first." >&2
    exit 1
fi

cd "$PROJECT_DIR"
exec "$PYTHON" -B -X utf8 -m cosmetic.runtime.server --backend jetson "$@"
