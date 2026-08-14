#!/usr/bin/env bash
set -eu

# Install the G8 user service only from the canonical handoff directory.  A
# fixed path keeps the service, documentation and another Codex in agreement.
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
EXPECTED_DIR=$(CDPATH= cd -- "$HOME" && pwd)/cosmetic_g8_runtime
UNIT_SOURCE="$SCRIPT_DIR/cosmetic-g8.service"
UNIT_DIR="$HOME/.config/systemd/user"
UNIT_TARGET="$UNIT_DIR/cosmetic-g8.service"

if [ "$PROJECT_DIR" != "$EXPECTED_DIR" ]; then
    echo "G8 service expects the bundle at $EXPECTED_DIR" >&2
    echo "Current project directory: $PROJECT_DIR" >&2
    exit 1
fi

if [ ! -x "$PROJECT_DIR/.venv-runtime/bin/python" ]; then
    echo "Missing .venv-runtime. Run deploy/jetson/install_runtime.sh first." >&2
    exit 1
fi

if [ ! -f "$UNIT_SOURCE" ]; then
    echo "Missing service unit: $UNIT_SOURCE" >&2
    exit 1
fi

mkdir -p "$UNIT_DIR"
cp "$UNIT_SOURCE" "$UNIT_TARGET"
systemctl --user daemon-reload
systemctl --user enable --now cosmetic-g8.service

echo "Installed $UNIT_TARGET"
echo "Check: systemctl --user status cosmetic-g8.service"
echo "Logs: journalctl --user -u cosmetic-g8.service -n 100 --no-pager"

if command -v loginctl >/dev/null 2>&1; then
    LINGER=$(loginctl show-user "$USER" -p Linger --value 2>/dev/null || true)
    if [ "$LINGER" != "yes" ]; then
        echo "Linger is not enabled; pre-login reboot recovery needs administrator approval:"
        echo "  sudo loginctl enable-linger $USER"
    fi
fi
