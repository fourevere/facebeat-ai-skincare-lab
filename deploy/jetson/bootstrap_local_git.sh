#!/usr/bin/env bash
set -eu

# Create an optional, local-only audit baseline for a Codex working on the
# extracted ZIP.  The embedded source commit remains authoritative; this local
# commit is only a convenient way to inspect G8 changes with git diff/status.
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
EXPECTED_DIR=$(CDPATH= cd -- "$HOME" && pwd)/cosmetic_g8_handoff

if [ "$PROJECT_DIR" != "$EXPECTED_DIR" ]; then
    echo "Local G8 Git expects the bundle at $EXPECTED_DIR" >&2
    echo "Current project directory: $PROJECT_DIR" >&2
    exit 1
fi

cd "$PROJECT_DIR"

if [ -e .git ]; then
    echo "A .git entry already exists; refusing to replace it." >&2
    exit 1
fi

if ! command -v git >/dev/null 2>&1; then
    echo "git is not installed; it is optional for running G8." >&2
    exit 1
fi

if [ ! -f BUNDLE_MANIFEST.json ]; then
    echo "Missing BUNDLE_MANIFEST.json; this is not a complete G8 handoff." >&2
    exit 1
fi

# Verify the untouched extraction before .git becomes an intentional extra
# directory.  Reverification later should use a newly extracted clean folder.
python3 deploy/jetson/verify_bundle.py --root .

SOURCE_COMMIT=$(python3 -c 'import json; print(json.load(open("BUNDLE_MANIFEST.json", encoding="utf-8"))["source_commit"])')
MANIFEST_SHA=$(python3 -c 'import hashlib; print(hashlib.sha256(open("BUNDLE_MANIFEST.json", "rb").read()).hexdigest())')

git init -b g8-board
git config user.name "G8 Handoff"
git config user.email "g8-handoff@local.invalid"
git config commit.gpgSign false
git config handoff.sourceCommit "$SOURCE_COMMIT"
git config handoff.manifestSha256 "$MANIFEST_SHA"
git add --all
git commit -m "chore: import G8 handoff snapshot" \
    -m "Source commit: $SOURCE_COMMIT" \
    -m "BUNDLE_MANIFEST SHA-256: $MANIFEST_SHA"

echo "Local-only G8 baseline created. No remote was configured."
echo "Original source commit: $SOURCE_COMMIT"
echo "BUNDLE_MANIFEST SHA-256: $MANIFEST_SHA"
git status --short
