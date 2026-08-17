"""Verify an extracted Jetson bundle against its embedded file manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(root: Path) -> int:
    target = root.resolve()
    manifest_path = target / "BUNDLE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_paths = set(manifest["files"]) | {"BUNDLE_MANIFEST.json"}
    actual_paths = {
        path.relative_to(target).as_posix()
        for path in target.rglob("*")
        if path.is_file()
    }
    if actual_paths != expected_paths:
        missing = sorted(expected_paths - actual_paths)
        extra = sorted(actual_paths - expected_paths)
        raise ValueError(f"bundle file set mismatch: missing={missing}, extra={extra}")
    checked = 0
    for relative, facts in manifest["files"].items():
        path = (target / relative).resolve()
        try:
            path.relative_to(target)
        except ValueError as exc:
            raise ValueError("bundle manifest path escaped its root") from exc
        if not path.is_file():
            raise FileNotFoundError(relative)
        if path.stat().st_size != facts["size_bytes"]:
            raise ValueError(f"bundle file size mismatch: {relative}")
        if _sha256(path) != facts["sha256"]:
            raise ValueError(f"bundle file SHA mismatch: {relative}")
        checked += 1
    if checked != manifest["file_count"]:
        raise ValueError("bundle manifest file count is inconsistent")
    print(json.dumps({"status": "ok", "verified_files": checked}, sort_keys=True))
    return checked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    verify(args.root)


if __name__ == "__main__":
    main()
