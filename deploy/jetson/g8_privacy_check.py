#!/usr/bin/env python3
"""Count privacy-sensitive traces without saving matching journal lines."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

CONTRACT_VERSION = "g8-privacy-check-1.0.0"
SERVICE_NAME = "cosmetic-g8.service"
UUID_PATTERN = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
SURVEY_KEY_PATTERN = re.compile(
    r"\b(?:current_symptoms|reaction_history|avoid_groups|routine_step|budget|"
    r"post_cleanse_feel|later_oiliness)\b",
    re.IGNORECASE,
)
HEALTH_KEY_PATTERN = re.compile(
    r"\b(?:safety_status|pregnant_or_nursing|under_dermatological_care)\b",
    re.IGNORECASE,
)
IMAGE_PAYLOAD_PATTERN = re.compile(
    r"(?:data:image/|content-type:\s*image/(?:jpeg|png)|(?:^|[\s\"'])/9j/)",
    re.IGNORECASE | re.MULTILINE,
)
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".log", ".txt"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
SKIP_PARTS = {".git", ".venv-jetson", "__pycache__"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _timestamp(value: str) -> datetime:
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("--since must include a timezone")
    return parsed


def _source_commit(project_root: Path) -> str:
    value = json.loads(
        (project_root.resolve() / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8")
    )
    commit = value.get("source_commit") if isinstance(value, Mapping) else None
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("bundle_source_commit_invalid")
    return commit


def _run_journal(
    since: str,
    until: str,
    *,
    runner: Any = subprocess.run,
) -> tuple[int, str]:
    command = [
        "journalctl",
        "--user",
        "-u",
        SERVICE_NAME,
        "--since",
        since,
        "--until",
        until,
        "--no-pager",
        "-o",
        "cat",
    ]
    try:
        result = runner(
            command,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30.0,
        )
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired):
        return 127, ""
    return int(result.returncode), result.stdout


def _pattern_counts(text: str) -> dict[str, int]:
    return {
        "uuid_pattern_matches": len(UUID_PATTERN.findall(text)),
        "survey_key_matches": len(SURVEY_KEY_PATTERN.findall(text)),
        "health_answer_key_matches": len(HEALTH_KEY_PATTERN.findall(text)),
        "image_payload_matches": len(IMAGE_PAYLOAD_PATTERN.findall(text)),
    }


def _recent_sensitive_files(
    project_root: Path,
    *,
    since_epoch: float,
) -> dict[str, int]:
    sensitive_files = 0
    scanned_text_files = 0
    for path in project_root.rglob("*"):
        if not path.is_file() or SKIP_PARTS.intersection(path.parts):
            continue
        try:
            if path.stat().st_mtime < since_epoch:
                continue
        except OSError:
            sensitive_files += 1
            continue
        if path.suffix.lower() in IMAGE_SUFFIXES:
            sensitive_files += 1
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            if path.stat().st_size > 16 * 1024 * 1024:
                sensitive_files += 1
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            sensitive_files += 1
            continue
        scanned_text_files += 1
        if any(_pattern_counts(text).values()):
            sensitive_files += 1
    return {
        "persisted_sensitive_files": sensitive_files,
        "scanned_recent_text_files": scanned_text_files,
    }


def collect_privacy_check(
    project_root: Path,
    since: str,
    *,
    journal_runner: Any = subprocess.run,
) -> dict[str, Any]:
    root = project_root.resolve()
    started = _timestamp(since)
    ended = datetime.now(timezone.utc)
    if started.astimezone(timezone.utc) > ended:
        raise ValueError("--since cannot be in the future")
    until = ended.isoformat().replace("+00:00", "Z")
    exit_code, journal = _run_journal(since, until, runner=journal_runner)
    journal_counts = _pattern_counts(journal) if exit_code == 0 else {
        "uuid_pattern_matches": None,
        "survey_key_matches": None,
        "health_answer_key_matches": None,
        "image_payload_matches": None,
    }
    file_counts = _recent_sensitive_files(root, since_epoch=started.timestamp())
    values = [*journal_counts.values(), file_counts["persisted_sensitive_files"]]
    passed = exit_code == 0 and all(value == 0 for value in values)
    return {
        "contract_version": CONTRACT_VERSION,
        "created_at": _utc_now(),
        "source_commit": _source_commit(root),
        "status": "pass" if passed else "fail",
        "journal_window_start": since,
        "journal_window_end": until,
        "journal_query_exit_code": exit_code,
        "counts": {
            **journal_counts,
            "persisted_sensitive_files": file_counts["persisted_sensitive_files"],
        },
        "scanned_recent_text_files": file_counts["scanned_recent_text_files"],
        "matching_lines_saved": False,
    }


def _safe_output(project_root: Path, output: Path) -> Path:
    allowed = (project_root.resolve() / "outputs" / "g8").resolve()
    target = output.resolve()
    try:
        target.relative_to(allowed)
    except ValueError as exc:
        raise ValueError("output_must_stay_inside_outputs_g8") from exc
    return target


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--since", required=True, help="timezone-aware ISO-8601 start")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/g8/privacy_check.json")
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    raw_output = args.output if args.output.is_absolute() else root / args.output
    output = _safe_output(root, raw_output)
    result = collect_privacy_check(root, args.since)
    _atomic_write_json(output, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                **result["counts"],
            },
            sort_keys=True,
        )
    )
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
