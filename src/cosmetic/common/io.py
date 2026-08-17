"""Crash-conscious JSON/JSONL helpers used by resumable local pipelines."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class AppendSummary:
    """Counts produced by an idempotent JSONL append."""

    written: int
    skipped: int


def _atomic_replace_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_quarantine_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"JSONL quarantine hash collision: {path}")
    finally:
        temporary.unlink(missing_ok=True)


def _repair_jsonl_tail(path: Path) -> None:
    """Recover only an unterminated final line; complete corrupt lines still fail."""

    if not path.exists():
        return
    payload = path.read_bytes()
    if not payload or payload.endswith(b"\n"):
        return
    boundary = payload.rfind(b"\n") + 1
    tail = payload[boundary:]
    try:
        json.loads(tail.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        digest = hashlib.sha256(tail).hexdigest()[:12]
        quarantine = path.parent / "_quarantine" / f"{path.name}.{digest}.partial"
        _write_quarantine_once(quarantine, tail)
        _atomic_replace_bytes(path, payload[:boundary])
        return
    # A complete JSON value can be flushed before its newline.  Commit that
    # row boundary atomically so the next append cannot concatenate two rows.
    _atomic_replace_bytes(path, payload + b"\n")


def read_json(path: Path, default: Any = None) -> Any:
    """Read JSON, returning ``default`` only when the file does not exist."""

    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write_json(path: Path, value: Any) -> None:
    """Durably replace a JSON checkpoint after writing a complete temp file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _key_from_row(row: Mapping[str, Any], key_fields: Sequence[str]) -> tuple[str, ...]:
    values: list[str] = []
    for field in key_fields:
        if field not in row or row[field] is None:
            raise ValueError(f"JSONL idempotency key is missing: {field}")
        values.append(str(row[field]))
    return tuple(values)


def load_jsonl_keys(path: Path, key_fields: Sequence[str]) -> set[tuple[str, ...]]:
    """Load stable keys from an existing JSONL file, failing on corrupt lines."""

    _repair_jsonl_tail(path)
    keys: set[tuple[str, ...]] = set()
    if not path.exists():
        return keys
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row must be an object at {path}:{line_number}")
            keys.add(_key_from_row(row, key_fields))
    return keys


def append_jsonl_idempotent(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    key_fields: Sequence[str],
    seen_keys: set[tuple[str, ...]] | None = None,
) -> AppendSummary:
    """Append unseen rows and fsync once; existing logical rows are skipped.

    A long-running sequential pipeline may pass a key set loaded once with
    :func:`load_jsonl_keys`.  The set is updated only for rows durably appended
    by this call, avoiding a full-file scan before every product/page.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    _repair_jsonl_tail(path)
    seen = load_jsonl_keys(path, key_fields) if seen_keys is None else seen_keys
    serialized: list[str] = []
    pending_keys: list[tuple[str, ...]] = []
    pending_set: set[tuple[str, ...]] = set()
    skipped = 0
    for row in rows:
        key = _key_from_row(row, key_fields)
        if key in seen or key in pending_set:
            skipped += 1
            continue
        serialized.append(json.dumps(dict(row), ensure_ascii=False, allow_nan=False))
        pending_keys.append(key)
        pending_set.add(key)
    if serialized:
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            for line in serialized:
                handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        seen.update(pending_keys)
    return AppendSummary(written=len(serialized), skipped=skipped)
