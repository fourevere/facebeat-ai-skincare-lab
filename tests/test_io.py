from __future__ import annotations

import json
from pathlib import Path

import pytest

from cosmetic.common.io import append_jsonl_idempotent, load_jsonl_keys


def _read_rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_append_repairs_and_quarantines_an_unterminated_partial_tail(
    tmp_path: Path,
) -> None:
    path = tmp_path / "rows.jsonl"
    complete = b'{"id":"kept","value":1}\n'
    partial = b'{"id":"interrupted","value":'
    path.write_bytes(complete + partial)

    summary = append_jsonl_idempotent(
        path,
        [{"id": "new", "value": 2}],
        key_fields=("id",),
    )

    assert summary.written == 1
    assert summary.skipped == 0
    assert _read_rows(path) == [
        {"id": "kept", "value": 1},
        {"id": "new", "value": 2},
    ]
    quarantines = list((tmp_path / "_quarantine").glob("rows.jsonl.*.partial"))
    assert len(quarantines) == 1
    assert quarantines[0].read_bytes() == partial


def test_append_commits_a_valid_final_json_value_missing_only_newline(
    tmp_path: Path,
) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_bytes(b'{"id":"first","text":"\xed\x95\x9c\xea\xb8\x80"}')

    summary = append_jsonl_idempotent(
        path,
        [{"id": "second", "text": "새 행"}],
        key_fields=("id",),
    )

    assert summary.written == 1
    assert _read_rows(path) == [
        {"id": "first", "text": "한글"},
        {"id": "second", "text": "새 행"},
    ]
    assert not (tmp_path / "_quarantine").exists()


def test_append_rejects_a_corrupt_complete_line_without_silent_repair(
    tmp_path: Path,
) -> None:
    path = tmp_path / "rows.jsonl"
    original = b'{"id":"kept"}\n{"id":"corrupt",}\n'
    path.write_bytes(original)

    with pytest.raises(ValueError, match="invalid JSONL"):
        append_jsonl_idempotent(
            path,
            [{"id": "new"}],
            key_fields=("id",),
        )

    assert path.read_bytes() == original
    assert not (tmp_path / "_quarantine").exists()


def test_append_reuses_and_updates_a_preloaded_key_index(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"id":"first"}\n', encoding="utf-8")
    seen = load_jsonl_keys(path, ("id",))

    first = append_jsonl_idempotent(
        path,
        [{"id": "first"}, {"id": "second"}],
        key_fields=("id",),
        seen_keys=seen,
    )
    second = append_jsonl_idempotent(
        path,
        [{"id": "second"}, {"id": "third"}],
        key_fields=("id",),
        seen_keys=seen,
    )

    assert first.written == 1 and first.skipped == 1
    assert second.written == 1 and second.skipped == 1
    assert seen == {("first",), ("second",), ("third",)}
    assert [row["id"] for row in _read_rows(path)] == ["first", "second", "third"]
