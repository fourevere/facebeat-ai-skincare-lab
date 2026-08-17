"""Windows-safe tests for the G8 privacy counter."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _load_privacy_module() -> Any:
    path = ROOT / "deploy" / "jetson" / "g8_privacy_check.py"
    spec = importlib.util.spec_from_file_location("g8_privacy_check_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


privacy = _load_privacy_module()


def _write_manifest(root: Path) -> None:
    (root / "BUNDLE_MANIFEST.json").write_text(
        json.dumps({"source_commit": "a" * 40}),
        encoding="utf-8",
    )


def _since() -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()


def _journal(stdout: str, returncode: int = 0):
    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, returncode, stdout=stdout, stderr="")

    return run


def test_clean_journal_and_recent_files_pass(tmp_path: Path) -> None:
    _write_manifest(tmp_path)
    (tmp_path / "service.log").write_text(
        "runtime ready; product_count=3\n",
        encoding="utf-8",
    )

    result = privacy.collect_privacy_check(
        tmp_path,
        _since(),
        journal_runner=_journal("runtime ready\n"),
    )

    assert result["status"] == "pass"
    assert result["journal_query_exit_code"] == 0
    assert result["counts"] == {
        "uuid_pattern_matches": 0,
        "survey_key_matches": 0,
        "health_answer_key_matches": 0,
        "image_payload_matches": 0,
        "persisted_sensitive_files": 0,
    }
    assert result["matching_lines_saved"] is False


def test_uuid_and_safety_keys_are_counted_without_retaining_raw_text(
    tmp_path: Path,
) -> None:
    _write_manifest(tmp_path)
    private_uuid = "123e4567-e89b-12d3-a456-426614174000"
    private_health_line = "safety_status=pregnant_or_nursing"
    raw_journal = f"analysis={private_uuid} {private_health_line}\n"

    result = privacy.collect_privacy_check(
        tmp_path,
        _since(),
        journal_runner=_journal(raw_journal),
    )
    output = tmp_path / "privacy_check.json"
    privacy._atomic_write_json(output, result)
    serialized = output.read_text(encoding="utf-8")

    assert result["status"] == "fail"
    assert result["counts"]["uuid_pattern_matches"] == 1
    assert result["counts"]["health_answer_key_matches"] == 2
    assert result["matching_lines_saved"] is False
    assert private_uuid not in serialized
    assert private_health_line not in serialized
    assert "safety_status" not in serialized
    assert "pregnant_or_nursing" not in serialized
    assert raw_journal.strip() not in serialized


def test_recent_image_file_fails_without_retaining_its_path(tmp_path: Path) -> None:
    _write_manifest(tmp_path)
    image = tmp_path / "outputs" / "g8" / "captured-face.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"not-a-real-image-but-sensitive-by-extension")

    result = privacy.collect_privacy_check(
        tmp_path,
        _since(),
        journal_runner=_journal("runtime ready\n"),
    )
    serialized = json.dumps(result, ensure_ascii=False, sort_keys=True)

    assert result["status"] == "fail"
    assert result["counts"]["persisted_sensitive_files"] == 1
    assert result["matching_lines_saved"] is False
    assert image.name not in serialized
    assert str(image) not in serialized
