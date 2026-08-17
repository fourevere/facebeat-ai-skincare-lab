from __future__ import annotations

import hashlib
import json
import warnings
import zipfile
from pathlib import Path

import pytest

from scripts import build_g8_handoff as bundle


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _tiny_source(tmp_path: Path) -> tuple[Path, tuple[Path, ...], dict[str, object]]:
    root = tmp_path / "project"
    policy = root / "config" / "policy.yaml"
    launcher = root / "deploy" / "run.sh"
    policy.parent.mkdir(parents=True)
    launcher.parent.mkdir(parents=True)
    policy.write_text("version: 1\n", encoding="utf-8", newline="\n")
    launcher.write_text("#!/usr/bin/env bash\necho ready\n", encoding="utf-8", newline="\n")

    files = (policy, launcher)
    facts = bundle._facts(root, files)
    manifest: dict[str, object] = {
        "contract_version": bundle.MANIFEST_VERSION,
        "handoff_stage": "G8",
        "source_commit": "1" * 40,
        "source_dirty": False,
        "source_commit_time": "2026-08-13T00:00:00+09:00",
        "g7_manifest_sha256": "2" * 64,
        "bundle_policy_sha256": "3" * 64,
        "file_count": len(files),
        "files": facts,
    }
    return root, files, manifest


def _write_malformed_archive(
    path: Path,
    *,
    members: tuple[tuple[str, bytes, int], ...],
    manifest: dict[str, object],
) -> None:
    with zipfile.ZipFile(path, "w", allowZip64=True) as archive:
        for name, payload, mode in members:
            bundle._write_member(archive, name, payload, mode)
        bundle._write_member(
            archive,
            "BUNDLE_MANIFEST.json",
            (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
            0o644,
        )


def test_tiny_handoff_archive_is_byte_deterministic(tmp_path: Path) -> None:
    root, files, manifest = _tiny_source(tmp_path)
    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"

    bundle._write_archive(first, root=root, files=files, manifest=manifest)
    bundle._write_archive(second, root=root, files=files, manifest=manifest)

    assert first.read_bytes() == second.read_bytes()
    assert bundle._sha256(first) == bundle._sha256(second)


def test_archive_contains_exact_manifest_and_fixed_metadata(tmp_path: Path) -> None:
    root, files, manifest = _tiny_source(tmp_path)
    archive_path = tmp_path / "handoff.zip"
    bundle._write_archive(archive_path, root=root, files=files, manifest=manifest)

    assert bundle._verify_archive(archive_path) == {
        "verified_entries": 2,
        "archive_errors": 0,
    }
    with zipfile.ZipFile(archive_path, "r") as archive:
        names = archive.namelist()
        embedded = json.loads(archive.read("BUNDLE_MANIFEST.json"))
        assert names == [
            "config/policy.yaml",
            "deploy/run.sh",
            "BUNDLE_MANIFEST.json",
        ]
        assert set(names) == set(embedded["files"]) | {"BUNDLE_MANIFEST.json"}
        assert embedded["file_count"] == len(embedded["files"]) == 2
        for name, facts in embedded["files"].items():
            payload = archive.read(name)
            assert len(payload) == facts["size_bytes"]
            assert _sha256_bytes(payload) == facts["sha256"]
        assert all(info.date_time == bundle.FIXED_ZIP_TIME for info in archive.infolist())
        assert (archive.getinfo("config/policy.yaml").external_attr >> 16) == 0o644
        assert (archive.getinfo("deploy/run.sh").external_attr >> 16) == 0o755


def test_archive_rejects_duplicate_member_path(tmp_path: Path) -> None:
    payload = b"same name twice\n"
    manifest = {
        "file_count": 1,
        "files": {
            "duplicate.txt": {
                "size_bytes": len(payload),
                "sha256": _sha256_bytes(payload),
            }
        },
    }
    archive_path = tmp_path / "duplicate.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _write_malformed_archive(
            archive_path,
            members=(
                ("duplicate.txt", payload, 0o644),
                ("duplicate.txt", payload, 0o644),
            ),
            manifest=manifest,
        )

    with pytest.raises(ValueError, match="duplicate paths"):
        bundle._verify_archive(archive_path)


def test_archive_rejects_payload_tampering(tmp_path: Path) -> None:
    declared = b"approved bytes\n"
    tampered = b"modified bytes\n"
    manifest = {
        "file_count": 1,
        "files": {
            "payload.txt": {
                "size_bytes": len(tampered),
                "sha256": _sha256_bytes(declared),
            }
        },
    }
    archive_path = tmp_path / "tampered.zip"
    _write_malformed_archive(
        archive_path,
        members=(("payload.txt", tampered, 0o644),),
        manifest=manifest,
    )

    with pytest.raises(ValueError, match="archive SHA mismatch: payload.txt"):
        bundle._verify_archive(archive_path)


def test_archive_rejects_undeclared_extra_member(tmp_path: Path) -> None:
    payload = b"declared\n"
    manifest = {
        "file_count": 1,
        "files": {
            "declared.txt": {
                "size_bytes": len(payload),
                "sha256": _sha256_bytes(payload),
            }
        },
    }
    archive_path = tmp_path / "extra.zip"
    _write_malformed_archive(
        archive_path,
        members=(
            ("declared.txt", payload, 0o644),
            ("extra.txt", b"not declared\n", 0o644),
        ),
        manifest=manifest,
    )

    with pytest.raises(ValueError, match="entries differ from its manifest"):
        bundle._verify_archive(archive_path)


def test_start_documents_match_current_trt_handoff() -> None:
    root = Path(__file__).parents[1]
    start = (root / "START_HERE.md").read_text(encoding="utf-8")
    prompt = (root / "CODEX_START_PROMPT.md").read_text(encoding="utf-8")
    handoff = (root / "G8_HANDOFF.md").read_text(encoding="utf-8")

    assert "cosmetic_g8_trt_ui_engine_only_fixed.zip" in start
    assert "./deploy/jetson/install_runtime.sh" in start
    assert "/usr/bin/python3" in prompt
    assert "requirements.txt" in prompt
    assert "build --model facebeat" not in prompt
    assert "build --model dry_oily" not in prompt
    assert "requirements-jetson.txt" not in start + prompt + handoff
    assert "engine-only 전달본" in handoff
    assert "FUTURE" not in handoff
