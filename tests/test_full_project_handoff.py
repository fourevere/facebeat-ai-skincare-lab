from __future__ import annotations

import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from scripts import build_full_project_handoff as builder
from scripts import verify_full_handoff as verifier


def _run(root: Path, *args: str) -> str:
    return subprocess.run(
        list(args),
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def _fact(path: Path) -> dict[str, object]:
    return {"size_bytes": path.stat().st_size, "sha256": verifier.sha256_file(path)}


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _tiny_transfer(tmp_path: Path) -> tuple[Path, Path, dict[str, object]]:
    source = tmp_path / "source"
    transfer = tmp_path / "transfer"
    source.mkdir()
    transfer.mkdir()
    _run(source, "git", "init", "-b", "main")
    _run(source, "git", "config", "user.name", "G8 Test")
    _run(source, "git", "config", "user.email", "g8@example.invalid")
    (source / "README.md").write_text("tracked\n", encoding="utf-8", newline="\n")
    (source / ".gitignore").write_text("/팀원코드/\n", encoding="utf-8", newline="\n")
    _run(source, "git", "add", "README.md", ".gitignore")
    _run(source, "git", "commit", "-m", "baseline")
    commit = _run(source, "git", "rev-parse", "HEAD")

    artifact_relative = "팀원코드/모델.bin"
    artifact = source / artifact_relative
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"approved model bytes\n")
    artifact_fact = _fact(artifact)

    bundle = transfer / "cosmetic_project_main.bundle"
    _run(source, "git", "bundle", "create", str(bundle), "main")
    supplement = transfer / "full_project_supplement.tar"
    builder.write_supplement(supplement, source, [artifact_relative])
    external = transfer / "FULL_HANDOFF.md"
    external.write_text("handoff\n", encoding="utf-8", newline="\n")

    manifest: dict[str, object] = {
        "contract_version": verifier.MANIFEST_VERSION,
        "created_at": "2026-08-13T00:00:00+09:00",
        "source": {
            "branch": "main",
            "commit": commit,
            "commit_count": 1,
            "tracked_files": 2,
            "dirty": False,
            "remote_required": False,
        },
        "layout": {
            "git_bundle": bundle.name,
            "supplement_archive": supplement.name,
            "manifest": "FULL_MANIFEST.json",
            "sha256_sidecar": "SHA256SUMS.txt",
        },
        "git_bundle": {
            "filename": bundle.name,
            **_fact(bundle),
            "heads": {"refs/heads/main": commit},
            "complete_history": True,
        },
        "supplement_archive": {
            "filename": supplement.name,
            **_fact(supplement),
            "format": "pax-tar",
            "file_count": 1,
            "files": {artifact_relative: artifact_fact},
            "scopes": ["팀원코드"],
            "deterministic_builds": 2,
        },
        "external_files": {external.name: _fact(external)},
        "external_sources": {external.name: "FULL_HANDOFF.md"},
        "excluded_categories": ["raw secrets"],
    }
    manifest_path = transfer / "FULL_MANIFEST.json"
    _write_json(manifest_path, manifest)
    checksummed = [bundle.name, supplement.name, external.name, manifest_path.name]
    (transfer / "SHA256SUMS.txt").write_text(
        "".join(f"{verifier.sha256_file(transfer / name)}  {name}\n" for name in sorted(checksummed)),
        encoding="utf-8",
        newline="\n",
    )
    return source, transfer, manifest


@pytest.mark.parametrize(
    "value", ["", "../secret", "/absolute", "C:/drive", "dir\\file"]
)
def test_safe_relative_path_rejects_unsafe_names(value: str) -> None:
    with pytest.raises(ValueError, match="unsafe handoff path"):
        verifier.safe_relative_path(value)


def test_unicode_supplement_tar_is_byte_deterministic(tmp_path: Path) -> None:
    source = tmp_path / "source"
    artifact = source / "팀원코드" / "모델.bin"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"model\n")
    first = tmp_path / "first.tar"
    second = tmp_path / "second.tar"
    builder.write_supplement(first, source, ["팀원코드/모델.bin"])
    builder.write_supplement(second, source, ["팀원코드/모델.bin"])

    assert first.read_bytes() == second.read_bytes()
    with tarfile.open(first, "r:") as archive:
        assert archive.getnames() == ["팀원코드/모델.bin"]
        assert archive.extractfile("팀원코드/모델.bin").read() == b"model\n"


def test_transfer_clone_extract_and_project_verification(tmp_path: Path) -> None:
    _, transfer, manifest = _tiny_transfer(tmp_path)
    result = verifier.verify_transfer(transfer)
    target = tmp_path / "target"
    _run(tmp_path, "git", "clone", "-b", "main", str(transfer / "cosmetic_project_main.bundle"), str(target))

    assert result["transfer_files"] == 5
    assert result["supplement_files"] == 1
    assert verifier.extract_supplement(transfer, target) == 1
    project = verifier.verify_project(transfer, target)
    assert project == {
        "project_head": manifest["source"]["commit"],
        "source_commit": manifest["source"]["commit"],
        "source_is_ancestor": True,
        "tracked_files": 2,
        "supplement_files": 1,
        "missing": 0,
        "sha_mismatches": 0,
    }
    assert (target / "팀원코드" / "모델.bin").read_bytes() == b"approved model bytes\n"


def test_transfer_rejects_tampered_external_file(tmp_path: Path) -> None:
    _, transfer, _ = _tiny_transfer(tmp_path)
    (transfer / "FULL_HANDOFF.md").write_text("tampered\n", encoding="utf-8")

    with pytest.raises(ValueError, match="transfer checksum mismatch"):
        verifier.verify_transfer(transfer)


def test_transfer_rejects_undeclared_extra_entry(tmp_path: Path) -> None:
    _, transfer, _ = _tiny_transfer(tmp_path)
    (transfer / "unexpected.txt").write_text("extra\n", encoding="utf-8")

    with pytest.raises(ValueError, match="undeclared entries"):
        verifier.verify_transfer(transfer)


def test_extract_refuses_existing_mismatched_artifact(tmp_path: Path) -> None:
    _, transfer, _ = _tiny_transfer(tmp_path)
    target = tmp_path / "target"
    _run(tmp_path, "git", "clone", "-b", "main", str(transfer / "cosmetic_project_main.bundle"), str(target))
    artifact = target / "팀원코드" / "모델.bin"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"wrong bytes\n")

    with pytest.raises(ValueError, match="handoff size mismatch|handoff SHA mismatch"):
        verifier.extract_supplement(transfer, target)


def test_project_verification_rejects_untracked_override(tmp_path: Path) -> None:
    _, transfer, _ = _tiny_transfer(tmp_path)
    target = tmp_path / "target"
    _run(tmp_path, "git", "clone", "-b", "main", str(transfer / "cosmetic_project_main.bundle"), str(target))
    verifier.extract_supplement(transfer, target)
    (target / "src").mkdir()
    (target / "src" / "override.py").write_text("unsafe = True\n", encoding="utf-8")

    with pytest.raises(ValueError, match="worktree is not clean"):
        verifier.verify_project(transfer, target)


def test_policy_root_names_reject_traversal_and_collision() -> None:
    policy = {
        "git_bundle": "../escape.bundle",
        "supplement_archive": "supplement.tar",
        "manifest": "FULL_MANIFEST.json",
        "sha256_sidecar": "SHA256SUMS.txt",
        "external_copies": {"FULL_HANDOFF.md": "FULL_HANDOFF.md"},
    }
    with pytest.raises(ValueError, match="unsafe handoff path|safe basename"):
        builder._validate_policy_names(policy)

    policy["git_bundle"] = "same-name"
    policy["supplement_archive"] = "same-name"
    with pytest.raises(ValueError, match="distinct"):
        builder._validate_policy_names(policy)


def test_frozen_g7_artifact_validation_rejects_tampering(tmp_path: Path) -> None:
    root = tmp_path / "project"
    manifest_path = root / "data" / "processed" / "g7_runtime_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    relatives = {
        "runtime_assets/skin_project/photo_producer.py": "artifact_producer",
        "runtime_assets/skin_project/skin_fullface_preprocess.py": "artifact_preprocess",
        "runtime_assets/skin_project/acne_lds_fold0_fp16.engine": "artifact_acne",
        "outputs/tensorrt/engines/skin_type_resnet50_sm87_trt103_fp16.engine": "artifact_dry_oily",
    }
    facts: dict[str, dict[str, object]] = {}
    recorded: dict[str, str] = {}
    for index, (relative, key) in enumerate(relatives.items()):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"artifact-{index}".encode())
        facts[relative] = _fact(path)
        recorded[key] = facts[relative]["sha256"]  # type: ignore[assignment]
    _write_json(
        manifest_path,
        {
            "stage": "G7",
            "status": "DONE",
            "producer_dirty": False,
            "handoff_ready": True,
            "input_sha256": recorded,
        },
    )
    assert builder._validate_frozen_artifacts(root, facts) == verifier.sha256_file(manifest_path)

    first = next(iter(facts))
    facts[first]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="differs from frozen G7 artifact"):
        builder._validate_frozen_artifacts(root, facts)


def test_descendant_mode_allows_new_clean_commits_but_keeps_supplement(tmp_path: Path) -> None:
    _, transfer, manifest = _tiny_transfer(tmp_path)
    target = tmp_path / "target"
    _run(tmp_path, "git", "clone", "-b", "main", str(transfer / "cosmetic_project_main.bundle"), str(target))
    _run(target, "git", "config", "user.name", "Jetson Test")
    _run(target, "git", "config", "user.email", "jetson@example.invalid")
    verifier.extract_supplement(transfer, target)
    (target / "G8_RESULT.md").write_text("verified\n", encoding="utf-8")
    _run(target, "git", "add", "G8_RESULT.md")
    _run(target, "git", "commit", "-m", "record G8")

    with pytest.raises(ValueError, match="HEAD differs"):
        verifier.verify_project(transfer, target)
    result = verifier.verify_project(transfer, target, allow_descendant=True)
    assert result["source_commit"] == manifest["source"]["commit"]
    assert result["project_head"] != result["source_commit"]
    assert result["source_is_ancestor"] is True


def test_descendant_mode_rejects_new_raw_commit(tmp_path: Path) -> None:
    _, transfer, _ = _tiny_transfer(tmp_path)
    target = tmp_path / "target"
    _run(tmp_path, "git", "clone", "-b", "main", str(transfer / "cosmetic_project_main.bundle"), str(target))
    _run(target, "git", "config", "user.name", "Jetson Test")
    _run(target, "git", "config", "user.email", "jetson@example.invalid")
    verifier.extract_supplement(transfer, target)
    raw = target / "data" / "raw" / "capture.har"
    raw.parent.mkdir(parents=True)
    raw.write_text("sensitive\n", encoding="utf-8")
    _run(target, "git", "add", "-f", "data/raw/capture.har")
    _run(target, "git", "commit", "-m", "unsafe raw")

    with pytest.raises(ValueError, match="forbidden handoff paths"):
        verifier.verify_project(transfer, target, allow_descendant=True)
