"""Verify and install the standalone full-project Jetson handoff.

This file intentionally uses only the Python standard library.  The receiver
can run it before installing project dependencies.  Python's tar reader also
keeps the UTF-8 Korean artifact path intact on boards whose old Info-ZIP tool
misdecodes Unicode names.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

MANIFEST_VERSION = "full-project-handoff-manifest-v1"
SHA_LINE = re.compile(r"^(?P<sha>[0-9a-f]{64})  (?P<name>[^/\\]+)$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def safe_relative_path(value: str) -> PurePosixPath:
    """Return an archive path only when it is a portable relative path."""

    if not value or "\\" in value or ":" in value:
        raise ValueError(f"unsafe handoff path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"unsafe handoff path: {value!r}")
    return path


def safe_root_name(value: str) -> str:
    path = safe_relative_path(value)
    if len(path.parts) != 1 or any(ord(character) < 32 for character in value):
        raise ValueError(f"handoff transfer name must be one safe basename: {value!r}")
    return value


def _inside(root: Path, relative: str) -> Path:
    portable = safe_relative_path(relative)
    target = root.joinpath(*portable.parts)
    resolved_root = root.resolve()
    resolved_target = target.resolve(strict=False)
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"handoff path escapes target root: {relative}") from exc
    return target


def _verify_fact(path: Path, fact: dict[str, Any], label: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"missing or non-regular handoff file: {label}")
    if path.stat().st_size != fact.get("size_bytes"):
        raise ValueError(f"handoff size mismatch: {label}")
    if sha256_file(path) != fact.get("sha256"):
        raise ValueError(f"handoff SHA mismatch: {label}")


def _read_checksums(path: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = SHA_LINE.fullmatch(line)
        if match is None:
            raise ValueError("invalid SHA256SUMS.txt line")
        name = match.group("name")
        safe_relative_path(name)
        if name in checksums:
            raise ValueError(f"duplicate checksum entry: {name}")
        checksums[name] = match.group("sha")
    if not checksums:
        raise ValueError("empty SHA256SUMS.txt")
    return checksums


def verify_git_bundle(bundle_path: Path, branch: str, commit: str) -> dict[str, str]:
    """Verify a complete bundle inside a temporary bare repository."""

    with tempfile.TemporaryDirectory(prefix="cosmetic-bundle-verify-") as name:
        repository = Path(name) / "verify.git"
        subprocess.run(
            ["git", "init", "--bare", str(repository)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        subprocess.run(
            ["git", "bundle", "verify", str(bundle_path.resolve())],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    output = subprocess.run(
        ["git", "bundle", "list-heads", str(bundle_path.resolve())],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    heads: dict[str, str] = {}
    for line in output.splitlines():
        object_id, reference = line.split(" ", 1)
        if reference in heads:
            raise ValueError(f"duplicate bundle ref: {reference}")
        heads[reference] = object_id
    expected = {f"refs/heads/{branch}": commit}
    if heads != expected:
        raise ValueError("Git bundle heads differ from the full-handoff manifest")
    return heads


def verify_transfer(transfer_root: Path) -> dict[str, Any]:
    root = transfer_root.resolve()
    manifest_path = root / "FULL_MANIFEST.json"
    sidecar_path = root / "SHA256SUMS.txt"
    manifest = _read_json(manifest_path)
    if manifest.get("contract_version") != MANIFEST_VERSION:
        raise ValueError("unsupported full-project handoff manifest")

    layout = manifest.get("layout")
    external = manifest.get("external_files")
    if not isinstance(layout, dict) or not isinstance(external, dict):
        raise ValueError("full-handoff layout is missing")
    layout_names = {
        key: safe_root_name(layout[key])
        for key in ("git_bundle", "supplement_archive", "manifest", "sha256_sidecar")
    }
    if layout_names["manifest"] != manifest_path.name or layout_names["sha256_sidecar"] != sidecar_path.name:
        raise ValueError("manifest layout does not name its actual root files")
    if manifest.get("git_bundle", {}).get("filename") != layout_names["git_bundle"]:
        raise ValueError("Git bundle filename metadata is inconsistent")
    supplement = manifest.get("supplement_archive")
    if not isinstance(supplement, dict) or supplement.get("filename") != layout_names["supplement_archive"]:
        raise ValueError("supplement filename metadata is inconsistent")
    supplement_files = supplement.get("files")
    if not isinstance(supplement_files, dict) or supplement.get("file_count") != len(supplement_files):
        raise ValueError("supplement file count metadata is inconsistent")
    if manifest.get("git_bundle", {}).get("complete_history") is not True:
        raise ValueError("full handoff requires a complete Git history bundle")
    if set(manifest.get("external_sources", {})) != set(external):
        raise ValueError("external source metadata is inconsistent")
    if len(set(layout_names.values()) | set(external)) != len(layout_names) + len(external):
        raise ValueError("full-handoff transfer filenames collide")
    required_names = {
        layout_names["git_bundle"],
        layout_names["supplement_archive"],
        layout_names["manifest"],
        *external.keys(),
    }
    checksums = _read_checksums(sidecar_path)
    if set(checksums) != required_names:
        raise ValueError("checksum file set differs from the manifest")
    actual_entries = {path.name for path in root.iterdir()}
    if actual_entries != required_names | {layout["sha256_sidecar"]}:
        raise ValueError("transfer folder contains missing or undeclared entries")

    for name, expected_sha in checksums.items():
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"invalid transfer file: {name}")
        if sha256_file(path) != expected_sha:
            raise ValueError(f"transfer checksum mismatch: {name}")

    _verify_fact(root / layout["git_bundle"], manifest["git_bundle"], layout["git_bundle"])
    _verify_fact(
        root / layout["supplement_archive"],
        manifest["supplement_archive"],
        layout["supplement_archive"],
    )
    for name, fact in external.items():
        _verify_fact(root / name, fact, name)

    source = manifest.get("source")
    if not isinstance(source, dict) or source.get("dirty") is not False:
        raise ValueError("full handoff must come from a clean source commit")
    heads = verify_git_bundle(
        root / layout["git_bundle"], source["branch"], source["commit"]
    )
    if manifest["git_bundle"].get("heads") != heads:
        raise ValueError("stored Git bundle heads are inconsistent")
    return {
        "transfer_files": len(required_names) + 1,
        "bundle_heads": heads,
        "supplement_files": manifest["supplement_archive"]["file_count"],
        "source_commit": source["commit"],
    }


def _archive_members(archive: tarfile.TarFile) -> dict[str, tarfile.TarInfo]:
    members: dict[str, tarfile.TarInfo] = {}
    for member in archive.getmembers():
        safe_relative_path(member.name)
        if not member.isfile():
            raise ValueError(f"supplement contains a non-regular member: {member.name}")
        if member.name in members:
            raise ValueError(f"duplicate supplement member: {member.name}")
        members[member.name] = member
    return members


def extract_supplement(transfer_root: Path, project_root: Path) -> int:
    transfer = transfer_root.resolve()
    project = project_root.resolve()
    manifest = _read_json(transfer / "FULL_MANIFEST.json")
    layout = manifest["layout"]
    expected: dict[str, dict[str, Any]] = manifest["supplement_archive"]["files"]
    archive_path = transfer / layout["supplement_archive"]

    if not (project / ".git").is_dir():
        raise ValueError("supplement target must be a cloned Git worktree")
    with tarfile.open(archive_path, "r:") as archive:
        members = _archive_members(archive)
        if set(members) != set(expected):
            raise ValueError("supplement archive members differ from the manifest")
        for relative in sorted(expected):
            target = _inside(project, relative)
            if target.exists() or target.is_symlink():
                _verify_fact(target, expected[relative], relative)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(members[relative])
            if source is None:
                raise ValueError(f"cannot read supplement member: {relative}")
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
            )
            try:
                with os.fdopen(descriptor, "wb") as destination:
                    shutil.copyfileobj(source, destination, length=1024 * 1024)
                    destination.flush()
                    os.fsync(destination.fileno())
                temporary = Path(temporary_name)
                _verify_fact(temporary, expected[relative], relative)
                os.chmod(temporary, 0o644)
                os.replace(temporary, target)
            finally:
                source.close()
                Path(temporary_name).unlink(missing_ok=True)
    return len(expected)


def _git(project: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=project,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def _forbidden_history_paths(project: Path, revision_range: str) -> list[str]:
    output = _git(project, "log", "--format=", "--name-only", revision_range)
    forbidden: list[str] = []
    for path in sorted({line.strip() for line in output.splitlines() if line.strip()}):
        lowered = path.lower()
        name = PurePosixPath(path).name.lower()
        if name.startswith(".env") and name != ".env.example":
            forbidden.append(path)
        elif lowered.startswith("data/raw/") or lowered.endswith(".har"):
            forbidden.append(path)
        elif "reviews.jsonl" in lowered or "raw_photo" in lowered or "raw_survey" in lowered:
            forbidden.append(path)
    return forbidden


def verify_project(
    transfer_root: Path, project_root: Path, *, allow_descendant: bool = False
) -> dict[str, Any]:
    transfer = transfer_root.resolve()
    project = project_root.resolve()
    manifest = _read_json(transfer / "FULL_MANIFEST.json")
    if not (project / ".git").is_dir():
        raise ValueError("project root is not a Git worktree")
    head = _git(project, "rev-parse", "HEAD")
    source_commit = manifest["source"]["commit"]
    if allow_descendant:
        ancestry = subprocess.run(
            ["git", "merge-base", "--is-ancestor", source_commit, head], cwd=project
        )
        if ancestry.returncode != 0:
            raise ValueError("project HEAD does not descend from the handoff source commit")
        forbidden = _forbidden_history_paths(project, f"{source_commit}..{head}")
        if forbidden:
            raise ValueError(f"descendant history contains forbidden handoff paths: {forbidden[:3]}")
    elif head != source_commit:
        raise ValueError("cloned project HEAD differs from the handoff source commit")
    if _git(project, "status", "--porcelain"):
        raise ValueError("tracked project worktree is not clean")
    tracked_count = int(_git(project, "ls-files").count("\n") + 1)
    if not allow_descendant and tracked_count != manifest["source"]["tracked_files"]:
        raise ValueError("tracked project file count differs from the manifest")

    expected: dict[str, dict[str, Any]] = manifest["supplement_archive"]["files"]
    for relative, fact in expected.items():
        _verify_fact(_inside(project, relative), fact, relative)
    for scope in manifest["supplement_archive"]["scopes"]:
        scope_path = _inside(project, scope)
        actual = {
            path.relative_to(project).as_posix()
            for path in scope_path.rglob("*")
            if path.is_file()
        }
        declared = {name for name in expected if name == scope or name.startswith(scope + "/")}
        if actual != declared:
            raise ValueError(f"supplement scope contains missing or extra files: {scope}")
    return {
        "project_head": head,
        "source_commit": source_commit,
        "source_is_ancestor": True,
        "tracked_files": tracked_count,
        "supplement_files": len(expected),
        "missing": 0,
        "sha_mismatches": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--extract-supplement", action="store_true")
    parser.add_argument(
        "--allow-descendant",
        action="store_true",
        help="Allow committed descendants while keeping supplement SHA immutable.",
    )
    args = parser.parse_args()
    if args.extract_supplement and args.project_root is None:
        parser.error("--extract-supplement requires --project-root")

    result: dict[str, Any] = {"transfer": verify_transfer(args.transfer_root)}
    if args.project_root is not None:
        if args.extract_supplement:
            result["extracted_supplement_files"] = extract_supplement(
                args.transfer_root, args.project_root
            )
        result["project"] = verify_project(
            args.transfer_root, args.project_root, allow_descendant=args.allow_descendant
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
