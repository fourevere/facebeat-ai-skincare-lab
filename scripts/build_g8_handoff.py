"""Build and verify the self-contained G8 transfer folder.

The archive is a clean source snapshot, not a Git clone.  Every payload file is
listed in ``BUNDLE_MANIFEST.json`` with its size and SHA-256.  Two independent
temporary archives must be byte-identical before the final path is published.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from cosmetic.common.io import atomic_write_json
from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.recommender.input_audit import resolve_project_path

POLICY_VERSION = "g8-handoff-bundle-policy-1.0.0"
MANIFEST_VERSION = "g8-handoff-bundle-manifest-v1"
APPROVED_G7_MANIFEST_SHA256 = (
    "2db5a3011303d100c78eb1425dc0044b9f6e3ada25d66a4a8e70c835cafa17f6"
)
FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)

app = typer.Typer(add_completion=False, help="Build the G8 Jetson handoff folder.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def _read_mapping(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"mapping root required: {path}")
    return value


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object root required: {path}")
    return value


def _included_files(root: Path, settings: dict[str, Any]) -> tuple[Path, ...]:
    values: set[Path] = set()
    for relative in settings["files"]:
        values.add(resolve_project_path(root, relative))
    for relative in settings["directories"]:
        directory = resolve_project_path(root, relative)
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in directory.rglob("*"):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix not in {".pyc", ".pyo"}
            ):
                values.add(path.resolve())
    for path in values:
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError("handoff input must stay inside project root") from exc
    return tuple(sorted(values, key=lambda item: item.relative_to(root).as_posix()))


def _facts(root: Path, files: tuple[Path, ...]) -> dict[str, dict[str, Any]]:
    return {
        path.relative_to(root).as_posix(): {
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in files
    }


def _validate_g7_handoff(root: Path) -> dict[str, Any]:
    """Validate the frozen upstream handoff and its four executable artifacts.

    G8 intentionally adds deployment instructions, measurements and a new
    requirements lock after G7.  The clean G7 manifest remains historical
    evidence; G8's own manifest pins every current handoff byte below.  Model
    artifacts are ignored by Git, so their hashes are rechecked explicitly.
    """

    from cosmetic.runtime.jetson_backend import artifact_paths, load_jetson_runtime_policy

    manifest_path = root / "data" / "processed" / "g7_runtime_manifest.json"
    if _sha256(manifest_path) != APPROVED_G7_MANIFEST_SHA256:
        raise ValueError("frozen G7 manifest differs from its approved closeout SHA")
    manifest = _read_json(manifest_path)
    if (
        manifest.get("stage") != "G7"
        or manifest.get("status") != "DONE"
        or manifest.get("producer_dirty") is not False
        or manifest.get("handoff_ready") is not True
    ):
        raise ValueError("G8 handoff requires a clean completed G7 manifest")

    for stage, relative in {
        "G4": "data/processed/g4_input_contract_manifest.json",
        "G5": "data/processed/g5_recommendation_manifest.json",
        "G6": "data/processed/g6_explanation_manifest.json",
    }.items():
        upstream = _read_json(root / relative)
        if (
            upstream.get("stage") != stage
            or upstream.get("status") != "DONE"
            or upstream.get("producer_dirty") is not False
            or upstream.get("handoff_ready") is not True
        ):
            raise ValueError(f"G8 handoff requires the frozen clean {stage} manifest")

    runtime_policy = load_jetson_runtime_policy(root / "config" / "jetson_runtime.yaml")
    paths = artifact_paths(runtime_policy, project_root=root)
    recorded_inputs = manifest.get("input_sha256")
    if not isinstance(recorded_inputs, dict):
        raise ValueError("G7 manifest input hashes are missing")
    for name, path in paths.items():
        if recorded_inputs.get(f"artifact_{name}") != _sha256(path):
            raise ValueError(f"G8 handoff found changed approved artifact: {name}")
    return manifest


def _write_member(
    archive: zipfile.ZipFile, name: str, payload: bytes, mode: int
) -> None:
    info = zipfile.ZipInfo(name, FIXED_ZIP_TIME)
    info.compress_type = zipfile.ZIP_STORED
    info.external_attr = (mode & 0xFFFF) << 16
    archive.writestr(info, payload)


def _write_archive(
    path: Path,
    *,
    root: Path,
    files: tuple[Path, ...],
    manifest: dict[str, Any],
) -> None:
    with zipfile.ZipFile(path, "w", allowZip64=True) as archive:
        for source in files:
            relative = source.relative_to(root).as_posix()
            mode = 0o755 if source.suffix == ".sh" else 0o644
            info = zipfile.ZipInfo(relative, FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = (mode & 0xFFFF) << 16
            expected = manifest["files"][relative]
            digest = hashlib.sha256()
            copied = 0
            with source.open("rb") as reader, archive.open(info, "w") as writer:
                for chunk in iter(lambda: reader.read(1024 * 1024), b""):
                    writer.write(chunk)
                    digest.update(chunk)
                    copied += len(chunk)
            if copied != expected["size_bytes"] or digest.hexdigest() != expected["sha256"]:
                raise ValueError(f"handoff input changed while copying: {relative}")
        _write_member(
            archive,
            "BUNDLE_MANIFEST.json",
            (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
            0o644,
        )


def _verify_archive(path: Path) -> dict[str, int]:
    with zipfile.ZipFile(path, "r") as archive:
        corrupt = archive.testzip()
        if corrupt is not None:
            raise ValueError(f"corrupt archive member: {corrupt}")
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("handoff archive contains duplicate paths")
        manifest = json.loads(archive.read("BUNDLE_MANIFEST.json"))
        declared = manifest["files"]
        if set(names) != set(declared) | {"BUNDLE_MANIFEST.json"}:
            raise ValueError("handoff archive entries differ from its manifest")
        for relative, fact in declared.items():
            payload = archive.read(relative)
            if len(payload) != fact["size_bytes"]:
                raise ValueError(f"archive size mismatch: {relative}")
            if hashlib.sha256(payload).hexdigest() != fact["sha256"]:
                raise ValueError(f"archive SHA mismatch: {relative}")
        if manifest["file_count"] != len(declared):
            raise ValueError("handoff manifest count is inconsistent")
    return {"verified_entries": len(declared), "archive_errors": 0}


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def build_handoff(root: Path, policy_path: Path, output: Path) -> dict[str, Any]:
    settings = _read_mapping(policy_path)
    if settings.get("contract_version") != POLICY_VERSION:
        raise ValueError("unsupported G8 handoff bundle policy")
    canonical = (root / "config" / "g8_handoff_bundle.yaml").resolve()
    if policy_path.resolve() != canonical:
        raise ValueError("final G8 handoff must use the canonical policy")
    if _git(root, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("refusing to build a final G8 handoff from a dirty worktree")
    g7 = _validate_g7_handoff(root)
    commit = _git(root, "rev-parse", "HEAD")
    files = _included_files(root, settings)
    file_facts = _facts(root, files)
    manifest = {
        "contract_version": MANIFEST_VERSION,
        "handoff_stage": "G8",
        "source_commit": commit,
        "source_dirty": False,
        "source_commit_time": _git(root, "show", "-s", "--format=%cI", "HEAD"),
        "g7_manifest_sha256": _sha256(
            root / "data" / "processed" / "g7_runtime_manifest.json"
        ),
        "bundle_policy_sha256": _sha256(policy_path),
        "file_count": len(files),
        "files": file_facts,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"handoff output already exists: {output}")

    temporary_paths: list[Path] = []
    try:
        for index in (1, 2):
            descriptor, name = tempfile.mkstemp(
                prefix=f".{output.name}.build{index}.", suffix=".tmp", dir=output.parent
            )
            os.close(descriptor)
            temporary = Path(name)
            temporary_paths.append(temporary)
            _write_archive(temporary, root=root, files=files, manifest=manifest)
            _verify_archive(temporary)
        if (
            temporary_paths[0].stat().st_size != temporary_paths[1].stat().st_size
            or _sha256(temporary_paths[0]) != _sha256(temporary_paths[1])
        ):
            raise ValueError("two clean G8 handoff builds were not byte-deterministic")

        if _git(root, "rev-parse", "HEAD") != commit:
            raise ValueError("repository HEAD changed while building the G8 handoff")
        if _git(root, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError("worktree changed while building the G8 handoff")
        _validate_g7_handoff(root)
        current_files = _included_files(root, settings)
        if current_files != files or _facts(root, current_files) != file_facts:
            raise ValueError("G8 handoff inputs changed while building")
        os.replace(temporary_paths[0], output)
        temporary_paths.pop(0)
    finally:
        for temporary in temporary_paths:
            temporary.unlink(missing_ok=True)

    verification = _verify_archive(output)
    return {
        "contract_version": "g8-handoff-bundle-report-v1",
        "output": str(output),
        "source_commit": commit,
        "source_dirty": False,
        "g7_producer_commit": g7["producer_commit"],
        "g7_manifest_sha256": manifest["g7_manifest_sha256"],
        "bundle_policy_sha256": manifest["bundle_policy_sha256"],
        "payload_files": len(files),
        "archive_files": len(files) + 1,
        "size_bytes": output.stat().st_size,
        "sha256": _sha256(output),
        "deterministic_builds": 2,
        **verification,
    }


@app.command()
def build(
    project_root: Annotated[
        Path,
        typer.Option("--project-root", file_okay=False, dir_okay=True, resolve_path=True),
    ] = PROJECT_ROOT,
    policy: Annotated[
        Path | None,
        typer.Option("--policy", file_okay=True, dir_okay=False, resolve_path=True),
    ] = None,
) -> None:
    root = project_root.resolve()
    policy_path = (policy or root / "config" / "g8_handoff_bundle.yaml").resolve()
    settings = _read_mapping(policy_path)
    output = resolve_project_path(root, settings["output"])
    report_path = resolve_project_path(root, settings["report"])
    sidecar_path = resolve_project_path(root, settings["sha256_sidecar"])
    output_root = (root / "outputs" / "g8_handoff").resolve()
    for path in (output, report_path, sidecar_path):
        try:
            path.relative_to(output_root)
        except ValueError as exc:
            raise ValueError("G8 transfer files must stay inside outputs/g8_handoff") from exc

    result = build_handoff(root, policy_path, output)
    atomic_write_json(report_path, result)
    _atomic_bytes(
        sidecar_path,
        f"{result['sha256']}  {output.name}\n".encode("utf-8"),
    )
    for relative in settings["external_copies"]:
        source = resolve_project_path(root, relative)
        _atomic_bytes(output_root / source.name, source.read_bytes())
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2) + "\n", nl=False)


if __name__ == "__main__":
    app()
