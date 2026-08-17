"""Build a deterministic, minimal G7 Jetson deployment ZIP."""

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

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.common.io import atomic_write_json
from cosmetic.recommender.input_audit import resolve_project_path
from cosmetic.runtime.jetson_backend import artifact_paths, load_jetson_runtime_policy

POLICY_VERSION = "jetson-bundle-policy-1.0.0"
FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)

app = typer.Typer(add_completion=False, help="Build the minimal G7 Jetson bundle.")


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


def _included_files(root: Path, settings: dict[str, Any]) -> tuple[Path, ...]:
    values: set[Path] = set()
    for relative in settings["files"]:
        values.add(resolve_project_path(root, relative))
    for relative in settings["directories"]:
        directory = resolve_project_path(root, relative)
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in directory.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                values.add(path.resolve())
    for path in values:
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError("bundle input must stay inside project root") from exc
    return tuple(sorted(values, key=lambda path: path.relative_to(root).as_posix()))


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _validate_g7_handoff(root: Path) -> dict[str, Any]:
    """Reject a bundle when tracked code or ignored model files changed after G7."""

    manifest_path = root / "data" / "processed" / "g7_runtime_manifest.json"
    manifest = _read_json(manifest_path)
    if (
        manifest.get("stage") != "G7"
        or manifest.get("status") != "DONE"
        or manifest.get("producer_dirty") is not False
        or manifest.get("handoff_ready") is not True
    ):
        raise ValueError("Jetson bundle requires a clean completed G7 handoff")
    current_commit = _git(root, "rev-parse", "HEAD")
    manifest_commit = _git(
        root,
        "log",
        "-1",
        "--format=%H",
        "--",
        manifest_path.relative_to(root).as_posix(),
    )
    if manifest_commit != current_commit:
        raise ValueError("G7 manifest must be committed at the current HEAD")

    audit_policy_path = root / "config" / "g7_audit.yaml"
    audit_policy = yaml.safe_load(audit_policy_path.read_text(encoding="utf-8"))
    current_inputs = {
        "audit_policy": _sha256(audit_policy_path),
        **{
            name: _sha256(resolve_project_path(root, value))
            for name, value in audit_policy["inputs"].items()
        },
    }
    runtime_policy = load_jetson_runtime_policy(
        resolve_project_path(root, audit_policy["inputs"]["runtime_policy"])
    )
    current_inputs.update(
        {
            f"artifact_{name}": _sha256(path)
            for name, path in artifact_paths(runtime_policy, project_root=root).items()
        }
    )
    current_implementation = {
        name: _sha256(resolve_project_path(root, value))
        for name, value in audit_policy["implementation"].items()
    }
    if manifest.get("input_sha256") != current_inputs:
        raise ValueError("G7 input or ignored model artifact changed after audit")
    if manifest.get("implementation_sha256") != current_implementation:
        raise ValueError("G7 implementation changed after audit")
    return manifest


def _write_bytes(archive: zipfile.ZipFile, name: str, payload: bytes, mode: int) -> None:
    info = zipfile.ZipInfo(name, FIXED_ZIP_TIME)
    info.compress_type = zipfile.ZIP_STORED
    info.external_attr = (mode & 0xFFFF) << 16
    archive.writestr(info, payload)


def _verify_archive(path: Path) -> dict[str, int]:
    """Read the completed ZIP back and verify every manifest entry."""

    with zipfile.ZipFile(path, "r") as archive:
        if archive.testzip() is not None:
            raise ValueError("Jetson bundle contains a corrupt ZIP member")
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Jetson bundle contains duplicate paths")
        manifest = json.loads(archive.read("BUNDLE_MANIFEST.json"))
        declared = manifest["files"]
        expected_names = set(declared) | {"BUNDLE_MANIFEST.json"}
        if set(names) != expected_names:
            raise ValueError("Jetson bundle entries differ from its manifest")
        for name, facts in declared.items():
            payload = archive.read(name)
            if len(payload) != facts["size_bytes"]:
                raise ValueError(f"Jetson bundle size mismatch: {name}")
            if hashlib.sha256(payload).hexdigest() != facts["sha256"]:
                raise ValueError(f"Jetson bundle SHA mismatch: {name}")
        if manifest["file_count"] != len(declared):
            raise ValueError("Jetson bundle manifest file count is inconsistent")
    return {"verified_entries": len(declared), "archive_errors": 0}


def build_bundle(root: Path, policy_path: Path, output: Path, allow_dirty: bool) -> dict[str, Any]:
    settings = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    if settings.get("contract_version") != POLICY_VERSION:
        raise ValueError("unsupported Jetson bundle policy")
    dirty = bool(_git(root, "status", "--porcelain"))
    if dirty and not allow_dirty:
        raise ValueError("refusing to build a final Jetson bundle from a dirty worktree")
    g7_manifest = _validate_g7_handoff(root)
    canonical_policy = (root / "config" / "jetson_bundle.yaml").resolve()
    if policy_path.resolve() != canonical_policy:
        raise ValueError("final bundle must use the canonical audited policy path")
    if _sha256(policy_path) != g7_manifest["input_sha256"]["bundle_policy"]:
        raise ValueError("bundle policy differs from the completed G7 audit")
    producer_commit = str(g7_manifest["producer_commit"])
    changed_since_audit = _git(
        root,
        "diff",
        "--name-only",
        producer_commit,
        "HEAD",
        "--",
    ).splitlines()
    allowed_closeout_files = {
        "data/processed/g7_runtime_manifest.json",
        "README.md",
        "docs/13_model_interface.md",
        "docs/14_work_split.md",
        "docs/18_mvp_execution_plan.md",
        "docs/19_g7_jetson_runtime.md",
    }
    unexpected_changes = sorted(set(changed_since_audit) - allowed_closeout_files)
    if unexpected_changes:
        raise ValueError(
            "runtime or bundle inputs changed after the G7 audit: "
            + ", ".join(unexpected_changes)
        )
    files = _included_files(root, settings)
    commit = _git(root, "rev-parse", "HEAD")
    commit_time = _git(root, "show", "-s", "--format=%cI", "HEAD")
    file_facts = {
        path.relative_to(root).as_posix(): {
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in files
    }
    manifest = {
        "contract_version": "jetson-bundle-manifest-v1",
        "source_commit": commit,
        "source_dirty": dirty,
        "source_commit_time": commit_time,
        "file_count": len(files),
        "files": file_facts,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"bundle output already exists: {output}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    os.close(descriptor)
    Path(temporary_name).unlink()
    try:
        with zipfile.ZipFile(temporary_name, "w", allowZip64=True) as archive:
            for path in files:
                relative = path.relative_to(root).as_posix()
                mode = 0o755 if path.suffix == ".sh" else 0o644
                info = zipfile.ZipInfo(relative, FIXED_ZIP_TIME)
                info.compress_type = zipfile.ZIP_STORED
                info.external_attr = (mode & 0xFFFF) << 16
                digest = hashlib.sha256()
                copied_size = 0
                with path.open("rb") as source, archive.open(info, "w") as target:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        target.write(chunk)
                        digest.update(chunk)
                        copied_size += len(chunk)
                expected = file_facts[relative]
                if copied_size != expected["size_bytes"] or digest.hexdigest() != expected["sha256"]:
                    raise ValueError(f"bundle input changed while being copied: {relative}")
            _write_bytes(
                archive,
                "BUNDLE_MANIFEST.json",
                (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
                0o644,
            )
        archive_verification = _verify_archive(Path(temporary_name))

        # Recheck HEAD, tracked dirtiness, ignored artifacts, and every included
        # byte after the archive snapshot but before the atomic publication.
        if _git(root, "rev-parse", "HEAD") != commit:
            raise ValueError("repository HEAD changed while building the bundle")
        if not allow_dirty and _git(root, "status", "--porcelain"):
            raise ValueError("worktree changed while building the bundle")
        _validate_g7_handoff(root)
        current_files = _included_files(root, settings)
        current_facts = {
            path.relative_to(root).as_posix(): {
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in current_files
        }
        if current_facts != file_facts:
            raise ValueError("bundle inputs changed while building the archive")
        Path(temporary_name).replace(output)
    finally:
        Path(temporary_name).unlink(missing_ok=True)
    return {
        "contract_version": "jetson-bundle-report-v1",
        "output": str(output),
        "source_commit": commit,
        "source_dirty": dirty,
        "g7_manifest_sha256": _sha256(
            root / "data" / "processed" / "g7_runtime_manifest.json"
        ),
        "g7_producer_commit": g7_manifest["producer_commit"],
        "file_count": len(files) + 1,
        "size_bytes": output.stat().st_size,
        "sha256": _sha256(output),
        **archive_verification,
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
    output: Annotated[
        Path | None,
        typer.Option("--output", file_okay=True, dir_okay=False, resolve_path=False),
    ] = None,
    allow_dirty: Annotated[bool, typer.Option("--allow-dirty")] = False,
) -> None:
    root = project_root.resolve()
    policy_path = (policy or root / "config" / "jetson_bundle.yaml").resolve()
    settings = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    destination = (output or resolve_project_path(root, settings["output"])).resolve()
    try:
        destination.relative_to((root / "outputs").resolve())
    except ValueError as exc:
        raise ValueError("Jetson bundle output must stay inside outputs") from exc
    result = build_bundle(root, policy_path, destination, allow_dirty)
    if output is None:
        report = resolve_project_path(root, settings["report"])
        try:
            report.relative_to((root / "outputs").resolve())
        except ValueError as exc:
            raise ValueError("Jetson bundle report must stay in outputs") from exc
        atomic_write_json(report, result)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2) + "\n", nl=False)


if __name__ == "__main__":
    app()
