"""Build the complete Jetson development handoff from a clean main commit."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from cosmetic.common.paths import PROJECT_ROOT
try:
    from scripts.verify_full_handoff import (
        extract_supplement,
        safe_root_name,
        sha256_file,
        verify_git_bundle,
        verify_project,
        verify_transfer,
    )
except ModuleNotFoundError:  # Direct ``python scripts/build_...py`` invocation.
    from verify_full_handoff import (  # type: ignore[no-redef]
        extract_supplement,
        safe_root_name,
        sha256_file,
        verify_git_bundle,
        verify_project,
        verify_transfer,
    )

POLICY_VERSION = "full-project-handoff-policy-1.0.0"
MANIFEST_VERSION = "full-project-handoff-manifest-v1"
FIXED_TAR_MTIME = 0

app = typer.Typer(add_completion=False, help="Build the full Jetson project handoff.")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def _git_bytes(root: Path, revision_path: str) -> bytes:
    return subprocess.run(
        ["git", "show", revision_path],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout


def _read_policy(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("full handoff policy must be a mapping")
    if value.get("contract_version") != POLICY_VERSION:
        raise ValueError("unsupported full handoff policy")
    return value


def _validate_policy_names(policy: dict[str, Any]) -> None:
    names = [
        safe_root_name(policy[key])
        for key in ("git_bundle", "supplement_archive", "manifest", "sha256_sidecar")
    ]
    external = policy.get("external_copies")
    if not isinstance(external, dict):
        raise ValueError("external_copies must be a mapping")
    names.extend(safe_root_name(name) for name in external.values())
    if len(names) != len(set(names)):
        raise ValueError("full handoff root filenames must be distinct")


def _validate_frozen_artifacts(root: Path, facts: dict[str, dict[str, Any]]) -> str:
    manifest_path = root / "data" / "processed" / "g7_runtime_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("stage") != "G7"
        or manifest.get("status") != "DONE"
        or manifest.get("producer_dirty") is not False
        or manifest.get("handoff_ready") is not True
    ):
        raise ValueError("full handoff requires a clean completed G7 manifest")
    recorded = manifest.get("input_sha256")
    if not isinstance(recorded, dict):
        raise ValueError("G7 artifact lineage is missing")
    expected = {
        "runtime_assets/skin_project/photo_producer.py": "artifact_producer",
        "runtime_assets/skin_project/skin_fullface_preprocess.py": "artifact_preprocess",
        "runtime_assets/skin_project/acne_lds_fold0_fp16.engine": "artifact_acne",
        "outputs/tensorrt/engines/skin_type_resnet50_sm87_trt103_fp16.engine": "artifact_dry_oily",
    }
    for relative, key in expected.items():
        if relative not in facts or facts[relative]["sha256"] != recorded.get(key):
            raise ValueError(f"supplement differs from frozen G7 artifact: {relative}")
    return sha256_file(manifest_path)


def _validate_snapshot_reports(
    root: Path, facts: dict[str, dict[str, Any]], supplement_relatives: list[str]
) -> int:
    """Reject obvious machine identifiers and unstable report kinds.

    These ignored reports are contextual audit snapshots, not G7-approved
    runtime inputs.  Their hashes are recorded as packaging-time provenance in
    FULL_MANIFEST rather than being described as frozen upstream lineage.
    """

    reports = [name for name in supplement_relatives if name.startswith("outputs/reports/")]
    if any(name.lower().endswith(".xml") for name in reports):
        raise ValueError("pytest/JUnit XML is not allowed in the full handoff supplement")
    forbidden = (b"hostname=", b"DESKTOP-", b"/home/", b"C:\\Users\\")
    for relative in reports:
        path = _project_file(root, relative)
        if path.suffix.lower() in {".json", ".csv", ".mjs", ".txt"}:
            payload = path.read_bytes()
            if any(marker in payload for marker in forbidden):
                raise ValueError(f"audit report contains a machine identifier: {relative}")
        if facts[relative]["sha256"] != sha256_file(path):
            raise ValueError(f"audit report changed during validation: {relative}")
    return len(reports)


def _audit_history_paths(root: Path, branch: str) -> int:
    output = _git(root, "log", "--format=", "--name-only", branch)
    paths = {line.strip() for line in output.splitlines() if line.strip()}
    forbidden: list[str] = []
    for path in sorted(paths):
        lowered = path.lower()
        name = Path(path).name.lower()
        if name.startswith(".env") and name != ".env.example":
            forbidden.append(path)
        elif lowered.startswith("data/raw/") or lowered.endswith(".har"):
            forbidden.append(path)
        elif "reviews.jsonl" in lowered or "raw_photo" in lowered or "raw_survey" in lowered:
            forbidden.append(path)
    if forbidden:
        raise ValueError(f"Git history contains forbidden handoff paths: {forbidden[:3]}")
    return len(paths)


def _project_file(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"handoff path escapes project root: {relative}") from exc
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(path)
    return path


def _facts(root: Path, relatives: list[str]) -> dict[str, dict[str, Any]]:
    return {
        relative: {
            "size_bytes": _project_file(root, relative).stat().st_size,
            "sha256": sha256_file(_project_file(root, relative)),
        }
        for relative in sorted(relatives)
    }


def _tar_info(relative: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(relative)
    info.size = size
    info.mtime = FIXED_TAR_MTIME
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


def write_supplement(path: Path, root: Path, relatives: list[str]) -> None:
    """Write a deterministic PAX tar with exact allowlisted regular files."""

    with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as archive:
        for relative in sorted(relatives):
            source = _project_file(root, relative)
            with source.open("rb") as handle:
                archive.addfile(_tar_info(relative, source.stat().st_size), handle)


def verify_supplement(
    path: Path, expected: dict[str, dict[str, Any]]
) -> dict[str, int]:
    with tarfile.open(path, "r:") as archive:
        members = archive.getmembers()
        if any(not member.isfile() for member in members):
            raise ValueError("supplement contains a non-regular member")
        names = [member.name for member in members]
        if len(names) != len(set(names)) or set(names) != set(expected):
            raise ValueError("supplement members differ from the policy")
        for member in members:
            fact = expected[member.name]
            if member.size != fact["size_bytes"]:
                raise ValueError(f"supplement size mismatch: {member.name}")
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"cannot read supplement member: {member.name}")
            digest = hashlib.sha256()
            size = 0
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
            if size != fact["size_bytes"] or digest.hexdigest() != fact["sha256"]:
                raise ValueError(f"supplement SHA mismatch: {member.name}")
    return {"verified_files": len(expected), "errors": 0}


def _file_fact(path: Path) -> dict[str, Any]:
    return {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    _write_bytes(
        path,
        (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )


def _copy_committed_external(
    root: Path, temporary: Path, external_copies: dict[str, str], commit: str
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    facts: dict[str, dict[str, Any]] = {}
    sources: dict[str, str] = {}
    for source_relative, output_name in sorted(external_copies.items()):
        if "/" in output_name or "\\" in output_name:
            raise ValueError("external copy names must stay at the transfer root")
        payload = _git_bytes(root, f"{commit}:{source_relative}")
        destination = temporary / output_name
        _write_bytes(destination, payload)
        facts[output_name] = _file_fact(destination)
        sources[output_name] = source_relative
    return facts, sources


def _create_git_bundle(root: Path, path: Path, branch: str) -> None:
    subprocess.run(
        ["git", "bundle", "create", str(path.resolve()), branch],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def _write_checksums(root: Path, names: set[str], output_name: str) -> None:
    lines = [f"{sha256_file(root / name)}  {name}" for name in sorted(names)]
    _write_bytes(root / output_name, ("\n".join(lines) + "\n").encode("utf-8"))


def build_full_handoff(root: Path, policy_path: Path) -> dict[str, Any]:
    project = root.resolve()
    canonical = (project / "config" / "full_project_handoff.yaml").resolve()
    if policy_path.resolve() != canonical:
        raise ValueError("final full handoff must use the canonical policy")
    policy = _read_policy(policy_path)
    _validate_policy_names(policy)
    if _git(project, "status", "--porcelain"):
        raise ValueError("refusing to build a full handoff from a dirty worktree")
    branch = policy["source_branch"]
    if _git(project, "branch", "--show-current") != branch:
        raise ValueError(f"full handoff must be built from branch {branch}")

    output = (project / policy["output_dir"]).resolve()
    output_parent = (project / "outputs").resolve()
    try:
        output.relative_to(output_parent)
    except ValueError as exc:
        raise ValueError("full handoff output must stay below outputs/") from exc
    if output.exists():
        raise FileExistsError(f"full handoff output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    commit = _git(project, "rev-parse", "HEAD")
    commit_time = _git(project, "show", "-s", "--format=%cI", "HEAD")
    tracked_files = len(_git(project, "ls-files").splitlines())
    commit_count = int(_git(project, "rev-list", "--count", branch))
    audited_history_paths = _audit_history_paths(project, branch)
    supplement_relatives = list(policy["supplement_files"])
    supplement_facts = _facts(project, supplement_relatives)
    g7_manifest_sha256 = _validate_frozen_artifacts(project, supplement_facts)
    snapshot_reports = _validate_snapshot_reports(
        project, supplement_facts, supplement_relatives
    )

    temporary = Path(tempfile.mkdtemp(prefix=".full-project-handoff-", dir=output.parent))
    published = False
    try:
        bundle_path = temporary / policy["git_bundle"]
        _create_git_bundle(project, bundle_path, branch)
        bundle_heads = verify_git_bundle(bundle_path, branch, commit)

        supplement_path = temporary / policy["supplement_archive"]
        comparison_path = temporary / f".{policy['supplement_archive']}.comparison"
        write_supplement(supplement_path, project, supplement_relatives)
        write_supplement(comparison_path, project, supplement_relatives)
        if (
            supplement_path.stat().st_size != comparison_path.stat().st_size
            or sha256_file(supplement_path) != sha256_file(comparison_path)
        ):
            raise ValueError("two supplement builds were not byte-deterministic")
        comparison_path.unlink()
        supplement_verification = verify_supplement(supplement_path, supplement_facts)

        external_facts, external_sources = _copy_committed_external(
            project, temporary, policy["external_copies"], commit
        )
        manifest = {
            "contract_version": MANIFEST_VERSION,
            "created_at": commit_time,
            "source": {
                "branch": branch,
                "commit": commit,
                "commit_count": commit_count,
                "tracked_files": tracked_files,
                "dirty": False,
                "remote_required": False,
                "audited_history_paths": audited_history_paths,
            },
            "layout": {
                "git_bundle": policy["git_bundle"],
                "supplement_archive": policy["supplement_archive"],
                "manifest": policy["manifest"],
                "sha256_sidecar": policy["sha256_sidecar"],
            },
            "git_bundle": {
                "filename": policy["git_bundle"],
                **_file_fact(bundle_path),
                "heads": bundle_heads,
                "complete_history": True,
            },
            "supplement_archive": {
                "filename": policy["supplement_archive"],
                **_file_fact(supplement_path),
                "format": "pax-tar",
                "file_count": len(supplement_facts),
                "files": supplement_facts,
                "scopes": list(policy["supplement_scopes"]),
                "deterministic_builds": 2,
                "runtime_artifact_lineage": "frozen-g7-manifest",
                "audit_report_lineage": "snapshot-at-packaging",
                "audit_report_files": snapshot_reports,
            },
            "external_files": external_facts,
            "external_sources": external_sources,
            "excluded_categories": list(policy["excluded_categories"]),
            "g7_manifest_sha256": g7_manifest_sha256,
        }
        manifest_path = temporary / policy["manifest"]
        _write_json(manifest_path, manifest)
        hashed_names = {
            policy["git_bundle"],
            policy["supplement_archive"],
            policy["manifest"],
            *external_facts.keys(),
        }
        _write_checksums(temporary, hashed_names, policy["sha256_sidecar"])

        transfer_verification = verify_transfer(temporary)
        with tempfile.TemporaryDirectory(prefix="cosmetic-full-clone-") as clone_name:
            clone = Path(clone_name) / "crawling_cosmetic"
            subprocess.run(
                ["git", "clone", "-b", branch, str(bundle_path.resolve()), str(clone)],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            extracted = extract_supplement(temporary, clone)
            project_verification = verify_project(temporary, clone)

        if _git(project, "rev-parse", "HEAD") != commit:
            raise ValueError("repository HEAD changed during full handoff build")
        if _git(project, "status", "--porcelain"):
            raise ValueError("worktree changed during full handoff build")
        if _facts(project, supplement_relatives) != supplement_facts:
            raise ValueError("supplement inputs changed during full handoff build")
        os.replace(temporary, output)
        published = True
    finally:
        if not published:
            shutil.rmtree(temporary, ignore_errors=True)

    final_verification = verify_transfer(output)
    return {
        "contract_version": "full-project-handoff-report-v1",
        "output_dir": str(output),
        "source_commit": commit,
        "source_branch": branch,
        "source_dirty": False,
        "commit_count": commit_count,
        "tracked_files": tracked_files,
        "transfer_files": final_verification["transfer_files"],
        "git_bundle_size_bytes": (output / policy["git_bundle"]).stat().st_size,
        "git_bundle_sha256": sha256_file(output / policy["git_bundle"]),
        "supplement_size_bytes": (output / policy["supplement_archive"]).stat().st_size,
        "supplement_sha256": sha256_file(output / policy["supplement_archive"]),
        "supplement_files": extracted,
        "supplement_missing": project_verification["missing"],
        "supplement_sha_mismatches": project_verification["sha_mismatches"],
        "deterministic_supplement_builds": 2,
        "archive_errors": supplement_verification["errors"],
        "clone_extract_smoke": "pass",
        "runtime_install": "not_run_on_windows",
        "checksum_errors": 0,
        "sample_paths": [
            "runtime_assets/skin_project/acne_lds_fold0_fp16.engine",
            "outputs/tensorrt/engines/skin_type_resnet50_sm87_trt103_fp16.engine",
            "outputs/reports/g25_agent_review_001_075.csv",
        ],
        "transfer_verification": transfer_verification,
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
    policy_path = (policy or root / "config" / "full_project_handoff.yaml").resolve()
    result = build_full_handoff(root, policy_path)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2) + "\n", nl=False)


if __name__ == "__main__":
    app()
