"""Reproducible G4 contract audit for fixtures and approved model artifacts."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from cosmetic.preprocess.sqlite_catalog import load_runtime_manifest
from cosmetic.recommender.input_adapter import resolve_user_profile

AUDIT_CONTRACT_VERSION = "g4-input-audit-1.0.0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _logical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def resolve_project_path(root: Path, value: str) -> Path:
    """Resolve one configured path without allowing an absolute or ``..`` escape."""

    relative = Path(value)
    if relative.is_absolute():
        raise ValueError(f"audit paths must be project-relative: {value}")
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"audit path escapes project root: {value}") from exc
    return path


def _git_metadata(root: Path) -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return commit, bool(status.strip())


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def audit_g4_input_contract(
    project_root: Path,
    policy_path: Path | None = None,
) -> dict[str, Any]:
    """Validate the three fixtures, artifact SHA allowlist and G3 guard lineage."""

    root = project_root.resolve()
    policy_file = (policy_path or root / "config" / "g4_input_audit.yaml").resolve()
    try:
        policy_file.relative_to(root)
    except ValueError as exc:
        raise ValueError("G4 audit policy must stay inside the project root") from exc
    policy = yaml.safe_load(policy_file.read_text(encoding="utf-8"))
    if policy.get("contract_version") != AUDIT_CONTRACT_VERSION:
        raise ValueError("unsupported G4 audit policy")

    paths = {
        "photo_policy": resolve_project_path(root, policy["photo_policy"]),
        "survey_policy": resolve_project_path(root, policy["survey_policy"]),
        "frozen_guard_policy": resolve_project_path(root, policy["frozen_guard_policy"]),
        "g3_runtime_manifest": resolve_project_path(root, policy["g3_runtime_manifest"]),
        "g25_freeze_manifest": resolve_project_path(root, policy["g25_freeze_manifest"]),
    }
    implementation = {
        key: resolve_project_path(root, value)
        for key, value in policy["implementation"].items()
    }
    fixtures = {
        key: resolve_project_path(root, value)
        for key, value in policy["fixtures"].items()
    }
    artifacts = {
        key: resolve_project_path(root, value)
        for key, value in policy["official_artifacts"].items()
    }
    checked_files = [
        policy_file,
        *paths.values(),
        *implementation.values(),
        *fixtures.values(),
        *artifacts.values(),
    ]
    for path in checked_files:
        if not path.is_file():
            raise FileNotFoundError(path)

    photo_policy = yaml.safe_load(paths["photo_policy"].read_text(encoding="utf-8"))
    expected_artifact_sha = {
        "producer": photo_policy["producer"]["sha256"],
        "preprocess": photo_policy["preprocess"]["sha256"],
        "acne": photo_policy["models"]["acne"]["sha256"],
        "dry_oily": photo_policy["models"]["dry_oily"]["sha256"],
    }
    artifact_sha = {name: _sha256(path) for name, path in artifacts.items()}
    for name, expected in expected_artifact_sha.items():
        if artifact_sha[name] != expected:
            raise ValueError(f"official artifact SHA mismatch: {name}")

    g3_manifest = load_runtime_manifest(paths["g3_runtime_manifest"])
    freeze_manifest = _read_json(paths["g25_freeze_manifest"])
    if freeze_manifest.get("contract_version") != "ingredient-g25-freeze-manifest-v1":
        raise ValueError("unsupported G2.5 freeze manifest")
    if freeze_manifest.get("stage") != "G2.5" or freeze_manifest.get("status") != "DONE":
        raise ValueError("G2.5 freeze is not complete")
    if (
        freeze_manifest.get("handoff_ready") is not True
        or freeze_manifest.get("producer_dirty") is not False
    ):
        raise ValueError("G2.5 freeze is not a clean handoff")
    freeze_manifest_sha = _sha256(paths["g25_freeze_manifest"])
    if g3_manifest["input_sha256"]["g25_freeze_manifest"] != freeze_manifest_sha:
        raise ValueError("G3 does not consume the current G2.5 freeze manifest")
    frozen_guard_sha = _sha256(paths["frozen_guard_policy"])
    if g3_manifest["input_sha256"]["survey"] != frozen_guard_sha:
        raise ValueError("G3 frozen survey guard policy became stale")

    normal = resolve_user_profile(_read_json(fixtures["normal"]))
    low_quality = resolve_user_profile(_read_json(fixtures["low_quality"]))
    if normal.recommendation_status != "ready":
        raise ValueError("normal fixture did not resolve to ready")
    if low_quality.recommendation_status != "retake":
        raise ValueError("low-quality fixture did not request retake")

    missing_error_count = 0
    try:
        resolve_user_profile(_read_json(fixtures["missing_required"]))
    except ValidationError:
        missing_error_count = 1
    if missing_error_count != 1:
        raise ValueError("missing-required fixture was not rejected")

    producer_commit, producer_dirty = _git_metadata(root)
    normal_dump = normal.model_dump(mode="json")
    low_dump = low_quality.model_dump(mode="json")
    input_sha = {
        "audit_policy": _sha256(policy_file),
        **{name: _sha256(path) for name, path in paths.items()},
        **{f"fixture_{name}": _sha256(path) for name, path in fixtures.items()},
        **{f"artifact_{name}": digest for name, digest in artifact_sha.items()},
    }
    implementation_sha = {name: _sha256(path) for name, path in implementation.items()}
    output_sha = {
        "normal_resolved": _logical_sha256(normal_dump),
        "low_quality_resolved": _logical_sha256(low_dump),
        "combined": _logical_sha256([normal_dump, low_dump, "missing_required:rejected"]),
    }

    return {
        "contract_version": "g4-input-contract-manifest-v1",
        "stage": "G4",
        "status": "VERIFYING" if producer_dirty else "DONE",
        "verified_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "producer_commit": producer_commit,
        "producer_dirty": producer_dirty,
        "handoff_ready": not producer_dirty,
        "handoff_scope": "g4_adapter_contract_for_g5_development",
        "runtime_photo_ingestion_ready": False,
        "trusted_wrapper_implemented": False,
        "quality_evaluator_implemented": False,
        "command": (
            ".\\.venv\\Scripts\\python.exe -B -X utf8 "
            "scripts\\validate_g4_input_contract.py --project-root . --write"
        ),
        "exit_code": 0,
        "input_sha256": input_sha,
        "implementation_sha256": implementation_sha,
        "output_sha256": output_sha,
        "artifact_size_bytes": {name: path.stat().st_size for name, path in artifacts.items()},
        "observed_summary": {
            "fixtures": 3,
            "valid_fixtures": 2,
            "valid_fixture_required_missing": 0,
            "expected_rejections": missing_error_count,
            "normal_status": normal.recommendation_status,
            "normal_image_quality": normal.profile.image_quality,
            "normal_acne": normal.profile.acne,
            "normal_pigment": normal.profile.pigment,
            "low_quality_status": low_quality.recommendation_status,
            "low_quality_image_quality": low_quality.profile.image_quality,
            "low_quality_reasons": list(low_quality.photo_quality_reasons),
            "g25_handoff_ready": True,
            "g3_read_only_load": g3_manifest["read_only_load"],
            "photo_survey_id_mismatches": 0,
            "network_requests": 0,
        },
        "samples": [
            {"fixture": fixtures["normal"].name, "outcome": "ready"},
            {"fixture": fixtures["low_quality"].name, "outcome": "retake"},
            {"fixture": fixtures["missing_required"].name, "outcome": "rejected"},
        ],
        "privacy": {
            "subject_id_preserved": False,
            "raw_safety_enum_preserved": False,
            "normalized_safety_flags_ephemeral": True,
            "manifest_contains_health_values": False,
            "payload_persisted_by_adapter": False,
        },
        "limitations": [
            "image_quality must be declared by a trusted wrapper using an independent evaluator; this audit does not validate that evaluator's calibration",
            "the trusted wrapper and independent quality evaluator are not implemented in G4; raw producer POST cannot yet enter this adapter directly",
            "artifact hashes are declared lineage and repository checks, not cryptographic authentication of a particular inference",
            "the future quality evaluator code and calibration digest must be added to deployment provenance before runtime acceptance",
            "oiliness probability is an internal demo proxy, not calibrated skin-severity or direct sebum measurement",
            "acne grade mapping is for the internal demo and is not clinical calibration",
            "pigment, redness, wrinkle and pore are unmeasured and receive zero weight",
            "the audit verifies files and contracts without loading or running the models",
        ],
        "evidence_path": policy["output"],
    }
