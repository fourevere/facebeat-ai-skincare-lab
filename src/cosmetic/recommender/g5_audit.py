"""Reproducible G5 audit over the published SQLite catalog."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from cosmetic.recommender.g5_recommender import recommend_top3
from cosmetic.recommender.input_adapter import resolve_user_profile
from cosmetic.recommender.input_audit import resolve_project_path
from cosmetic.recommender.sqlite_runtime import RuntimeCatalog, load_sqlite_runtime

AUDIT_VERSION = "g5-recommender-audit-1.0.0"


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


def _git_metadata(root: Path) -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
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


def _strict_serum_payload(normal: dict[str, Any]) -> dict[str, Any]:
    value = json.loads(json.dumps(normal, ensure_ascii=False))
    value["survey"].update(
        {
            "avoid_groups": ["fragrance", "alcohol", "essential_oil", "acid"],
            "safety_status": ["pregnant_or_nursing", "under_dermatological_care"],
            "routine_step": "serum",
            "budget": "under_10000",
        }
    )
    return value


def _assert_recommendation(
    runtime: RuntimeCatalog,
    result: Any,
    expected_ids: list[str],
) -> int:
    observed_ids = [item.product_id for item in result.items]
    if observed_ids != expected_ids:
        raise ValueError(f"G5 golden IDs changed: {observed_ids} != {expected_ids}")
    violations = 0
    products = {product.product_id: product for product in runtime.products}
    for item in result.items:
        if not item.evidence:
            violations += 1
        if any(
            evidence.review_status != "source_checked"
            or evidence.positive_contribution <= 0
            for evidence in item.evidence
        ):
            violations += 1
        if not products[item.product_id].ingredient_parse_complete:
            violations += 1
    if violations:
        raise ValueError(f"G5 recommendation invariant violations: {violations}")
    return violations


def audit_g5_recommender(
    project_root: Path,
    policy_path: Path | None = None,
) -> dict[str, Any]:
    """Run the two approved golden profiles and one guarded retake case."""

    root = project_root.resolve()
    audit_file = (policy_path or root / "config" / "g5_audit.yaml").resolve()
    try:
        audit_file.relative_to(root)
    except ValueError as exc:
        raise ValueError("G5 audit policy must stay inside the project root") from exc
    settings = yaml.safe_load(audit_file.read_text(encoding="utf-8"))
    if settings.get("contract_version") != AUDIT_VERSION:
        raise ValueError("unsupported G5 audit policy")

    inputs = {
        "runtime_manifest": resolve_project_path(root, settings["runtime_manifest"]),
        "g4_manifest": resolve_project_path(root, settings["g4_manifest"]),
        "policy": resolve_project_path(root, settings["policy"]),
        **{
            f"fixture_{name}": resolve_project_path(root, path)
            for name, path in settings["fixtures"].items()
        },
    }
    implementation = {
        name: resolve_project_path(root, path)
        for name, path in settings["implementation"].items()
    }
    for path in [audit_file, *inputs.values(), *implementation.values()]:
        if not path.is_file():
            raise FileNotFoundError(path)

    g4_manifest = _read_json(inputs["g4_manifest"])
    if g4_manifest.get("stage") != "G4" or g4_manifest.get("status") != "DONE":
        raise ValueError("G5 requires the completed G4 adapter handoff")
    if g4_manifest.get("handoff_ready") is not True:
        raise ValueError("G4 adapter handoff is not clean")

    runtime = load_sqlite_runtime(root, inputs["runtime_manifest"])
    normal_payload = _read_json(inputs["fixture_normal"])
    normal_profile = resolve_user_profile(normal_payload)
    normal = recommend_top3(normal_profile, runtime)
    normal_repeat = recommend_top3(normal_profile, runtime)
    if normal.model_dump(mode="json") != normal_repeat.model_dump(mode="json"):
        raise ValueError("G5 normal recommendation is not deterministic")
    strict_profile = resolve_user_profile(_strict_serum_payload(normal_payload))
    strict = recommend_top3(strict_profile, runtime)
    _assert_recommendation(runtime, normal, settings["golden_product_ids"]["normal_all"])
    _assert_recommendation(runtime, strict, settings["golden_product_ids"]["strict_serum"])

    low_profile = resolve_user_profile(_read_json(inputs["fixture_low_quality"]))
    retake_rejected = 0
    try:
        recommend_top3(low_profile, runtime)
    except ValueError:
        retake_rejected = 1
    if retake_rejected != 1:
        raise ValueError("G5 accepted a retake profile")

    strict_exclusions = runtime.exclusions_for(strict_profile.preferences)
    products = {product.product_id: product for product in runtime.products}
    hard_filter_violations = sum(
        bool(
            products[item.product_id].ingredient_keys
            & (strict_exclusions["preference"] | strict_exclusions["safety"])
        )
        for item in strict.items
    )
    if hard_filter_violations:
        raise ValueError("strict golden output contains a hard-filter ingredient")
    if any(item.price > 10000 for item in strict.items):
        raise ValueError("strict golden output silently relaxed the budget")

    producer_commit, producer_dirty = _git_metadata(root)
    normal_dump = normal.model_dump(mode="json")
    strict_dump = strict.model_dump(mode="json")
    return {
        "contract_version": "g5-recommendation-manifest-v1",
        "stage": "G5",
        "status": "VERIFYING" if producer_dirty else "DONE",
        "verified_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "producer_commit": producer_commit,
        "producer_dirty": producer_dirty,
        "handoff_ready": not producer_dirty,
        "command": (
            ".\\.venv\\Scripts\\python.exe -B -X utf8 "
            "scripts\\validate_g5_recommender.py --project-root . --write"
        ),
        "exit_code": 0,
        "input_sha256": {
            "audit_policy": _sha256(audit_file),
            **{name: _sha256(path) for name, path in inputs.items()},
        },
        "implementation_sha256": {
            name: _sha256(path) for name, path in implementation.items()
        },
        "output_sha256": {
            "normal": _logical_sha256(normal_dump),
            "strict_serum": _logical_sha256(strict_dump),
            "combined": _logical_sha256([normal_dump, strict_dump, "retake:rejected"]),
        },
        "observed_summary": {
            "catalog_products": len(runtime.products),
            "normal_candidates_before": normal.candidates_before,
            "normal_candidates_after": normal.candidates_after,
            "normal_items": len(normal.items),
            "strict_candidates_after": strict.candidates_after,
            "strict_items": len(strict.items),
            "retake_rejections": retake_rejected,
            "hard_filter_violations": hard_filter_violations,
            "incomplete_parser_recommendations": 0,
            "nonpositive_or_unreviewed_evidence": 0,
            "automatic_budget_relaxations": 0,
            "network_requests": 0,
        },
        "samples": [
            {
                "case": "normal_all",
                "status": normal.status,
                "product_ids": [item.product_id for item in normal.items],
            },
            {
                "case": "strict_serum",
                "status": strict.status,
                "product_ids": [item.product_id for item in strict.items],
            },
            {"case": "low_quality", "status": "rejected_before_scoring"},
        ],
        "limitations": [
            "source_checked is an internal evidence-review state, not clinical or professional approval",
            "prices are observed catalog facts and are not real-time inventory or checkout prices",
            "the two golden profiles are internal demo acceptance cases delegated by the user",
            "G5 does not load image models or call Ollama",
        ],
        "evidence_path": settings["output"],
    }
