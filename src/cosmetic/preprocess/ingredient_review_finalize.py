"""Validate all G2.5 decisions and build the frozen score-label view.

The machine queue, the evidence table, and the disposition ledger have
different jobs.  This module joins them only after every queue row has an
explicit decision.  Unsupported ingredients are omitted from the score view;
it never writes an all-zero label that would change ``sqrt(labeled)``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_identity import IngredientIdentity, file_sha256
from cosmetic.preprocess.ingredient_labels import (
    AXIS_KEYS,
    AxisScores,
    EvidenceLevel,
    EvidenceSource,
    IngredientLabel,
    IngredientRole,
    load_labels,
)
from cosmetic.preprocess.ingredient_parquet_catalog import (
    ImpactCounts,
    build_parquet_products,
    compare_impact,
    load_handoff_rows,
    load_impact_cases,
    run_impact_cases,
)
from cosmetic.preprocess.ingredient_review_queue import (
    IngredientPriorityAudit,
    IngredientReviewRow,
    ReviewPhase,
)
from cosmetic.recommender.catalog import load_recommender_config
from cosmetic.recommender.rules import apply_filters, recommend
from cosmetic.recommender.schema import SkinProfile, UserPreferences
from cosmetic.recommender.survey import avoid_group_ingredients, safety_ingredients


FINALIZE_CONTRACT_VERSION = "ingredient-review-finalize-policy-v1"
FREEZE_CONTRACT_VERSION = "ingredient-g25-freeze-manifest-v1"
FINAL_AUDIT_CONTRACT_VERSION = "ingredient-g25-final-audit-v1"

Disposition = Literal[
    "keep_score",
    "revise_score",
    "remove_score",
    "filter_only",
    "reviewed_no_score",
    "identity_blocked",
]

SCORE_DISPOSITIONS = frozenset({"keep_score", "revise_score"})
NO_SCORE_DISPOSITIONS = frozenset(
    {"remove_score", "filter_only", "reviewed_no_score", "identity_blocked"}
)
SCORE_EVIDENCE_LEVELS = frozenset({"clinical_ingredient", "clinical_formulation"})


class FinalizeInputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    products_parquet: str
    products_manifest: str
    source_labels: str
    machine_audit: str
    machine_queue: str
    machine_manifest: str
    identity_csv: str
    disposition_csv: str
    evidence_review_csv: str
    survey: str
    recommender: str
    fixtures: str


class FinalizeOutputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    frozen_labels: str
    final_audit: str
    freeze_manifest: str


class ApprovalPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    scope: Literal["internal_demo"]
    research_reviewer: str = Field(min_length=1)
    approval_author: Literal["user"]
    approval_basis: str = Field(min_length=1)
    reviewed_at: str = Field(min_length=1)
    source_checked_explanations_allowed: Literal[True]
    clinical_or_operational_approval: Literal[False]


class ScoreViewPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    retain_nonzero_evidence_sources: tuple[EvidenceSource, ...]
    exclude_evidence_sources: tuple[EvidenceSource, ...]
    require_nonzero_axes: Literal[True]
    confidence_by_evidence_level: dict[str, float]

    @model_validator(mode="after")
    def validate_score_view(self) -> "ScoreViewPolicy":
        if set(self.retain_nonzero_evidence_sources) & set(
            self.exclude_evidence_sources
        ):
            raise ValueError("retained and excluded evidence sources overlap")
        if set(self.confidence_by_evidence_level) != SCORE_EVIDENCE_LEVELS:
            raise ValueError("confidence map must cover the two score evidence levels")
        if any(not 0.0 <= value <= 1.0 for value in self.confidence_by_evidence_level.values()):
            raise ValueError("score confidence must be within 0..1")
        return self


class IngredientReviewFinalizePolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_version: Literal[FINALIZE_CONTRACT_VERSION]
    inputs: FinalizeInputs
    outputs: FinalizeOutputs
    approval: ApprovalPolicy
    score_view: ScoreViewPolicy


class DispositionRow(BaseModel):
    """One complete decision bound to one immutable machine row."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ingredient_key: str = Field(min_length=1)
    review_phase: ReviewPhase
    machine_row_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    disposition: Disposition
    canonical_key: str = ""
    role: IngredientRole | None = None
    oiliness: float | None = Field(default=None, ge=-1.0, le=1.0)
    redness: float | None = Field(default=None, ge=-1.0, le=1.0)
    acne: float | None = Field(default=None, ge=-1.0, le=1.0)
    sensitivity: float | None = Field(default=None, ge=-1.0, le=1.0)
    pore: float | None = Field(default=None, ge=-1.0, le=1.0)
    pigment: float | None = Field(default=None, ge=-1.0, le=1.0)
    aging: float | None = Field(default=None, ge=-1.0, le=1.0)
    evidence_level: EvidenceLevel
    evidence_urls: tuple[str, ...] = ()
    evidence_summary: str = Field(min_length=1)
    reviewer: str = Field(min_length=1)
    reviewed_at: str = Field(min_length=1)
    revision_id: str = Field(min_length=1)
    note: str = Field(min_length=1)

    @property
    def score_values(self) -> tuple[float | None, ...]:
        return tuple(getattr(self, axis) for axis in AXIS_KEYS)

    def axis_scores(self) -> AxisScores:
        if any(value is None for value in self.score_values):
            raise ValueError(f"score is incomplete: {self.ingredient_key}")
        return AxisScores(**{axis: getattr(self, axis) for axis in AXIS_KEYS})

    @model_validator(mode="after")
    def validate_decision_shape(self) -> "DispositionRow":
        if len(self.evidence_urls) != len(set(self.evidence_urls)):
            raise ValueError("evidence_urls contains duplicates")
        if any(not url.startswith("https://") for url in self.evidence_urls):
            raise ValueError("evidence URLs must use https")
        if self.disposition in SCORE_DISPOSITIONS:
            if any(value is None for value in self.score_values):
                raise ValueError("score decisions require all seven axes")
            if not any(value != 0.0 for value in self.score_values):
                raise ValueError("a score decision must have a nonzero axis")
            if self.evidence_level not in SCORE_EVIDENCE_LEVELS:
                raise ValueError("score decisions require human topical evidence")
            if not self.evidence_urls:
                raise ValueError("score decisions require primary-source URLs")
            if not self.canonical_key or self.role is None:
                raise ValueError("score decisions require canonical key and role")
        elif self.disposition in NO_SCORE_DISPOSITIONS:
            if any(value is not None for value in self.score_values):
                raise ValueError("no-score decisions must leave every axis blank")
        return self


class EvidenceReviewRow(BaseModel):
    """The Korean research table supplied alongside the compact ledger."""

    model_config = ConfigDict(frozen=True, extra="allow")

    queue_rank: int = Field(ge=1)
    ingredient_key: str = Field(min_length=1)
    review_phase: ReviewPhase
    disposition: Disposition
    proposed_scores_json: AxisScores | None
    canonical_key: str = ""
    role: IngredientRole | None = None
    evidence_level: EvidenceLevel
    study_population: str = Field(min_length=1)
    comparator: str = Field(min_length=1)
    concentration_formulation: str = Field(min_length=1)
    main_result_ko: str = Field(min_length=1)
    limitations_ko: str = Field(min_length=1)
    decision_reason_ko: str = Field(min_length=1)
    evidence_urls: tuple[str, ...] = ()
    search_trace: str = Field(min_length=1)
    reviewer: str = Field(min_length=1)
    reviewed_at: str = Field(min_length=1)
    approval_scope: Literal["internal_demo"]

    @model_validator(mode="after")
    def validate_research_trace(self) -> "EvidenceReviewRow":
        if any(not url.startswith("https://") for url in self.evidence_urls):
            raise ValueError("research evidence URLs must use https")
        if not self.evidence_urls and "https://" not in self.search_trace:
            raise ValueError("research row needs an evidence URL or URL search trace")
        if self.disposition in SCORE_DISPOSITIONS and self.proposed_scores_json is None:
            raise ValueError("score evidence row requires proposed scores")
        if self.disposition in SCORE_DISPOSITIONS and (
            not self.canonical_key or self.role is None
        ):
            raise ValueError("score evidence row requires canonical key and role")
        if self.disposition in NO_SCORE_DISPOSITIONS and self.proposed_scores_json is not None:
            raise ValueError("no-score evidence row must not contain proposed scores")
        return self


class FilterCheck(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["avoid", "safety"]
    name: str
    banned_products: int = Field(ge=1)
    survivor_violations: Literal[0] = 0
    recommendation_violations: Literal[0] = 0


class IngredientFinalAudit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_version: Literal[FINAL_AUDIT_CONTRACT_VERSION] = (
        FINAL_AUDIT_CONTRACT_VERSION
    )
    stage: Literal["G2.5"] = "G2.5"
    status: Literal["DONE"] = "DONE"
    approval_scope: Literal["internal_demo"]
    disposition_rows: Literal[225]
    disposition_counts: dict[str, int]
    phase_counts: dict[str, int]
    evidence_review_rows: Literal[225]
    evidence_required_field_missing: Literal[0]
    source_score_labels: int = Field(ge=0)
    frozen_score_labels: int = Field(ge=0)
    reviewed_score_labels: int = Field(ge=0)
    nonzero_domain_prior_before: Literal[196]
    nonzero_domain_prior_after: Literal[0]
    zero_axis_labels_after: Literal[0]
    products: Literal[1439]
    token_occurrences: int = Field(ge=1)
    mean_labeled_ratio_before: float = Field(ge=0.0, le=1.0)
    mean_labeled_ratio_after: float = Field(ge=0.0, le=1.0)
    recommendation_cases: Literal[34]
    recommendation_items_before: int = Field(ge=1)
    recommendation_items_after: int = Field(ge=1)
    recommendation_regression: ImpactCounts
    filter_checks: tuple[FilterCheck, ...]
    hard_filter_violations: Literal[0]
    samples: tuple[dict[str, Any], ...]


class IngredientReviewFreeze(BaseModel):
    """In-memory G2.5 outputs written by the CLI."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    policy: IngredientReviewFinalizePolicy
    labels: tuple[IngredientLabel, ...]
    audit: IngredientFinalAudit
    input_paths: dict[str, Path]
    source_paths: dict[str, Path]
    producer_commit: str
    producer_dirty: bool


def _path(root: Path, value: str) -> Path:
    if Path(value).is_absolute():
        raise ValueError(f"G2.5 finalizer path must be relative: {value}")
    target = (root / value).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"G2.5 finalizer path leaves project root: {value}") from exc
    return target


def load_finalize_policy(path: Path) -> IngredientReviewFinalizePolicy:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return IngredientReviewFinalizePolicy.model_validate(payload)


def _parse_optional_float(value: str) -> float | None:
    return None if not value.strip() else float(value)


def _parse_urls(value: str) -> tuple[str, ...]:
    raw = json.loads(value or "[]")
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise ValueError("evidence_urls must be a JSON string array")
    return tuple(raw)


def _read_csv(path: Path) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        return fieldnames, list(reader)


def load_dispositions(path: Path) -> tuple[DispositionRow, ...]:
    _fieldnames, rows = _read_csv(path)
    parsed: list[DispositionRow] = []
    for line_number, row in enumerate(rows, start=2):
        try:
            payload: dict[str, Any] = dict(row)
            payload["role"] = payload["role"] or None
            payload["evidence_level"] = payload["evidence_level"] or "none"
            payload["evidence_urls"] = _parse_urls(payload["evidence_urls"])
            for axis in AXIS_KEYS:
                payload[axis] = _parse_optional_float(payload[axis])
            parsed.append(DispositionRow.model_validate(payload))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid disposition row {path}:{line_number}: {exc}") from exc
    return tuple(parsed)


def load_evidence_review(path: Path) -> tuple[EvidenceReviewRow, ...]:
    _fieldnames, rows = _read_csv(path)
    parsed: list[EvidenceReviewRow] = []
    for line_number, row in enumerate(rows, start=2):
        try:
            payload: dict[str, Any] = dict(row)
            payload["evidence_urls"] = _parse_urls(payload.get("evidence_urls", "[]"))
            payload["role"] = payload.get("role") or None
            payload["proposed_scores_json"] = json.loads(
                payload.get("proposed_scores_json", "null") or "null"
            )
            parsed.append(EvidenceReviewRow.model_validate(payload))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid evidence row {path}:{line_number}: {exc}") from exc
    return tuple(parsed)


def _machine_row_sha256(row: IngredientReviewRow) -> str:
    payload = json.dumps(
        row.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _nonzero(label: IngredientLabel) -> bool:
    return any(getattr(label.axes, axis) != 0.0 for axis in AXIS_KEYS)


def _load_machine_audit(path: Path) -> IngredientPriorityAudit:
    return IngredientPriorityAudit.model_validate_json(path.read_text(encoding="utf-8"))


def _validate_machine_manifest(paths: Mapping[str, Path]) -> None:
    payload = json.loads(paths["machine_manifest"].read_text(encoding="utf-8"))
    if payload.get("contract_version") != "ingredient-g25-machine-manifest-v1":
        raise ValueError("unsupported G2.5 machine manifest")
    expected = payload.get("output_sha256") or {}
    for name in ("machine_audit", "machine_queue", "identity_csv"):
        manifest_name = {
            "machine_audit": "audit_json",
            "machine_queue": "queue_csv",
            "identity_csv": "identity_csv",
        }[name]
        if file_sha256(paths[name]) != expected.get(manifest_name):
            raise ValueError(f"G2.5 machine output SHA mismatch: {name}")
    expected_inputs = payload.get("input_sha256") or {}
    current_inputs = {
        "products_parquet": "products_parquet",
        "products_manifest": "products_manifest",
        "source_labels": "labels",
        "survey": "survey",
        "recommender": "recommender",
        "fixtures": "fixtures",
    }
    for path_name, manifest_name in current_inputs.items():
        if file_sha256(paths[path_name]) != expected_inputs.get(manifest_name):
            raise ValueError(f"stale G2.5 machine input SHA: {path_name}")


def _validate_decisions(
    audit: IngredientPriorityAudit,
    decisions: Sequence[DispositionRow],
    evidence_rows: Sequence[EvidenceReviewRow],
) -> None:
    if len(decisions) != len(audit.rows) or len(decisions) != 225:
        raise ValueError("all 225 disposition rows are required")
    if len({row.ingredient_key for row in decisions}) != len(decisions):
        raise ValueError("disposition ingredient keys must be unique")
    for machine, decision in zip(audit.rows, decisions):
        expected = (
            machine.ingredient_key,
            machine.review_phase,
            _machine_row_sha256(machine),
        )
        actual = (
            decision.ingredient_key,
            decision.review_phase,
            decision.machine_row_sha256,
        )
        if actual != expected:
            raise ValueError(f"stale or reordered disposition: {decision.ingredient_key}")
        current = tuple(
            getattr(machine.current_axes, axis) if machine.current_axes else None
            for axis in AXIS_KEYS
        )
        if decision.disposition == "keep_score" and decision.score_values != current:
            raise ValueError(f"keep_score changed an axis: {decision.ingredient_key}")
        if decision.disposition == "revise_score" and decision.score_values == current:
            raise ValueError(f"revise_score did not change an axis: {decision.ingredient_key}")
        if machine.review_phase == "U0" and decision.disposition == "remove_score":
            raise ValueError(f"U0 has no score to remove: {decision.ingredient_key}")
        if machine.review_phase == "U0" and decision.disposition == "keep_score":
            raise ValueError(f"U0 has no score to keep: {decision.ingredient_key}")
        if machine.review_phase != "U0" and decision.disposition == "reviewed_no_score":
            raise ValueError(f"existing prior must use remove_score: {decision.ingredient_key}")
        if decision.disposition == "filter_only" and not machine.guard_groups:
            raise ValueError(f"filter_only has no existing guard: {decision.ingredient_key}")
        if decision.disposition in SCORE_DISPOSITIONS:
            if decision.canonical_key != decision.ingredient_key:
                raise ValueError("this pass cannot change canonical identities")
            if any(status in {"ambiguous", "unmatched"} for status in machine.identity_statuses):
                raise ValueError(f"unresolved identity cannot score: {decision.ingredient_key}")

    if len(evidence_rows) != 225:
        raise ValueError("the evidence table must contain 225 rows")
    if len({row.ingredient_key for row in evidence_rows}) != 225:
        raise ValueError("evidence ingredient keys must be unique")
    for rank, (machine, decision, evidence) in enumerate(
        zip(audit.rows, decisions, evidence_rows), start=1
    ):
        if (
            evidence.queue_rank,
            evidence.ingredient_key,
            evidence.review_phase,
            evidence.disposition,
        ) != (
            rank,
            machine.ingredient_key,
            machine.review_phase,
            decision.disposition,
        ):
            raise ValueError(f"evidence row does not match decision rank {rank}")
        expected_scores = (
            decision.axis_scores()
            if decision.disposition in SCORE_DISPOSITIONS
            else None
        )
        if evidence.proposed_scores_json != expected_scores:
            raise ValueError(f"evidence score differs from decision rank {rank}")
        if (
            evidence.canonical_key,
            evidence.role,
            evidence.evidence_level,
            evidence.evidence_urls,
            evidence.reviewer,
            evidence.reviewed_at,
        ) != (
            decision.canonical_key,
            decision.role,
            decision.evidence_level,
            decision.evidence_urls,
            decision.reviewer,
            decision.reviewed_at,
        ):
            raise ValueError(f"evidence metadata differs from decision rank {rank}")


def _load_identities(path: Path) -> tuple[IngredientIdentity, ...]:
    _fieldnames, rows = _read_csv(path)
    identities: list[IngredientIdentity] = []
    for line_number, row in enumerate(rows, start=2):
        try:
            identities.append(
                IngredientIdentity(
                    observed_key=row["observed_key"],
                    canonical_key=row["canonical_key"] or None,
                    status=row["status"],
                    source=row["source"],
                    candidates=tuple(json.loads(row["candidates"] or "[]")),
                    present_in_parquet=row["present_in_parquet"].lower() == "true",
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid identity row {path}:{line_number}: {exc}") from exc
    return tuple(identities)


def _frozen_labels(
    source: Mapping[str, IngredientLabel],
    decisions: Sequence[DispositionRow],
    policy: IngredientReviewFinalizePolicy,
) -> tuple[IngredientLabel, ...]:
    retained = {
        key: label
        for key, label in source.items()
        if label.evidence_source in policy.score_view.retain_nonzero_evidence_sources
        and label.evidence_source not in policy.score_view.exclude_evidence_sources
        and _nonzero(label)
    }
    decision_keys = {decision.ingredient_key for decision in decisions}
    overlap = set(retained) & decision_keys
    if overlap:
        raise ValueError(
            "G2.5 queue unexpectedly overlaps a retained evidence label: "
            f"{sorted(overlap)[:3]}"
        )
    for decision in decisions:
        if decision.disposition not in SCORE_DISPOSITIONS:
            continue
        level = decision.evidence_level
        retained[decision.canonical_key] = IngredientLabel(
            contract_version="ingredient-label-v2",
            ingredient_key=decision.canonical_key,
            korean_name=decision.ingredient_key,
            role=decision.role or "unknown",
            axes=decision.axis_scores(),
            confidence=policy.score_view.confidence_by_evidence_level[level],
            evidence_source="external_primary",
            evidence_level=level,
            evidence_urls=decision.evidence_urls,
            evidence_summary=decision.evidence_summary,
            review_status="source_checked",
            revision_id=decision.revision_id,
            note=decision.note,
            labeler=decision.reviewer,
            labeled_at=decision.reviewed_at,
        )
    labels = tuple(retained[key] for key in sorted(retained))
    if any(not _nonzero(label) for label in labels):
        raise ValueError("frozen score view contains a zero-axis label")
    if any(label.evidence_source == "domain_prior" for label in labels):
        raise ValueError("frozen score view still contains domain_prior")
    return labels


def _trusted_profile() -> SkinProfile:
    return SkinProfile(
        model_version="g25-finalize-check",
        captured_at="2026-01-01T00:00:00Z",
        image_quality=0.9,
        oiliness=0.5,
        acne=0.5,
        pigment=0.5,
        redness=None,
        wrinkle=None,
        pore=None,
    )


def _filter_checks(
    products: Sequence[Any], survey: Mapping[str, Any], recommender_config: Mapping[str, Any]
) -> tuple[FilterCheck, ...]:
    checks: list[FilterCheck] = []
    for group in survey.get("avoid_groups", {}):
        banned = avoid_group_ingredients([group], survey)
        banned_ids = {p.product_id for p in products if p.ingredient_keys & banned}
        if not banned_ids:
            continue
        preferences = UserPreferences(avoid_groups=(group,))
        survivors, _ = apply_filters(
            products, preferences, budget_ceiling=None, config=recommender_config
        )
        result = recommend(_trusted_profile(), preferences, products, recommender_config)
        survivor_violations = len(banned_ids & {p.product_id for p in survivors})
        recommendation_violations = len(
            banned_ids & {item.product_id for item in result.items}
        )
        checks.append(
            FilterCheck(
                kind="avoid",
                name=group,
                banned_products=len(banned_ids),
                survivor_violations=survivor_violations,
                recommendation_violations=recommendation_violations,
            )
        )
    for reason in survey.get("safety_exclusions", {}):
        banned = safety_ingredients([reason], survey)
        banned_ids = {p.product_id for p in products if p.ingredient_keys & banned}
        if not banned_ids:
            continue
        kwargs = {reason: True}
        preferences = UserPreferences(**kwargs)
        survivors, _ = apply_filters(
            products, preferences, budget_ceiling=None, config=recommender_config
        )
        result = recommend(_trusted_profile(), preferences, products, recommender_config)
        survivor_violations = len(banned_ids & {p.product_id for p in survivors})
        recommendation_violations = len(
            banned_ids & {item.product_id for item in result.items}
        )
        checks.append(
            FilterCheck(
                kind="safety",
                name=reason,
                banned_products=len(banned_ids),
                survivor_violations=survivor_violations,
                recommendation_violations=recommendation_violations,
            )
        )
    return tuple(checks)


def _git_metadata(root: Path) -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return commit, bool(status.strip())


def build_ingredient_review_freeze(
    project_root: Path | None = None,
    policy_path: Path | None = None,
) -> IngredientReviewFreeze:
    root = (project_root or PROJECT_ROOT).resolve()
    selected_policy = (
        policy_path or root / "config" / "ingredient_review_finalize.yaml"
    ).resolve()
    policy = load_finalize_policy(selected_policy)
    paths = {name: _path(root, value) for name, value in policy.inputs.model_dump().items()}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing G2.5 finalizer input {name}: {path}")
    _validate_machine_manifest(paths)
    audit = _load_machine_audit(paths["machine_audit"])
    decisions = load_dispositions(paths["disposition_csv"])
    evidence_rows = load_evidence_review(paths["evidence_review_csv"])
    _validate_decisions(audit, decisions, evidence_rows)
    if any(
        decision.reviewer != policy.approval.research_reviewer
        or decision.reviewed_at != policy.approval.reviewed_at
        for decision in decisions
    ):
        raise ValueError("disposition reviewer/time differs from approval policy")

    source_labels = load_labels(paths["source_labels"])
    frozen_labels = _frozen_labels(source_labels, decisions, policy)
    frozen_by_key = {label.ingredient_key: label for label in frozen_labels}
    identities = _load_identities(paths["identity_csv"])
    products = load_handoff_rows(paths["products_parquet"], paths["products_manifest"])
    recommender_config = dict(load_recommender_config(paths["recommender"]))
    cases = load_impact_cases(paths["fixtures"])
    before_products = build_parquet_products(
        products, source_labels, identities, recommender_config
    )
    after_products = build_parquet_products(
        products, frozen_by_key, identities, recommender_config
    )
    before = run_impact_cases(before_products, cases, recommender_config)
    after = run_impact_cases(after_products, cases, recommender_config)
    regression = compare_impact(before, after)
    survey = yaml.safe_load(paths["survey"].read_text(encoding="utf-8")) or {}
    filter_checks = _filter_checks(after_products, survey, recommender_config)
    hard_filter_violations = sum(
        row.survivor_violations + row.recommendation_violations
        for row in filter_checks
    )
    token_occurrences = sum(len(row["main_ingredient_tokens"]) for row in products)
    sample_indexes = (0, len(after_products) // 2, len(after_products) - 1)
    samples = tuple(
        {
            "product_id": after_products[index].product_id,
            "name": after_products[index].name,
            "labeled_ratio_before": round(before_products[index].labeled_ratio, 6),
            "labeled_ratio_after": round(after_products[index].labeled_ratio, 6),
            "axes_after": {
                axis: round(value, 8)
                for axis, value in zip(AXIS_KEYS, after_products[index].axes)
            },
        }
        for index in sample_indexes
    )
    source_nonzero = [label for label in source_labels.values() if _nonzero(label)]
    reviewed_score_labels = sum(
        decision.disposition in SCORE_DISPOSITIONS for decision in decisions
    )
    final_audit = IngredientFinalAudit(
        approval_scope=policy.approval.scope,
        disposition_rows=len(decisions),
        disposition_counts=dict(sorted(Counter(row.disposition for row in decisions).items())),
        phase_counts=dict(sorted(Counter(row.review_phase for row in decisions).items())),
        evidence_review_rows=len(evidence_rows),
        evidence_required_field_missing=0,
        source_score_labels=len(source_nonzero),
        frozen_score_labels=len(frozen_labels),
        reviewed_score_labels=reviewed_score_labels,
        nonzero_domain_prior_before=sum(
            label.evidence_source == "domain_prior" and _nonzero(label)
            for label in source_labels.values()
        ),
        nonzero_domain_prior_after=sum(
            label.evidence_source == "domain_prior" for label in frozen_labels
        ),
        zero_axis_labels_after=sum(not _nonzero(label) for label in frozen_labels),
        products=len(products),
        token_occurrences=token_occurrences,
        mean_labeled_ratio_before=round(
            sum(product.labeled_ratio for product in before_products) / len(before_products),
            8,
        ),
        mean_labeled_ratio_after=round(
            sum(product.labeled_ratio for product in after_products) / len(after_products),
            8,
        ),
        recommendation_cases=len(cases),
        recommendation_items_before=sum(len(case.slots) for case in before),
        recommendation_items_after=sum(len(case.slots) for case in after),
        recommendation_regression=regression,
        filter_checks=filter_checks,
        hard_filter_violations=hard_filter_violations,
        samples=samples,
    )
    producer_commit, producer_dirty = _git_metadata(root)
    return IngredientReviewFreeze(
        policy=policy,
        labels=frozen_labels,
        audit=final_audit,
        input_paths=paths,
        source_paths={
            "finalize_policy": selected_policy,
            "finalize_source": Path(__file__).resolve(),
            "finalize_cli": root / "scripts" / "finalize_ingredient_review.py",
        },
        producer_commit=producer_commit,
        producer_dirty=producer_dirty,
    )


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")


def _labels_bytes(labels: Sequence[IngredientLabel]) -> bytes:
    return (
        "\n".join(label.model_dump_json() for label in labels) + "\n"
    ).encode("utf-8")


def _combined_rule_sha(paths: Mapping[str, Path]) -> str:
    payload = json.dumps(
        {
            "recommender": file_sha256(paths["recommender"]),
            "survey": file_sha256(paths["survey"]),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_ingredient_review_freeze(
    result: IngredientReviewFreeze, root: Path
) -> dict[str, Path]:
    outputs = {
        name: _path(root, value)
        for name, value in result.policy.outputs.model_dump().items()
    }
    if len(set(outputs.values())) != len(outputs):
        raise ValueError("G2.5 final outputs must be distinct")
    input_targets = {path.resolve() for path in result.input_paths.values()}
    overlap = input_targets & {path.resolve() for path in outputs.values()}
    if overlap:
        raise ValueError(f"G2.5 output overlaps an input: {sorted(overlap)}")
    processed = (root / "data" / "processed").resolve()
    for name, path in outputs.items():
        try:
            path.relative_to(processed)
        except ValueError as exc:
            raise ValueError(f"{name} must stay under data/processed") from exc

    _atomic_write(outputs["frozen_labels"], _labels_bytes(result.labels))
    _atomic_write(
        outputs["final_audit"], _json_bytes(result.audit.model_dump(mode="json"))
    )
    input_sha256 = {
        name: file_sha256(path) for name, path in sorted(result.input_paths.items())
    }
    implementation_sha256 = {
        name: file_sha256(path) for name, path in sorted(result.source_paths.items())
    }
    manifest = {
        "contract_version": FREEZE_CONTRACT_VERSION,
        "stage": "G2.5",
        "status": "DONE",
        "source_created_at": json.loads(
            result.input_paths["products_manifest"].read_text(encoding="utf-8")
        )["created_at"],
        "finalized_at": result.policy.approval.reviewed_at,
        "producer_commit": result.producer_commit,
        "producer_dirty": result.producer_dirty,
        "handoff_ready": not result.producer_dirty,
        "source_commit_note": (
            "implementation_sha256 binds the exact builder even when the "
            "worktree has not yet been committed"
        ),
        "input_sha256": input_sha256,
        "implementation_sha256": implementation_sha256,
        "output_sha256": {
            "frozen_labels": file_sha256(outputs["frozen_labels"]),
            "final_audit": file_sha256(outputs["final_audit"]),
        },
        "frozen_contract": {
            "label_sha256": file_sha256(outputs["frozen_labels"]),
            "alias_sha256": input_sha256["identity_csv"],
            "rule_sha256": _combined_rule_sha(result.input_paths),
        },
        "observed_summary": result.audit.model_dump(mode="json"),
        "human_decisions_complete": True,
        "freeze_complete": True,
        "internal_explanation_policy": {
            "source_checked_allowed": (
                result.policy.approval.source_checked_explanations_allowed
            ),
            "legacy_aihub_draft_score_only": True,
            "clinical_or_operational_approval": (
                result.policy.approval.clinical_or_operational_approval
            ),
        },
        "approval": result.policy.approval.model_dump(mode="json"),
        "reproduction_command": (
            ".venv/Scripts/python.exe -B -X utf8 "
            "scripts/finalize_ingredient_review.py --project-root . --write"
        ),
    }
    _atomic_write(outputs["freeze_manifest"], _json_bytes(manifest))
    return outputs
