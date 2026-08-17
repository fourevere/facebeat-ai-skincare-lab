"""Create the post-Parquet G2.5 ingredient review queue.

This module does not research ingredients and does not invent scores.  It only
answers four reproducible questions:

1. Which exact ingredient identities occur in the 1,439 G2 products?
2. How often and how early do they occur?
3. Which current ``domain_prior`` labels can change the fixed 34-case ranking?
4. Which frequent, early ingredients still have no score label?

Those facts become a machine-generated CSV.  Human evidence decisions live in
a separate CSV so rerunning this audit cannot erase them.
"""

from __future__ import annotations

import json
import statistics
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_identity import (
    IngredientIdentity,
    file_sha256,
    load_mfds_identity_index,
    resolve_ingredient_identities,
)
from cosmetic.preprocess.ingredient_knowledge import normalize_identity
from cosmetic.preprocess.ingredient_labels import (
    AXIS_KEYS,
    AxisScores,
    IngredientLabel,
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
from cosmetic.recommender.catalog import load_recommender_config, position_weight


AUDIT_CONTRACT_VERSION = "ingredient-g25-priority-audit-v1"
ReviewPhase = Literal["D0", "U0", "D1", "D2"]


class ReviewInputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    products_parquet: str
    products_manifest: str
    labels: str
    mfds_dictionary: str
    survey: str
    recommender: str
    ingredient: str
    fixtures: str


class ReviewOutputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    audit_json: str
    queue_csv: str
    identity_csv: str
    disposition_csv: str
    machine_manifest: str


class IngredientReviewPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_version: Literal["ingredient-review-policy-v1"]
    inputs: ReviewInputs
    outputs: ReviewOutputs
    phase_order: tuple[ReviewPhase, ...]


class PriorityThresholds(BaseModel):
    """Exposure selects investigation order, never efficacy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_products: int = Field(ge=1)
    min_position_weighted_exposure: float = Field(gt=0.0)


class IngredientReviewRow(BaseModel):
    """One domain prior or high-exposure unlabelled ingredient."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    queue_rank: int = Field(ge=1)
    review_phase: ReviewPhase
    ingredient_key: str
    present_in_parquet: bool
    observed_keys: tuple[str, ...] = ()
    identity_statuses: tuple[str, ...] = ()
    product_count: int = Field(ge=0)
    occurrence_count: int = Field(ge=0)
    top5_product_count: int = Field(ge=0)
    top10_product_count: int = Field(ge=0)
    top20_product_count: int = Field(ge=0)
    position_weighted_exposure: float = Field(ge=0.0)
    mean_position: float | None = Field(default=None, ge=1.0)
    current_role: str | None = None
    current_evidence_source: str | None = None
    current_review_status: str | None = None
    current_axes: AxisScores | None = None
    guard_groups: tuple[str, ...] = ()
    recommendation_reason_count: int = Field(ge=0)
    positive_reason_count: int = Field(ge=0)
    negative_reason_count: int = Field(ge=0)
    score_zero_impact: ImpactCounts
    label_remove_impact: ImpactCounts


class IngredientPriorityAudit(BaseModel):
    """Deterministic evidence for the still-incomplete G2.5 gate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_version: Literal["ingredient-g25-priority-audit-v1"] = (
        AUDIT_CONTRACT_VERSION
    )
    source_created_at: str
    producer_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    producer_dirty: bool
    input_sha256: dict[str, str]
    thresholds: PriorityThresholds
    parquet_rows: int
    token_occurrences: int
    product_key_occurrences: int
    observed_unique_keys: int
    catalog_review_keys: int
    resolved_canonical_keys: int
    unresolved_observed_keys: int
    identity_status_counts: dict[str, int]
    physical_label_rows: int
    effective_labels: int
    present_effective_labels: int
    effective_nonzero_labels: int
    present_nonzero_labels: int
    unlabeled_canonical_keys: int
    raw_configured_guard_keys: int
    canonical_guard_keys: int
    present_guard_keys: int
    runtime_critical_keys: int
    nonzero_domain_prior_labels: int
    present_nonzero_domain_prior_labels: int
    absent_nonzero_domain_prior_labels: int
    review_phase_counts: dict[str, int]
    priority_unlabeled_candidates: int
    provisional_meaningful_keys: int
    review_queue_rows: int
    recommendation_cases: int
    recommendation_items: int
    domain_prior_reason_keys: int
    score_zero_order_impact_labels: int
    score_zero_membership_impact_labels: int
    score_zero_top1_impact_labels: int
    label_remove_order_impact_labels: int
    label_remove_membership_impact_labels: int
    label_remove_top1_impact_labels: int
    machine_queue_complete: Literal[True] = True
    disposition_completed: Literal[0] = 0
    nonzero_domain_prior_after: int = Field(ge=0)
    network_requests: Literal[0] = 0
    human_decisions_complete: Literal[False] = False
    freeze_complete: Literal[False] = False
    internal_explanation_policy: Literal["pending_human_decision"] = (
        "pending_human_decision"
    )
    rows: tuple[IngredientReviewRow, ...]


@dataclass(frozen=True, slots=True)
class IngredientReviewBuild:
    """In-memory outputs that the CLI serializes atomically."""

    audit: IngredientPriorityAudit
    identities: tuple[IngredientIdentity, ...]
    policy: IngredientReviewPolicy


def _sha256_map(paths: dict[str, Path]) -> dict[str, str]:
    return {name: file_sha256(path) for name, path in paths.items()}


def _source_files(root: Path, inputs: dict[str, Path], policy: Path) -> dict[str, Path]:
    """Inputs and source files that can change the audit result."""

    return {
        "products_parquet": inputs["products_parquet"],
        "products_manifest": inputs["products_manifest"],
        "labels": inputs["labels"],
        "mfds_dictionary": inputs["mfds_dictionary"],
        "survey": inputs["survey"],
        "recommender": inputs["recommender"],
        "ingredient": inputs["ingredient"],
        "fixtures": inputs["fixtures"],
        "review_policy": policy,
        "identity_source": Path(__file__).with_name("ingredient_identity.py"),
        "parquet_catalog_source": Path(__file__).with_name(
            "ingredient_parquet_catalog.py"
        ),
        "queue_source": Path(__file__),
        "writer_source": root / "scripts" / "build_ingredient_review_queue.py",
        "recommendation_rules_source": root / "src" / "cosmetic" / "recommender" / "rules.py",
        "recommendation_catalog_source": root / "src" / "cosmetic" / "recommender" / "catalog.py",
        "recommendation_schema_source": root / "src" / "cosmetic" / "recommender" / "schema.py",
        "recommendation_survey_source": root / "src" / "cosmetic" / "recommender" / "survey.py",
        "label_contract_source": root / "src" / "cosmetic" / "preprocess" / "ingredient_labels.py",
        "normalization_source": root / "src" / "cosmetic" / "preprocess" / "ingredient_knowledge.py",
        "handoff_contract_source": root / "src" / "cosmetic" / "preprocess" / "products_handoff.py",
    }


def load_review_policy(path: Path) -> IngredientReviewPolicy:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    policy = IngredientReviewPolicy.model_validate(payload)
    if len(policy.phase_order) != 4 or set(policy.phase_order) != {
        "D0",
        "U0",
        "D1",
        "D2",
    }:
        raise ValueError("phase_order must contain D0, U0, D1, D2 exactly once")
    return policy


def _path(root: Path, value: str) -> Path:
    if Path(value).is_absolute():
        raise ValueError(f"review config paths must be project-relative: {value}")
    target = (root / value).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"review path leaves project root: {value}") from exc
    return target


def _git_metadata(root: Path, ignored_outputs: tuple[Path, ...]) -> tuple[str, bool]:
    """Record the source commit while ignoring only declared generated files."""

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    ignored = {
        str(path.relative_to(root)).replace("\\", "/")
        for path in ignored_outputs
    }
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    dirty = False
    for line in status:
        changed = line[3:].strip().replace("\\", "/")
        if " -> " in changed:
            changed = changed.split(" -> ", 1)[1]
        if changed not in ignored:
            dirty = True
            break
    return commit, dirty


def _nonzero(label: IngredientLabel | None) -> bool:
    return bool(label and any(getattr(label.axes, axis) != 0.0 for axis in AXIS_KEYS))


def _guard_observed_keys(path: Path) -> set[str]:
    survey = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {
        normalize_identity(ingredient)
        for section in ("avoid_groups", "safety_exclusions")
        for entry in (survey.get(section) or {}).values()
        for ingredient in entry.get("ingredients", ())
    }


def _zero_impact() -> ImpactCounts:
    return ImpactCounts(
        changed_cases=0,
        changed_order_groups=0,
        changed_membership_groups=0,
        changed_top1_groups=0,
        changed_product_slots=0,
        changed_score_slots=0,
        changed_reason_slots=0,
    )


def _identity_key(identity: IngredientIdentity) -> str:
    return identity.canonical_key or identity.observed_key


def _guards(path: Path, identities: tuple[IngredientIdentity, ...]) -> dict[str, set[str]]:
    survey = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    identity_by_key = {row.observed_key: row for row in identities}
    result: dict[str, set[str]] = defaultdict(set)
    for section in ("avoid_groups", "safety_exclusions"):
        for group, entry in (survey.get(section) or {}).items():
            for ingredient in entry.get("ingredients", ()):
                observed = normalize_identity(ingredient)
                identity = identity_by_key.get(observed)
                key = _identity_key(identity) if identity else observed
                result[key].add(f"{section}:{group}")
    return result


def _measure_prior_impacts(
    domain_prior: set[str],
    stats: dict[str, dict[str, Any]],
    product_rows: tuple[dict[str, Any], ...],
    labels: dict[str, IngredientLabel],
    identities: tuple[IngredientIdentity, ...],
    recommender_config: dict[str, Any],
    cases: tuple[Any, ...],
    baseline: tuple[Any, ...],
) -> dict[str, tuple[ImpactCounts, ImpactCounts]]:
    """Compare both possible outcomes of closing an unsupported score label.

    ``score_zero`` is an append-only zero-axis revision. ``label_remove`` is the
    planned effective runtime view where reviewed-no-score rows do not enter the
    ``sqrt(labeled)`` denominator.  Keeping both results makes the denominator
    effect visible instead of hiding it in a policy decision.
    """

    impacts: dict[str, tuple[ImpactCounts, ImpactCounts]] = {}
    for key in sorted(domain_prior):
        if key not in stats:
            impacts[key] = (_zero_impact(), _zero_impact())
            continue
        zero_labels = dict(labels)
        zero_labels[key] = labels[key].model_copy(update={"axes": AxisScores()})
        zero_snapshot = run_impact_cases(
            build_parquet_products(
                product_rows, zero_labels, identities, recommender_config
            ),
            cases,
            recommender_config,
        )
        removed_labels = {
            label_key: value
            for label_key, value in labels.items()
            if label_key != key
        }
        removed_snapshot = run_impact_cases(
            build_parquet_products(
                product_rows, removed_labels, identities, recommender_config
            ),
            cases,
            recommender_config,
        )
        impacts[key] = (
            compare_impact(baseline, zero_snapshot),
            compare_impact(baseline, removed_snapshot),
        )
    return impacts


def _aggregate_exposure(
    product_rows: tuple[dict[str, Any], ...],
    identities: tuple[IngredientIdentity, ...],
    recommender_config: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], int, int]:
    identity_by_key = {row.observed_key: row for row in identities}
    stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "observed": set(),
            "statuses": set(),
            "occurrences": 0,
            "products": 0,
            "top5": 0,
            "top10": 0,
            "top20": 0,
            "weighted": 0.0,
            "positions": [],
        }
    )
    token_occurrences = 0
    product_key_occurrences = 0
    bands = recommender_config["position_weights"]

    for product in product_rows:
        per_product: dict[str, list[int]] = defaultdict(list)
        for token in product["main_ingredient_tokens"]:
            observed = token["normalized_key"]
            identity = identity_by_key.get(observed)
            if identity is None:
                raise ValueError(f"missing identity during exposure audit: {observed}")
            key = _identity_key(identity)
            current = stats[key]
            current["observed"].add(observed)
            current["statuses"].add(identity.status)
            current["occurrences"] += 1
            current["positions"].append(token["position"])
            per_product[key].append(token["position"])
            token_occurrences += 1
        product_key_occurrences += len(per_product)
        for key, positions in per_product.items():
            first = min(positions)
            current = stats[key]
            current["products"] += 1
            current["top5"] += int(first <= 5)
            current["top10"] += int(first <= 10)
            current["top20"] += int(first <= 20)
            current["weighted"] += position_weight(first, bands)
    return stats, token_occurrences, product_key_occurrences


def _reason_counts(snapshots: tuple[Any, ...]) -> tuple[Counter[str], Counter[str], Counter[str]]:
    total: Counter[str] = Counter()
    positive: Counter[str] = Counter()
    negative: Counter[str] = Counter()
    for case in snapshots:
        for slot in case.slots:
            for key, _position, _axis, contribution in slot.reasons:
                total[key] += 1
                if contribution > 0:
                    positive[key] += 1
                elif contribution < 0:
                    negative[key] += 1
    return total, positive, negative


def _phase(
    label: IngredientLabel,
    zero_impact: ImpactCounts,
    remove_impact: ImpactCounts,
    reason_count: int,
) -> Literal["D0", "D1", "D2"]:
    # D0 means directly visible or ranking-relevant in the fixed 34 cases.
    if zero_impact.changes_ranking or remove_impact.changes_ranking or reason_count:
        return "D0"
    if label.role != "active" or label.axes.sensitivity < 0:
        return "D1"
    return "D2"


def _sort_key(row: IngredientReviewRow, phase_order: tuple[ReviewPhase, ...]) -> tuple[Any, ...]:
    phase_index = {phase: index for index, phase in enumerate(phase_order)}
    zero = row.score_zero_impact
    removed = row.label_remove_impact
    return (
        phase_index[row.review_phase],
        -zero.changed_membership_groups,
        -removed.changed_membership_groups,
        -zero.changed_top1_groups,
        -removed.changed_top1_groups,
        -zero.changed_order_groups,
        -removed.changed_order_groups,
        -row.recommendation_reason_count,
        -zero.changed_score_slots,
        -removed.changed_score_slots,
        -zero.changed_reason_slots,
        -removed.changed_reason_slots,
        -row.position_weighted_exposure,
        -row.product_count,
        row.ingredient_key,
    )


def build_ingredient_review_queue(
    project_root: Path | None = None,
    policy_path: Path | None = None,
) -> IngredientReviewBuild:
    """Build the machine queue without writing or changing any label."""

    root = (project_root or PROJECT_ROOT).resolve()
    chosen_policy = policy_path or root / "config" / "ingredient_review.yaml"
    chosen_policy = chosen_policy.resolve()
    policy = load_review_policy(chosen_policy)
    inputs = {
        name: _path(root, value)
        for name, value in policy.inputs.model_dump().items()
    }
    for name, path in inputs.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing G2.5 input {name}: {path}")
    declared_outputs = tuple(
        _path(root, value) for value in policy.outputs.model_dump().values()
    )
    producer_commit, producer_dirty = _git_metadata(root, declared_outputs)
    source_files = _source_files(root, inputs, chosen_policy)
    starting_sha256 = _sha256_map(source_files)

    product_rows = load_handoff_rows(
        inputs["products_parquet"], inputs["products_manifest"]
    )
    observed_keys = {
        token["normalized_key"]
        for product in product_rows
        for token in product["main_ingredient_tokens"]
    }
    identity_index = load_mfds_identity_index(inputs["mfds_dictionary"])
    labels = load_labels(inputs["labels"])
    domain_prior = {
        key
        for key, label in labels.items()
        if label.evidence_source == "domain_prior" and _nonzero(label)
    }
    raw_guard_keys = _guard_observed_keys(inputs["survey"])
    identity_universe = observed_keys | domain_prior | raw_guard_keys
    identities = resolve_ingredient_identities(
        identity_universe, identity_index, parquet_keys=observed_keys
    )
    identity_by_observed = {row.observed_key: row for row in identities}
    observed_identities = tuple(identity_by_observed[key] for key in sorted(observed_keys))
    identity_status_counts = Counter(row.status for row in observed_identities)
    physical_label_rows = sum(
        bool(line.strip())
        for line in inputs["labels"].read_text(encoding="utf-8").splitlines()
    )
    ingredient_config = yaml.safe_load(
        inputs["ingredient"].read_text(encoding="utf-8")
    ) or {}
    thresholds = PriorityThresholds.model_validate(
        ingredient_config.get("priority_review") or {}
    )
    recommender_config = dict(load_recommender_config(inputs["recommender"]))
    stats, token_occurrences, product_key_occurrences = _aggregate_exposure(
        product_rows, identities, recommender_config
    )
    guards = _guards(inputs["survey"], identities)

    cases = load_impact_cases(inputs["fixtures"])
    baseline_products = build_parquet_products(
        product_rows, labels, identities, recommender_config
    )
    baseline = run_impact_cases(baseline_products, cases, recommender_config)
    reason_counts, positive_counts, negative_counts = _reason_counts(baseline)
    recommendation_items = sum(len(case.slots) for case in baseline)

    impacts = _measure_prior_impacts(
        domain_prior,
        stats,
        product_rows,
        labels,
        identities,
        recommender_config,
        cases,
        baseline,
    )

    stats_keys = set(stats)
    unlabeled = stats_keys - set(labels)
    u0 = {
        key
        for key in unlabeled
        if key not in guards
        and (
            stats[key]["products"] >= thresholds.min_products
            or stats[key]["weighted"] >= thresholds.min_position_weighted_exposure
        )
    }

    queue_rows: list[IngredientReviewRow] = []
    for key in sorted(domain_prior | u0):
        current = stats.get(key)
        label = labels.get(key)
        zero_impact, remove_impact = impacts.get(key, (_zero_impact(), _zero_impact()))
        phase: ReviewPhase = (
            "U0"
            if key in u0
            else _phase(label, zero_impact, remove_impact, reason_counts[key])
        )
        positions = current["positions"] if current else []
        queue_rows.append(
            IngredientReviewRow(
                queue_rank=1,
                review_phase=phase,
                ingredient_key=key,
                present_in_parquet=current is not None,
                observed_keys=tuple(sorted(current["observed"])) if current else (),
                identity_statuses=(
                    tuple(sorted(current["statuses"]))
                    if current
                    else (identity_by_observed[key].status,)
                ),
                product_count=current["products"] if current else 0,
                occurrence_count=current["occurrences"] if current else 0,
                top5_product_count=current["top5"] if current else 0,
                top10_product_count=current["top10"] if current else 0,
                top20_product_count=current["top20"] if current else 0,
                position_weighted_exposure=(
                    round(current["weighted"], 6) if current else 0.0
                ),
                mean_position=(
                    round(statistics.mean(positions), 6) if positions else None
                ),
                current_role=label.role if label else None,
                current_evidence_source=label.evidence_source if label else None,
                current_review_status=label.review_status if label else None,
                current_axes=label.axes if label else None,
                guard_groups=tuple(sorted(guards.get(key, ()))),
                recommendation_reason_count=reason_counts[key],
                positive_reason_count=positive_counts[key],
                negative_reason_count=negative_counts[key],
                score_zero_impact=zero_impact,
                label_remove_impact=remove_impact,
            )
        )

    queue_rows.sort(key=lambda row: _sort_key(row, policy.phase_order))
    queue_rows = [
        row.model_copy(update={"queue_rank": rank})
        for rank, row in enumerate(queue_rows, start=1)
    ]

    effective_nonzero = {key for key, label in labels.items() if _nonzero(label)}
    present_labels = stats_keys & set(labels)
    present_nonzero = stats_keys & effective_nonzero
    present_guards = stats_keys & set(guards)
    phase_counts = Counter(row.review_phase for row in queue_rows)
    prior_rows = [row for row in queue_rows if row.review_phase != "U0"]
    resolved_canonical_keys = {
        row.canonical_key for row in observed_identities if row.canonical_key
    }
    unresolved_observed_keys = {
        row.observed_key
        for row in observed_identities
        if row.canonical_key is None
    }
    manifest_payload = json.loads(inputs["products_manifest"].read_text(encoding="utf-8"))
    # The audit takes about two minutes because it reruns 196 ablations.  Hash
    # the same inputs at both ends so an edit during that time fails closed.
    ending_sha256 = _sha256_map(source_files)
    if ending_sha256 != starting_sha256:
        raise ValueError("G2.5 input changed during audit")
    producer_commit_after, producer_dirty_after = _git_metadata(
        root, declared_outputs
    )
    if producer_commit_after != producer_commit:
        raise ValueError("git commit changed during G2.5 audit")
    producer_dirty = producer_dirty or producer_dirty_after
    audit = IngredientPriorityAudit(
        source_created_at=manifest_payload["created_at"],
        producer_commit=producer_commit,
        producer_dirty=producer_dirty,
        input_sha256=ending_sha256,
        thresholds=thresholds,
        parquet_rows=len(product_rows),
        token_occurrences=token_occurrences,
        product_key_occurrences=product_key_occurrences,
        observed_unique_keys=len(observed_identities),
        catalog_review_keys=len(stats_keys),
        resolved_canonical_keys=len(resolved_canonical_keys),
        unresolved_observed_keys=len(unresolved_observed_keys),
        identity_status_counts=dict(sorted(identity_status_counts.items())),
        physical_label_rows=physical_label_rows,
        effective_labels=len(labels),
        present_effective_labels=len(present_labels),
        effective_nonzero_labels=len(effective_nonzero),
        present_nonzero_labels=len(present_nonzero),
        unlabeled_canonical_keys=len(unlabeled),
        raw_configured_guard_keys=len(raw_guard_keys),
        canonical_guard_keys=len(guards),
        present_guard_keys=len(present_guards),
        runtime_critical_keys=len(present_nonzero | present_guards),
        nonzero_domain_prior_labels=len(domain_prior),
        present_nonzero_domain_prior_labels=len(domain_prior & stats_keys),
        absent_nonzero_domain_prior_labels=len(domain_prior - stats_keys),
        review_phase_counts={
            phase: phase_counts[phase] for phase in policy.phase_order
        },
        priority_unlabeled_candidates=len(u0),
        provisional_meaningful_keys=len(present_nonzero | present_guards | u0),
        review_queue_rows=len(queue_rows),
        recommendation_cases=len(cases),
        recommendation_items=recommendation_items,
        domain_prior_reason_keys=sum(
            row.recommendation_reason_count > 0 for row in prior_rows
        ),
        score_zero_order_impact_labels=sum(
            row.score_zero_impact.changed_order_groups > 0 for row in prior_rows
        ),
        score_zero_membership_impact_labels=sum(
            row.score_zero_impact.changed_membership_groups > 0 for row in prior_rows
        ),
        score_zero_top1_impact_labels=sum(
            row.score_zero_impact.changed_top1_groups > 0 for row in prior_rows
        ),
        label_remove_order_impact_labels=sum(
            row.label_remove_impact.changed_order_groups > 0 for row in prior_rows
        ),
        label_remove_membership_impact_labels=sum(
            row.label_remove_impact.changed_membership_groups > 0 for row in prior_rows
        ),
        label_remove_top1_impact_labels=sum(
            row.label_remove_impact.changed_top1_groups > 0 for row in prior_rows
        ),
        nonzero_domain_prior_after=len(domain_prior),
        rows=tuple(queue_rows),
    )
    return IngredientReviewBuild(audit=audit, identities=identities, policy=policy)
