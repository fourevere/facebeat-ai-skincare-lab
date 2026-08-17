"""Deterministic audit for ingredient-label research priority."""

from __future__ import annotations

import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_knowledge import (
    build_vocabulary,
    load_config,
    normalize_identity,
    tokenize_ingredients_detailed,
)
from cosmetic.preprocess.ingredient_labels import AXIS_KEYS, IngredientLabel, load_labels
from cosmetic.recommender.catalog import build_catalog, load_recommender_config
from cosmetic.recommender.fixtures import build_matrix, optional_axis_cases
from cosmetic.recommender.rules import recommend
from cosmetic.recommender.schema import SkinProfile, UserPreferences

AUDIT_CONTRACT_VERSION = "ingredient-priority-audit-v1"
ReviewPhase = Literal["D0", "D1", "D2", "U0", "none"]


class PriorityThresholds(BaseModel):
    """Exposure thresholds select research order, never efficacy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_products: int = Field(ge=1)
    min_position_weighted_exposure: float = Field(gt=0.0)


class IngredientPriorityRow(BaseModel):
    """One exact catalog identity with its current recommendation impact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ingredient_key: str
    review_phase: ReviewPhase
    product_count: int = Field(ge=0)
    occurrence_count: int = Field(ge=0)
    top5_product_count: int = Field(ge=0)
    top10_product_count: int = Field(ge=0)
    top20_product_count: int = Field(ge=0)
    position_weighted_exposure: float = Field(ge=0.0)
    mean_position: float | None = Field(default=None, ge=1.0)
    label_present: bool
    label_nonzero: bool
    label_role: str | None
    evidence_source: str | None
    review_status: str | None
    nonzero_axis_count: int = Field(ge=0, le=7)
    guard_groups: tuple[str, ...] = ()
    in_knowledge_base: bool
    has_efficacy_text: bool
    recommendation_reason_count: int = Field(ge=0)
    positive_reason_count: int = Field(ge=0)
    negative_reason_count: int = Field(ge=0)


class IngredientPriorityAudit(BaseModel):
    """Counts behind the provisional, operationally meaningful ingredient set."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_version: Literal["ingredient-priority-audit-v1"] = AUDIT_CONTRACT_VERSION
    input_sha256: dict[str, str]
    thresholds: PriorityThresholds
    total_articles: int
    parse_complete_products: int
    physical_label_rows: int
    effective_labels: int
    catalog_unique_ingredients: int
    present_labeled_ingredients: int
    unlabeled_ingredients: int
    effective_nonzero_labels: int
    present_nonzero_labels: int
    configured_guard_keys: int
    present_guard_keys: int
    runtime_critical_ingredients: int
    priority_unlabeled_candidates: int
    priority_unlabeled_additional: int
    provisional_meaningful_ingredients: int
    nonzero_domain_prior_labels: int
    present_nonzero_domain_prior_labels: int
    domain_prior_reason_ingredients: int
    domain_prior_positive_reason_ingredients: int
    domain_prior_negative_reason_ingredients: int
    domain_review_d0: int
    domain_review_d1: int
    domain_review_d2: int
    unlabeled_review_u0: int
    review_queue_rows: int
    recommendation_cases: int
    recommendation_items: int
    rows: tuple[IngredientPriorityRow, ...]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl_strict(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw.strip():
            continue
        try:
            rows.append(json.loads(raw))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL row {path}:{line_number}: {exc}") from exc
    return rows


def _nonzero_axis_count(label: IngredientLabel | None) -> int:
    if label is None:
        return 0
    return sum(abs(getattr(label.axes, axis)) > 0.0 for axis in AXIS_KEYS)


def _position_weight(position: int) -> float:
    if position <= 5:
        return 1.0
    if position <= 10:
        return 0.7
    if position <= 20:
        return 0.4
    return 0.2


def _domain_review_phase(
    label: IngredientLabel,
    *,
    in_reasons: bool,
) -> Literal["D0", "D1", "D2"]:
    """Put recommendation-visible priors first, then high-risk policy shapes."""

    if in_reasons:
        return "D0"
    if label.role != "active" or label.axes.sensitivity < 0:
        return "D1"
    return "D2"


def audit_ingredient_priorities(
    project_root: Path | None = None,
) -> IngredientPriorityAudit:
    """Build a review queue from the current complete-parsed catalog snapshot."""

    root = (project_root or PROJECT_ROOT).resolve()
    ingredient_config_path = root / "config" / "ingredient_knowledge.yaml"
    survey_path = root / "config" / "survey.yaml"
    recommender_path = root / "config" / "recommender.yaml"
    articles_path = (
        root / "data" / "interim" / "oliveyoung_catalog" / "product_articles.jsonl"
    )
    labels_path = (
        root / "data" / "interim" / "ingredient_knowledge" / "axis_labels.jsonl"
    )
    knowledge_path = (
        root / "data" / "interim" / "ingredient_knowledge" / "knowledge_base.jsonl"
    )
    mfds_path = root / "공공데이터" / "ingredient_components_original.csv"
    tokenizer_source = Path(__file__).with_name("ingredient_knowledge.py")

    ingredient_config = load_config(ingredient_config_path)
    normalization = ingredient_config.get("normalization") or {}
    thresholds = PriorityThresholds.model_validate(
        ingredient_config.get("priority_review") or {}
    )
    vocabulary = build_vocabulary(
        knowledge_base=knowledge_path,
        survey_config=survey_path,
        mfds_dictionary=mfds_path,
        max_words=int(normalization.get("max_words_per_name", 4)),
    )
    labels = load_labels(labels_path)
    physical_label_rows = sum(
        bool(line.strip()) for line in labels_path.read_text(encoding="utf-8").splitlines()
    )

    survey = yaml.safe_load(survey_path.read_text(encoding="utf-8")) or {}
    guards: dict[str, set[str]] = defaultdict(set)
    for section in ("avoid_groups", "safety_exclusions"):
        for group, entry in (survey.get(section) or {}).items():
            for ingredient in entry.get("ingredients", ()):
                guards[normalize_identity(ingredient)].add(f"{section}:{group}")

    knowledge = {
        normalize_identity(row["ingredient_key"]): row
        for row in _read_jsonl_strict(knowledge_path)
    }
    stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "occurrences": 0,
            "products": 0,
            "top5": 0,
            "top10": 0,
            "top20": 0,
            "weighted": 0.0,
            "positions": [],
        }
    )
    complete_products = 0
    articles = _read_jsonl_strict(articles_path)
    for article in articles:
        parsed = tokenize_ingredients_detailed(
            article.get("ingredients_raw") or "", normalization, vocabulary
        )
        if not parsed.parse_complete:
            continue
        complete_products += 1
        per_product: dict[str, list[int]] = defaultdict(list)
        for position, token in enumerate(parsed.tokens, start=1):
            key = normalize_identity(token)
            if key:
                per_product[key].append(position)
        for key, positions in per_product.items():
            first = min(positions)
            current = stats[key]
            current["occurrences"] += len(positions)
            current["products"] += 1
            current["top5"] += int(first <= 5)
            current["top10"] += int(first <= 10)
            current["top20"] += int(first <= 20)
            current["weighted"] += _position_weight(first)
            current["positions"].extend(positions)

    recommender_config = load_recommender_config(recommender_path)
    products = build_catalog(root, recommender_config)
    reason_counts: Counter[str] = Counter()
    positive_counts: Counter[str] = Counter()
    negative_counts: Counter[str] = Counter()
    cases = [*build_matrix(), *optional_axis_cases()]
    recommendation_items = 0
    for case in cases:
        result = recommend(
            SkinProfile(**case["input"]), UserPreferences(), products, recommender_config
        )
        recommendation_items += len(result.items)
        for item in result.items:
            for token, _position, _axis, contribution in item.reasons:
                key = normalize_identity(token)
                reason_counts[key] += 1
                if contribution > 0:
                    positive_counts[key] += 1
                elif contribution < 0:
                    negative_counts[key] += 1

    catalog_keys = set(stats)
    present_nonzero = {
        key for key in catalog_keys if _nonzero_axis_count(labels.get(key)) > 0
    }
    present_guards = catalog_keys & set(guards)
    runtime_critical = present_nonzero | present_guards
    unlabeled = catalog_keys - set(labels)
    priority_candidates = {
        key
        for key in unlabeled
        if stats[key]["products"] >= thresholds.min_products
        or stats[key]["weighted"] >= thresholds.min_position_weighted_exposure
    }
    priority_additional = priority_candidates - runtime_critical
    domain_prior = {
        key
        for key, label in labels.items()
        if label.evidence_source == "domain_prior"
        and _nonzero_axis_count(label) > 0
    }

    phases: dict[str, ReviewPhase] = {}
    for key in domain_prior:
        phases[key] = _domain_review_phase(labels[key], in_reasons=key in reason_counts)
    for key in priority_additional:
        phases[key] = "U0"

    all_row_keys = catalog_keys | domain_prior
    rows: list[IngredientPriorityRow] = []
    for key in all_row_keys:
        current = stats.get(key) or {
            "occurrences": 0,
            "products": 0,
            "top5": 0,
            "top10": 0,
            "top20": 0,
            "weighted": 0.0,
            "positions": [],
        }
        label = labels.get(key)
        knowledge_row = knowledge.get(key) or {}
        positions = current["positions"]
        rows.append(
            IngredientPriorityRow(
                ingredient_key=key,
                review_phase=phases.get(key, "none"),
                product_count=current["products"],
                occurrence_count=current["occurrences"],
                top5_product_count=current["top5"],
                top10_product_count=current["top10"],
                top20_product_count=current["top20"],
                position_weighted_exposure=round(current["weighted"], 6),
                mean_position=(
                    round(statistics.mean(positions), 6) if positions else None
                ),
                label_present=label is not None,
                label_nonzero=_nonzero_axis_count(label) > 0,
                label_role=label.role if label else None,
                evidence_source=label.evidence_source if label else None,
                review_status=label.review_status if label else None,
                nonzero_axis_count=_nonzero_axis_count(label),
                guard_groups=tuple(sorted(guards.get(key, ()))),
                in_knowledge_base=bool(knowledge_row),
                has_efficacy_text=bool(knowledge_row.get("has_efficacy_text")),
                recommendation_reason_count=reason_counts[key],
                positive_reason_count=positive_counts[key],
                negative_reason_count=negative_counts[key],
            )
        )

    phase_order = {"D0": 0, "D1": 1, "D2": 2, "U0": 3, "none": 4}
    rows.sort(
        key=lambda row: (
            phase_order[row.review_phase],
            -row.recommendation_reason_count,
            -row.position_weighted_exposure,
            -row.product_count,
            row.ingredient_key,
        )
    )
    phase_counts = Counter(row.review_phase for row in rows)
    effective_nonzero = {
        key for key, label in labels.items() if _nonzero_axis_count(label) > 0
    }

    input_paths = {
        "articles": articles_path,
        "labels": labels_path,
        "knowledge": knowledge_path,
        "mfds_dictionary": mfds_path,
        "ingredient_config": ingredient_config_path,
        "survey_config": survey_path,
        "recommender_config": recommender_path,
        "tokenizer_source": tokenizer_source,
    }
    return IngredientPriorityAudit(
        input_sha256={name: _sha256(path) for name, path in input_paths.items()},
        thresholds=thresholds,
        total_articles=len(articles),
        parse_complete_products=complete_products,
        physical_label_rows=physical_label_rows,
        effective_labels=len(labels),
        catalog_unique_ingredients=len(catalog_keys),
        present_labeled_ingredients=len(catalog_keys & set(labels)),
        unlabeled_ingredients=len(unlabeled),
        effective_nonzero_labels=len(effective_nonzero),
        present_nonzero_labels=len(present_nonzero),
        configured_guard_keys=len(guards),
        present_guard_keys=len(present_guards),
        runtime_critical_ingredients=len(runtime_critical),
        priority_unlabeled_candidates=len(priority_candidates),
        priority_unlabeled_additional=len(priority_additional),
        provisional_meaningful_ingredients=len(runtime_critical | priority_candidates),
        nonzero_domain_prior_labels=len(domain_prior),
        present_nonzero_domain_prior_labels=len(domain_prior & catalog_keys),
        domain_prior_reason_ingredients=len(domain_prior & set(reason_counts)),
        domain_prior_positive_reason_ingredients=len(
            domain_prior & set(positive_counts)
        ),
        domain_prior_negative_reason_ingredients=len(
            domain_prior & set(negative_counts)
        ),
        domain_review_d0=phase_counts["D0"],
        domain_review_d1=phase_counts["D1"],
        domain_review_d2=phase_counts["D2"],
        unlabeled_review_u0=phase_counts["U0"],
        review_queue_rows=sum(phase_counts[phase] for phase in ("D0", "D1", "D2", "U0")),
        recommendation_cases=len(cases),
        recommendation_items=recommendation_items,
        rows=tuple(rows),
    )
