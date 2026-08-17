"""Build the existing rule-engine input from the verified G2 Parquet file.

The older catalog builder reads crawler JSONL and tokenizes ingredients again.
G2.5 must instead use the 1,439 representatives that already passed the G2
gate.  This module is the small adapter between those rows and the unchanged
``Product``/``recommend`` functions.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from cosmetic.preprocess.ingredient_identity import IngredientIdentity, file_sha256
from cosmetic.preprocess.ingredient_labels import AXIS_KEYS, IngredientLabel
from cosmetic.preprocess.products_handoff import PARQUET_SCHEMA, ProductsManifest
from cosmetic.recommender.catalog import Product, position_weight
from cosmetic.recommender.rules import Recommendation, recommend
from cosmetic.recommender.schema import SkinProfile, UserPreferences


RESOLVED_IDENTITY_STATUSES = {
    "exact_standard",
    "approved_synonym",
    "approved_observed_repair",
}


class ImpactCase(BaseModel):
    """The two fixture fields used by the impact audit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(min_length=1)
    input: dict[str, Any]


class RecommendationSlot(BaseModel):
    """One stable comparison position within a recommendation group."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    group: str
    rank: int = Field(ge=1)
    product_id: str
    score: float
    reasons: tuple[tuple[str, int, str, float], ...]


class CaseSnapshot(BaseModel):
    """Compact output of one 34-case recommendation run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    slots: tuple[RecommendationSlot, ...]


class ImpactCounts(BaseModel):
    """How much one label change moved the fixed recommendation matrix."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    changed_cases: int = Field(ge=0)
    changed_order_groups: int = Field(ge=0)
    changed_membership_groups: int = Field(ge=0)
    changed_top1_groups: int = Field(ge=0)
    changed_product_slots: int = Field(ge=0)
    changed_score_slots: int = Field(ge=0)
    changed_reason_slots: int = Field(ge=0)

    @property
    def changes_ranking(self) -> bool:
        """Whether any product order or membership changed."""

        return bool(self.changed_order_groups)


def load_handoff_rows(parquet_path: Path, manifest_path: Path) -> tuple[dict[str, Any], ...]:
    """Verify the G2 handoff and return rows in its deterministic order."""

    manifest = ProductsManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    actual_sha = file_sha256(parquet_path)
    if actual_sha != manifest.parquet_sha256:
        raise ValueError("products.parquet SHA does not match its manifest")

    table = pq.read_table(parquet_path)
    if not table.schema.equals(PARQUET_SCHEMA, check_metadata=False):
        raise ValueError("products.parquet schema does not match G2 contract")
    if table.num_rows != manifest.parquet_rows:
        raise ValueError("products.parquet row count does not match its manifest")

    rows = tuple(table.to_pylist())
    product_ids: set[str] = set()
    for row_number, row in enumerate(rows, start=1):
        product_id = row["product_id"]
        if product_id in product_ids:
            raise ValueError(f"duplicate product_id in G2 row {row_number}: {product_id}")
        product_ids.add(product_id)
        if row["ingredient_parse_complete"] is not True:
            raise ValueError(f"G2 representative has incomplete ingredients: {product_id}")
        tokens = row["main_ingredient_tokens"]
        if not tokens:
            raise ValueError(f"G2 representative has no ingredient tokens: {product_id}")
        positions = [token["position"] for token in tokens]
        if positions != list(range(1, len(tokens) + 1)):
            raise ValueError(f"ingredient token positions are not contiguous: {product_id}")
        if any(not token["normalized_key"].strip() for token in tokens):
            raise ValueError(f"blank normalized ingredient key: {product_id}")
    return rows


def load_impact_cases(fixture_path: Path) -> tuple[ImpactCase, ...]:
    """Load the 27 main and 7 optional-axis fixtures, excluding edge cases."""

    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    raw_cases = [*payload.get("cases", ()), *payload.get("optional_axis_cases", ())]
    cases = tuple(
        ImpactCase(case_id=row["case_id"], input=row["input"])
        for row in raw_cases
    )
    identifiers = [case.case_id for case in cases]
    if len(cases) != 34 or len(set(identifiers)) != len(identifiers):
        raise ValueError("impact fixture must contain 34 unique cases")
    return cases


def _identity_lookup(
    identities: Sequence[IngredientIdentity],
) -> dict[str, IngredientIdentity]:
    lookup: dict[str, IngredientIdentity] = {}
    for identity in identities:
        if identity.observed_key in lookup:
            raise ValueError(f"duplicate identity row: {identity.observed_key}")
        resolved = identity.status in RESOLVED_IDENTITY_STATUSES
        if resolved != bool(identity.canonical_key):
            raise ValueError(f"identity status/canonical mismatch: {identity.observed_key}")
        lookup[identity.observed_key] = identity
    return lookup


def _resolved_key(identity: IngredientIdentity) -> str:
    """Use a canonical key only after an exact, unambiguous decision."""

    return identity.canonical_key or identity.observed_key


def _canonical_price(row: Mapping[str, Any]) -> int | None:
    sale = row["price_sale"]
    return sale if sale is not None else row["price_original"]


def build_parquet_products(
    rows: Sequence[Mapping[str, Any]],
    labels: Mapping[str, IngredientLabel],
    identities: Sequence[IngredientIdentity],
    config: Mapping[str, Any],
) -> tuple[Product, ...]:
    """Translate G2 rows using the same score arithmetic as ``build_catalog``."""

    identity_by_observed = _identity_lookup(identities)
    bands = config["position_weights"]
    normalization = config.get("score_normalization", "sqrt")
    products: list[Product] = []

    for row in rows:
        totals = dict.fromkeys(AXIS_KEYS, 0.0)
        ingredient_keys: set[str] = set()
        notable: list[tuple[str, int, tuple[float, ...]]] = []
        seen_notable: set[str] = set()
        labeled_occurrences = 0
        tokens = row["main_ingredient_tokens"]

        for token in tokens:
            observed = token["normalized_key"]
            identity = identity_by_observed.get(observed)
            if identity is None:
                raise ValueError(f"missing identity decision for observed key: {observed}")
            key = _resolved_key(identity)
            ingredient_keys.add(observed)
            ingredient_keys.add(key)

            # Unresolved identities are retained for exact hard filters but are
            # not allowed to inherit a scoring label by coincidence.
            label = labels.get(key) if identity.canonical_key else None
            if label is None:
                continue
            labeled_occurrences += 1
            weight = position_weight(token["position"], bands)
            vector = tuple(
                getattr(label.axes, axis) * weight for axis in AXIS_KEYS
            )
            for axis, value in zip(AXIS_KEYS, vector):
                totals[axis] += value
            if key not in seen_notable and any(abs(value) >= 0.15 for value in vector):
                seen_notable.add(key)
                notable.append((key, token["position"], vector))

        divisor = 1.0
        if labeled_occurrences:
            if normalization == "sqrt":
                divisor = labeled_occurrences**0.5
            elif normalization == "count":
                divisor = float(labeled_occurrences)
            elif normalization != "none":
                raise ValueError(f"unsupported score normalization: {normalization}")

        products.append(
            Product(
                product_id=row["product_id"],
                name=row["name"],
                brand=row["brand"],
                category=row["category"],
                price=_canonical_price(row),
                url=row["url"],
                axes=tuple(totals[axis] / divisor for axis in AXIS_KEYS),
                ingredient_keys=frozenset(ingredient_keys),
                labeled_ratio=labeled_occurrences / len(tokens),
                notable=tuple(notable),
                ingredient_parse_complete=True,
                ingredient_parse_warnings=tuple(row["ingredient_parse_warnings"]),
                unresolved_ingredient_fragments=(),
            )
        )
    return tuple(products)


def run_impact_cases(
    products: Sequence[Product],
    cases: Sequence[ImpactCase],
    config: Mapping[str, Any],
) -> tuple[CaseSnapshot, ...]:
    """Run the unchanged rule engine and retain only comparison fields."""

    snapshots: list[CaseSnapshot] = []
    for case in cases:
        result: Recommendation = recommend(
            SkinProfile(**case.input), UserPreferences(), products, config
        )
        group_ranks: dict[str, int] = {}
        slots: list[RecommendationSlot] = []
        for item in result.items:
            rank = group_ranks.get(item.group, 0) + 1
            group_ranks[item.group] = rank
            slots.append(
                RecommendationSlot(
                    group=item.group,
                    rank=rank,
                    product_id=item.product_id,
                    score=item.score,
                    reasons=item.reasons,
                )
            )
        snapshots.append(CaseSnapshot(case_id=case.case_id, slots=tuple(slots)))
    return tuple(snapshots)


def compare_impact(
    before: Sequence[CaseSnapshot], after: Sequence[CaseSnapshot]
) -> ImpactCounts:
    """Compare recommendations by ``case + group + rank`` rather than list index."""

    before_cases = {case.case_id: case for case in before}
    after_cases = {case.case_id: case for case in after}
    if set(before_cases) != set(after_cases):
        raise ValueError("before/after impact cases differ")

    changed_cases = 0
    changed_order_groups = 0
    changed_membership_groups = 0
    changed_top1_groups = 0
    changed_product_slots = 0
    changed_score_slots = 0
    changed_reason_slots = 0

    for case_id in sorted(before_cases):
        before_slots = before_cases[case_id].slots
        after_slots = after_cases[case_id].slots
        before_by_group: dict[str, list[RecommendationSlot]] = {}
        after_by_group: dict[str, list[RecommendationSlot]] = {}
        for slot in before_slots:
            before_by_group.setdefault(slot.group, []).append(slot)
        for slot in after_slots:
            after_by_group.setdefault(slot.group, []).append(slot)

        case_changed = False
        for group in sorted(set(before_by_group) | set(after_by_group)):
            old = before_by_group.get(group, [])
            new = after_by_group.get(group, [])
            old_ids = tuple(slot.product_id for slot in old)
            new_ids = tuple(slot.product_id for slot in new)
            if old_ids != new_ids:
                changed_order_groups += 1
                case_changed = True
            if set(old_ids) != set(new_ids):
                changed_membership_groups += 1
            if (old_ids[:1] or ()) != (new_ids[:1] or ()):
                changed_top1_groups += 1

        old_lookup = {(slot.group, slot.rank): slot for slot in before_slots}
        new_lookup = {(slot.group, slot.rank): slot for slot in after_slots}
        for key in set(old_lookup) | set(new_lookup):
            old = old_lookup.get(key)
            new = new_lookup.get(key)
            if old is None or new is None or old.product_id != new.product_id:
                changed_product_slots += 1
                continue
            changed_score_slots += int(old.score != new.score)
            changed_reason_slots += int(old.reasons != new.reasons)
        changed_cases += int(case_changed)

    return ImpactCounts(
        changed_cases=changed_cases,
        changed_order_groups=changed_order_groups,
        changed_membership_groups=changed_membership_groups,
        changed_top1_groups=changed_top1_groups,
        changed_product_slots=changed_product_slots,
        changed_score_slots=changed_score_slots,
        changed_reason_slots=changed_reason_slots,
    )
