"""Final deterministic Top-3 recommender over the G3 SQLite read model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from cosmetic.preprocess.ingredient_labels import AXIS_KEYS
from cosmetic.recommender.catalog import Product, category_group
from cosmetic.recommender.g5_contract import (
    ExplanationEvidence,
    G5Policy,
    G5Recommendation,
    G5RecommendedProduct,
    load_g5_policy,
)
from cosmetic.recommender.input_contract import ResolvedUserProfile
from cosmetic.recommender.rules import apply_filters, build_weights
from cosmetic.recommender.sqlite_runtime import (
    RuntimeCatalog,
    RuntimeIngredientAttribution,
    load_sqlite_runtime,
)


def _positive_evidence(
    attribution: RuntimeIngredientAttribution,
    weights: Mapping[str, float],
    policy: G5Policy,
) -> ExplanationEvidence | None:
    """Return one directly positive, externally reviewed ingredient reason."""

    if attribution.review_status not in policy.explanation.allowed_review_statuses:
        return None
    if not (
        attribution.revision_id
        and attribution.evidence_summary
        and attribution.evidence_urls
    ):
        return None
    per_axis = [
        value * float(weights.get(axis, 0.0))
        for axis, value in zip(AXIS_KEYS, attribution.axes)
    ]
    net_contribution = sum(per_axis)
    # A positive component on one axis must not hide a larger negative effect
    # on another axis.  The ingredient is explainable only when its net effect
    # for this request is positive; G6 may then name its strongest positive axis.
    if net_contribution <= 0.0:
        return None
    positive = [(value, axis) for axis, value in zip(AXIS_KEYS, per_axis) if value > 0.0]
    if not positive:
        return None
    _axis_contribution, axis = max(positive, key=lambda pair: (pair[0], pair[1]))
    limitations = (
        "성분 근거이며 실제 완제품의 농도·제형 효과를 그대로 보장하지 않습니다.",
    )
    if attribution.note:
        limitations = (*limitations, attribution.note)
    return ExplanationEvidence(
        evidence_id=attribution.revision_id,
        ingredient_key=attribution.ingredient_key,
        display_name=attribution.display_name,
        position=attribution.position,
        axis=axis,
        positive_contribution=round(net_contribution, 6),
        review_status=attribution.review_status,
        evidence_summary=attribution.evidence_summary,
        evidence_urls=attribution.evidence_urls,
        limitations=limitations,
    )


def _evidence_for(
    product_id: str,
    weights: Mapping[str, float],
    runtime: RuntimeCatalog,
    policy: G5Policy,
) -> tuple[ExplanationEvidence, ...]:
    evidence = [
        item
        for attribution in runtime.attributions[product_id]
        if (item := _positive_evidence(attribution, weights, policy)) is not None
    ]
    evidence.sort(
        key=lambda item: (
            -item.positive_contribution,
            item.position,
            item.ingredient_key,
            item.evidence_id,
        )
    )
    # An ingredient may occur more than once in a bundled INCI list.  The
    # runtime keeps the first occurrence, and this second guard keeps an
    # evidence ID from being repeated if source metadata are ever shared.
    unique: list[ExplanationEvidence] = []
    seen: set[str] = set()
    for item in evidence:
        if item.evidence_id in seen:
            continue
        seen.add(item.evidence_id)
        unique.append(item)
        if len(unique) >= policy.explanation.max_evidence_per_product:
            break
    return tuple(unique)


def _rank_group(
    products: Sequence[Product],
    weights: Mapping[str, float],
    evidence: Mapping[str, tuple[ExplanationEvidence, ...]],
) -> list[tuple[Product, float]]:
    eligible = [product for product in products if evidence.get(product.product_id)]
    return sorted(
        ((product, product.score(weights)) for product in eligible),
        key=lambda pair: (-pair[1], -pair[0].labeled_ratio, pair[0].product_id),
    )


def _pick_brand_diverse(
    ranked_groups: Sequence[tuple[str, Sequence[tuple[Product, float]], int]],
    max_per_brand: int,
) -> list[tuple[str, Product, float]]:
    """Prefer distinct brands, then deterministically fill any open slot."""

    chosen: list[tuple[str, Product, float]] = []
    brand_counts: dict[str, int] = {}
    chosen_ids: set[str] = set()
    for group, ranked, limit in ranked_groups:
        group_picks: list[tuple[Product, float]] = []
        for product, score in ranked:
            if len(group_picks) >= limit:
                break
            if product.brand and brand_counts.get(product.brand, 0) >= max_per_brand:
                continue
            group_picks.append((product, score))
            chosen_ids.add(product.product_id)
            if product.brand:
                brand_counts[product.brand] = brand_counts.get(product.brand, 0) + 1
        if len(group_picks) < limit:
            for product, score in ranked:
                if len(group_picks) >= limit:
                    break
                if product.product_id in chosen_ids:
                    continue
                group_picks.append((product, score))
                chosen_ids.add(product.product_id)
        chosen.extend((group, product, score) for product, score in group_picks)
    return chosen


def recommend_top3(
    resolved: ResolvedUserProfile,
    runtime: RuntimeCatalog | None = None,
    policy: G5Policy | None = None,
) -> G5Recommendation:
    """Return at most three explainable products or fail before SQLite scoring."""

    profile, preferences = resolved.recommendation_inputs()
    catalog = runtime or load_sqlite_runtime()
    selected_policy = policy or load_g5_policy()
    settings: dict[str, Any] = catalog.recommender_config
    exclusions = catalog.exclusions_for(preferences)
    survivors, applied = apply_filters(
        catalog.products,
        preferences,
        budget_ceiling=preferences.budget_max,
        config=settings,
        exclusions=exclusions,
    )
    weights = build_weights(profile, preferences, settings)
    evidence = {
        product.product_id: _evidence_for(product.product_id, weights, catalog, selected_policy)
        for product in survivors
    }
    by_group: dict[str, list[Product]] = {
        group: [] for group in selected_policy.all_routine_groups
    }
    for product in survivors:
        group = category_group(product.category, settings)
        if group in by_group:
            by_group[group].append(product)

    requested = tuple(preferences.categories)
    if len(requested) > 1 or any(group not in by_group for group in requested):
        raise ValueError("G5 accepts one routine group or all groups")
    if requested:
        groups = ((requested[0], selected_policy.selected_group_limit),)
    else:
        groups = tuple((group, 1) for group in selected_policy.all_routine_groups)

    ranked_groups: list[tuple[str, list[tuple[Product, float]], int]] = []
    warnings: list[str] = []
    for group, limit in groups:
        ranked = _rank_group(by_group[group], weights, evidence)
        ranked_groups.append((group, ranked, limit))
        if not ranked:
            warnings.append(f"no_explainable_candidates_in_group:{group}")
    picked = _pick_brand_diverse(ranked_groups, selected_policy.max_per_brand)

    items: list[G5RecommendedProduct] = []
    for rank, (group, product, score) in enumerate(picked, start=1):
        fact = catalog.product_facts[product.product_id]
        items.append(
            G5RecommendedProduct(
                rank=rank,
                product_id=product.product_id,
                name=product.name,
                brand=product.brand,
                category=product.category,
                group=group,
                price=product.price,
                price_observed_at=fact.price_observed_at,
                url=product.url,
                image_url=fact.image_url,
                usage_raw=fact.usage_raw,
                precautions_raw=fact.precautions_raw,
                score=round(score, 6),
                labeled_ratio=round(product.labeled_ratio, 6),
                evidence=evidence[product.product_id],
            )
        )

    if not items:
        warnings.append("no_candidates_after_filters_and_evidence")
    return G5Recommendation(
        status="ready" if items else "no_candidates",
        items=tuple(items),
        applied_filters=tuple(applied),
        candidates_before=len(catalog.products),
        candidates_after=len(survivors),
        warnings=tuple(warnings),
    )
