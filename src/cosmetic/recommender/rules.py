"""Rule-based recommendation engine.

Filters cut the candidate set, then scoring ranks what survives.  The order
matters: scoring first and filtering after would let a product containing a
declared allergen reach the top of the list before being removed.

The engine is deterministic — the same inputs always produce the same output —
so every recommendation can be traced back to the ingredients and weights that
produced it.  That traceability is why product selection stays here and never
moves to an LLM.

Design rationale: ``docs/04_recommendation_design.md`` section 4.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from cosmetic.preprocess.ingredient_labels import AXIS_KEYS
from cosmetic.recommender.catalog import (
    Product,
    category_group,
    load_recommender_config,
    price_tiers,
)
from cosmetic.recommender.schema import SkinProfile, UserPreferences
from cosmetic.recommender.survey import excluded_ingredients, relaxation_policy


class RecommendedProduct(BaseModel):
    """One ranked product with the evidence that put it there."""

    model_config = ConfigDict(frozen=True)

    product_id: str
    name: str
    brand: str
    category: str
    group: str
    price: int | None
    url: str
    score: float
    price_tier: str
    labeled_ratio: float
    #: Ingredients that moved this user's score, as
    #: ``(ingredient, position, dominant_axis, weighted_contribution)``.
    reasons: tuple[tuple[str, int, str, float], ...]


class Recommendation(BaseModel):
    """Engine output, including why the candidate set ended up this size."""

    model_config = ConfigDict(frozen=True)

    items: tuple[RecommendedProduct, ...] = ()
    applied_filters: tuple[str, ...] = ()
    relaxed: tuple[str, ...] = ()
    candidates_before: int = 0
    candidates_after: int = 0
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    warnings: tuple[str, ...] = ()
    retake_requested: bool = False


def build_weights(
    profile: SkinProfile,
    prefs: UserPreferences,
    config: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Merge the two inputs into one weight vector.

    Six axes come from the image; ``sensitivity`` cannot be observed in a photo
    and comes from the survey instead.  This is the single point where the two
    contracts meet.
    """

    settings = config or load_recommender_config()
    weights = profile.rule_weights(age_prior=float(settings.get("default_age_prior", 0.0)))
    weights["sensitivity"] = prefs.sensitivity_weight()
    return weights


def _passes_budget(product: Product, prefs: UserPreferences, ceiling: int | None) -> bool:
    if product.price is None:
        return True  # unknown price is not evidence of being too expensive
    if prefs.budget_min is not None and product.price < prefs.budget_min:
        return False
    return ceiling is None or product.price <= ceiling


def apply_filters(
    products: Sequence[Product],
    prefs: UserPreferences,
    *,
    budget_ceiling: int | None,
    config: Mapping[str, Any] | None = None,
    exclusions: Mapping[str, frozenset[str]] | None = None,
) -> tuple[list[Product], list[str]]:
    """Drop products the user must not or cannot buy.

    Safety exclusions and preference exclusions are looked up separately so a
    later relaxation pass cannot confuse the two.
    """

    settings = config or load_recommender_config()
    excluded = dict(exclusions) if exclusions is not None else excluded_ingredients(prefs)
    if set(excluded) != {"preference", "safety"}:
        raise ValueError("exclusions must contain preference and safety sets")
    banned = excluded["preference"] | excluded["safety"]
    wanted_groups = set(prefs.categories)

    applied: list[str] = []
    if excluded["safety"]:
        applied.append("safety")
    if excluded["preference"]:
        applied.extend(f"avoid:{group}" for group in prefs.avoid_groups)
    if budget_ceiling is not None or prefs.budget_min is not None:
        applied.append("budget")
    if wanted_groups:
        applied.append("category")
    if any(not product.ingredient_parse_complete for product in products):
        applied.append("ingredient_parse_complete")

    survivors: list[Product] = []
    for product in products:
        if not product.ingredient_parse_complete:
            continue
        if banned & product.ingredient_keys:
            continue
        if not _passes_budget(product, prefs, budget_ceiling):
            continue
        group = category_group(product.category, settings)
        if group is None:
            continue  # outside the approved routine steps
        if wanted_groups and group not in wanted_groups:
            continue
        survivors.append(product)
    return survivors, applied


def _tier_of(price: int | None, cuts: tuple[int, int] | None) -> str:
    if price is None or cuts is None:
        return "unknown"
    low, high = cuts
    if price <= low:
        return "low"
    return "mid" if price <= high else "high"


def _pick_top(
    ranked: Sequence[tuple[Product, float]],
    limit: int,
    cuts: tuple[int, int] | None,
    *,
    spread_prices: bool,
    limit_brands: bool,
    max_per_brand: int,
) -> list[tuple[Product, float, str]]:
    """Take the best products, preferring one per price tier and per brand.

    Diversity is a preference, not a constraint: if the filters left too few
    candidates the engine fills the remaining slots by score alone rather than
    returning fewer products than asked for.
    """

    chosen: list[tuple[Product, float, str]] = []
    used_tiers: set[str] = set()
    brand_counts: dict[str, int] = {}

    def brand_ok(product: Product) -> bool:
        if not limit_brands or not product.brand:
            return True
        return brand_counts.get(product.brand, 0) < max_per_brand

    for product, score in ranked:
        if len(chosen) >= limit:
            break
        tier = _tier_of(product.price, cuts)
        if spread_prices and tier in used_tiers:
            continue
        if not brand_ok(product):
            continue
        chosen.append((product, score, tier))
        used_tiers.add(tier)
        brand_counts[product.brand] = brand_counts.get(product.brand, 0) + 1

    if len(chosen) < limit:
        picked = {p.product_id for p, _, _ in chosen}
        for product, score in ranked:
            if len(chosen) >= limit:
                break
            if product.product_id in picked:
                continue
            chosen.append((product, score, _tier_of(product.price, cuts)))
    return chosen


def recommend(
    profile: SkinProfile,
    prefs: UserPreferences,
    products: Sequence[Product],
    config: Mapping[str, Any] | None = None,
) -> Recommendation:
    """Rank the catalog for one person."""

    settings = dict(config or load_recommender_config())
    policy = relaxation_policy()
    output = settings["output"]
    limits = settings["relaxation"]
    warnings: list[str] = []

    # A poor frame produces axis values that look confident but are not.
    if not profile.is_trusted:
        return Recommendation(
            retake_requested=True,
            candidates_before=len(products),
            warnings=("image_quality_too_low",),
        )

    ceiling = prefs.budget_max
    survivors, applied = apply_filters(products, prefs, budget_ceiling=ceiling, config=settings)
    relaxed: list[str] = []

    if len(survivors) < int(limits["min_candidates"]) and ceiling is not None:
        ceiling = int(ceiling * float(limits["budget_relax_ratio"]))
        survivors, applied = apply_filters(
            products, prefs, budget_ceiling=ceiling, config=settings
        )
        relaxed.append("budget_max")
        warnings.append("budget_relaxed_to_fill_results")

    if not survivors:
        return Recommendation(
            applied_filters=tuple(applied),
            relaxed=tuple(relaxed),
            candidates_before=len(products),
            candidates_after=0,
            warnings=tuple([*warnings, "no_candidates_after_filters"]),
        )

    weights = build_weights(profile, prefs, settings)
    scored = [(product, product.score(weights)) for product in survivors]

    by_group: dict[str, list[tuple[Product, float]]] = {}
    for product, score in scored:
        group = category_group(product.category, settings)
        if group is not None:
            by_group.setdefault(group, []).append((product, score))

    items: list[RecommendedProduct] = []
    for group in output["category_groups"]:
        ranked = sorted(by_group.get(group, []), key=lambda pair: -pair[1])
        if not ranked:
            warnings.append(f"no_candidates_in_group:{group}")
            continue
        cuts = price_tiers((p for p, _ in ranked), settings)
        picks = _pick_top(
            ranked,
            int(output["top_n_per_category"]),
            cuts,
            spread_prices=len(ranked) >= int(limits["min_candidates_for_price_spread"]),
            limit_brands=len(ranked) >= int(limits["min_candidates_for_brand_limit"]),
            max_per_brand=int(output["max_per_brand"]),
        )
        for product, score, tier in picks:
            items.append(
                RecommendedProduct(
                    product_id=product.product_id,
                    name=product.name,
                    brand=product.brand,
                    category=product.category,
                    group=group,
                    price=product.price,
                    url=product.url,
                    score=round(score, 4),
                    price_tier=tier,
                    labeled_ratio=round(product.labeled_ratio, 4),
                    reasons=product.top_reasons(weights),
                )
            )

    confidence = _confidence(items, settings)
    if confidence < float(settings["confidence"]["warn_below"]):
        warnings.append("low_ingredient_label_coverage")

    return Recommendation(
        items=tuple(items),
        applied_filters=tuple(applied),
        relaxed=tuple(relaxed),
        candidates_before=len(products),
        candidates_after=len(survivors),
        confidence=confidence,
        warnings=tuple(warnings),
    )


def _confidence(items: Sequence[RecommendedProduct], settings: Mapping[str, Any]) -> float:
    """How much of the recommended products' ingredients carry labels."""

    if not items:
        return 0.0
    full = float(settings["confidence"]["min_labeled_ratio_for_full"])
    mean_ratio = sum(item.labeled_ratio for item in items) / len(items)
    return round(min(mean_ratio / full, 1.0), 4)
