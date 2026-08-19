"""Request-time filtering and score-weight construction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from cosmetic.recommender.catalog import Product, category_group
from cosmetic.recommender.schema import SkinProfile, UserPreferences


def build_weights(
    profile: SkinProfile,
    preferences: UserPreferences,
    config: Mapping[str, Any],
) -> dict[str, float]:
    weights = profile.rule_weights(
        age_prior=float(config.get("default_age_prior", 0.0))
    )
    weights["sensitivity"] = preferences.sensitivity_weight()
    return weights


def _passes_budget(
    product: Product,
    preferences: UserPreferences,
    ceiling: int | None,
) -> bool:
    if product.price is None:
        return True
    if preferences.budget_min is not None and product.price < preferences.budget_min:
        return False
    return ceiling is None or product.price <= ceiling


def apply_filters(
    products: Sequence[Product],
    preferences: UserPreferences,
    *,
    budget_ceiling: int | None,
    config: Mapping[str, Any],
    exclusions: Mapping[str, frozenset[str]],
) -> tuple[list[Product], list[str]]:
    if set(exclusions) != {"preference", "safety"}:
        raise ValueError("exclusions must contain preference and safety sets")
    banned = exclusions["preference"] | exclusions["safety"]
    wanted_groups = set(preferences.categories)

    applied: list[str] = []
    if exclusions["safety"]:
        applied.append("safety")
    if exclusions["preference"]:
        applied.extend(f"avoid:{group}" for group in preferences.avoid_groups)
    if budget_ceiling is not None or preferences.budget_min is not None:
        applied.append("budget")
    if wanted_groups:
        applied.append("category")

    survivors: list[Product] = []
    for product in products:
        if not product.ingredient_parse_complete:
            continue
        if banned & product.ingredient_keys:
            continue
        if not _passes_budget(product, preferences, budget_ceiling):
            continue
        group = category_group(product.category, config)
        if group is None or (wanted_groups and group not in wanted_groups):
            continue
        survivors.append(product)
    return survivors, applied
