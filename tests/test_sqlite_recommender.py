"""G5 integration tests over the frozen G3 SQLite read model."""

from __future__ import annotations

import json
import csv
from dataclasses import replace
from pathlib import Path

import pytest

from cosmetic.preprocess.ingredient_labels import AXIS_KEYS
from cosmetic.recommender.catalog import Product
from cosmetic.recommender.g5_recommender import recommend_top3
from cosmetic.recommender.input_adapter import resolve_user_profile
from cosmetic.recommender.sqlite_runtime import (
    RuntimeCatalog,
    RuntimeIngredientAttribution,
    RuntimeProductFact,
    load_sqlite_runtime,
)
from cosmetic.preprocess.ingredient_identity import IngredientIdentity
from cosmetic.preprocess.ingredient_labels import load_labels
from cosmetic.preprocess.ingredient_parquet_catalog import (
    build_parquet_products,
    load_handoff_rows,
)


FIXTURES = Path(__file__).parent / "fixtures"
NORMAL_GOLDEN_IDS = (
    "A000000161571",
    "A000000206874",
    "A000000145835",
)
STRICT_SERUM_GOLDEN_IDS = (
    "A000000147077",
    "A000000235580",
    "A000000251844",
)


def _payload(name: str = "g4_input_normal.json") -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _strict_serum_payload() -> dict:
    payload = _payload()
    payload["survey"].update(
        {
            "avoid_groups": ["fragrance", "alcohol", "essential_oil", "acid"],
            "safety_status": [
                "pregnant_or_nursing",
                "under_dermatological_care",
            ],
            "routine_step": "serum",
            "budget": "under_10000",
        }
    )
    return payload


@pytest.fixture(scope="module")
def runtime() -> RuntimeCatalog:
    return load_sqlite_runtime()


def _assert_grounded_positive_evidence(result) -> None:
    assert result.items
    for item in result.items:
        assert item.evidence
        assert all(evidence.review_status == "source_checked" for evidence in item.evidence)
        assert all(evidence.positive_contribution > 0 for evidence in item.evidence)
        assert all(evidence.evidence_id for evidence in item.evidence)
        assert all(evidence.evidence_urls for evidence in item.evidence)


def test_runtime_restores_frozen_counts_config_and_exact_exclusions(
    runtime: RuntimeCatalog,
) -> None:
    assert len(runtime.products) == 1_439
    assert len(runtime.product_facts) == 1_439
    assert len(runtime.attributions) == 1_439
    assert len({product.product_id for product in runtime.products}) == 1_439
    assert runtime.manifest["table_row_counts"]["products"] == 1_439
    assert runtime.recommender_config["contract_version"] == "recommender-v1"
    assert runtime.recommender_config["score_normalization"] == "sqrt"
    assert runtime.recommender_config["position_weights"] == [
        {"max_index": 5, "weight": 1.0},
        {"max_index": 10, "weight": 0.7},
        {"max_index": 20, "weight": 0.4},
        {"max_index": None, "weight": 0.2},
    ]
    assert {
        key: len(values) for key, values in runtime.rule_observed_keys.items()
    } == {
        ("avoid", "acid"): 8,
        ("avoid", "alcohol"): 2,
        ("avoid", "essential_oil"): 10,
        ("avoid", "fragrance"): 13,
        ("safety", "pregnant_or_nursing"): 8,
        ("safety", "under_dermatological_care"): 8,
    }


def test_runtime_scoring_matches_the_frozen_parquet_adapter(
    runtime: RuntimeCatalog,
) -> None:
    root = Path(__file__).parents[1]
    rows = load_handoff_rows(
        root / "data" / "processed" / "products.parquet",
        root / "data" / "processed" / "products.manifest.json",
    )
    labels = load_labels(root / "data" / "processed" / "ingredient_labels_g25.jsonl")
    with (root / "data" / "processed" / "ingredient_identity.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        identities = tuple(
            IngredientIdentity(
                observed_key=row["observed_key"],
                canonical_key=row["canonical_key"] or None,
                status=row["status"],
                source=row["source"],
                candidates=tuple(json.loads(row["candidates"] or "[]")),
                present_in_parquet=row["present_in_parquet"].lower() == "true",
            )
            for row in csv.DictReader(handle)
        )
    expected = {
        product.product_id: product
        for product in build_parquet_products(
            rows,
            labels,
            identities,
            runtime.recommender_config,
        )
    }
    actual = {product.product_id: product for product in runtime.products}

    assert tuple(actual) == tuple(sorted(expected))
    for product_id in (
        "A000000002839",
        "A000000161571",
        "A000000206874",
    ):
        assert actual[product_id].axes == pytest.approx(expected[product_id].axes)
        assert actual[product_id].labeled_ratio == pytest.approx(
            expected[product_id].labeled_ratio
        )
        assert actual[product_id].ingredient_keys == expected[product_id].ingredient_keys


def test_normal_profile_has_stable_one_per_routine_golden(
    runtime: RuntimeCatalog,
) -> None:
    result = recommend_top3(resolve_user_profile(_payload()), runtime)

    assert result.status == "ready"
    assert tuple(item.product_id for item in result.items) == NORMAL_GOLDEN_IDS
    assert tuple(item.group for item in result.items) == (
        "toner",
        "serum",
        "moisturizer",
    )
    assert tuple(item.rank for item in result.items) == (1, 2, 3)
    assert result.candidates_before == 1_439
    assert result.candidates_after == 683
    _assert_grounded_positive_evidence(result)


def test_strict_serum_profile_never_relaxes_budget_or_exact_hard_filters(
    runtime: RuntimeCatalog,
) -> None:
    resolved = resolve_user_profile(_strict_serum_payload())
    result = recommend_top3(resolved, runtime)

    assert result.status == "ready"
    assert tuple(item.product_id for item in result.items) == STRICT_SERUM_GOLDEN_IDS
    assert tuple(item.group for item in result.items) == ("serum", "serum", "serum")
    assert result.candidates_before == 1_439
    assert result.candidates_after == 9
    assert result.applied_filters == (
        "safety",
        "avoid:fragrance",
        "avoid:alcohol",
        "avoid:essential_oil",
        "avoid:acid",
        "budget",
        "category",
    )
    assert all(item.price <= 10_000 for item in result.items)

    _, preferences = resolved.recommendation_inputs()
    exclusions = runtime.exclusions_for(preferences)
    banned = exclusions["preference"] | exclusions["safety"]
    by_id = {product.product_id: product for product in runtime.products}
    violations = [
        item.product_id
        for item in result.items
        if by_id[item.product_id].ingredient_keys & banned
    ]
    assert violations == []
    _assert_grounded_positive_evidence(result)


def test_recommendation_is_deterministic_for_identical_input(
    runtime: RuntimeCatalog,
) -> None:
    resolved = resolve_user_profile(_strict_serum_payload())

    first = recommend_top3(resolved, runtime)
    second = recommend_top3(resolved, runtime)

    assert first.model_dump_json() == second.model_dump_json()


@pytest.mark.parametrize("status", ["retake", "blocked"])
def test_non_ready_g4_profiles_are_rejected_before_scoring(
    status: str,
    runtime: RuntimeCatalog,
) -> None:
    if status == "retake":
        payload = _payload("g4_input_low_quality.json")
    else:
        payload = _payload()
        payload["survey"]["current_symptoms"] = "severe"
    resolved = resolve_user_profile(payload)
    assert resolved.recommendation_status == status

    with pytest.raises(ValueError, match="unless status is ready"):
        recommend_top3(resolved, runtime)


def _axis_vector(**values: float) -> tuple[float, ...]:
    return tuple(values.get(axis, 0.0) for axis in AXIS_KEYS)


def test_ties_use_score_then_labeled_ratio_then_product_id(
    runtime: RuntimeCatalog,
) -> None:
    payload = _payload()
    payload["survey"]["routine_step"] = "serum"
    resolved = resolve_user_profile(payload)
    serum_category = next(
        product.category
        for product in runtime.products
        if product.product_id == "A000000206874"
    )
    definitions = (
        ("TIE-C", 0.5, 0.9),
        ("TIE-B", 1.0, 0.2),
        ("TIE-A", 1.0, 0.8),
        ("TIE-D", 0.1, 1.0),
    )
    products = tuple(
        Product(
            product_id=product_id,
            name=product_id,
            brand=f"brand-{product_id}",
            category=serum_category,
            price=1_000,
            url=f"https://example.com/{product_id}",
            axes=_axis_vector(oiliness=score_axis),
            ingredient_keys=frozenset(),
            labeled_ratio=labeled_ratio,
            notable=(),
        )
        for product_id, score_axis, labeled_ratio in definitions
    )
    facts = {
        product.product_id: RuntimeProductFact(
            product_id=product.product_id,
            image_url=None,
            usage_raw=None,
            precautions_raw=None,
            price_observed_at="2026-08-10T00:00:00+00:00",
        )
        for product in products
    }
    attributions = {
        product.product_id: (
            RuntimeIngredientAttribution(
                ingredient_key=f"ingredient-{product.product_id}",
                display_name=f"ingredient-{product.product_id}",
                position=1,
                axes=_axis_vector(oiliness=0.1),
                review_status="source_checked",
                revision_id=f"evidence-{product.product_id}",
                evidence_summary="external primary evidence",
                evidence_urls=("https://example.com/evidence",),
                note="",
            ),
        )
        for product in products
    }
    small_runtime = replace(
        runtime,
        products=products,
        product_facts=facts,
        attributions=attributions,
        rule_observed_keys={},
    )

    result = recommend_top3(resolved, small_runtime)

    assert tuple(item.product_id for item in result.items) == (
        "TIE-A",
        "TIE-B",
        "TIE-C",
    )
