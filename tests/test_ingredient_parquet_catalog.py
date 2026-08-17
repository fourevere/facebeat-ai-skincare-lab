"""Tests for the small G2 Parquet-to-rule-engine adapter."""

import json
from math import sqrt
from pathlib import Path

import pytest

from cosmetic.preprocess.ingredient_identity import IngredientIdentity
from cosmetic.preprocess.ingredient_labels import AXIS_KEYS, AxisScores, IngredientLabel
from cosmetic.preprocess.ingredient_parquet_catalog import (
    CaseSnapshot,
    RecommendationSlot,
    build_parquet_products,
    compare_impact,
    load_handoff_rows,
    load_impact_cases,
)


def _identity(key: str, canonical: str | None = None) -> IngredientIdentity:
    return IngredientIdentity(
        observed_key=key,
        canonical_key=canonical or key,
        status="exact_standard" if canonical is None else "approved_synonym",
        source="test",
        candidates=(canonical or key,),
    )


def test_parquet_product_keeps_occurrence_math_and_deduplicates_reasons() -> None:
    label = IngredientLabel(
        ingredient_key="표준성분",
        korean_name="표준성분",
        role="active",
        axes=AxisScores(acne=0.8),
        confidence=0.7,
        evidence_source="domain_prior",
    )
    rows = (
        {
            "product_id": "A1",
            "name": "테스트",
            "brand": "브랜드",
            "category": "크림",
            "price_sale": 10000,
            "price_original": 12000,
            "url": "https://example.test/A1",
            "main_ingredient_tokens": [
                {"position": 1, "token": "표준성분", "normalized_key": "표준성분"},
                {"position": 6, "token": "동의어", "normalized_key": "동의어"},
            ],
            "ingredient_parse_warnings": [],
        },
    )
    config = {
        "position_weights": [
            {"max_index": 5, "weight": 1.0},
            {"max_index": 10, "weight": 0.7},
            {"max_index": None, "weight": 0.2},
        ],
        "score_normalization": "sqrt",
    }

    product = build_parquet_products(
        rows,
        {"표준성분": label},
        (_identity("표준성분"), _identity("동의어", "표준성분")),
        config,
    )[0]

    expected = (0.8 * 1.0 + 0.8 * 0.7) / sqrt(2)
    assert product.axes[AXIS_KEYS.index("acne")] == pytest.approx(expected)
    assert product.labeled_ratio == 1.0
    assert len(product.notable) == 1
    assert product.notable[0][0] == "표준성분"
    assert product.ingredient_keys == frozenset({"표준성분", "동의어"})


def test_unresolved_identity_does_not_inherit_a_label() -> None:
    label = IngredientLabel(
        ingredient_key="애매한이름",
        korean_name="애매한이름",
        role="active",
        axes=AxisScores(pigment=1.0),
        confidence=0.7,
        evidence_source="domain_prior",
    )
    identity = IngredientIdentity(
        observed_key="애매한이름",
        canonical_key=None,
        status="ambiguous",
        source="test",
        candidates=("후보1", "후보2"),
    )
    row = {
        "product_id": "A1",
        "name": "테스트",
        "brand": "브랜드",
        "category": "크림",
        "price_sale": None,
        "price_original": 12000,
        "url": "https://example.test/A1",
        "main_ingredient_tokens": [
            {"position": 1, "token": "애매한이름", "normalized_key": "애매한이름"}
        ],
        "ingredient_parse_warnings": [],
    }

    product = build_parquet_products(
        (row,),
        {"애매한이름": label},
        (identity,),
        {"position_weights": [{"max_index": None, "weight": 1.0}]},
    )[0]

    assert product.axes == (0.0,) * len(AXIS_KEYS)
    assert product.labeled_ratio == 0.0
    assert product.price == 12000


def test_impact_comparison_uses_group_and_rank_slots() -> None:
    before = (
        CaseSnapshot(
            case_id="C1",
            slots=(
                RecommendationSlot(
                    group="toner", rank=1, product_id="A", score=1.0, reasons=()
                ),
                RecommendationSlot(
                    group="toner", rank=2, product_id="B", score=0.5, reasons=()
                ),
            ),
        ),
    )
    after = (
        CaseSnapshot(
            case_id="C1",
            slots=(
                RecommendationSlot(
                    group="toner", rank=1, product_id="B", score=0.6, reasons=()
                ),
                RecommendationSlot(
                    group="toner", rank=2, product_id="C", score=0.4, reasons=()
                ),
            ),
        ),
    )

    impact = compare_impact(before, after)

    assert impact.changed_cases == 1
    assert impact.changed_order_groups == 1
    assert impact.changed_membership_groups == 1
    assert impact.changed_top1_groups == 1
    assert impact.changed_product_slots == 2


def test_real_handoff_loader_rejects_a_manifest_sha_mismatch(tmp_path: Path) -> None:
    root = Path(__file__).parents[1]
    manifest_path = root / "data" / "processed" / "products.manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["parquet_sha256"] = "0" * 64
    changed = tmp_path / "products.manifest.json"
    changed.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA"):
        load_handoff_rows(root / "data" / "processed" / "products.parquet", changed)


def test_static_impact_fixture_has_34_unique_cases() -> None:
    root = Path(__file__).parents[1]
    cases = load_impact_cases(root / "tests" / "fixtures" / "skin_profile_27cases.json")

    assert len(cases) == 34
    assert len({case.case_id for case in cases}) == 34
