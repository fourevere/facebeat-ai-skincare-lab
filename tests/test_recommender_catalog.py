"""Catalog boundary tests for tokenization provenance and fail-closed filtering."""

from __future__ import annotations

import json
from dataclasses import replace

from cosmetic.preprocess.ingredient_knowledge import IngredientVocabulary
from cosmetic.preprocess.ingredient_labels import AXIS_KEYS, AxisScores, IngredientLabel
from cosmetic.recommender.catalog import build_catalog, default_vocabulary
from cosmetic.recommender.fixtures import build_matrix, optional_axis_cases
from cosmetic.recommender.rules import apply_filters, recommend
from cosmetic.recommender.schema import SkinProfile, UserPreferences


TOKEN_SETTINGS = {
    "split_pattern": "[,\n·]",
    "delimiter_tokens": ["@", "[]"],
    "delimiter_min_repeat": 2,
    "space_segmentation": {"enabled": True, "max_unmatched_run_for_token": 1},
    "min_token_length": 2,
    "max_token_length": 40,
}


def _write_jsonl(path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_default_vocabulary_uses_the_configured_dictionary_path(tmp_path) -> None:
    config = tmp_path / "config"
    config.mkdir(parents=True)
    (config / "ingredient_knowledge.yaml").write_text(
        "sources:\n"
        "  mfds_dictionary:\n"
        "    path: custom/mfds.csv\n"
        "normalization:\n"
        "  max_words_per_name: 4\n",
        encoding="utf-8",
    )
    (config / "survey.yaml").write_text("avoid_groups: {}\nsafety_exclusions: {}\n", encoding="utf-8")
    dictionary = tmp_path / "custom" / "mfds.csv"
    dictionary.parent.mkdir(parents=True)
    dictionary.write_text(
        "INGR_KOR_NAME,INGR_SYNONYM\n설정사전성분,설정사전동의어\n",
        encoding="utf-8-sig",
    )

    vocabulary = default_vocabulary(tmp_path)

    assert {"설정사전성분", "설정사전동의어"} <= vocabulary.keys


def test_catalog_reads_labels_from_the_supplied_root(tmp_path) -> None:
    catalog = tmp_path / "data" / "interim" / "oliveyoung_catalog"
    knowledge = tmp_path / "data" / "interim" / "ingredient_knowledge"
    _write_jsonl(
        catalog / "product_articles.jsonl",
        [{"source_product_id": "A1", "ingredients_raw": "고유성분"}],
    )
    _write_jsonl(
        catalog / "product_details.jsonl",
        [{"source_product_id": "A1", "name": "테스트", "brand": "브랜드"}],
    )
    _write_jsonl(
        catalog / "ranking_occurrences.jsonl",
        [{"source_product_id": "A1", "source_category_name": "크림"}],
    )
    label = IngredientLabel(
        ingredient_key="고유성분",
        korean_name="고유성분",
        role="active",
        axes=AxisScores(acne=0.8),
        confidence=1.0,
        evidence_source="domain_prior",
    )
    _write_jsonl(knowledge / "axis_labels.jsonl", [label.model_dump(mode="json")])

    products = build_catalog(
        tmp_path,
        {"position_weights": [{"max_index": None, "weight": 1.0}]},
        token_settings=TOKEN_SETTINGS,
        vocabulary=IngredientVocabulary(keys=frozenset({"고유성분"})),
    )

    assert len(products) == 1
    assert products[0].axes[AXIS_KEYS.index("acne")] == 0.8
    assert products[0].ingredient_parse_complete


def test_catalog_accepts_an_immutable_label_snapshot(tmp_path) -> None:
    catalog = tmp_path / "data" / "interim" / "oliveyoung_catalog"
    knowledge = tmp_path / "data" / "interim" / "ingredient_knowledge"
    _write_jsonl(
        catalog / "product_articles.jsonl",
        [{"source_product_id": "A1", "ingredients_raw": "고유성분"}],
    )
    _write_jsonl(catalog / "product_details.jsonl", [{"source_product_id": "A1"}])
    _write_jsonl(
        catalog / "ranking_occurrences.jsonl",
        [{"source_product_id": "A1", "source_category_name": "크림"}],
    )
    _write_jsonl(knowledge / "axis_labels.jsonl", [])
    snapshot = tmp_path / "snapshots" / "labels-before.jsonl"
    _write_jsonl(
        snapshot,
        [
            IngredientLabel(
                ingredient_key="고유성분",
                korean_name="고유성분",
                role="active",
                axes=AxisScores(aging=0.6),
                confidence=1.0,
                evidence_source="domain_prior",
            ).model_dump(mode="json")
        ],
    )

    product = build_catalog(
        tmp_path,
        {"position_weights": [{"max_index": None, "weight": 1.0}]},
        token_settings=TOKEN_SETTINGS,
        vocabulary=IngredientVocabulary(keys=frozenset({"고유성분"})),
        labels_path=snapshot,
    )[0]

    assert product.axes[AXIS_KEYS.index("aging")] == 0.6


def test_parenthesised_identity_does_not_inherit_truncated_label(tmp_path) -> None:
    catalog = tmp_path / "data" / "interim" / "oliveyoung_catalog"
    knowledge = tmp_path / "data" / "interim" / "ingredient_knowledge"
    full_name = "하이드로제네이티드폴리(C6-14올레핀)"
    _write_jsonl(
        catalog / "product_articles.jsonl",
        [{"source_product_id": "A1", "ingredients_raw": full_name}],
    )
    _write_jsonl(catalog / "product_details.jsonl", [{"source_product_id": "A1"}])
    _write_jsonl(
        catalog / "ranking_occurrences.jsonl",
        [{"source_product_id": "A1", "source_category_name": "크림"}],
    )
    truncated = IngredientLabel(
        ingredient_key="하이드로제네이티드폴리",
        korean_name="하이드로제네이티드폴리",
        role="base",
        axes=AxisScores(oiliness=-0.4),
        confidence=0.7,
        evidence_source="domain_prior",
    )
    _write_jsonl(knowledge / "axis_labels.jsonl", [truncated.model_dump(mode="json")])

    product = build_catalog(
        tmp_path,
        {"position_weights": [{"max_index": None, "weight": 1.0}]},
        token_settings=TOKEN_SETTINGS,
        vocabulary=IngredientVocabulary(keys=frozenset({full_name.lower()})),
    )[0]

    assert product.ingredient_keys == frozenset({full_name.lower()})
    assert product.labeled_ratio == 0.0
    assert product.axes[AXIS_KEYS.index("oiliness")] == 0.0


def test_incomplete_ingredient_parse_is_filtered_before_safety_and_scoring(tmp_path) -> None:
    catalog = tmp_path / "data" / "interim" / "oliveyoung_catalog"
    knowledge = tmp_path / "data" / "interim" / "ingredient_knowledge"
    _write_jsonl(
        catalog / "product_articles.jsonl",
        [{"source_product_id": "A1", "ingredients_raw": "정제수 미확인 설명문"}],
    )
    _write_jsonl(
        catalog / "product_details.jsonl",
        [{"source_product_id": "A1", "name": "테스트", "brand": "브랜드"}],
    )
    _write_jsonl(
        catalog / "ranking_occurrences.jsonl",
        [{"source_product_id": "A1", "source_category_name": "크림"}],
    )
    _write_jsonl(knowledge / "axis_labels.jsonl", [])
    products = build_catalog(
        tmp_path,
        {"position_weights": [{"max_index": None, "weight": 1.0}]},
        token_settings=TOKEN_SETTINGS,
        vocabulary=IngredientVocabulary(keys=frozenset({"정제수"})),
    )
    assert not products[0].ingredient_parse_complete
    assert products[0].unresolved_ingredient_fragments

    settings = {
        "output": {
            "category_groups": {"moisturizer": ["크림"]},
            "price_tier_quantiles": [0.33, 0.66],
        }
    }
    survivors, applied = apply_filters(
        products,
        UserPreferences(),
        budget_ceiling=None,
        config=settings,
    )
    assert survivors == []
    assert "ingredient_parse_complete" in applied


def test_complete_product_remains_eligible(tmp_path) -> None:
    # A direct dataclass regression makes the filter contract independent of
    # filesystem fixtures and protects future Product field changes.
    catalog = tmp_path / "data" / "interim" / "oliveyoung_catalog"
    knowledge = tmp_path / "data" / "interim" / "ingredient_knowledge"
    _write_jsonl(catalog / "product_articles.jsonl", [{"source_product_id": "A1", "ingredients_raw": "정제수"}])
    _write_jsonl(catalog / "product_details.jsonl", [{"source_product_id": "A1"}])
    _write_jsonl(catalog / "ranking_occurrences.jsonl", [{"source_product_id": "A1", "source_category_name": "크림"}])
    _write_jsonl(knowledge / "axis_labels.jsonl", [])
    product = build_catalog(
        tmp_path,
        {"position_weights": [{"max_index": None, "weight": 1.0}]},
        token_settings=TOKEN_SETTINGS,
        vocabulary=IngredientVocabulary(keys=frozenset({"정제수"})),
    )[0]
    product = replace(product, ingredient_parse_complete=True)
    settings = {"output": {"category_groups": {"moisturizer": ["크림"]}}}
    survivors, _ = apply_filters([product], UserPreferences(), budget_ceiling=None, config=settings)
    assert survivors == [product]


def test_real_34_case_matrix_recommends_only_complete_parses() -> None:
    products = build_catalog()
    by_id = {product.product_id: product for product in products}
    cases = [*build_matrix(), *optional_axis_cases()]

    results = [
        recommend(SkinProfile(**case["input"]), UserPreferences(), products)
        for case in cases
    ]

    assert len(results) == 34
    assert all(len(result.items) == 9 for result in results)
    assert all(
        by_id[item.product_id].ingredient_parse_complete
        for result in results
        for item in result.items
    )
    assert all("ingredient_parse_complete" in result.applied_filters for result in results)
    items = [item for result in results for item in result.items]
    assert min(item.labeled_ratio for item in items) >= 0.3
    assert all(any(reason[3] > 0 for reason in item.reasons) for item in items)
