from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from cosmetic.common.io import append_jsonl_idempotent
from cosmetic.preprocess.product_scope import (
    BundleType,
    ComponentSplitStatus,
    ProductGroupReviewRow,
    ProductScopeInput,
    ProductScopePolicy,
    append_product_scope_build,
    broad_compare_name,
    build_product_scope,
    classify_bundle,
    conservative_name,
    extract_main_volume,
    split_component_ingredients,
    write_product_group_review_csv,
)


def _policy(*, source_products: int, final_groups: int) -> ProductScopePolicy:
    return ProductScopePolicy.model_validate(
        {
            "version": 1,
            "policy_version": "test-product-scope-v1",
            "inputs": {
                "checkpoint": "checkpoint.json",
                "details": "details.jsonl",
                "articles": "articles.jsonl",
                "decisions": "decisions.csv",
            },
            "outputs": {
                "rows": "rows.jsonl",
                "runs": "runs.jsonl",
                "review_csv": "review.csv",
            },
            "expected": {
                "source_products": source_products,
                "final_groups": final_groups,
                "multi_product_groups": 1 if source_products > final_groups else 0,
                "grouped_products": 2 if source_products > final_groups else 0,
                "reduction": source_products - final_groups,
                "category_groups": {"cream": final_groups},
            },
            "categories": {"cream": {"id": "15", "name": "크림"}},
            "grouping": {},
            "bundle": {
                "allowed_formulations": {"cream": ["크림", "젤"]},
            },
            "components": {
                "marker_pattern": (
                    r"(?m)^\s*(?:[\*●■□▶]\s*\S|\[[^\]]{1,20}\]|"
                    r"[가-힣A-Za-z][가-힣A-Za-z0-9 ]{1,14}\s*[:：])"
                ),
            },
            "overrides": {},
        }
    )


def _product(
    position: int,
    product_id: str,
    name: str,
    *,
    ingredients: str = "정제수, 글리세린",
    price: int = 10_000,
) -> ProductScopeInput:
    digest = f"{position:064x}"
    volume_raw = "100ml" if "100ml" in name else "50ml"
    return ProductScopeInput(
        position=position,
        source_product_id=product_id,
        brand="브랜드",
        name=name,
        category_key="cream",
        category_name="크림",
        price_sale=price,
        price_original=price,
        volume_raw=volume_raw,
        ingredients_raw=ingredients,
        detail_raw_ref=f"data/raw/{product_id}.json",
        detail_payload_sha256=digest,
        article_raw_ref=f"data/raw/{product_id}_article.json",
        article_payload_sha256=digest,
    )


def test_conservative_name_matches_documented_order() -> None:
    assert (
        conservative_name("[단독] 브랜드 진정 크림 50ml 기획 (+10ml)", "브랜드")
        == "진정크림"
    )
    # Standalone DEAL text is intentionally retained in the automatic key.
    assert "1" in conservative_name("브랜드 진정 크림 1+1", "브랜드")


def test_broad_name_is_review_only_and_more_aggressive() -> None:
    left = "브랜드 진정 크림 (지성용) 50ml"
    right = "브랜드 진정 크림 (건성용) 50ml"
    assert conservative_name(left, "브랜드") != conservative_name(right, "브랜드")
    assert broad_compare_name(left, "브랜드") == broad_compare_name(right, "브랜드")


def test_bundle_precedence_and_basic_classes() -> None:
    cross = classify_bundle(
        "브랜드 크림 기획 (+세럼 10ml + 파우치)", "50ml", "cream"
    )
    assert cross.bundle_type is BundleType.CROSS_PRODUCT_SET
    assert classify_bundle("브랜드 크림 50ml/100ml", None, "cream").bundle_type is BundleType.OPTION_VARIANT
    assert classify_bundle("브랜드 크림 기획 (+파우치)", None, "cream").bundle_type is BundleType.NON_COSMETIC_GIFT
    assert classify_bundle("브랜드 크림 1+1", None, "cream").bundle_type is BundleType.SAME_PRODUCT_BONUS
    assert classify_bundle("브랜드 진정 크림", "50ml", "cream").bundle_type is BundleType.SINGLE


def test_component_split_uses_first_labelled_block_when_marker_starts_at_zero() -> None:
    result = split_component_ingredients(
        "[본품]\n정제수, 글리세린\n[증정 크림]\n정제수, 세라마이드"
    )
    assert result.status is ComponentSplitStatus.SPLIT
    assert result.main_label == "본품"
    assert result.main_ingredients_raw == "정제수, 글리세린"
    assert result.component_ingredients[0].label == "증정 크림"


def test_component_single_leading_label_is_not_empty_main() -> None:
    result = split_component_ingredients("*본품\n정제수, 글리세린")
    assert result.status is ComponentSplitStatus.SINGLE_BLOCK
    assert result.main_label == "본품"
    assert result.main_ingredients_raw == "정제수, 글리세린"


def test_component_multiple_water_without_marker_is_ambiguous() -> None:
    result = split_component_ingredients("정제수, 글리세린, 정제수, 판테놀")
    assert result.status is ComponentSplitStatus.AMBIGUOUS
    assert result.main_ingredients_raw == "정제수, 글리세린, 정제수, 판테놀"


def test_build_is_deterministic_and_ready_when_exact_gate_matches() -> None:
    policy = _policy(source_products=3, final_groups=2)
    products = [
        _product(1, "A1", "브랜드 진정 크림 50ml 기획"),
        _product(2, "A2", "브랜드 진정 크림 100ml"),
        _product(3, "A3", "브랜드 장벽 크림 50ml"),
    ]
    first = build_product_scope(
        product_order=["A1", "A2", "A3"], products=products, policy=policy
    )
    second = build_product_scope(
        product_order=["A1", "A2", "A3"], products=products, policy=policy
    )
    assert first == second
    assert first.run.final_groups == 2
    assert first.run.ready_for_collection is True
    assert first.rows[0].product_group_id == first.rows[1].product_group_id
    assert first.rows[0].representative_product_id == "A2"


def test_broad_ambiguity_is_reviewed_and_fails_closed() -> None:
    policy = _policy(source_products=2, final_groups=1)
    products = [
        _product(1, "A1", "브랜드 진정 크림 (지성용) 50ml"),
        _product(2, "A2", "브랜드 진정 크림 (건성용) 50ml"),
    ]
    result = build_product_scope(
        product_order=["A1", "A2"], products=products, policy=policy
    )
    assert result.run.final_groups == 2
    assert result.run.review_candidate_groups == 1
    assert result.run.review_candidate_products == 2
    assert result.run.ready_for_collection is False
    assert "human_group_review_incomplete" in result.run.blockers


def test_deal_only_automatic_difference_enters_review_queue() -> None:
    policy = _policy(source_products=2, final_groups=1)
    products = [
        _product(1, "A1", "브랜드 진정 크림 50ml 1+1"),
        _product(2, "A2", "브랜드 진정 크림 50ml"),
    ]
    result = build_product_scope(
        product_order=["A1", "A2"], products=products, policy=policy
    )
    assert result.run.review_candidate_groups == 1
    assert result.run.review_max_additional_reduction == 1
    assert result.run.review_best_case_groups == 1
    assert result.run.review_best_case_category_groups == {"cream": 1}
    assert result.run.review_queue_can_reach_expected_counts is True


def test_review_queue_category_lower_bound_fails_closed() -> None:
    policy_payload = _policy(source_products=2, final_groups=1).model_dump(mode="json")
    policy_payload["expected"]["category_groups"]["cream"] = 0
    policy = ProductScopePolicy.model_validate(policy_payload)
    products = [
        _product(1, "A1", "브랜드 진정 크림 50ml 1+1"),
        _product(2, "A2", "브랜드 진정 크림 50ml"),
    ]
    result = build_product_scope(
        product_order=["A1", "A2"], products=products, policy=policy
    )
    assert result.run.review_queue_can_reach_expected_counts is False
    assert "expected_counts_unreachable_from_review_queue" in result.run.blockers


def test_complete_authoritative_map_can_bind_products_outside_review_queue() -> None:
    policy = _policy(source_products=3, final_groups=2)
    products = [
        _product(1, "A1", "브랜드 진정 크림 50ml"),
        _product(2, "A2", "브랜드 수분 크림 100ml"),
        _product(3, "A3", "브랜드 장벽 크림 50ml"),
    ]
    result = build_product_scope(
        product_order=["A1", "A2", "A3"],
        products=products,
        policy=policy,
        decisions={"A1": "approved-1", "A2": "approved-1", "A3": "approved-2"},
    )
    assert result.run.decision_mode == "authoritative_map"
    assert result.run.ready_for_collection is True
    assert result.run.blockers == ()


def test_main_volume_priority_fl_oz_and_conflict() -> None:
    labelled = extract_main_volume(
        "[총200ml] 브랜드 진정 크림 80ml",
        "[본품] 80ml + [증정] 20ml",
    )
    assert labelled.model_dump() == {
        "value": 80.0,
        "unit": "ml",
        "source": "name",
        "warnings": (),
    }
    fl_oz = extract_main_volume("브랜드 크림", "200 ml / 6.76 fl. oz.")
    assert fl_oz.value == 200.0
    assert fl_oz.unit == "ml"
    conflict = extract_main_volume(
        "브랜드 진정 크림 80ml",
        "[본품] 100ml + [증정] 20ml",
    )
    assert conflict.value is None
    assert conflict.warnings[0].startswith("main_volume_conflict:")


def test_append_is_idempotent(tmp_path: Path) -> None:
    policy = _policy(source_products=2, final_groups=1)
    products = [
        _product(1, "A1", "브랜드 진정 크림 50ml"),
        _product(2, "A2", "브랜드 진정 크림 100ml"),
    ]
    result = build_product_scope(
        product_order=["A1", "A2"], products=products, policy=policy
    )
    rows_path = tmp_path / "rows.jsonl"
    runs_path = tmp_path / "runs.jsonl"
    first = append_product_scope_build(result, rows_path=rows_path, runs_path=runs_path)
    second = append_product_scope_build(result, rows_path=rows_path, runs_path=runs_path)
    assert first.model_dump() == {
        "rows_written": 2,
        "rows_skipped": 0,
        "runs_written": 1,
        "runs_skipped": 0,
    }
    assert second.rows_written == 0
    assert second.rows_skipped == 2
    assert second.runs_written == 0
    assert second.runs_skipped == 1


def test_append_resumes_partial_rows_before_manifest(tmp_path: Path) -> None:
    policy = _policy(source_products=2, final_groups=1)
    products = [
        _product(1, "A1", "브랜드 진정 크림 50ml"),
        _product(2, "A2", "브랜드 진정 크림 100ml"),
    ]
    result = build_product_scope(
        product_order=["A1", "A2"], products=products, policy=policy
    )
    rows_path = tmp_path / "rows.jsonl"
    runs_path = tmp_path / "runs.jsonl"
    append_jsonl_idempotent(
        rows_path,
        [result.rows[0].model_dump(mode="json")],
        key_fields=("run_id", "source_product_id"),
    )
    summary = append_product_scope_build(
        result, rows_path=rows_path, runs_path=runs_path
    )
    assert summary.rows_written == 1
    assert summary.rows_skipped == 1
    assert summary.runs_written == 1


def test_append_rejects_same_key_different_payload(tmp_path: Path) -> None:
    policy = _policy(source_products=2, final_groups=1)
    products = [
        _product(1, "A1", "브랜드 진정 크림 50ml"),
        _product(2, "A2", "브랜드 진정 크림 100ml"),
    ]
    result = build_product_scope(
        product_order=["A1", "A2"], products=products, policy=policy
    )
    rows_path = tmp_path / "rows.jsonl"
    runs_path = tmp_path / "runs.jsonl"
    append_product_scope_build(result, rows_path=rows_path, runs_path=runs_path)
    saved = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    saved[0]["name"] = "tampered"
    rows_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in saved) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="same-key.*payload collision"):
        append_product_scope_build(result, rows_path=rows_path, runs_path=runs_path)


def test_review_csv_is_utf8_formula_safe_and_idempotent(tmp_path: Path) -> None:
    row = ProductGroupReviewRow(
        candidate_group_id="candidate_0123456789abcdef",
        source_product_id="A1",
        position=1,
        brand="브랜드",
        category_key="cream",
        category_name="크림",
        name="=DANGEROUS",
        broad_name_key="key",
        conservative_name_key="different",
        automatic_product_group_id="pg_0123456789abcdef01234567",
        ingredients_sha256="0" * 64,
    )
    path = tmp_path / "review.csv"
    assert write_product_group_review_csv([row], path) is True
    assert write_product_group_review_csv([row], path) is False
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        saved = next(csv.DictReader(handle))
    assert saved["name"] == "'=DANGEROUS"
