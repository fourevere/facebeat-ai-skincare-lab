from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from cosmetic.crawlers.base import (
    CategoryCrawlState,
    CrawlCheckpoint,
    CrawlCheckpointV2,
    DerivedIngredientScope,
    IngredientArticleBrowserRecovery,
    IngredientArticleNoBrowserRecovery,
    IngredientDetailBrowserRecovery,
    IngredientScopeExclusion,
    IngredientScopeExclusionReason,
    IngredientTailSkipContinuation,
    JobScope,
    LegacyCrawlCheckpoint,
    ProductCategoryMembership,
    ProductCrawlStateV2,
    RankingPageState,
    ScopeCategory,
    StageState,
    StageStatus,
    stable_json_hash,
)


def _job_scope() -> JobScope:
    return JobScope(
        categories=(
            ScopeCategory(
                key="skin_toner",
                source_category_id="1000001000100130001",
                name="스킨/토너",
            ),
            ScopeCategory(
                key="essence_serum_ampoule",
                source_category_id="100000100010014",
                name="에센스/세럼/앰플",
            ),
            ScopeCategory(
                key="cream",
                source_category_id="100000100010015",
                name="크림",
            ),
            ScopeCategory(
                key="lotion",
                source_category_id="100000100010016",
                name="로션",
            ),
        )
    )


def _checkpoint() -> CrawlCheckpointV2:
    return CrawlCheckpointV2.create(
        job_id="oliveyoung-skincare-full-20260810",
        contract_version="oliveyoung-full-v1",
        job_scope=_job_scope(),
        config_fingerprint="a" * 64,
    )


def test_stage_state_round_trips_next_cursor_count() -> None:
    state = StageState(
        next_cursor_id=9001,
        next_cursor_score=123.5,
        next_cursor_count=30,
    )

    restored = StageState.model_validate(state.model_dump(mode="json"))

    assert restored.next_cursor_count == 30
    with pytest.raises(ValidationError):
        StageState(next_cursor_count=-1)


def test_v2_factory_creates_exactly_four_independent_category_states() -> None:
    checkpoint = _checkpoint()

    assert checkpoint.schema_version == "2.0"
    assert tuple(checkpoint.categories) == (
        "skin_toner",
        "essence_serum_ampoule",
        "cream",
        "lotion",
    )
    assert len(checkpoint.scope_fingerprint) == 64
    assert len(checkpoint.job_fingerprint) == 64
    assert all(state.pages == {} for state in checkpoint.categories.values())
    assert checkpoint.job_scope.reviews_per_product == 20
    assert checkpoint.job_scope.review_sort == "DATETIME_DESC"
    assert checkpoint.job_scope.review_page_size == 10
    assert checkpoint.ingredient_scope is None


def test_v2_additive_ingredient_scope_is_strict_and_round_trips() -> None:
    checkpoint = _checkpoint()
    product_id = "A000000261742"
    checkpoint.product_order = [product_id]
    checkpoint.products[product_id] = ProductCrawlStateV2()
    checkpoint.ingredient_scope = DerivedIngredientScope(
        policy_fingerprint="b" * 64,
        product_order_sha256=stable_json_hash(checkpoint.product_order),
        target_limit=1,
        effective_target_count=0,
        exclusions={
            product_id: IngredientScopeExclusion(
                reason=IngredientScopeExclusionReason.LATE_UNAVAILABLE,
                evidence_stage="detail",
                raw_ref=f"data/raw/oliveyoung/20260810/product/{product_id}.json",
                payload_sha256="c" * 64,
                evidence_code="product_not_found_sale_ended",
            )
        },
    )

    restored = CrawlCheckpointV2.model_validate(checkpoint.model_dump(mode="json"))

    assert restored.ingredient_scope == checkpoint.ingredient_scope
    bad = checkpoint.model_dump(mode="json")
    bad["ingredient_scope"]["effective_target_count"] = 1
    with pytest.raises(ValidationError, match="effective count"):
        CrawlCheckpointV2.model_validate(bad)

    bad_reason = checkpoint.model_dump(mode="json")
    bad_reason["ingredient_scope"]["exclusions"][product_id]["evidence_stage"] = (
        "article"
    )
    with pytest.raises(ValidationError, match="late-unavailable"):
        CrawlCheckpointV2.model_validate(bad_reason)


def test_v2_h016_recovery_is_persistent_strict_and_order_bound() -> None:
    checkpoint = _checkpoint()
    product_ids = ["A000000261742", "A000000126470"]
    raw_ref = "data/raw/oliveyoung/20260811/product/A000000126470_http403_abcd.json"
    checkpoint.product_order = product_ids
    checkpoint.products = {
        product_ids[0]: ProductCrawlStateV2(),
        product_ids[1]: ProductCrawlStateV2(
            detail=StageState(raw_paths=[raw_ref]),
        ),
    }
    checkpoint.ingredient_detail_browser_recovery = IngredientDetailBrowserRecovery(
        phase="bootstrap_consumed",
        product_id=product_ids[1],
        catalog_position=2,
        previous_target_limit=1,
        target_limit=2,
        failure_raw_ref=raw_ref,
        failure_payload_sha256="b" * 64,
        failure_request_fingerprint="c" * 64,
    )

    payload = checkpoint.model_dump(mode="json")
    restored = CrawlCheckpointV2.model_validate(payload)

    assert restored.ingredient_detail_browser_recovery == (
        checkpoint.ingredient_detail_browser_recovery
    )
    bad_order = copy.deepcopy(payload)
    bad_order["ingredient_detail_browser_recovery"]["catalog_position"] = 1
    with pytest.raises(ValidationError, match="first position"):
        CrawlCheckpointV2.model_validate(bad_order)
    missing_raw = copy.deepcopy(payload)
    missing_raw["products"][product_ids[1]]["detail"]["raw_paths"] = []
    with pytest.raises(ValidationError, match="raw evidence"):
        CrawlCheckpointV2.model_validate(missing_raw)


def test_v2_h017_article_recovery_is_persistent_and_binds_both_raw_stages() -> None:
    checkpoint = _checkpoint()
    product_ids = ["A000000261742", "A000000210719", "A000000126470"]
    detail_ref = "data/raw/oliveyoung/20260811/product/A000000210719.json"
    failure_ref = (
        "data/raw/oliveyoung/20260811/product/"
        "A000000210719_article_v2_http403_7777ea1e8ce8.json"
    )
    checkpoint.product_order = product_ids
    checkpoint.products = {
        product_ids[0]: ProductCrawlStateV2(),
        product_ids[1]: ProductCrawlStateV2(
            detail=StageState(raw_paths=[detail_ref]),
            article=StageState(raw_paths=[failure_ref]),
        ),
        product_ids[2]: ProductCrawlStateV2(),
    }
    checkpoint.ingredient_article_browser_recovery = IngredientArticleBrowserRecovery(
        phase="bootstrap_consumed",
        product_id=product_ids[1],
        catalog_position=2,
        previous_target_limit=2,
        target_limit=3,
        detail_raw_ref=detail_ref,
        detail_payload_sha256="a" * 64,
        detail_request_fingerprint="b" * 64,
        failure_raw_ref=failure_ref,
        failure_payload_sha256="c" * 64,
        failure_request_fingerprint="d" * 64,
        article_request_sha256="e" * 64,
    )

    payload = checkpoint.model_dump(mode="json")
    restored = CrawlCheckpointV2.model_validate(payload)

    assert restored.ingredient_article_browser_recovery == (
        checkpoint.ingredient_article_browser_recovery
    )
    missing_detail = copy.deepcopy(payload)
    missing_detail["products"][product_ids[1]]["detail"]["raw_paths"] = []
    with pytest.raises(ValidationError, match="detail evidence"):
        CrawlCheckpointV2.model_validate(missing_detail)
    missing_failure = copy.deepcopy(payload)
    missing_failure["products"][product_ids[1]]["article"]["raw_paths"] = []
    with pytest.raises(ValidationError, match="failure evidence"):
        CrawlCheckpointV2.model_validate(missing_failure)


def test_v2_h018_probe_ledger_binds_consumed_h017_and_final_tail() -> None:
    checkpoint = _checkpoint()
    product_ids = ["A000000261742", "A000000210719", "A000000126470"]
    detail_ref = "data/raw/oliveyoung/20260811/product/A000000210719.json"
    failure_ref = (
        "data/raw/oliveyoung/20260811/product/"
        "A000000210719_article_v2_http403_7777ea1e8ce8.json"
    )
    checkpoint.product_order = product_ids
    checkpoint.products = {
        product_ids[0]: ProductCrawlStateV2(),
        product_ids[1]: ProductCrawlStateV2(
            detail=StageState(raw_paths=[detail_ref]),
            article=StageState(raw_paths=[failure_ref]),
        ),
        product_ids[2]: ProductCrawlStateV2(),
    }
    h017 = IngredientArticleBrowserRecovery(
        phase="bootstrap_consumed",
        product_id=product_ids[1],
        catalog_position=2,
        previous_target_limit=2,
        target_limit=3,
        detail_raw_ref=detail_ref,
        detail_payload_sha256="a" * 64,
        detail_request_fingerprint="b" * 64,
        failure_raw_ref=failure_ref,
        failure_payload_sha256="c" * 64,
        failure_request_fingerprint="d" * 64,
        article_request_sha256="e" * 64,
    )
    checkpoint.ingredient_article_browser_recovery = h017
    consumed_at = datetime(2026, 8, 11, 1, 13, tzinfo=timezone.utc)
    checkpoint.ingredient_article_no_browser_recovery = (
        IngredientArticleNoBrowserRecovery(
            phase="probe_consumed",
            product_id=product_ids[1],
            catalog_position=2,
            previous_target_limit=2,
            target_limit=3,
            detail_raw_ref=detail_ref,
            detail_payload_sha256="a" * 64,
            detail_request_fingerprint="b" * 64,
            failure_raw_ref=failure_ref,
            failure_payload_sha256="c" * 64,
            failure_request_fingerprint="d" * 64,
            article_request_sha256="e" * 64,
            h017_recovery_sha256=stable_json_hash(h017.model_dump(mode="json")),
            source_checkpoint_sha256="f" * 64,
            source_checkpoint_h018_field_present=True,
            prior_checkpoint_updated_at=consumed_at,
            minimum_cooldown_seconds=3600,
            cooldown_not_before=consumed_at + timedelta(seconds=3600),
            tail_product_count=1,
            tail_order_sha256=stable_json_hash([product_ids[2]]),
        )
    )

    payload = checkpoint.model_dump(mode="json")
    restored = CrawlCheckpointV2.model_validate(payload)
    assert restored.ingredient_article_no_browser_recovery == (
        checkpoint.ingredient_article_no_browser_recovery
    )
    bad_h017 = copy.deepcopy(payload)
    bad_h017["ingredient_article_no_browser_recovery"][
        "h017_recovery_sha256"
    ] = "0" * 64
    with pytest.raises(ValidationError, match="consumed H-017"):
        CrawlCheckpointV2.model_validate(bad_h017)
    bad_tail = copy.deepcopy(payload)
    bad_tail["ingredient_article_no_browser_recovery"]["tail_order_sha256"] = (
        "0" * 64
    )
    with pytest.raises(ValidationError, match="tail evidence"):
        CrawlCheckpointV2.model_validate(bad_tail)


def test_v2_h019_skip_ledger_binds_failed_product_and_preserves_scope() -> None:
    checkpoint = _checkpoint()
    product_ids = [
        "A000000261742",
        "A000000210719",
        "A000000126470",
        "A000000144119",
    ]
    detail_ref = "data/raw/oliveyoung/20260811/product/A000000210719.json"
    first_failure = (
        "data/raw/oliveyoung/20260811/product/"
        "A000000210719_article_v2_http403_7777ea1e8ce8.json"
    )
    final_failure = (
        "data/raw/oliveyoung/20260811/product/"
        "A000000210719_article_v2_http403_c8319705c856.json"
    )
    failed_product = ProductCrawlStateV2(
        detail=StageState(
            status=StageStatus.WARNING,
            attempts=1,
            raw_paths=[detail_ref],
            collected=1,
        ),
        article=StageState(
            status=StageStatus.PERMANENT_FAILED,
            attempts=2,
            raw_paths=[first_failure, final_failure],
            last_error="HTTP 403",
        ),
    )
    checkpoint.product_order = product_ids
    checkpoint.products = {
        product_ids[0]: ProductCrawlStateV2(),
        product_ids[1]: failed_product,
        product_ids[2]: ProductCrawlStateV2(),
        product_ids[3]: ProductCrawlStateV2(),
    }
    checkpoint.ingredient_scope = DerivedIngredientScope(
        policy_fingerprint="9" * 64,
        product_order_sha256=stable_json_hash(product_ids),
        target_limit=4,
        effective_target_count=4,
    )
    h017 = IngredientArticleBrowserRecovery(
        phase="bootstrap_consumed",
        product_id=product_ids[1],
        catalog_position=2,
        previous_target_limit=2,
        target_limit=4,
        detail_raw_ref=detail_ref,
        detail_payload_sha256="a" * 64,
        detail_request_fingerprint="b" * 64,
        failure_raw_ref=first_failure,
        failure_payload_sha256="c" * 64,
        failure_request_fingerprint="d" * 64,
        article_request_sha256="e" * 64,
    )
    checkpoint.ingredient_article_browser_recovery = h017
    consumed_at = datetime(2026, 8, 11, 1, 13, tzinfo=timezone.utc)
    h018 = IngredientArticleNoBrowserRecovery(
        phase="probe_consumed",
        product_id=product_ids[1],
        catalog_position=2,
        previous_target_limit=2,
        target_limit=4,
        detail_raw_ref=detail_ref,
        detail_payload_sha256="a" * 64,
        detail_request_fingerprint="b" * 64,
        failure_raw_ref=first_failure,
        failure_payload_sha256="c" * 64,
        failure_request_fingerprint="d" * 64,
        article_request_sha256="e" * 64,
        h017_recovery_sha256=stable_json_hash(h017.model_dump(mode="json")),
        source_checkpoint_sha256="f" * 64,
        source_checkpoint_h018_field_present=True,
        prior_checkpoint_updated_at=consumed_at,
        minimum_cooldown_seconds=3600,
        cooldown_not_before=consumed_at + timedelta(seconds=3600),
        tail_product_count=2,
        tail_order_sha256=stable_json_hash(product_ids[2:]),
    )
    checkpoint.ingredient_article_no_browser_recovery = h018
    scope = checkpoint.ingredient_scope
    assert scope is not None
    checkpoint.ingredient_tail_skip_continuation = IngredientTailSkipContinuation(
        phase="first_chunk_in_progress",
        authorized_at=consumed_at + timedelta(hours=2),
        product_id=product_ids[1],
        catalog_position=2,
        previous_target_limit=2,
        intermediate_target_limit=3,
        target_limit=4,
        final_failure_raw_ref=final_failure,
        final_failure_payload_sha256="1" * 64,
        final_failure_request_fingerprint="d" * 64,
        article_request_sha256="e" * 64,
        failed_article_state_sha256=stable_json_hash(
            failed_product.article.model_dump(mode="json")
        ),
        skipped_product_state_sha256=stable_json_hash(
            failed_product.model_dump(mode="json")
        ),
        h017_recovery_sha256=stable_json_hash(h017.model_dump(mode="json")),
        h018_recovery_sha256=stable_json_hash(h018.model_dump(mode="json")),
        prior_ingredient_scope_sha256=stable_json_hash(scope.model_dump(mode="json")),
        prior_ingredient_exclusions={},
        tail_product_count=2,
        tail_order_sha256=stable_json_hash(product_ids[2:]),
        max_products_per_chunk=1,
        chunk_sizes=(1, 1),
    )

    payload = checkpoint.model_dump(mode="json")
    restored = CrawlCheckpointV2.model_validate(payload)
    assert restored.ingredient_tail_skip_continuation == (
        checkpoint.ingredient_tail_skip_continuation
    )
    changed_skip = copy.deepcopy(payload)
    changed_skip["products"][product_ids[1]]["detail"]["attempts"] = 2
    with pytest.raises(ValidationError, match="skipped product state"):
        CrawlCheckpointV2.model_validate(changed_skip)
    changed_scope = copy.deepcopy(payload)
    changed_scope["ingredient_scope"]["exclusions"][product_ids[1]] = {
        "reason": "late_unavailable",
        "evidence_stage": "detail",
        "raw_ref": detail_ref,
        "payload_sha256": "a" * 64,
        "evidence_code": "product_not_found_sale_ended",
        "legal_class_raw": None,
        "material_composition_raw": None,
    }
    changed_scope["ingredient_scope"]["effective_target_count"] = 3
    with pytest.raises(ValidationError, match="preserve the semantic ingredient scope"):
        CrawlCheckpointV2.model_validate(changed_scope)


def test_v2_round_trip_preserves_page_state_and_product_memberships() -> None:
    checkpoint = _checkpoint()
    payload = checkpoint.model_dump(mode="json")
    payload["categories"]["skin_toner"] = CategoryCrawlState(
        source_category_id="1000001000100130001",
        expected_total=374,
        expected_pages=16,
        next_page=2,
        pages={
            1: RankingPageState(
                page=1,
                status=StageStatus.SUCCESS,
                raw_paths=[
                    "data/raw/oliveyoung/20260810/ranking/1000001000100130001_1.json"
                ],
                request_fingerprint="b" * 64,
                payload_sha256="c" * 64,
                page_signature="d" * 64,
                item_count=1,
                product_ids=["A000000261742"],
            )
        },
        product_order=["A000000261742"],
    ).model_dump(mode="json")
    payload["product_order"] = ["A000000261742"]
    payload["products"] = {
        "A000000261742": ProductCrawlStateV2(
            memberships=[
                ProductCategoryMembership(
                    category_key="skin_toner",
                    source_category_id="1000001000100130001",
                    page=1,
                    response_rank=1,
                    category_rank=1,
                    is_temporarily_sold_out=False,
                )
            ]
        ).model_dump(mode="json")
    }

    restored = CrawlCheckpointV2.model_validate(payload)

    page = restored.categories["skin_toner"].pages[1]
    assert page.product_ids == ["A000000261742"]
    assert page.status is StageStatus.SUCCESS
    assert restored.products["A000000261742"].memberships[0].category_rank == 1


def test_v2_rejects_scope_and_job_fingerprint_tampering() -> None:
    payload = _checkpoint().model_dump(mode="json")
    bad_scope = copy.deepcopy(payload)
    bad_scope["scope_fingerprint"] = "0" * 64
    with pytest.raises(ValidationError, match="scope fingerprint"):
        CrawlCheckpointV2.model_validate(bad_scope)

    bad_job = copy.deepcopy(payload)
    bad_job["job_fingerprint"] = "0" * 64
    with pytest.raises(ValidationError, match="job fingerprint"):
        CrawlCheckpointV2.model_validate(bad_job)


def test_v2_rejects_category_and_membership_outside_scope() -> None:
    payload = _checkpoint().model_dump(mode="json")
    payload["categories"]["makeup"] = payload["categories"].pop("lotion")
    with pytest.raises(ValidationError, match="categories must exactly match"):
        CrawlCheckpointV2.model_validate(payload)

    membership_payload = _checkpoint().model_dump(mode="json")
    membership_payload["products"] = {
        "A000000261742": ProductCrawlStateV2(
            memberships=[
                ProductCategoryMembership(
                    category_key="skin_toner",
                    source_category_id="wrong-category-id",
                    page=1,
                    response_rank=1,
                    category_rank=1,
                )
            ]
        ).model_dump(mode="json")
    }
    with pytest.raises(ValidationError, match="membership is outside"):
        CrawlCheckpointV2.model_validate(membership_payload)


def test_v2_compatibility_check_fails_closed_without_mutation() -> None:
    checkpoint = _checkpoint()
    before = checkpoint.model_dump_json()

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        checkpoint.assert_compatible(
            job_fingerprint=checkpoint.job_fingerprint,
            scope_fingerprint=checkpoint.scope_fingerprint,
            config_fingerprint="f" * 64,
        )

    assert checkpoint.model_dump_json() == before


def test_legacy_checkpoint_name_and_schema_remain_available() -> None:
    legacy = LegacyCrawlCheckpoint(category="skincare", config_sha256="legacy")

    assert CrawlCheckpoint is LegacyCrawlCheckpoint
    assert legacy.schema_version == "1.0"
    with pytest.raises(ValidationError):
        LegacyCrawlCheckpoint.model_validate(
            {
                "schema_version": "2.0",
                "category": "skincare",
                "config_sha256": "legacy",
            }
        )


def test_job_scope_requires_four_unique_categories() -> None:
    categories = _job_scope().categories

    with pytest.raises(ValidationError):
        JobScope(categories=categories[:3])
    with pytest.raises(ValidationError, match="category keys must be unique"):
        JobScope(categories=(categories[0], categories[0], categories[2], categories[3]))


def test_category_page_key_must_match_embedded_page() -> None:
    with pytest.raises(ValidationError, match="page key"):
        CategoryCrawlState(
            source_category_id="100000100010014",
            pages={1: RankingPageState(page=2)},
        )
