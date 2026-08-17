from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import scripts.audit_oliveyoung_ingredients as audit_cli

from cosmetic.crawlers.base import (
    CrawlCheckpointV2,
    DerivedIngredientScope,
    IngredientArticleBrowserRecovery,
    IngredientArticleNoBrowserRecovery,
    IngredientScopeExclusion,
    IngredientScopeExclusionReason,
    IngredientTailSkipContinuation,
    JobScope,
    ProductCategoryMembership,
    ProductCrawlStateV2,
    ScopeCategory,
    StageState,
    StageStatus,
    stable_json_hash,
)
from cosmetic.preprocess.ingredient_coverage_audit import (
    audit_oliveyoung_ingredient_coverage,
)


PRODUCT_ONE = "A000000000001"
PRODUCT_TWO = "A000000000002"


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _raw(
    root: Path,
    *,
    product_id: str,
    stage: str,
    body: str,
    declared_hash: str | None = None,
    sensitive_meta: bool = False,
) -> tuple[str, str]:
    suffix = "" if stage == "detail" else "_article_v2"
    relative = f"data/raw/oliveyoung/20260810/product/{product_id}{suffix}.json"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = declared_hash or hashlib.sha256(body.encode("utf-8")).hexdigest()
    meta: dict[str, Any] = {
        "url": (
            f"https://www.oliveyoung.co.kr/goods?goodsNo={product_id}"
            if stage == "detail"
            else "https://www.oliveyoung.co.kr/goods/api/v1/article"
        ),
        "method": "GET" if stage == "detail" else "POST",
        "params": (
            {"query": {"goodsNo": product_id}}
            if stage == "detail"
            else {"json": {"goodsNumber": product_id}}
        ),
        "status": 200,
        "fetched_at": "2026-08-10T10:00:00+09:00",
        "collector": "script",
        "page": 1,
        "payload_sha256": digest,
    }
    if sensitive_meta:
        meta["headers"] = {"Authorization": "secret"}
    path.write_text(
        json.dumps({"_meta": meta, "_body": body}, ensure_ascii=False),
        encoding="utf-8",
    )
    return relative, digest


def _checkpoint(root: Path, *, complete_second: bool = False) -> tuple[Path, dict[str, str]]:
    categories = tuple(
        ScopeCategory(key=key, source_category_id=source_id, name=name)
        for key, source_id, name in (
            ("skin_toner", "1001", "스킨/토너"),
            ("essence_serum_ampoule", "1002", "에센스/세럼/앰플"),
            ("cream", "1003", "크림"),
            ("lotion", "1004", "로션"),
        )
    )
    checkpoint = CrawlCheckpointV2.create(
        job_id="fixture",
        contract_version="v1",
        job_scope=JobScope(categories=categories),
        config_fingerprint="a" * 64,
    )
    refs: dict[str, str] = {}
    for position, product_id in enumerate((PRODUCT_ONE, PRODUCT_TWO), 1):
        should_complete = position == 1 or complete_second
        if should_complete:
            detail_ref, _ = _raw(
                root, product_id=product_id, stage="detail", body=f"<p>{product_id}</p>"
            )
            article_ref, _ = _raw(
                root,
                product_id=product_id,
                stage="article",
                body=json.dumps({"goodsNumber": product_id}),
            )
            refs[f"{product_id}:detail"] = detail_ref
            refs[f"{product_id}:article"] = article_ref
            detail_state = StageState(
                status=StageStatus.WARNING,
                attempts=1,
                raw_paths=[detail_ref],
                collected=1,
                warnings=["official_notice_fallback_required"],
            )
            article_state = StageState(
                status=StageStatus.SUCCESS,
                attempts=1,
                raw_paths=[article_ref],
                collected=1,
            )
        else:
            detail_state = StageState()
            article_state = StageState()
        checkpoint.product_order.append(product_id)
        checkpoint.products[product_id] = ProductCrawlStateV2(
            detail=detail_state,
            article=article_state,
            memberships=[
                ProductCategoryMembership(
                    category_key="skin_toner" if position == 1 else "cream",
                    source_category_id="1001" if position == 1 else "1003",
                    page=1,
                    response_rank=position,
                    category_rank=position,
                    is_temporarily_sold_out=False,
                )
            ],
        )
    checkpoint_path = root / "checkpoint.json"
    checkpoint_path.write_text(
        checkpoint.model_dump_json(indent=2), encoding="utf-8"
    )
    return checkpoint_path, refs


def _rows(
    root: Path,
    refs: dict[str, str],
    *,
    include_second: bool = False,
    second_ingredients: str = "정제수, 세라마이드",
) -> tuple[Path, Path, Path, Path]:
    products = (PRODUCT_ONE, PRODUCT_TWO) if include_second else (PRODUCT_ONE,)
    ranking = root / "ranking.jsonl"
    details = root / "details.jsonl"
    articles = root / "articles.jsonl"
    failures = root / "failures.jsonl"
    _jsonl(
        ranking,
        [
            {
                "source_product_id": product_id,
                "brand": f"브랜드-{index}",
                "name": f"상품-{index}",
                "price_original": 20_000,
                "price_sale": 15_000,
                "url": f"https://example.test/{product_id}",
                "image_url": f"https://example.test/{product_id}.jpg",
                "is_sold_out": False,
            }
            for index, product_id in enumerate((PRODUCT_ONE, PRODUCT_TWO), 1)
        ],
    )
    detail_rows: list[dict[str, Any]] = []
    article_rows: list[dict[str, Any]] = []
    for index, product_id in enumerate(products, 1):
        detail_body = f"<p>{product_id}</p>"
        article_body = json.dumps({"goodsNumber": product_id})
        detail_rows.append(
            {
                "source": "oliveyoung",
                "source_product_id": product_id,
                "brand": f"브랜드-{index}",
                "name": f"상품-{index}",
                "price_original": 20_000,
                "price_sale": 15_000,
                "url": f"https://example.test/{product_id}",
                "image_url": f"https://example.test/{product_id}.jpg",
                "category_path_raw": ["뷰티", "스킨케어"],
                "raw_ref": refs[f"{product_id}:detail"],
                "payload_sha256": hashlib.sha256(detail_body.encode()).hexdigest(),
                "parser_version": "test-v1",
            }
        )
        article_rows.append(
            {
                "source": "oliveyoung",
                "source_product_id": product_id,
                "volume": "200 ml",
                "skin_spec_raw": "모든 피부",
                "ingredients_raw": (
                    "정제수, 글리세린, 부틸렌글라이콜"
                    if product_id == PRODUCT_ONE
                    else second_ingredients
                ),
                "functional_claims_raw": "해당사항 없음",
                "raw_ref": refs[f"{product_id}:article"],
                "payload_sha256": hashlib.sha256(article_body.encode()).hexdigest(),
                "parser_version": "test-v1",
                "content_origin": "official_product_notice",
            }
        )
    _jsonl(details, detail_rows)
    _jsonl(articles, article_rows)
    _jsonl(failures, [])
    return ranking, details, articles, failures


def _audit(
    root: Path,
    checkpoint: Path,
    ranking: Path,
    details: Path,
    articles: Path,
    failures: Path,
):
    return audit_oliveyoung_ingredient_coverage(
        project_root=root,
        checkpoint_path=checkpoint,
        ranking_path=ranking,
        details_path=details,
        articles_path=articles,
        failures_path=failures,
        raw_root=root / "data/raw",
    )


def test_reports_complete_pending_category_and_privacy_safe_sample(tmp_path: Path) -> None:
    checkpoint, refs = _checkpoint(tmp_path)
    ranking, details, articles, failures = _rows(tmp_path, refs)

    report = _audit(
        tmp_path, checkpoint, ranking, details, articles, failures
    )

    assert report.target_product_count == 2
    assert report.completed_product_count == 1
    assert report.pending_product_count == 1
    assert report.failed_product_count == 0
    assert report.ingredients.present_products == 1
    assert report.ingredients.missing_products == 1
    assert report.field_coverage["ingredients_raw"].missing_rate == 0.5
    assert report.categories[0].completed_products == 1
    assert report.categories[2].pending_products == 1
    assert report.raw_lineage.selected_lineage_errors == 0
    assert report.integrity_passed is True
    assert report.ready_for_next_stage is False
    assert len(report.samples) == 1
    serialized = report.model_dump_json()
    assert "정제수" not in serialized
    assert report.samples[0].ingredient_char_count > 0


def test_detects_duplicates_privacy_and_bad_ingredient_encoding(tmp_path: Path) -> None:
    checkpoint, refs = _checkpoint(tmp_path, complete_second=True)
    ranking, details, articles, failures = _rows(
        tmp_path,
        refs,
        include_second=True,
        second_ingredients="정제수, \ufffd, 글리세린",
    )
    detail_rows = [json.loads(line) for line in details.read_text(encoding="utf-8").splitlines()]
    detail_rows.append(detail_rows[0])
    detail_rows[0]["authorization"] = "must-not-be-stored"
    _jsonl(details, detail_rows)

    report = _audit(
        tmp_path, checkpoint, ranking, details, articles, failures
    )

    assert report.detail_dedup.exact_duplicate_rows == 1
    assert report.detail_dedup.natural_key_duplicate_rows == 1
    assert report.privacy_key_violations == 2
    assert report.ingredients.replacement_character_products == 1
    assert report.failed_product_count == 1
    codes = {finding.code for finding in report.findings}
    assert "detail_natural_key_duplicate_rows" in codes
    assert "interim_privacy_key" in codes
    assert "ingredients_replacement_character" in codes
    assert report.integrity_passed is False


def test_detects_raw_body_hash_and_selected_lineage_failure(tmp_path: Path) -> None:
    checkpoint, refs = _checkpoint(tmp_path)
    ranking, details, articles, failures = _rows(tmp_path, refs)
    article_path = tmp_path / refs[f"{PRODUCT_ONE}:article"]
    envelope = json.loads(article_path.read_text(encoding="utf-8"))
    envelope["_body"] = "tampered"
    article_path.write_text(json.dumps(envelope), encoding="utf-8")

    report = _audit(
        tmp_path, checkpoint, ranking, details, articles, failures
    )

    assert report.raw_lineage.body_hash_errors == 1
    assert report.raw_lineage.selected_lineage_errors == 1
    assert report.completed_product_count == 0
    assert report.failed_product_count == 1
    assert report.pending_product_count == 1
    assert report.integrity_passed is False


def test_windows_cli_reconfigures_stdout_as_strict_utf8(monkeypatch) -> None:
    calls: list[dict[str, str]] = []

    class FakeStdout:
        def reconfigure(self, **kwargs: str) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(audit_cli.sys, "platform", "win32")
    monkeypatch.setattr(audit_cli.sys, "stdout", FakeStdout())

    audit_cli._configure_utf8_stdout()

    assert calls == [{"encoding": "utf-8", "errors": "strict"}]


def test_audit_excludes_late_unavailable_from_effective_ingredient_denominator(
    tmp_path: Path,
) -> None:
    checkpoint_path, refs = _checkpoint(tmp_path)
    ranking, details, articles, failures = _rows(tmp_path, refs)
    checkpoint = CrawlCheckpointV2.model_validate_json(
        checkpoint_path.read_text(encoding="utf-8")
    )
    late_body = (
        "<html><body><strong>상품을 찾을 수 없어요</strong>"
        "<p>판매종료 또는 중지되어 해당 상품을 찾을 수 없어요.</p></body></html>"
    )
    late_ref, late_digest = _raw(
        tmp_path,
        product_id=PRODUCT_TWO,
        stage="detail",
        body=late_body,
    )
    checkpoint.products[PRODUCT_TWO].detail = StageState(
        status=StageStatus.WARNING,
        attempts=1,
        raw_paths=[late_ref],
        collected=1,
    )
    rules = {
        "product_not_found_titles": ["상품을 찾을 수 없어요"],
        "sale_end_description_markers": ["판매종료 또는 중지"],
        "medical_device_group_titles": ["의료 기기"],
        "certification_labels": ["인증·허가"],
        "quasi_drug_value_markers": ["의약외품"],
        "material_composition_prefixes": ["성분 :", "성분:"],
    }
    checkpoint.ingredient_scope = DerivedIngredientScope(
        policy_fingerprint=stable_json_hash(
            {
                "policy_version": "oliveyoung-ingredient-scope-v1",
                "rules": rules,
            }
        ),
        product_order_sha256=stable_json_hash(checkpoint.product_order),
        target_limit=2,
        effective_target_count=1,
        exclusions={
            PRODUCT_TWO: IngredientScopeExclusion(
                reason=IngredientScopeExclusionReason.LATE_UNAVAILABLE,
                evidence_stage="detail",
                raw_ref=late_ref,
                payload_sha256=late_digest,
                evidence_code="product_not_found_sale_ended",
            )
        },
    )
    checkpoint_path.write_text(checkpoint.model_dump_json(indent=2), encoding="utf-8")
    config_path = tmp_path / "oliveyoung.yaml"
    config_path.write_text(
        json.dumps(
            {"catalog_ingredients": {"scope_exclusion_rules": rules}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    report = audit_oliveyoung_ingredient_coverage(
        project_root=tmp_path,
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        ranking_path=ranking,
        details_path=details,
        articles_path=articles,
        failures_path=failures,
        raw_root=tmp_path / "data/raw",
    )

    assert report.target_product_count == 2
    assert report.effective_target_product_count == 1
    assert report.excluded_late_unavailable_count == 1
    assert report.excluded_non_cosmetic_count == 0
    assert report.completed_product_count == 1
    assert report.pending_product_count == 0
    assert report.failed_product_count == 0
    assert report.field_coverage["ingredients_raw"].target == 1
    assert report.collection_complete is True
    assert report.ready_for_next_stage is True


def test_audit_preserves_semantic_denominator_and_reports_actionable_skip(
    tmp_path: Path,
) -> None:
    checkpoint_path, refs = _checkpoint(tmp_path, complete_second=True)
    ranking, details, articles, failures = _rows(
        tmp_path,
        refs,
        include_second=True,
    )
    checkpoint = CrawlCheckpointV2.model_validate_json(
        checkpoint_path.read_text(encoding="utf-8")
    )
    old_article_ref = refs[f"{PRODUCT_TWO}:article"]
    old_article_path = tmp_path / old_article_ref
    old_article_path.unlink()
    article_rows = [
        json.loads(line)
        for line in articles.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    _jsonl(
        articles,
        [row for row in article_rows if row["source_product_id"] != PRODUCT_TWO],
    )

    request_fingerprint = "d" * 64
    failed_refs: list[str] = []
    failed_hashes: list[str] = []
    for index in (1, 2):
        body = f"synthetic challenge {index}"
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        relative = (
            "data/raw/oliveyoung/20260810/product/"
            f"{PRODUCT_TWO}_article_v2_http403_{digest[:12]}.json"
        )
        path = tmp_path / relative
        path.write_text(
            json.dumps(
                {
                    "_meta": {
                        "url": "https://www.oliveyoung.co.kr/goods/api/v1/article",
                        "method": "POST",
                        "params": {
                            "query": {},
                            "json": {"goodsNumber": PRODUCT_TWO},
                            "context": {"failed_status": 403},
                        },
                        "status": 403,
                        "fetched_at": "2026-08-10T10:00:00+09:00",
                        "collector": "script",
                        "page": 1,
                        "payload_sha256": digest,
                        "request_fingerprint": request_fingerprint,
                        "response_headers": {"cf-mitigated": "challenge"},
                    },
                    "_body": body,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        failed_refs.append(relative)
        failed_hashes.append(digest)

    failed_product = checkpoint.products[PRODUCT_TWO]
    failed_product.article = StageState(
        status=StageStatus.PERMANENT_FAILED,
        attempts=2,
        raw_paths=failed_refs,
        last_error="HTTP 403",
    )
    detail_ref = failed_product.detail.raw_paths[0]
    h017 = IngredientArticleBrowserRecovery(
        phase="bootstrap_consumed",
        product_id=PRODUCT_TWO,
        catalog_position=2,
        previous_target_limit=2,
        target_limit=4,
        detail_raw_ref=detail_ref,
        detail_payload_sha256="a" * 64,
        detail_request_fingerprint="b" * 64,
        failure_raw_ref=failed_refs[0],
        failure_payload_sha256=failed_hashes[0],
        failure_request_fingerprint=request_fingerprint,
        article_request_sha256="e" * 64,
    )
    # The audit fixture has two products; append two inert tail states solely to
    # satisfy the persisted H-017/H-018 positional contract, then exclude them
    # semantically from this fixture's user-facing assertions.
    tail_ids = ["A000000000003", "A000000000004"]
    checkpoint.product_order.extend(tail_ids)
    ranking_rows = [
        json.loads(line)
        for line in ranking.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    detail_rows = [
        json.loads(line)
        for line in details.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    current_article_rows = [
        json.loads(line)
        for line in articles.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for offset, tail_id in enumerate(tail_ids, start=3):
        detail_body = f"<p>{tail_id}</p>"
        article_body = json.dumps({"goodsNumber": tail_id})
        tail_detail_ref, tail_detail_hash = _raw(
            tmp_path,
            product_id=tail_id,
            stage="detail",
            body=detail_body,
        )
        tail_article_ref, tail_article_hash = _raw(
            tmp_path,
            product_id=tail_id,
            stage="article",
            body=article_body,
        )
        checkpoint.products[tail_id] = ProductCrawlStateV2(
            detail=StageState(
                status=StageStatus.WARNING,
                attempts=1,
                raw_paths=[tail_detail_ref],
                collected=1,
                warnings=["official_notice_fallback_required"],
            ),
            article=StageState(
                status=StageStatus.SUCCESS,
                attempts=1,
                raw_paths=[tail_article_ref],
                collected=1,
            ),
            memberships=[
                ProductCategoryMembership(
                    category_key="skin_toner",
                    source_category_id="1001",
                    page=1,
                    response_rank=offset,
                    category_rank=offset,
                    is_temporarily_sold_out=False,
                )
            ],
        )
        ranking_rows.append(
            {
                "source_product_id": tail_id,
                "brand": f"brand-{offset}",
                "name": f"product-{offset}",
                "price_original": 20_000,
                "price_sale": 15_000,
                "url": f"https://example.test/{tail_id}",
                "image_url": f"https://example.test/{tail_id}.jpg",
                "is_sold_out": False,
            }
        )
        detail_rows.append(
            {
                "source": "oliveyoung",
                "source_product_id": tail_id,
                "brand": f"brand-{offset}",
                "name": f"product-{offset}",
                "price_original": 20_000,
                "price_sale": 15_000,
                "url": f"https://example.test/{tail_id}",
                "image_url": f"https://example.test/{tail_id}.jpg",
                "category_path_raw": ["beauty", "skincare"],
                "raw_ref": tail_detail_ref,
                "payload_sha256": tail_detail_hash,
                "parser_version": "test-v1",
            }
        )
        current_article_rows.append(
            {
                "source": "oliveyoung",
                "source_product_id": tail_id,
                "volume": "200 ml",
                "skin_spec_raw": "all skin",
                "ingredients_raw": "water glycerin",
                "functional_claims_raw": "none",
                "raw_ref": tail_article_ref,
                "payload_sha256": tail_article_hash,
                "parser_version": "test-v1",
                "content_origin": "official_product_notice",
            }
        )
    _jsonl(ranking, ranking_rows)
    _jsonl(details, detail_rows)
    _jsonl(articles, current_article_rows)
    rules = {
        "product_not_found_titles": ["product not found"],
        "sale_end_description_markers": ["sale ended"],
        "medical_device_group_titles": ["medical device"],
        "certification_labels": ["certification"],
        "quasi_drug_value_markers": ["quasi drug"],
        "material_composition_prefixes": ["composition:"],
    }
    config_path = tmp_path / "config/oliveyoung.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(
            {"catalog_ingredients": {"scope_exclusion_rules": rules}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    checkpoint.ingredient_scope = DerivedIngredientScope(
        policy_fingerprint=stable_json_hash(
            {
                "policy_version": "oliveyoung-ingredient-scope-v1",
                "rules": rules,
            }
        ),
        product_order_sha256=stable_json_hash(checkpoint.product_order),
        target_limit=4,
        effective_target_count=4,
    )
    checkpoint.ingredient_article_browser_recovery = h017
    consumed_at = datetime(2026, 8, 11, 1, 13, tzinfo=timezone.utc)
    h018 = IngredientArticleNoBrowserRecovery(
        phase="probe_consumed",
        product_id=PRODUCT_TWO,
        catalog_position=2,
        previous_target_limit=2,
        target_limit=4,
        detail_raw_ref=detail_ref,
        detail_payload_sha256="a" * 64,
        detail_request_fingerprint="b" * 64,
        failure_raw_ref=failed_refs[0],
        failure_payload_sha256=failed_hashes[0],
        failure_request_fingerprint=request_fingerprint,
        article_request_sha256="e" * 64,
        h017_recovery_sha256=stable_json_hash(h017.model_dump(mode="json")),
        source_checkpoint_sha256="f" * 64,
        source_checkpoint_h018_field_present=True,
        prior_checkpoint_updated_at=consumed_at,
        minimum_cooldown_seconds=3600,
        cooldown_not_before=consumed_at + timedelta(seconds=3600),
        tail_product_count=2,
        tail_order_sha256=stable_json_hash(tail_ids),
    )
    checkpoint.ingredient_article_no_browser_recovery = h018
    scope = checkpoint.ingredient_scope
    assert scope is not None
    checkpoint.ingredient_tail_skip_continuation = IngredientTailSkipContinuation(
        phase="tail_succeeded",
        authorized_at=consumed_at + timedelta(hours=2),
        product_id=PRODUCT_TWO,
        catalog_position=2,
        previous_target_limit=2,
        intermediate_target_limit=3,
        target_limit=4,
        final_failure_raw_ref=failed_refs[1],
        final_failure_payload_sha256=failed_hashes[1],
        final_failure_request_fingerprint=request_fingerprint,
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
        tail_order_sha256=stable_json_hash(tail_ids),
        max_products_per_chunk=1,
        chunk_sizes=(1, 1),
    )
    checkpoint_path.write_text(checkpoint.model_dump_json(indent=2), encoding="utf-8")

    report = _audit(tmp_path, checkpoint_path, ranking, details, articles, failures)

    assert report.effective_target_product_count == 4
    assert report.user_approved_skipped_count == 1
    assert report.actionable_target_product_count == 3
    assert report.actionable_completed_product_count == 3
    assert report.actionable_pending_product_count == 0
    assert report.actionable_collection_complete is True
    assert report.actionable_ready_for_next_stage is True
    assert report.collection_complete is False
    assert report.failed_product_count == 1
    assert report.ingredients.present_products == 3
    assert report.ingredients.missing_products == 1
