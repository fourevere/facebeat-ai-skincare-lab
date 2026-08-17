from __future__ import annotations

import csv
import io

from cosmetic.crawlers.base import (
    CategoryCrawlState,
    CrawlCheckpointV2,
    JobScope,
    ProductCategoryMembership,
    ProductCrawlStateV2,
    RankingPageState,
    ScopeCategory,
    StageState,
    StageStatus,
)
from cosmetic.preprocess.catalog_export import (
    build_catalog_export,
    render_csv_bytes,
)


def _success(raw_path: str, *, collected: int = 1) -> StageState:
    return StageState(
        status=StageStatus.SUCCESS,
        attempts=1,
        raw_paths=[raw_path],
        collected=collected,
        has_next=False,
    )


def _checkpoint() -> CrawlCheckpointV2:
    categories = tuple(
        ScopeCategory(key=key, source_category_id=source_id, name=name)
        for key, source_id, name in (
            ("skin_toner", "cat1", "스킨/토너"),
            ("essence", "cat2", "에센스"),
            ("cream", "cat3", "크림"),
            ("lotion", "cat4", "로션"),
        )
    )
    checkpoint = CrawlCheckpointV2.create(
        job_id="test_catalog",
        contract_version="test-v1",
        job_scope=JobScope(categories=categories),
        config_fingerprint="a" * 64,
    )
    checkpoint.categories["skin_toner"] = CategoryCrawlState(
        source_category_id="cat1",
        expected_total=1,
        expected_pages=1,
        next_page=2,
        pages={
            1: RankingPageState(
                page=1,
                status=StageStatus.SUCCESS,
                raw_paths=["ranking.json"],
                item_count=1,
                product_ids=["A000000000001"],
            )
        },
        product_order=["A000000000001"],
        complete=True,
    )
    for key, source_id in (("essence", "cat2"), ("cream", "cat3"), ("lotion", "cat4")):
        checkpoint.categories[key] = CategoryCrawlState(
            source_category_id=source_id,
            expected_total=0,
            expected_pages=0,
            complete=True,
        )
    checkpoint.product_order = ["A000000000001"]
    checkpoint.products = {
        "A000000000001": ProductCrawlStateV2(
            detail=StageState(
                status=StageStatus.WARNING,
                attempts=1,
                raw_paths=["detail.json"],
            ),
            article=_success("article.json"),
            review_stats=_success("stats.json"),
            reviews=_success("reviews.json"),
            image=_success("image.jpg"),
            memberships=[
                ProductCategoryMembership(
                    category_key="skin_toner",
                    source_category_id="cat1",
                    page=1,
                    response_rank=1,
                    category_rank=1,
                    is_temporarily_sold_out=False,
                )
            ],
        )
    }
    return CrawlCheckpointV2.model_validate(checkpoint.model_dump(mode="json"))


def test_build_catalog_export_preserves_full_ingredients_and_source_category() -> None:
    checkpoint = _checkpoint()
    fingerprint = checkpoint.job_fingerprint
    bundle = build_catalog_export(
        checkpoint=checkpoint,
        ranking_rows=[
            {
                "source_product_id": "A000000000001",
                "category_key": "skin_toner",
                "page": 1,
                "page_rank": 1,
                "raw_ref": "ranking.json",
                "job_fingerprint": fingerprint,
                "is_sold_out": False,
                "brand": "테스트브랜드",
                "name": "테스트 토너",
                "price_original": 20_000,
                "price_sale": 10_000,
                "url": "https://example.test/product",
                "image_url": "https://example.test/image.jpg",
            }
        ],
        detail_rows=[
            {
                "source_product_id": "A000000000001",
                "raw_ref": "detail.json",
                "brand": "테스트브랜드",
                "name": "테스트 토너",
                "price_original": 20_000,
                "price_sale": 10_000,
                "url": "https://example.test/product",
                "image_url": "https://example.test/image.jpg",
                "category_path_raw": ["뷰티", "스킨케어", "스킨/토너"],
            }
        ],
        article_rows=[
            {
                "source_product_id": "A000000000001",
                "raw_ref": "article.json",
                "volume": "200 ml",
                "skin_spec_raw": "모든 피부 타입",
                "ingredients_raw": '정제수, "테스트,성분"\n글리세린',
                "functional_claims_raw": "해당사항 없음",
            }
        ],
        review_stats_rows=[
            {
                "source_product_id": "A000000000001",
                "raw_ref": "stats.json",
                "review_count": 1,
                "rating_avg": 4.5,
                "rating_distribution": {"5": 50, "4": 50},
            }
        ],
        review_rows=[
            {
                "source_product_id": "A000000000001",
                "source_review_id": "review-1",
                "raw_ref": "reviews.json",
            }
        ],
        image_rows=[
            {
                "source_product_id": "A000000000001",
                "local_path": "image.jpg",
                "sha256": "b" * 64,
            }
        ],
        limit=1,
    )

    product = bundle.products[0]
    assert product.ingredients_raw == '정제수, "테스트,성분"\n글리세린'
    assert product.category_path == ["뷰티", "스킨케어", "스킨/토너"]
    assert product.discount_rate_percent == 50.0
    assert product.collected_review_count == 1
    assert product.image_sha256 == "b" * 64
    assert bundle.categories[0].displayed_unique == 1
    assert bundle.categories[0].available_unique == 1
    assert bundle.categories[0].review_products == 1
    assert bundle.categories[-1].displayed_occurrences == 1


def test_render_csv_bytes_is_utf8_sig_round_trip_and_deterministic() -> None:
    rows = [{"이름": "토너", "전성분": '정제수, "성분"\n글리세린'}]
    first = render_csv_bytes(("이름", "전성분"), rows)
    second = render_csv_bytes(("이름", "전성분"), rows)

    assert first.startswith(b"\xef\xbb\xbf")
    assert first == second
    parsed = list(csv.DictReader(io.StringIO(first.decode("utf-8-sig"))))
    assert parsed == rows


def test_render_csv_bytes_guards_excel_formula_prefixes() -> None:
    payload = render_csv_bytes(("상품명",), [{"상품명": "=HYPERLINK(\"x\")"}])
    parsed = next(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
    assert parsed["상품명"] == "'=HYPERLINK(\"x\")"
