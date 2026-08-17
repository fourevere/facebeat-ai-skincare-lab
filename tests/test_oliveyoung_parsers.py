from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from cosmetic.common.paths import OLIVEYOUNG_CONFIG_FILE, RAW_SAMPLES_DIR
from cosmetic.parsers.oliveyoung import (
    OliveYoungRankingItem,
    extract_product_article_request,
    parse_category_page_html,
    parse_product_article_json,
    parse_product_html,
    parse_ranking_html,
    parse_review_page_json,
    parse_review_stats_json,
)

FIXTURES = Path(__file__).parent / "fixtures"

CATEGORY_SAMPLE_CASES = (
    (
        "oliveyoung_category_013_page1_20260810.html",
        "1000001000100130001",
        "스킨/토너",
        1,
        374,
        16,
        24,
        0,
    ),
    (
        "oliveyoung_category_013_page2_20260810.html",
        "1000001000100130001",
        "스킨/토너",
        2,
        374,
        16,
        24,
        0,
    ),
    (
        "oliveyoung_category_013_last_20260810.html",
        "1000001000100130001",
        "스킨/토너",
        16,
        374,
        16,
        14,
        14,
    ),
    (
        "oliveyoung_category_014_page1_20260810.html",
        "100000100010014",
        "에센스/세럼/앰플",
        1,
        912,
        38,
        24,
        0,
    ),
    (
        "oliveyoung_category_014_last_20260810.html",
        "100000100010014",
        "에센스/세럼/앰플",
        38,
        912,
        38,
        24,
        24,
    ),
    (
        "oliveyoung_category_015_page1_20260810.html",
        "100000100010015",
        "크림",
        1,
        766,
        32,
        24,
        0,
    ),
    (
        "oliveyoung_category_015_last_20260810.html",
        "100000100010015",
        "크림",
        32,
        766,
        32,
        22,
        22,
    ),
    (
        "oliveyoung_category_016_page1_20260810.html",
        "100000100010016",
        "로션",
        1,
        270,
        12,
        24,
        0,
    ),
    (
        "oliveyoung_category_016_last_20260810.html",
        "100000100010016",
        "로션",
        12,
        270,
        12,
        6,
        6,
    ),
)


def _config() -> dict:
    return yaml.safe_load(OLIVEYOUNG_CONFIG_FILE.read_text(encoding="utf-8"))


def _category_selectors() -> dict:
    selectors = dict(_config()["selectors"]["ranking"])
    selectors["pagination"] = {
        "category_id": "form#initForm input[name='dispCatNo']",
        "page": "form#initForm input[name='pageIdx']",
        "rows_per_page": "form#initForm input[name='rowsPerPage']",
        "prd_sort": "form#initForm input[name='prdSort']",
        "total_count": ".cate_info_tx span",
    }
    selectors["availability"] = {
        "sold_out": ".status_flag.soldout",
        "sold_out_texts": ["일시품절"],
    }
    return selectors


def test_ranking_sample_parses_three_products() -> None:
    config = _config()
    result = parse_ranking_html(
        (FIXTURES / "oliveyoung_ranking_sample.html").read_text(encoding="utf-8"),
        category_id="10000010001",
        category_name="스킨케어",
        selectors=config["selectors"]["ranking"],
        web_base=config["endpoints"]["web_base"],
        product_path=config["endpoints"]["product"]["path"],
    )

    assert len(result.items) == 3
    assert result.warnings == []
    assert [item.source_product_id for item in result.items] == [
        "A000000000001",
        "B000000000002",
        "A000000000003",
    ]
    assert result.items[0].price_original == 20_000
    assert result.items[0].price_sale == 15_000
    assert result.items[1].price_original == result.items[1].price_sale == 18_000
    assert result.items[1].image_url == "https://image.oliveyoung.co.kr/two.png"
    assert [item.page_rank for item in result.items] == [1, 2, 3]
    assert [item.global_rank for item in result.items] == [1, 2, 3]
    assert all(item.is_sold_out is False for item in result.items)


def test_ranking_model_accepts_legacy_interim_row_without_new_fields() -> None:
    legacy = OliveYoungRankingItem.model_validate(
        {
            "source_product_id": "A000000000001",
            "source_category_id": "10000010001",
            "source_category_name": "스킨케어",
            "rank": 7,
            "url": (
                "https://www.oliveyoung.co.kr/store/goods/getGoodsDetail.do"
                "?goodsNo=A000000000001"
            ),
        }
    )

    assert legacy.page == 1
    assert legacy.page_rank is None
    assert legacy.global_rank is None
    assert legacy.is_sold_out is False
    assert legacy.availability_raw is None


@pytest.mark.parametrize(
    (
        "filename",
        "category_id",
        "category_name",
        "expected_page",
        "expected_total",
        "expected_total_pages",
        "expected_items",
        "expected_sold_out",
    ),
    CATEGORY_SAMPLE_CASES,
)
def test_saved_category_pages_match_pagination_and_availability_contract(
    filename: str,
    category_id: str,
    category_name: str,
    expected_page: int,
    expected_total: int,
    expected_total_pages: int,
    expected_items: int,
    expected_sold_out: int,
) -> None:
    sample_path = RAW_SAMPLES_DIR / filename
    if not sample_path.exists():
        pytest.skip(f"user-provided raw sample is unavailable: {sample_path}")
    config = _config()
    page = parse_category_page_html(
        sample_path.read_text(encoding="utf-8"),
        category_id=category_id,
        category_name=category_name,
        selectors=_category_selectors(),
        web_base=config["endpoints"]["web_base"],
        product_path=config["endpoints"]["product"]["path"],
        expected_page=expected_page,
        expected_rows_per_page=24,
        expected_prd_sort="01",
    )

    assert page.page == expected_page
    assert page.rows_per_page == 24
    assert page.total_count == expected_total
    assert page.total_pages == expected_total_pages
    assert len(page.items) == expected_items
    assert page.warnings == []
    assert [item.page_rank for item in page.items] == list(range(1, expected_items + 1))
    first_global_rank = (expected_page - 1) * 24 + 1
    assert [item.global_rank for item in page.items] == list(
        range(first_global_rank, first_global_rank + expected_items)
    )
    assert sum(item.is_sold_out for item in page.items) == expected_sold_out
    if expected_sold_out:
        assert {item.availability_raw for item in page.items} == {"일시품절"}


def test_saved_category_sample_aggregate_counts() -> None:
    config = _config()
    pages = []
    for case in CATEGORY_SAMPLE_CASES:
        filename, category_id, category_name, expected_page, *_ = case
        sample_path = RAW_SAMPLES_DIR / filename
        if not sample_path.exists():
            pytest.skip(f"user-provided raw sample is unavailable: {sample_path}")
        pages.append(
            parse_category_page_html(
                sample_path.read_text(encoding="utf-8"),
                category_id=category_id,
                category_name=category_name,
                selectors=_category_selectors(),
                web_base=config["endpoints"]["web_base"],
                product_path=config["endpoints"]["product"]["path"],
                expected_page=expected_page,
                expected_rows_per_page=24,
                expected_prd_sort="01",
            )
        )

    first_pages = [page for page in pages if page.page == 1]
    last_pages = [page for page in pages if page.page == page.total_pages]
    assert [len(page.items) for page in first_pages] == [24, 24, 24, 24]
    assert [len(page.items) for page in last_pages] == [14, 24, 22, 6]
    assert sum(page.total_count for page in first_pages) == 2_322
    assert sum(item.is_sold_out for page in last_pages for item in page.items) == 66


def test_product_detail_uses_labels_for_rag_source_text() -> None:
    config = _config()
    result = parse_product_html(
        (FIXTURES / "oliveyoung_product_sample.html").read_text(encoding="utf-8"),
        source_product_id="A000000000001",
        request_url="https://www.oliveyoung.co.kr/store/goods/getGoodsDetail.do?goodsNo=A000000000001",
        selectors=config["selectors"]["product"],
    )

    assert result.warnings == []
    product = result.items[0]
    assert product.name == "진정 토너 200ml"
    assert product.brand == "브랜드 하나"
    assert product.volume == "200 ml"
    assert product.ingredients_raw == "정제수, 글리세린, 판테놀"
    assert product.functional_claims_raw == "해당사항 없음"
    assert product.image_url == "https://image.oliveyoung.co.kr/detail-one.jpg"


def test_product_detail_reads_current_next_flight_payload() -> None:
    config = _config()
    product = {
        "goodsNumber": "A000000000001",
        "goodsName": "현재 상품명",
        "onlineBrandName": "현재 브랜드",
        "salePrice": 43_000,
        "finalPrice": 23_900,
        "thumbnailImage": [
            {"url": "https://image.oliveyoung.co.kr/base", "path": "one.jpg"}
        ],
        "displayCategory": {
            "upperCategoryName": "뷰티",
            "middleCategoryName": "스킨케어",
            "lowerCategoryName": "에센스/세럼/앰플",
            "leafCategoryName": "세럼",
        },
        "options": [{"standardCode": "8800000000001", "optionName": "기본"}],
    }
    query = {
        "state": {"data": {"data": product}},
        "queryKey": ["goods", {"goodsNumber": "A000000000001"}],
    }
    flight = ["$", "$L20", None, {"state": {"queries": [query]}}]
    pushed = [1, "f:" + json.dumps(flight, ensure_ascii=False, separators=(",", ":"))]
    html = (
        "<html><head><meta property='og:url' content='https://example.test/product'/></head>"
        f"<body><script>self.__next_f.push({json.dumps(pushed, ensure_ascii=False)})</script>"
        "</body></html>"
    )

    result = parse_product_html(
        html,
        source_product_id="A000000000001",
        request_url="https://example.test/product",
        selectors=config["selectors"]["product"],
    )
    parsed = result.items[0]

    assert parsed.name == "현재 상품명"
    assert parsed.brand == "현재 브랜드"
    assert parsed.price_original == 43_000
    assert parsed.price_sale == 23_900
    assert parsed.image_url == "https://image.oliveyoung.co.kr/base/one.jpg"
    assert parsed.category_path_raw == ["뷰티", "스킨케어", "에센스/세럼/앰플", "세럼"]
    assert parsed.option_source_codes == ["8800000000001"]
    assert {warning.code for warning in result.warnings} == {
        "product_information_missing",
        "product_ingredients_raw_missing",
    }

    request = extract_product_article_request(
        html, source_product_id="A000000000001"
    )
    assert request == {
        "goodsNumber": "A000000000001",
        "liquorFlag": False,
        "goodsOptionInfoList": [
            {"standardCode": "8800000000001", "optionName": "기본"}
        ],
    }


def test_product_article_parses_official_ingredient_rows() -> None:
    config = _config()
    body = json.loads(
        (FIXTURES / "oliveyoung_product_article_sample.json").read_text(encoding="utf-8")
    )

    result = parse_product_article_json(
        body,
        source_product_id="A000000000001",
        label_aliases=config["selectors"]["product"]["label_aliases"],
    )

    assert result.warnings == []
    article = result.items[0]
    assert article.volume == "200 ml"
    assert article.ingredients_raw == "정제수, 글리세린 , 판테놀"
    assert article.functional_claims_raw == "해당사항 없음"


def test_product_not_found_requires_rendered_title_and_sale_end_description() -> None:
    config = _config()
    rules = config["catalog_ingredients"]["scope_exclusion_rules"]
    html = (
        "<html><body><strong>상품을 찾을 수 없어요</strong>"
        "<p>주소가 잘못 입력되었거나, 판매종료 또는 중지되어 해당 상품을 찾을 수 없어요.</p>"
        "</body></html>"
    )

    result = parse_product_html(
        html,
        source_product_id="A000000000001",
        request_url="https://example.test/product?goodsNo=A000000000001",
        selectors=config["selectors"]["product"],
        scope_rules=rules,
    )

    assert result.items[0].scope_evidence_code == "product_not_found_sale_ended"
    assert "product_not_found_sale_ended" in {warning.code for warning in result.warnings}

    script_only = (
        "<html><body><script>const text='상품을 찾을 수 없어요 판매종료 또는 중지';"
        "</script><strong>상품을 찾을 수 없어요</strong></body></html>"
    )
    not_excluded = parse_product_html(
        script_only,
        source_product_id="A000000000001",
        request_url="https://example.test/product?goodsNo=A000000000001",
        selectors=config["selectors"]["product"],
        scope_rules=rules,
    )
    assert not_excluded.items[0].scope_evidence_code is None


def test_medical_device_material_is_not_cosmetic_ingredients() -> None:
    config = _config()
    body = {
        "data": {
            "articleInfoList": [
                {
                    "title": "의료 기기",
                    "items": [
                        {
                            "title": "제품의 사용목적 및 사용방법",
                            "content": "성분 : 정제수, 베타글루칸\n\n손상된 피부 보호용",
                        },
                        {"title": "전성분", "content": "잘못 매핑되면 안 됨"},
                    ],
                }
            ]
        }
    }

    result = parse_product_article_json(
        body,
        source_product_id="A000000000001",
        label_aliases=config["selectors"]["product"]["label_aliases"],
        scope_rules=config["catalog_ingredients"]["scope_exclusion_rules"],
    )

    article = result.items[0]
    assert article.scope_evidence_code == "article_legal_medical_device"
    assert article.legal_class_raw == "의료 기기"
    assert article.material_composition_raw == "정제수, 베타글루칸"
    assert article.ingredients_raw is None
    assert "product_article_ingredients_missing" not in {
        warning.code for warning in result.warnings
    }


def test_quasi_drug_requires_exact_certification_label_and_value_marker() -> None:
    config = _config()
    body = {
        "data": {
            "articleInfoList": [
                {
                    "title": "기타 재화",
                    "items": [{"title": "인증·허가", "content": "센테카솔 연고 (의약외품)"}],
                }
            ]
        }
    }

    result = parse_product_article_json(
        body,
        source_product_id="A000000000001",
        label_aliases=config["selectors"]["product"]["label_aliases"],
        scope_rules=config["catalog_ingredients"]["scope_exclusion_rules"],
    )

    article = result.items[0]
    assert article.scope_evidence_code == "article_legal_quasi_drug"
    assert article.legal_class_raw == "기타 재화"
    assert article.material_composition_raw is None
    assert article.ingredients_raw is None


def test_review_samples_keep_skin_fields_but_drop_nickname() -> None:
    stats_body = json.loads(
        (FIXTURES / "oliveyoung_review_stats_sample.json").read_text(encoding="utf-8")
    )
    page_body = json.loads(
        (FIXTURES / "oliveyoung_review_cursor_sample.json").read_text(encoding="utf-8")
    )
    stats = parse_review_stats_json(stats_body, source_product_id="A000000000001")
    page = parse_review_page_json(
        page_body,
        source_product_id="A000000000001",
        trial_keywords=("무상으로 제공",),
    )

    assert stats.items[0].review_count == 321
    assert stats.items[0].rating_avg == 4.75
    assert len(page.reviews) == 3
    assert page.reviews[0].author_skin_type == "A02"
    assert page.reviews[0].author_skin_concern == ["C01", "C03"]
    assert page.reviews[1].is_trial_disclosed is True
    assert "memberNickname" not in page.reviews[0].model_dump()
    assert "nickname" not in page.reviews[0].model_dump()
    assert page.next_cursor_id == 9003
    assert page.has_next is True


def test_review_dotted_calendar_date_is_normalized_to_naive_midnight() -> None:
    body = {
        "data": {
            "goodsReviewList": [
                {
                    "reviewId": 1,
                    "createdDateTime": "2026.08.10",
                    "goodsDto": {},
                    "profileDto": {},
                }
            ],
            "hasNext": False,
        }
    }

    page = parse_review_page_json(body, source_product_id="A000000000001")

    assert page.warnings == []
    assert page.reviews[0].written_at == datetime(2026, 8, 10)
    assert page.reviews[0].written_at.tzinfo is None


def test_invalid_review_date_is_warned_and_review_is_retained() -> None:
    body = {
        "data": {
            "goodsReviewList": [
                {
                    "reviewId": 1,
                    "createdDateTime": "2026.02.31",
                    "goodsDto": {},
                    "profileDto": {},
                }
            ],
            "hasNext": False,
        }
    }

    page = parse_review_page_json(body, source_product_id="A000000000001")

    assert len(page.reviews) == 1
    assert page.reviews[0].written_at is None
    assert [warning.code for warning in page.warnings] == [
        "review_written_at_invalid"
    ]
