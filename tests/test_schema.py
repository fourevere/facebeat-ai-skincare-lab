"""Offline Pydantic v2 schema tests with synthetic rows only."""

from datetime import date, datetime, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from cosmetic.common.schema import (
    Ingredient,
    Product,
    Review,
    Source,
    make_ingredient_id,
    make_product_id,
    make_review_id,
)


def test_three_synthetic_rows_validate() -> None:
    product_id = make_product_id(Source.OLIVEYOUNG, "A000000000001")
    product = Product(
        product_id=product_id,
        source=Source.OLIVEYOUNG,
        source_product_id="A000000000001",
        brand="테스트 브랜드",
        name="테스트 수분 크림",
        price_original=20_000,
        price_sale=15_000,
        url="https://example.test/products/A000000000001",
        crawled_at=datetime(2026, 8, 10, tzinfo=timezone.utc),
    )
    review = Review(
        review_id=make_review_id(Source.OLIVEYOUNG, 101),
        product_id=product_id,
        source=Source.OLIVEYOUNG,
        rating=Decimal("4.5"),
        text="합성 테스트 리뷰입니다.",
        written_at=date(2026, 8, 9),
        crawled_at=datetime(2026, 8, 10, tzinfo=timezone.utc),
    )
    ingredient = Ingredient(
        ingredient_id=make_ingredient_id(
            name_ko="글리세린",
            name_en="Glycerin",
            cas_no="56-81-5",
        ),
        name_ko="글리세린",
        name_en="Glycerin",
        cas_no="56-81-5",
        functions=["보습제"],
    )

    assert product.product_id == product_id
    assert review.rating == Decimal("4.5")
    assert ingredient.cas_no == "56-81-5"


def test_product_id_is_namespaced_and_deterministic() -> None:
    first = make_product_id(Source.OLIVEYOUNG, "123")
    assert first == make_product_id("oliveyoung", "123")
    assert first != make_product_id(Source.HWAHAE, "123")


def test_naive_crawled_at_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Product(
            product_id=make_product_id(Source.HWAHAE, "1"),
            source=Source.HWAHAE,
            source_product_id="1",
            name="테스트",
            url="https://example.test/1",
            crawled_at=datetime(2026, 8, 10),
        )

