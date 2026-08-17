"""Pydantic v2 row schemas for the four normalized tables."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Annotated

from typing_extensions import Self

from cosmetic.common.compat import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
NonEmptyText = Annotated[str, Field(min_length=1)]
HttpUrlText = Annotated[str, Field(pattern=r"^https?://", max_length=2048)]
Rating = Annotated[
    Decimal,
    Field(ge=Decimal("0"), le=Decimal("5"), max_digits=3, decimal_places=2),
]


class Source(StrEnum):
    """Supported first-party product sources."""

    OLIVEYOUNG = "oliveyoung"
    HWAHAE = "hwahae"


def _canonical_part(value: object) -> str:
    normalized = unicodedata.normalize("NFKC", str(value)).strip()
    return re.sub(r"\s+", " ", normalized)


def _stable_sha256(*parts: object) -> str:
    payload = "\x1f".join(_canonical_part(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_product_id(source: Source | str, source_product_id: str) -> str:
    """Hash a source namespace and its native product identifier."""

    source_value = source.value if isinstance(source, Source) else source
    if not _canonical_part(source_product_id):
        raise ValueError("source_product_id must not be blank")
    return _stable_sha256(source_value, source_product_id)


def make_review_id(
    source: Source | str,
    source_review_id: str | int | None = None,
    *,
    product_id: str | None = None,
    written_at: date | None = None,
    rating: Decimal | int | float | None = None,
    text: str | None = None,
) -> str:
    """Hash a native review ID, with a deterministic content fallback when absent."""

    source_value = source.value if isinstance(source, Source) else source
    if source_review_id is not None and _canonical_part(source_review_id):
        return _stable_sha256(source_value, source_review_id)
    if not product_id or not text:
        raise ValueError("product_id and text are required when source_review_id is absent")
    return _stable_sha256(source_value, product_id, written_at or "", rating or "", text)


def make_ingredient_id(
    *,
    name_ko: str | None = None,
    name_en: str | None = None,
    cas_no: str | None = None,
) -> str:
    """Hash the strongest available normalized ingredient identity."""

    if cas_no and _canonical_part(cas_no):
        return _stable_sha256("cas", cas_no.upper())
    if name_en and _canonical_part(name_en):
        return _stable_sha256("name_en", _canonical_part(name_en).casefold())
    if name_ko and _canonical_part(name_ko):
        return _stable_sha256("name_ko", name_ko)
    raise ValueError("one of cas_no, name_en, or name_ko is required")


class TableRow(BaseModel):
    """Strict common configuration for normalized table rows."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    @field_validator("crawled_at", check_fields=False)
    @classmethod
    def normalize_crawled_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("crawled_at must be timezone-aware")
        return value.astimezone(timezone.utc)


class Product(TableRow):
    """A row in processed/products.parquet."""

    product_id: Sha256Hex
    source: Source
    source_product_id: NonEmptyText
    brand: str | None = None
    name: NonEmptyText
    category_l1: str | None = None
    category_l2: str | None = None
    category_l3: str | None = None
    price_original: int | None = Field(default=None, ge=0)
    price_sale: int | None = Field(default=None, ge=0)
    volume: str | None = None
    unit_price: Decimal | None = Field(
        default=None,
        ge=Decimal("0"),
        max_digits=14,
        decimal_places=4,
    )
    url: HttpUrlText
    image_url: HttpUrlText | None = None
    rating_avg: Rating | None = None
    review_count: int | None = Field(default=None, ge=0)
    ingredients_raw: str | None = None
    functional_claims: list[str] = Field(default_factory=list)
    skin_type_tags: list[str] = Field(default_factory=list)
    concern_tags: list[str] = Field(default_factory=list)
    is_ewg_green_only: bool | None = None
    crawled_at: datetime

    @model_validator(mode="after")
    def validate_prices(self) -> Self:
        expected_id = make_product_id(self.source, self.source_product_id)
        if self.product_id != expected_id:
            raise ValueError("product_id does not match source and source_product_id")
        if (
            self.price_original is not None
            and self.price_sale is not None
            and self.price_sale > self.price_original
        ):
            raise ValueError("price_sale must not exceed price_original")
        return self


class Review(TableRow):
    """A row in processed/reviews.parquet."""

    review_id: Sha256Hex
    product_id: Sha256Hex
    source: Source
    rating: Rating | None = None
    title: str | None = None
    text: NonEmptyText
    author_skin_type: str | None = None
    author_skin_concern: list[str] = Field(default_factory=list)
    author_age_group: str | None = None
    helpful_count: int | None = Field(default=None, ge=0)
    written_at: date | None = None
    crawled_at: datetime


class Ingredient(TableRow):
    """A row in processed/ingredients.parquet."""

    ingredient_id: Sha256Hex
    name_ko: str | None = None
    name_en: str | None = None
    cas_no: str | None = Field(default=None, pattern=r"^\d{2,7}-\d{2}-\d$")
    functions: list[str] = Field(default_factory=list)
    ewg_grade: int | None = Field(default=None, ge=1, le=10)
    hwahae_grade: int | None = Field(default=None, ge=0, le=10)
    is_allergen_20: bool | None = None
    is_comedogenic: bool | None = None
    note: str | None = None

    @model_validator(mode="after")
    def require_identity(self) -> Self:
        if not any((self.name_ko, self.name_en, self.cas_no)):
            raise ValueError("at least one ingredient identity field is required")
        expected_id = make_ingredient_id(
            name_ko=self.name_ko,
            name_en=self.name_en,
            cas_no=self.cas_no,
        )
        if self.ingredient_id != expected_id:
            raise ValueError("ingredient_id does not match the strongest identity field")
        return self


class ProductIngredient(TableRow):
    """A row in processed/product_ingredients.parquet."""

    product_id: Sha256Hex
    ingredient_id: Sha256Hex
    rank: int = Field(ge=1)
    is_key: bool = False
