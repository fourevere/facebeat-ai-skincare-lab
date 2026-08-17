"""Pure Olive Young HTML/JSON parsers.

No function in this module performs file or network I/O.  Unknown or missing
fields are reported as warnings so a single drifted item cannot terminate a run.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from math import ceil
from typing import Any, Generic, Literal, TypeVar
from urllib.parse import parse_qs, urljoin, urlparse

from bs4 import BeautifulSoup
from bs4.element import Tag
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

T = TypeVar("T")
_NUMBER = re.compile(r"[0-9][0-9,]*")
_DOTTED_REVIEW_DATE = re.compile(r"^[0-9]{4}\.[0-9]{2}\.[0-9]{2}$")


class ParseWarning(BaseModel):
    """A recoverable parser problem with machine-readable context."""

    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    location: str | None = None


@dataclass(frozen=True, slots=True)
class ParseResult(Generic[T]):
    """Parsed items plus recoverable warnings."""

    items: list[T]
    warnings: list[ParseWarning]


class OliveYoungRow(BaseModel):
    """Strict base for source-shaped interim rows."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class OliveYoungRankingItem(OliveYoungRow):
    source: str = "oliveyoung"
    source_product_id: str
    source_category_id: str
    source_category_name: str
    rank: int = Field(ge=1)
    brand: str | None = None
    name: str | None = None
    price_original: int | None = Field(default=None, ge=0)
    price_sale: int | None = Field(default=None, ge=0)
    url: str
    image_url: str | None = None
    promotions: list[str] = Field(default_factory=list)
    # These fields are optional/defaulted so existing TOP100 interim JSONL rows
    # remain loadable.  Category-page parsing always fills page_rank and
    # global_rank explicitly.
    page: int = Field(default=1, ge=1)
    page_rank: int | None = Field(default=None, ge=1)
    global_rank: int | None = Field(default=None, ge=1)
    is_sold_out: bool = False
    availability_raw: str | None = None


class CategoryPage(OliveYoungRow):
    """Validated metadata and product occurrences from one category page."""

    source: str = "oliveyoung"
    source_category_id: str
    source_category_name: str
    page: int = Field(ge=1)
    rows_per_page: int = Field(ge=1)
    prd_sort: str = Field(min_length=1)
    total_count: int = Field(ge=0)
    total_pages: int = Field(ge=0)
    items: list[OliveYoungRankingItem] = Field(default_factory=list)
    warnings: list[ParseWarning] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_page_contract(self) -> CategoryPage:
        expected_pages = ceil(self.total_count / self.rows_per_page)
        if self.total_pages != expected_pages:
            raise ValueError(
                f"total_pages={self.total_pages} differs from ceil(total_count / "
                f"rows_per_page)={expected_pages}"
            )
        if self.total_pages == 0:
            if self.items:
                raise ValueError("a zero-total category page cannot contain product items")
        elif self.page > self.total_pages:
            raise ValueError(
                f"page={self.page} exceeds total_pages={self.total_pages}"
            )
        if len(self.items) > self.rows_per_page:
            raise ValueError(
                f"page contains {len(self.items)} items but rows_per_page={self.rows_per_page}"
            )
        for expected_page_rank, item in enumerate(self.items, start=1):
            expected_global_rank = (self.page - 1) * self.rows_per_page + expected_page_rank
            if item.page != self.page:
                raise ValueError("item page differs from category page metadata")
            if item.page_rank != expected_page_rank:
                raise ValueError("item page_rank is not contiguous in source-card order")
            if item.global_rank != expected_global_rank or item.rank != expected_global_rank:
                raise ValueError("item global rank differs from pagination metadata")
        return self


class OliveYoungProductDetail(OliveYoungRow):
    source: str = "oliveyoung"
    source_product_id: str
    brand: str | None = None
    name: str | None = None
    price_original: int | None = Field(default=None, ge=0)
    price_sale: int | None = Field(default=None, ge=0)
    url: str
    image_url: str | None = None
    volume: str | None = None
    skin_spec_raw: str | None = None
    usage_raw: str | None = None
    ingredients_raw: str | None = None
    functional_claims_raw: str | None = None
    precautions_raw: str | None = None
    category_path_raw: list[str] = Field(default_factory=list)
    option_source_codes: list[str] = Field(default_factory=list)
    scope_evidence_code: Literal["product_not_found_sale_ended"] | None = None


class OliveYoungReviewStats(OliveYoungRow):
    source: str = "oliveyoung"
    source_product_id: str
    review_count: int = Field(default=0, ge=0)
    rating_avg: float | None = Field(default=None, ge=0, le=5)
    rating_distribution: dict[int, float | int | None] = Field(default_factory=dict)


class OliveYoungProductArticle(OliveYoungRow):
    """Official product-notice fields returned by the current article API."""

    source: str = "oliveyoung"
    source_product_id: str
    volume: str | None = None
    skin_spec_raw: str | None = None
    usage_raw: str | None = None
    ingredients_raw: str | None = None
    functional_claims_raw: str | None = None
    precautions_raw: str | None = None
    legal_class_raw: str | None = None
    material_composition_raw: str | None = None
    scope_evidence_code: Literal[
        "article_legal_medical_device",
        "article_legal_quasi_drug",
    ] | None = None


class OliveYoungReviewItem(OliveYoungRow):
    source: str = "oliveyoung"
    source_product_id: str
    source_review_id: str
    rating: float | None = Field(default=None, ge=0, le=5)
    text: str = ""
    written_at: datetime | None = None
    review_type: str | None = None
    option_name: str | None = None
    author_skin_type: str | None = None
    author_skin_tone: str | None = None
    author_skin_concern: list[str] = Field(default_factory=list)
    helpful_count: int | None = Field(default=None, ge=0)
    useful_score: float | int | None = None
    has_photo: bool | None = None
    is_repurchase: bool | None = None
    is_trial_disclosed: bool = False


@dataclass(frozen=True, slots=True)
class ReviewPage:
    """One parsed cursor response and its continuation state."""

    reviews: list[OliveYoungReviewItem]
    next_cursor_id: Any
    next_cursor_score: Any
    next_cursor_count: int | None
    has_next: bool
    warnings: list[ParseWarning]


def _number(text: str | None) -> int | None:
    if not text:
        return None
    match = _NUMBER.search(text)
    return int(match.group().replace(",", "")) if match else None


def _review_written_at(value: Any) -> datetime | None:
    """Normalize source review dates to a timezone-naive ``datetime``.

    The current review API returns calendar dates as ``YYYY.MM.DD``.  ISO
    dates/datetimes are retained for saved fixtures and older snapshots, but
    timezone-aware ISO values are reduced to the source wall-clock value so
    every output satisfies the established timezone-naive interim contract.
    """

    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime.combine(value, time.min)
    elif isinstance(value, str):
        candidate = value.strip()
        if not candidate:
            return None
        if _DOTTED_REVIEW_DATE.fullmatch(candidate):
            parsed = datetime.strptime(candidate, "%Y.%m.%d")
        else:
            parsed = datetime.fromisoformat(candidate)
    else:
        raise ValueError("review date must be a date, datetime, or string")
    return parsed.replace(tzinfo=None)


def _first_tag(root: Tag | BeautifulSoup, selectors: str | Sequence[str]) -> Tag | None:
    choices = [selectors] if isinstance(selectors, str) else selectors
    for selector in choices:
        found = root.select_one(selector)
        if isinstance(found, Tag):
            return found
    return None


def _tag_value(tag: Tag | None, *, attribute: str | None = None) -> str | None:
    if tag is None:
        return None
    if attribute:
        raw = tag.get(attribute)
    elif tag.name == "meta":
        raw = tag.get("content")
    elif tag.name == "link":
        raw = tag.get("href")
    else:
        raw = tag.get_text(" ", strip=True)
    value = str(raw).strip() if raw is not None else ""
    return value or None


def _image_url(root: Tag, image_config: Mapping[str, Any], base_url: str) -> str | None:
    image = _first_tag(root, image_config.get("element", ["img"]))
    if image is None:
        return None
    for attribute in image_config.get("attributes", ["src"]):
        value = _tag_value(image, attribute=str(attribute))
        if not value or value.startswith("data:"):
            continue
        lowered = value.casefold()
        if "blank" in lowered or "loading" in lowered:
            continue
        return urljoin(base_url, value)
    return None


def _nested_config(selectors: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = selectors.get(key)
    return value if isinstance(value, Mapping) else {}


def _configured_texts(value: Any, *, default: Sequence[str]) -> tuple[str, ...]:
    if value is None:
        raw_values: Sequence[Any] = default
    elif isinstance(value, str):
        raw_values = (value,)
    elif isinstance(value, Sequence):
        raw_values = value
    else:
        raise ValueError("configured availability texts must be a string or sequence")
    texts = tuple(str(item).strip() for item in raw_values if str(item).strip())
    if not texts:
        raise ValueError("at least one sold-out marker text must be configured")
    return texts


def _normalized_marker(value: str) -> str:
    return " ".join(value.split()).casefold()


def parse_ranking_html(
    html: str,
    *,
    category_id: str,
    category_name: str,
    selectors: Mapping[str, Any],
    web_base: str,
    product_path: str,
    page: int = 1,
    rows_per_page: int | None = None,
) -> ParseResult[OliveYoungRankingItem]:
    """Parse product cards while preserving legacy TOP100-call compatibility."""

    if isinstance(page, bool) or page < 1:
        raise ValueError("page must be an integer greater than or equal to 1")
    if rows_per_page is not None and (
        isinstance(rows_per_page, bool) or rows_per_page < 1
    ):
        raise ValueError("rows_per_page must be an integer greater than or equal to 1")
    if page > 1 and rows_per_page is None:
        raise ValueError("rows_per_page is required when parsing page 2 or later")

    soup = BeautifulSoup(html, "lxml")
    warnings: list[ParseWarning] = []
    items: list[OliveYoungRankingItem] = []
    seen: set[str] = set()
    item_selector = str(selectors.get("item", "ul.cate_prd_list > li"))
    nodes = soup.select(item_selector)
    if not nodes:
        warnings.append(
            ParseWarning(
                code="ranking_items_missing",
                message=f"no nodes matched selector {item_selector!r}",
                location="ranking",
            )
        )
        return ParseResult(items=[], warnings=warnings)

    availability_config = _nested_config(selectors, "availability")
    sold_out_selector = str(
        availability_config.get(
            "sold_out",
            selectors.get("sold_out", ".status_flag.soldout"),
        )
    ).strip()
    if not sold_out_selector:
        raise ValueError("sold-out selector must not be empty")
    sold_out_texts = _configured_texts(
        availability_config.get(
            "sold_out_texts",
            selectors.get("sold_out_texts"),
        ),
        default=("일시품절",),
    )
    normalized_sold_out_texts = {_normalized_marker(value) for value in sold_out_texts}
    rank_offset = (page - 1) * (rows_per_page or 0)

    for index, node in enumerate(nodes, start=1):
        if not isinstance(node, Tag):
            continue
        info_selector = str(selectors.get("info", "div.prd_info"))
        info = node.select_one(info_selector)
        if not isinstance(info, Tag):
            warnings.append(
                ParseWarning(
                    code="ranking_info_missing",
                    message="product info container is missing",
                    location=f"ranking[{index}]",
                )
            )
            continue
        link = _first_tag(info, selectors.get("link", ["a.prd_thumb"]))
        product_id = _tag_value(link, attribute="data-ref-goodsno")
        href = _tag_value(link, attribute="href")
        if not product_id and href:
            product_id = (parse_qs(urlparse(href).query).get("goodsNo") or [None])[0]
        if not product_id:
            warnings.append(
                ParseWarning(
                    code="product_id_missing",
                    message="data-ref-goodsno and href goodsNo are both missing",
                    location=f"ranking[{index}]",
                )
            )
            continue
        if product_id in seen:
            warnings.append(
                ParseWarning(
                    code="duplicate_product",
                    message=f"duplicate product ID {product_id} skipped",
                    location=f"ranking[{index}]",
                )
            )
            continue
        seen.add(product_id)

        rank_text = _tag_value(_first_tag(info, str(selectors.get("rank", "span.thumb_flag"))))
        availability_tag = _first_tag(node, sold_out_selector)
        availability_raw = _tag_value(availability_tag)
        is_sold_out = bool(
            availability_raw
            and _normalized_marker(availability_raw) in normalized_sold_out_texts
        )
        if availability_tag is not None and not is_sold_out:
            warnings.append(
                ParseWarning(
                    code="availability_marker_unrecognized",
                    message=(
                        f"availability marker text {availability_raw!r} did not match the "
                        "configured sold-out texts"
                    ),
                    location=f"ranking[{index}]",
                )
            )
        flags_selector = str(selectors.get("flags", ".prd_flag .icon_flag"))
        promotions = [tag.get_text(" ", strip=True) for tag in info.select(flags_selector)]
        original = _number(
            _tag_value(_first_tag(info, str(selectors.get("price_original", ".tx_org .tx_num"))))
        )
        sale = _number(
            _tag_value(_first_tag(info, str(selectors.get("price_sale", ".tx_cur .tx_num"))))
        )
        if original is None:
            original = sale
        canonical_url = urljoin(web_base, href) if href else ""
        if not canonical_url or "goodsNo=" not in canonical_url:
            canonical_url = f"{urljoin(web_base, product_path)}?goodsNo={product_id}"
        global_rank = (
            rank_offset + index
            if rows_per_page is not None
            else (_number(rank_text) or index)
        )
        try:
            item = OliveYoungRankingItem(
                source_product_id=product_id,
                source_category_id=category_id,
                source_category_name=category_name,
                rank=global_rank,
                brand=_tag_value(_first_tag(info, str(selectors.get("brand", "span.tx_brand")))),
                name=_tag_value(_first_tag(info, str(selectors.get("name", "p.tx_name")))),
                price_original=original,
                price_sale=sale,
                url=canonical_url,
                image_url=_image_url(node, selectors.get("image", {}), web_base),
                promotions=[value for value in promotions if value],
                page=page,
                page_rank=index,
                global_rank=global_rank,
                is_sold_out=is_sold_out,
                availability_raw=availability_raw,
            )
        except ValidationError as exc:
            warnings.append(
                ParseWarning(
                    code="ranking_item_invalid",
                    message=str(exc),
                    location=f"ranking[{index}]",
                )
            )
            continue
        items.append(item)
    return ParseResult(items=items, warnings=warnings)


def _required_input_value(
    soup: BeautifulSoup,
    selector: str,
    *,
    field: str,
) -> str:
    tag = soup.select_one(selector)
    value = _tag_value(tag if isinstance(tag, Tag) else None, attribute="value")
    if value is None:
        raise ValueError(f"category page is missing hidden field {field!r}")
    return value


def parse_category_page_html(
    html: str,
    *,
    category_id: str,
    category_name: str,
    selectors: Mapping[str, Any],
    web_base: str,
    product_path: str,
    expected_page: int | None = None,
    expected_rows_per_page: int | None = None,
    expected_prd_sort: str | None = None,
) -> CategoryPage:
    """Parse and fail-closed validate one saved Olive Young category page."""

    soup = BeautifulSoup(html, "lxml")
    pagination = _nested_config(selectors, "pagination")

    def configured_selector(key: str, default: str) -> str:
        value = str(pagination.get(key, selectors.get(key, default))).strip()
        if not value:
            raise ValueError(f"configured category-page selector {key!r} must not be empty")
        return value

    observed_category_id = _required_input_value(
        soup,
        configured_selector(
            "category_id",
            "form#initForm input[name='dispCatNo']",
        ),
        field="dispCatNo",
    )
    page_text = _required_input_value(
        soup,
        configured_selector("page", "form#initForm input[name='pageIdx']"),
        field="pageIdx",
    )
    rows_text = _required_input_value(
        soup,
        configured_selector(
            "rows_per_page",
            "form#initForm input[name='rowsPerPage']",
        ),
        field="rowsPerPage",
    )
    prd_sort = _required_input_value(
        soup,
        configured_selector("prd_sort", "form#initForm input[name='prdSort']"),
        field="prdSort",
    )
    total_tag = soup.select_one(
        configured_selector("total_count", ".cate_info_tx span")
    )
    total_count = _number(_tag_value(total_tag if isinstance(total_tag, Tag) else None))
    if total_count is None:
        raise ValueError("category page total-count selector did not contain an integer")

    try:
        observed_page = int(page_text)
        rows_per_page = int(rows_text)
    except ValueError as exc:
        raise ValueError("pageIdx and rowsPerPage must contain integers") from exc
    if observed_page < 1 or rows_per_page < 1:
        raise ValueError("pageIdx and rowsPerPage must be positive integers")
    if observed_category_id != category_id:
        raise ValueError(
            f"hidden dispCatNo={observed_category_id!r} differs from requested "
            f"category_id={category_id!r}"
        )
    if expected_page is not None and observed_page != expected_page:
        raise ValueError(
            f"hidden pageIdx={observed_page} differs from expected_page={expected_page}"
        )
    if expected_rows_per_page is not None and rows_per_page != expected_rows_per_page:
        raise ValueError(
            f"hidden rowsPerPage={rows_per_page} differs from "
            f"expected_rows_per_page={expected_rows_per_page}"
        )
    if expected_prd_sort is not None and prd_sort != expected_prd_sort:
        raise ValueError(
            f"hidden prdSort={prd_sort!r} differs from expected_prd_sort={expected_prd_sort!r}"
        )

    total_pages = ceil(total_count / rows_per_page)
    parsed = parse_ranking_html(
        html,
        category_id=category_id,
        category_name=category_name,
        selectors=selectors,
        web_base=web_base,
        product_path=product_path,
        page=observed_page,
        rows_per_page=rows_per_page,
    )
    if total_pages == 0:
        expected_items = 0
    elif observed_page < total_pages:
        expected_items = rows_per_page
    else:
        expected_items = total_count - (total_pages - 1) * rows_per_page
    if len(parsed.items) != expected_items:
        raise ValueError(
            f"category page {observed_page} parsed {len(parsed.items)} product cards; "
            f"expected {expected_items} from total_count={total_count} and "
            f"rows_per_page={rows_per_page}"
        )
    return CategoryPage(
        source_category_id=category_id,
        source_category_name=category_name,
        page=observed_page,
        rows_per_page=rows_per_page,
        prd_sort=prd_sort,
        total_count=total_count,
        total_pages=total_pages,
        items=parsed.items,
        warnings=parsed.warnings,
    )


def _normalize_label(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z가-힣]+", "", value).casefold()


def _extract_information_rows(
    soup: BeautifulSoup,
    selectors: Mapping[str, Any],
) -> dict[str, str]:
    container_selector = str(selectors.get("info_container", "#artcInfo"))
    container = soup.select_one(container_selector)
    if not isinstance(container, Tag):
        return {}
    values: dict[str, str] = {}
    label_selector = str(selectors.get("info_label", "dt"))
    value_selector = str(selectors.get("info_value", "dd"))
    for row in container.select(str(selectors.get("info_rows", "dl"))):
        if not isinstance(row, Tag):
            continue
        label = _tag_value(row.select_one(label_selector))
        value = _tag_value(row.select_one(value_selector))
        if label and value:
            values[_normalize_label(label)] = value
    return values


def _match_information_value(
    rows: Mapping[str, str],
    aliases: Sequence[str],
) -> str | None:
    normalized_aliases = [_normalize_label(alias) for alias in aliases]
    for label, value in rows.items():
        if any(alias in label or label in alias for alias in normalized_aliases):
            return value
    return None


def _json_ld_products(soup: BeautifulSoup) -> list[Mapping[str, Any]]:
    products: list[Mapping[str, Any]] = []
    for script in soup.select("script[type='application/ld+json']"):
        text = script.string or script.get_text()
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            continue
        queue = parsed if isinstance(parsed, list) else [parsed]
        for value in queue:
            if not isinstance(value, Mapping):
                continue
            graph = value.get("@graph")
            if isinstance(graph, list):
                queue.extend(graph)
            if str(value.get("@type", "")).casefold() == "product":
                products.append(value)
    return products


def _first_product_ld_value(products: Sequence[Mapping[str, Any]], key: str) -> Any:
    for product in products:
        value = product.get(key)
        if value not in (None, "", []):
            return value
    return None


def _walk_mappings(value: Any) -> list[Mapping[str, Any]]:
    mappings: list[Mapping[str, Any]] = []
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, Mapping):
            mappings.append(current)
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return mappings


def _next_flight_product(
    soup: BeautifulSoup,
    source_product_id: str,
) -> Mapping[str, Any] | None:
    """Extract the public product payload embedded in a Next.js RSC response."""

    prefix = "self.__next_f.push("
    for script in soup.select("script"):
        text = script.string or script.get_text()
        if not text.startswith(prefix):
            continue
        payload_text = text[len(prefix) :].strip()
        if payload_text.endswith(")"):
            payload_text = payload_text[:-1]
        try:
            payload = json.loads(payload_text)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(payload, list) or len(payload) < 2 or not isinstance(payload[1], str):
            continue
        chunk = payload[1]
        separator = chunk.find(":")
        if separator < 0:
            continue
        try:
            decoded = json.loads(chunk[separator + 1 :].strip())
        except json.JSONDecodeError:
            continue
        for candidate in _walk_mappings(decoded):
            query_key = candidate.get("queryKey")
            if not (
                isinstance(query_key, list)
                and query_key
                and query_key[0] == "goods"
            ):
                continue
            state = candidate.get("state")
            if not isinstance(state, Mapping):
                continue
            outer_data = state.get("data")
            if not isinstance(outer_data, Mapping):
                continue
            product = outer_data.get("data")
            if (
                isinstance(product, Mapping)
                and str(product.get("goodsNumber") or "") == source_product_id
            ):
                return product
    return None


def _next_image_url(product: Mapping[str, Any]) -> str | None:
    images = product.get("thumbnailImage")
    if not isinstance(images, list):
        return None
    for image in images:
        if not isinstance(image, Mapping):
            continue
        base = str(image.get("url") or "").strip()
        path = str(image.get("path") or "").strip()
        if base and path:
            return f"{base.rstrip('/')}/{path.lstrip('/')}"
        if base:
            return base
    return None


def extract_product_article_request(
    html: str,
    *,
    source_product_id: str,
) -> dict[str, Any] | None:
    """Build the public article-API body from the saved Next.js product payload."""

    soup = BeautifulSoup(html, "lxml")
    product = _next_flight_product(soup, source_product_id)
    if product is None:
        return None
    raw_options = product.get("options")
    raw_options = raw_options if isinstance(raw_options, list) else []
    options = []
    for option in raw_options:
        if not isinstance(option, Mapping):
            continue
        standard_code = str(option.get("standardCode") or "")
        if not standard_code:
            continue
        option_name = str(option.get("optionName") or "")
        if "\ufffd" in option_name:
            # A pre-0.2.0 snapshot may contain irreversible replacement
            # characters from a transport decoding bug.  standardCode is the
            # stable request key; omit only the damaged display name.
            option_name = ""
        options.append(
            {
                "standardCode": standard_code,
                "optionName": option_name,
            }
        )
    if not options:
        return None
    return {
        "goodsNumber": source_product_id,
        "liquorFlag": bool(product.get("liquorFlag")),
        "goodsOptionInfoList": options,
    }


def _scope_rule_values(rules: Mapping[str, Any], key: str) -> tuple[str, ...]:
    raw = rules.get(key)
    if isinstance(raw, str):
        values: Sequence[Any] = (raw,)
    elif isinstance(raw, Sequence):
        values = raw
    else:
        raise ValueError(f"ingredient scope rule {key!r} must be a string sequence")
    normalized = tuple(
        value
        for item in values
        if (value := _normalized_marker(str(item)))
    )
    if not normalized or len(normalized) != len(set(normalized)):
        raise ValueError(f"ingredient scope rule {key!r} is empty or duplicated")
    return normalized


def classify_product_detail_scope(
    html: str,
    *,
    rules: Mapping[str, Any],
) -> Literal["product_not_found_sale_ended"] | None:
    """Classify only a structurally rendered ProductNotFound sale-end page."""

    titles = set(_scope_rule_values(rules, "product_not_found_titles"))
    sale_end_markers = _scope_rule_values(rules, "sale_end_description_markers")
    soup = BeautifulSoup(html, "lxml")
    title_found = any(
        _normalized_marker(tag.get_text(" ", strip=True)) in titles
        for tag in soup.find_all(("h1", "h2", "h3", "strong"))
    )
    description_found = any(
        any(marker in _normalized_marker(tag.get_text(" ", strip=True)) for marker in sale_end_markers)
        for tag in soup.find_all(("p", "div"))
    )
    if title_found and description_found:
        return "product_not_found_sale_ended"
    return None


def _material_composition(
    content: str,
    *,
    prefixes: Sequence[str],
) -> str | None:
    candidate = content.strip()
    for raw_prefix in prefixes:
        prefix = str(raw_prefix).strip()
        if not prefix or not candidate.startswith(prefix):
            continue
        value = candidate[len(prefix) :].lstrip()
        value = re.split(r"\r?\n\s*\r?\n", value, maxsplit=1)[0].strip()
        return value or None
    return None


def classify_product_article_scope(
    body: Mapping[str, Any],
    *,
    rules: Mapping[str, Any],
) -> tuple[
    Literal["article_legal_medical_device", "article_legal_quasi_drug"] | None,
    str | None,
    str | None,
]:
    """Return (evidence code, legal class, material composition) from notice rows."""

    medical_groups = set(_scope_rule_values(rules, "medical_device_group_titles"))
    certification_labels = set(_scope_rule_values(rules, "certification_labels"))
    quasi_drug_markers = _scope_rule_values(rules, "quasi_drug_value_markers")
    material_prefixes = tuple(
        str(value).strip()
        for value in rules.get("material_composition_prefixes", ())
        if str(value).strip()
    )
    if not material_prefixes:
        raise ValueError("ingredient scope material-composition prefixes are empty")

    data = body.get("data")
    groups = data.get("articleInfoList") if isinstance(data, Mapping) else None
    groups = groups if isinstance(groups, list) else []
    for group in groups:
        if not isinstance(group, Mapping):
            continue
        legal_class = str(group.get("title") or "").strip()
        normalized_group = _normalized_marker(legal_class)
        items = group.get("items")
        items = items if isinstance(items, list) else []
        material: str | None = None
        quasi_drug = False
        for raw_item in items:
            if not isinstance(raw_item, Mapping):
                continue
            label = _normalized_marker(str(raw_item.get("title") or ""))
            raw_content = str(raw_item.get("content") or "").strip()
            plain_content = BeautifulSoup(raw_content, "lxml").get_text("\n", strip=True)
            material = material or _material_composition(
                plain_content,
                prefixes=material_prefixes,
            )
            normalized_content = _normalized_marker(plain_content)
            if label in certification_labels and any(
                marker in normalized_content for marker in quasi_drug_markers
            ):
                quasi_drug = True
        if normalized_group in medical_groups:
            return "article_legal_medical_device", legal_class, material
        if quasi_drug:
            return "article_legal_quasi_drug", legal_class, material
    return None, None, None


def parse_product_html(
    html: str,
    *,
    source_product_id: str,
    request_url: str,
    selectors: Mapping[str, Any],
    scope_rules: Mapping[str, Any] | None = None,
) -> ParseResult[OliveYoungProductDetail]:
    """Parse detail information using stable labels before positional selectors."""

    soup = BeautifulSoup(html, "lxml")
    warnings: list[ParseWarning] = []
    rows = _extract_information_rows(soup, selectors)
    if not rows:
        warnings.append(
            ParseWarning(
                code="product_information_missing",
                message="product information label/value rows were not found",
                location=source_product_id,
            )
        )
    aliases = selectors.get("label_aliases", {})
    ld_products = _json_ld_products(soup)
    next_product = _next_flight_product(soup, source_product_id) or {}

    brand = str(next_product.get("onlineBrandName") or "").strip() or None
    brand = brand or _tag_value(_first_tag(soup, selectors.get("brand", [".prd_brand"])))
    if not brand:
        raw_brand = _first_product_ld_value(ld_products, "brand")
        if isinstance(raw_brand, Mapping):
            brand = str(raw_brand.get("name") or "").strip() or None
        elif raw_brand:
            brand = str(raw_brand).strip() or None
    name = str(next_product.get("goodsName") or "").strip() or None
    name = name or _tag_value(_first_tag(soup, selectors.get("name", [".prd_name"])))
    name = name or _first_product_ld_value(ld_products, "name")
    name = str(name).strip() if name else None

    original = _number(str(next_product.get("salePrice") or ""))
    original = original or _number(
        _tag_value(_first_tag(soup, selectors.get("price_original", [".price-1"])))
    )
    sale = _number(str(next_product.get("finalPrice") or ""))
    sale = sale or _number(
        _tag_value(_first_tag(soup, selectors.get("price_sale", [".price-2"])))
    )
    offers = _first_product_ld_value(ld_products, "offers")
    if sale is None and isinstance(offers, Mapping):
        sale = _number(str(offers.get("price") or ""))
    if original is None:
        original = sale

    image_url = _next_image_url(next_product)
    image_tag = _first_tag(soup, selectors.get("image", ["#mainImg"]))
    image_url = image_url or _tag_value(image_tag, attribute="src")
    if image_url is None:
        image_url = _tag_value(image_tag)
    if image_url is None:
        raw_image = _first_product_ld_value(ld_products, "image")
        if isinstance(raw_image, list) and raw_image:
            raw_image = raw_image[0]
        image_url = str(raw_image).strip() if raw_image else None
    if image_url:
        image_url = urljoin(request_url, image_url)

    url_tag = _first_tag(soup, selectors.get("canonical_url", ["link[rel='canonical']"]))
    canonical_url = _tag_value(url_tag)
    canonical_url = urljoin(request_url, canonical_url) if canonical_url else request_url

    def information(field: str) -> str | None:
        raw_aliases = aliases.get(field, []) if isinstance(aliases, Mapping) else []
        return _match_information_value(rows, [str(value) for value in raw_aliases])

    display_category = next_product.get("displayCategory")
    display_category = display_category if isinstance(display_category, Mapping) else {}
    category_path = [
        str(display_category.get(key) or "").strip()
        for key in (
            "upperCategoryName",
            "middleCategoryName",
            "lowerCategoryName",
            "leafCategoryName",
        )
    ]
    options = next_product.get("options")
    options = options if isinstance(options, list) else []
    option_source_codes = [
        str(option.get("standardCode") or "").strip()
        for option in options
        if isinstance(option, Mapping) and str(option.get("standardCode") or "").strip()
    ]

    scope_evidence_code = (
        classify_product_detail_scope(html, rules=scope_rules)
        if scope_rules is not None
        else None
    )
    item = OliveYoungProductDetail(
        source_product_id=source_product_id,
        brand=brand,
        name=name,
        price_original=original,
        price_sale=sale,
        url=canonical_url,
        image_url=image_url,
        volume=information("volume"),
        skin_spec_raw=information("skin_spec"),
        usage_raw=information("usage"),
        ingredients_raw=information("ingredients_raw"),
        functional_claims_raw=information("functional_claims"),
        precautions_raw=information("precautions"),
        category_path_raw=[value for value in category_path if value],
        option_source_codes=option_source_codes,
        scope_evidence_code=scope_evidence_code,
    )
    for field in ("name", "brand", "ingredients_raw"):
        if getattr(item, field) is None:
            warnings.append(
                ParseWarning(
                    code=f"product_{field}_missing",
                    message=f"{field} was not found in the saved detail response",
                    location=source_product_id,
                )
            )
    if scope_evidence_code is not None:
        warnings.append(
            ParseWarning(
                code=scope_evidence_code,
                message="saved detail is a rendered ProductNotFound sale-end page",
                location=source_product_id,
            )
        )
    return ParseResult(items=[item], warnings=warnings)


def parse_product_article_json(
    body: Mapping[str, Any],
    *,
    source_product_id: str,
    label_aliases: Mapping[str, Any],
    scope_rules: Mapping[str, Any] | None = None,
) -> ParseResult[OliveYoungProductArticle]:
    """Parse official product-notice rows from ``goods/api/v1/article``."""

    warnings: list[ParseWarning] = []
    data = body.get("data")
    if not isinstance(data, Mapping):
        data = {}
        warnings.append(
            ParseWarning(
                code="product_article_data_missing",
                message="article response.data is absent",
                location=source_product_id,
            )
        )
    groups = data.get("articleInfoList")
    groups = groups if isinstance(groups, list) else []
    rows: dict[str, str] = {}
    for group in groups:
        if not isinstance(group, Mapping):
            continue
        items = group.get("items")
        if not isinstance(items, list):
            continue
        for raw_item in items:
            if not isinstance(raw_item, Mapping):
                continue
            label = str(raw_item.get("title") or "").strip()
            raw_content = str(raw_item.get("content") or "").strip()
            content = BeautifulSoup(raw_content, "lxml").get_text(" ", strip=True)
            if label and content:
                rows[_normalize_label(label)] = content
    if not rows:
        warnings.append(
            ParseWarning(
                code="product_article_rows_missing",
                message="articleInfoList did not contain label/content items",
                location=source_product_id,
            )
        )

    def information(field: str) -> str | None:
        raw_aliases = label_aliases.get(field, [])
        aliases = raw_aliases if isinstance(raw_aliases, list) else []
        return _match_information_value(rows, [str(value) for value in aliases])

    scope_code: Literal[
        "article_legal_medical_device", "article_legal_quasi_drug"
    ] | None = None
    legal_class_raw: str | None = None
    material_composition_raw: str | None = None
    if scope_rules is not None:
        scope_code, legal_class_raw, material_composition_raw = (
            classify_product_article_scope(body, rules=scope_rules)
        )
    article = OliveYoungProductArticle(
        source_product_id=source_product_id,
        volume=information("volume"),
        skin_spec_raw=information("skin_spec"),
        usage_raw=information("usage"),
        # A device/drug material list is retained separately and must never be
        # mislabeled as cosmetic all-ingredients data.
        ingredients_raw=(None if scope_code is not None else information("ingredients_raw")),
        functional_claims_raw=information("functional_claims"),
        precautions_raw=information("precautions"),
        legal_class_raw=legal_class_raw,
        material_composition_raw=material_composition_raw,
        scope_evidence_code=scope_code,
    )
    if scope_code is not None:
        warnings.append(
            ParseWarning(
                code=scope_code,
                message="official notice legally classifies this item outside cosmetics",
                location=source_product_id,
            )
        )
    elif article.ingredients_raw is None:
        warnings.append(
            ParseWarning(
                code="product_article_ingredients_missing",
                message="official article response did not contain the all-ingredients label",
                location=source_product_id,
            )
        )
    return ParseResult(items=[article], warnings=warnings)


def parse_review_stats_json(
    body: Mapping[str, Any],
    *,
    source_product_id: str,
) -> ParseResult[OliveYoungReviewStats]:
    """Parse review count, average and distribution from the stats response."""

    warnings: list[ParseWarning] = []
    data = body.get("data")
    if not isinstance(data, Mapping):
        warnings.append(
            ParseWarning(
                code="review_stats_data_missing",
                message="response.data is absent; treated as a product with no review stats",
                location=source_product_id,
            )
        )
        return ParseResult(
            items=[OliveYoungReviewStats(source_product_id=source_product_id)],
            warnings=warnings,
        )
    distribution = data.get("ratingDistribution")
    distribution = distribution if isinstance(distribution, Mapping) else {}
    values: dict[int, float | int | None] = {}
    entries = distribution.get("ratingStatDtos")
    if isinstance(entries, list):
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            rating = entry.get("rating")
            if isinstance(rating, int) and 1 <= rating <= 5:
                percentage = entry.get("percentage")
                values[rating] = percentage if isinstance(percentage, (int, float)) else None
    stats = OliveYoungReviewStats(
        source_product_id=source_product_id,
        review_count=int(data.get("reviewCount") or 0),
        rating_avg=distribution.get("averageRating"),
        rating_distribution=values,
    )
    return ParseResult(items=[stats], warnings=warnings)


def parse_review_page_json(
    body: Mapping[str, Any],
    *,
    source_product_id: str,
    trial_keywords: Sequence[str] = (),
) -> ReviewPage:
    """Parse a cursor page while excluding nickname/member identifiers from interim rows."""

    warnings: list[ParseWarning] = []
    data = body.get("data")
    if not isinstance(data, Mapping):
        warnings.append(
            ParseWarning(
                code="review_page_data_missing",
                message="response.data is absent",
                location=source_product_id,
            )
        )
        return ReviewPage([], None, None, None, False, warnings)
    raw_reviews = data.get("goodsReviewList")
    if not isinstance(raw_reviews, list):
        warnings.append(
            ParseWarning(
                code="review_list_missing",
                message="data.goodsReviewList is not a list",
                location=source_product_id,
            )
        )
        raw_reviews = []

    reviews: list[OliveYoungReviewItem] = []
    for index, raw in enumerate(raw_reviews):
        if not isinstance(raw, Mapping):
            warnings.append(
                ParseWarning(
                    code="review_item_invalid_type",
                    message="review item is not an object",
                    location=f"{source_product_id}.reviews[{index}]",
                )
            )
            continue
        review_id = raw.get("reviewId")
        if review_id is None or str(review_id).strip() == "":
            warnings.append(
                ParseWarning(
                    code="review_id_missing",
                    message="review without reviewId was skipped",
                    location=f"{source_product_id}.reviews[{index}]",
                )
            )
            continue
        profile = raw.get("profileDto")
        profile = profile if isinstance(profile, Mapping) else {}
        goods = raw.get("goodsDto")
        goods = goods if isinstance(goods, Mapping) else {}
        content = str(raw.get("content") or "")
        concerns = profile.get("skinTrouble")
        if not isinstance(concerns, list):
            concerns = []
        try:
            written_at = _review_written_at(raw.get("createdDateTime"))
        except (TypeError, ValueError) as exc:
            warnings.append(
                ParseWarning(
                    code="review_written_at_invalid",
                    message=str(exc),
                    location=f"{source_product_id}.reviews[{index}].createdDateTime",
                )
            )
            written_at = None
        try:
            item = OliveYoungReviewItem(
                source_product_id=source_product_id,
                source_review_id=str(review_id),
                rating=raw.get("reviewScore"),
                text=content,
                written_at=written_at,
                review_type=str(raw.get("reviewType") or "") or None,
                option_name=str(goods.get("optionName") or "") or None,
                author_skin_type=str(profile.get("skinType") or "") or None,
                author_skin_tone=str(profile.get("skinTone") or "") or None,
                author_skin_concern=[str(value) for value in concerns if value],
                helpful_count=raw.get("recommendCount"),
                useful_score=raw.get("usefulPoint"),
                has_photo=bool(raw.get("hasPhoto")) if raw.get("hasPhoto") is not None else None,
                is_repurchase=(
                    bool(raw.get("isRepurchase"))
                    if raw.get("isRepurchase") is not None
                    else None
                ),
                is_trial_disclosed=any(keyword in content for keyword in trial_keywords),
            )
        except ValidationError as exc:
            warnings.append(
                ParseWarning(
                    code="review_item_invalid",
                    message=str(exc),
                    location=f"{source_product_id}.reviews[{index}]",
                )
            )
            continue
        reviews.append(item)
    return ReviewPage(
        reviews=reviews,
        next_cursor_id=data.get("nextCursorId"),
        next_cursor_score=data.get("nextCursorScore"),
        next_cursor_count=(
            data.get("nextCursorCount")
            if isinstance(data.get("nextCursorCount"), int)
            and not isinstance(data.get("nextCursorCount"), bool)
            else None
        ),
        has_next=bool(data.get("hasNext")),
        warnings=warnings,
    )
