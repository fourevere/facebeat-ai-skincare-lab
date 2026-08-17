"""Deterministic, offline CSV export for the saved Olive Young catalog."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.common.schema import make_product_id
from cosmetic.crawlers.base import CrawlCheckpointV2, StageState, StageStatus


PRODUCT_HEADERS = (
    "수집순번", "상품ID", "원천상품ID", "소스", "브랜드", "상품명",
    "정상가_원", "판매가_원", "할인율_%", "용량", "피부타입표시",
    "전성분", "전성분_글자수", "기능성", "평점", "원천리뷰수",
    "수집리뷰수", "평점분포_JSON", "상품URL", "이미지URL",
    "이미지_로컬경로", "원천_카테고리경로_JSON",
    "원천_카테고리멤버십_JSON", "상품_카테고리_판매가능_JSON",
    "랭킹_raw_ref_JSON", "상세_raw_ref", "상품고시_raw_ref",
    "리뷰통계_raw_ref", "리뷰_raw_ref_JSON", "이미지_SHA256",
)
CATEGORY_HEADERS = (
    "구분", "원천카테고리ID", "카테고리명", "표시행수",
    "표시고유상품수", "일시품절고유상품수", "판매가능고유상품수",
    "상세수집상품수", "전성분수집상품수", "리뷰수집상품수", "수집리뷰수",
)


class CatalogProductExportRow(BaseModel):
    """One product-level inspection row; review bodies are intentionally excluded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    position: int = Field(ge=1)
    product_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_product_id: str
    source: str = "oliveyoung"
    brand: str
    name: str
    price_original: int | None = Field(default=None, ge=0)
    price_sale: int | None = Field(default=None, ge=0)
    discount_rate_percent: float | None = Field(default=None, ge=0)
    volume: str
    skin_spec_raw: str
    ingredients_raw: str
    functional_claims_raw: str
    rating_avg: float | None = Field(default=None, ge=0, le=5)
    source_review_count: int = Field(ge=0)
    collected_review_count: int = Field(ge=0)
    rating_distribution: dict[str, Any]
    product_url: str
    image_url: str
    image_local_path: str
    category_path: list[str]
    memberships: list[dict[str, Any]]
    availability_by_category: dict[str, bool]
    ranking_raw_refs: list[str]
    detail_raw_ref: str
    article_raw_ref: str
    review_stats_raw_ref: str
    review_raw_refs: list[str]
    image_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class CatalogCategoryExportRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    source_category_id: str
    name: str
    displayed_occurrences: int = Field(ge=0)
    displayed_unique: int = Field(ge=0)
    sold_out_unique: int = Field(ge=0)
    available_unique: int = Field(ge=0)
    details: int = Field(ge=0)
    ingredients: int = Field(ge=0)
    review_products: int = Field(ge=0)
    reviews: int = Field(ge=0)


class CatalogExportBundle(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    products: list[CatalogProductExportRow]
    categories: list[CatalogCategoryExportRow]


class CatalogExportSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    products_path: str
    categories_path: str
    product_rows: int
    category_rows: int
    collected_reviews: int
    products_sha256: str
    categories_sha256: str
    products_changed: bool
    categories_changed: bool


@dataclass(frozen=True, slots=True)
class CatalogExportPaths:
    checkpoint: Path
    ranking: Path
    details: Path
    articles: Path
    review_stats: Path
    reviews: Path
    images: Path
    products_output: Path
    categories_output: Path
    output_root: Path


def _safe_input(root: Path, value: object) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError("catalog_storage paths must be non-empty relative paths")
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError("catalog_storage path escapes project root")
    return path


def _safe_output(root: Path, path: Path) -> Path:
    output_root = (root / "outputs").resolve()
    resolved = path.resolve()
    if resolved.suffix.casefold() != ".csv" or not resolved.is_relative_to(output_root):
        raise ValueError("CSV output must stay below project_root/outputs")
    if resolved.is_symlink():
        raise ValueError("CSV output must not be a symlink")
    return resolved


def resolve_catalog_export_paths(
    *,
    project_root: Path = PROJECT_ROOT,
    limit: int = 50,
    config_path: Path | None = None,
    products_output: Path | None = None,
    categories_output: Path | None = None,
) -> CatalogExportPaths:
    """Resolve current catalog inputs and derived-only outputs without writes."""

    if isinstance(limit, bool) or limit < 1:
        raise ValueError("limit must be an integer >= 1")
    root = project_root.resolve()
    config = yaml.safe_load(
        (config_path or root / "config/oliveyoung.yaml").read_text(encoding="utf-8")
    )
    storage = config.get("catalog_storage") if isinstance(config, dict) else None
    if not isinstance(storage, dict):
        raise ValueError("catalog_storage mapping is required")
    output_root = (root / "outputs").resolve()
    default_dir = output_root / "exports"
    product_path = products_output or default_dir / f"oliveyoung_catalog_{limit}.csv"
    category_path = categories_output or default_dir / f"oliveyoung_catalog_{limit}_categories.csv"
    product_path = _safe_output(root, product_path)
    category_path = _safe_output(root, category_path)
    if product_path == category_path:
        raise ValueError("product and category outputs must be different files")
    return CatalogExportPaths(
        checkpoint=_safe_input(root, storage.get("checkpoint")),
        ranking=_safe_input(root, storage.get("interim_ranking")),
        details=_safe_input(root, storage.get("interim_products")),
        articles=_safe_input(root, storage.get("interim_product_articles")),
        review_stats=_safe_input(root, storage.get("interim_review_stats")),
        reviews=_safe_input(root, storage.get("interim_reviews")),
        images=_safe_input(root, storage.get("image_manifest")),
        products_output=product_path,
        categories_output=category_path,
        output_root=output_root,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row must be an object: {path}:{number}")
            rows.append(value)
    return rows


def _present(*values: Any) -> Any:
    for value in values:
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        return value
    return None


def _require_stage(state: StageState, name: str, *, warning_ok: bool = False) -> None:
    valid = {StageStatus.SUCCESS}
    if warning_ok:
        valid.add(StageStatus.WARNING)
    if state.status not in valid or state.last_error is not None or not state.raw_paths:
        raise ValueError(f"{name} stage is not complete")


def _latest_active(
    rows: Sequence[Mapping[str, Any]], product_id: str, raw_refs: Sequence[str], name: str,
    *, ref_field: str = "raw_ref",
) -> Mapping[str, Any]:
    refs = set(raw_refs)
    matches = [
        row for row in rows
        if row.get("source_product_id") == product_id and row.get(ref_field) in refs
    ]
    if not matches:
        raise ValueError(f"active {name} row missing for {product_id}")
    return matches[-1]


def _active_rankings(
    checkpoint: CrawlCheckpointV2, rows: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    active: list[Mapping[str, Any]] = []
    for scope in checkpoint.job_scope.categories:
        category = checkpoint.categories.get(scope.key)
        if category is None or not category.complete:
            raise ValueError(f"category is incomplete: {scope.key}")
        for page_number in sorted(category.pages):
            page = category.pages[page_number]
            if page.status is not StageStatus.SUCCESS:
                raise ValueError(f"ranking page is incomplete: {scope.key}/{page_number}")
            latest: dict[int, Mapping[str, Any]] = {}
            for row in rows:
                if (
                    row.get("category_key") == scope.key
                    and row.get("page") == page_number
                    and row.get("raw_ref") in set(page.raw_paths)
                    and row.get("job_fingerprint") == checkpoint.job_fingerprint
                ):
                    latest[int(row["page_rank"])] = row
            ordered = [latest[key] for key in sorted(latest)]
            if len(ordered) != page.item_count or [r["source_product_id"] for r in ordered] != page.product_ids:
                raise ValueError(f"active ranking rows mismatch checkpoint: {scope.key}/{page_number}")
            active.extend(ordered)
    return active


def build_catalog_export(
    *,
    checkpoint: CrawlCheckpointV2,
    ranking_rows: Sequence[Mapping[str, Any]],
    detail_rows: Sequence[Mapping[str, Any]],
    article_rows: Sequence[Mapping[str, Any]],
    review_stats_rows: Sequence[Mapping[str, Any]],
    review_rows: Sequence[Mapping[str, Any]],
    image_rows: Sequence[Mapping[str, Any]],
    limit: int = 50,
) -> CatalogExportBundle:
    """Pure active/latest merge; category membership is never inferred from titles."""

    targets = checkpoint.product_order[:limit]
    if len(targets) != limit or len(targets) != len(set(targets)):
        raise ValueError("checkpoint does not contain the requested unique product slice")
    active_rankings = _active_rankings(checkpoint, ranking_rows)
    rankings_by_product: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in active_rankings:
        rankings_by_product[str(row["source_product_id"])].append(row)
    scope_order = {item.key: index for index, item in enumerate(checkpoint.job_scope.categories)}
    scope_names = {item.key: item.name for item in checkpoint.job_scope.categories}
    products: list[CatalogProductExportRow] = []

    for position, product_id in enumerate(targets, 1):
        state = checkpoint.products.get(product_id)
        if state is None:
            raise ValueError(f"checkpoint product state missing: {product_id}")
        _require_stage(state.detail, "detail", warning_ok=True)
        _require_stage(state.article, "article")
        _require_stage(state.review_stats, "review_stats")
        _require_stage(state.reviews, "reviews")
        _require_stage(state.image, "image")
        ranking_candidates = [r for r in rankings_by_product.get(product_id, []) if not r.get("is_sold_out")]
        if not ranking_candidates:
            raise ValueError(f"available ranking row missing: {product_id}")
        ranking = ranking_candidates[0]
        detail = _latest_active(detail_rows, product_id, state.detail.raw_paths, "detail")
        article = _latest_active(article_rows, product_id, state.article.raw_paths, "article")
        stats = _latest_active(review_stats_rows, product_id, state.review_stats.raw_paths, "review stats")
        image = _latest_active(image_rows, product_id, state.image.raw_paths, "image", ref_field="local_path")
        active_review_refs = set(state.reviews.raw_paths)
        latest_reviews: dict[str, Mapping[str, Any]] = {}
        for review in review_rows:
            if review.get("source_product_id") == product_id and review.get("raw_ref") in active_review_refs:
                latest_reviews[str(review.get("source_review_id"))] = review
        if len(latest_reviews) != state.reviews.collected:
            raise ValueError(f"active review count mismatch: {product_id}")
        memberships = sorted(state.memberships, key=lambda item: (scope_order[item.category_key], item.category_rank))
        membership_payload = [
            {
                "category_key": item.category_key,
                "source_category_id": item.source_category_id,
                "category_name": scope_names[item.category_key],
                "page": item.page,
                "response_rank": item.response_rank,
                "category_rank": item.category_rank,
                "is_temporarily_sold_out": item.is_temporarily_sold_out,
            }
            for item in memberships
        ]
        availability_by_category = {
            item.category_key: not item.is_temporarily_sold_out
            for item in memberships
        }
        ingredients = _present(detail.get("ingredients_raw"), article.get("ingredients_raw"))
        volume = _present(detail.get("volume"), article.get("volume"))
        skin_spec = _present(detail.get("skin_spec_raw"), article.get("skin_spec_raw"))
        claims = _present(detail.get("functional_claims_raw"), article.get("functional_claims_raw"))
        name = _present(detail.get("name"), detail.get("ranking_name"), ranking.get("name"))
        brand = _present(detail.get("brand"), detail.get("ranking_brand"), ranking.get("brand"))
        url = _present(detail.get("url"), ranking.get("url"))
        image_url = _present(detail.get("image_url"), detail.get("ranking_image_url"), ranking.get("image_url"))
        category_path = detail.get("category_path_raw")
        if not isinstance(category_path, list) or not category_path or not all(
            isinstance(part, str) and part.strip() for part in category_path
        ):
            raise ValueError(f"source category path missing: {product_id}")
        if not all(isinstance(v, str) and v.strip() for v in (
            name, brand, volume, skin_spec, ingredients, claims, url, image_url
        )):
            raise ValueError(f"required merged field missing: {product_id}")
        price_original = _present(detail.get("price_original"), detail.get("ranking_price_original"), ranking.get("price_original"))
        price_sale = _present(detail.get("price_sale"), detail.get("ranking_price_sale"), ranking.get("price_sale"))
        if price_original is None and price_sale is None:
            raise ValueError(f"price missing: {product_id}")
        discount_rate_percent = None
        if (
            isinstance(price_original, (int, float))
            and not isinstance(price_original, bool)
            and price_original > 0
            and isinstance(price_sale, (int, float))
            and not isinstance(price_sale, bool)
        ):
            discount_rate_percent = round(
                (float(price_original) - float(price_sale)) / float(price_original) * 100,
                2,
            )
        products.append(CatalogProductExportRow(
            position=position,
            product_id=make_product_id("oliveyoung", product_id),
            source_product_id=product_id,
            brand=str(brand), name=str(name),
            price_original=price_original, price_sale=price_sale,
            discount_rate_percent=discount_rate_percent,
            volume=str(volume), skin_spec_raw=str(skin_spec),
            ingredients_raw=str(ingredients), functional_claims_raw=str(claims),
            rating_avg=stats.get("rating_avg"), source_review_count=int(stats.get("review_count") or 0),
            collected_review_count=len(latest_reviews), rating_distribution={str(k): v for k, v in (stats.get("rating_distribution") or {}).items()},
            product_url=str(url), image_url=str(image_url), image_local_path=str(image["local_path"]),
            category_path=[str(part) for part in category_path],
            memberships=membership_payload,
            availability_by_category=availability_by_category,
            ranking_raw_refs=sorted({str(r["raw_ref"]) for r in rankings_by_product[product_id]}),
            detail_raw_ref=str(detail["raw_ref"]), article_raw_ref=str(article["raw_ref"]),
            review_stats_raw_ref=str(stats["raw_ref"]), review_raw_refs=sorted({str(r["raw_ref"]) for r in latest_reviews.values()}),
            image_sha256=str(image["sha256"]),
        ))

    categories: list[CatalogCategoryExportRow] = []
    product_by_id = {row.source_product_id: row for row in products}
    for scope in checkpoint.job_scope.categories:
        occurrences = [row for row in active_rankings if row.get("category_key") == scope.key]
        occurrences_by_id: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for occurrence in occurrences:
            occurrences_by_id[str(occurrence["source_product_id"])].append(occurrence)
        selected = [
            pid for pid in targets if any(m.category_key == scope.key and not m.is_temporarily_sold_out for m in checkpoint.products[pid].memberships)
        ]
        categories.append(CatalogCategoryExportRow(
            key=scope.key, source_category_id=scope.source_category_id, name=scope.name,
            displayed_occurrences=len(occurrences),
            displayed_unique=len(occurrences_by_id),
            sold_out_unique=sum(
                all(bool(row.get("is_sold_out")) for row in rows)
                for rows in occurrences_by_id.values()
            ),
            available_unique=sum(
                any(not bool(row.get("is_sold_out")) for row in rows)
                for rows in occurrences_by_id.values()
            ),
            details=len(selected),
            ingredients=sum(bool(product_by_id[pid].ingredients_raw.strip()) for pid in selected),
            review_products=len(selected),
            reviews=sum(product_by_id[pid].collected_review_count for pid in selected),
        ))
    occurrences_by_product: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in active_rankings:
        occurrences_by_product[str(row["source_product_id"])].append(row)
    categories.append(CatalogCategoryExportRow(
        key="TOTAL_UNIQUE", source_category_id="", name="중복제거 전체",
        displayed_occurrences=len(active_rankings),
        displayed_unique=len(occurrences_by_product),
        sold_out_unique=sum(
            all(bool(row.get("is_sold_out")) for row in rows)
            for rows in occurrences_by_product.values()
        ),
        available_unique=sum(
            any(not bool(row.get("is_sold_out")) for row in rows)
            for rows in occurrences_by_product.values()
        ),
        details=len(products), ingredients=sum(bool(row.ingredients_raw.strip()) for row in products),
        review_products=len(products),
        reviews=sum(row.collected_review_count for row in products),
    ))
    return CatalogExportBundle(products=products, categories=categories)


def _normalize_text(value: str) -> str:
    if "\x00" in value:
        raise ValueError("CSV text must not contain NUL")
    return value.replace("\r\n", "\n").replace("\r", "\n")


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if isinstance(value, bool):
        return "true" if value else "false"
    if not isinstance(value, str):
        return value
    value = _normalize_text(value)
    probe = value.lstrip()
    if probe.startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\n")):
        return "'" + value
    return value


def _product_record(row: CatalogProductExportRow) -> dict[str, Any]:
    return dict(zip(PRODUCT_HEADERS, (
        row.position, row.product_id, row.source_product_id, row.source, row.brand, row.name,
        row.price_original, row.price_sale, row.discount_rate_percent,
        row.volume, row.skin_spec_raw, row.ingredients_raw, len(row.ingredients_raw),
        row.functional_claims_raw, row.rating_avg, row.source_review_count,
        row.collected_review_count, row.rating_distribution, row.product_url,
        row.image_url, row.image_local_path, row.category_path, row.memberships,
        row.availability_by_category, row.ranking_raw_refs, row.detail_raw_ref, row.article_raw_ref,
        row.review_stats_raw_ref, row.review_raw_refs, row.image_sha256,
    ), strict=True))


def _category_record(row: CatalogCategoryExportRow) -> dict[str, Any]:
    return dict(zip(CATEGORY_HEADERS, (
        row.key, row.source_category_id, row.name, row.displayed_occurrences,
        row.displayed_unique, row.sold_out_unique, row.available_unique,
        row.details, row.ingredients, row.review_products, row.reviews,
    ), strict=True))


def render_csv_bytes(headers: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> bytes:
    """Render RFC-compatible UTF-8-SIG CSV with Excel formula protection."""

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(headers), lineterminator="\r\n", extrasaction="raise")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _csv_cell(value) for key, value in row.items()})
    return stream.getvalue().encode("utf-8-sig")


def _atomic_write_derived(path: Path, payload: bytes, output_root: Path) -> bool:
    resolved = path.resolve()
    if not resolved.is_relative_to(output_root.resolve()) or resolved.suffix.casefold() != ".csv":
        raise ValueError("refusing to overwrite a non-derived path")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("derived CSV target must be a regular file")
    if path.exists() and path.read_bytes() == payload:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def export_oliveyoung_catalog(
    *, project_root: Path = PROJECT_ROOT, limit: int = 50,
    products_output: Path | None = None, categories_output: Path | None = None,
) -> CatalogExportSummary:
    """Load saved inputs, build pure joins, and atomically refresh two derived CSVs."""

    paths = resolve_catalog_export_paths(
        project_root=project_root, limit=limit,
        products_output=products_output, categories_output=categories_output,
    )
    checkpoint = CrawlCheckpointV2.model_validate(json.loads(paths.checkpoint.read_text(encoding="utf-8")))
    bundle = build_catalog_export(
        checkpoint=checkpoint, ranking_rows=_read_jsonl(paths.ranking),
        detail_rows=_read_jsonl(paths.details), article_rows=_read_jsonl(paths.articles),
        review_stats_rows=_read_jsonl(paths.review_stats), review_rows=_read_jsonl(paths.reviews),
        image_rows=_read_jsonl(paths.images), limit=limit,
    )
    product_payload = render_csv_bytes(PRODUCT_HEADERS, [_product_record(row) for row in bundle.products])
    category_payload = render_csv_bytes(CATEGORY_HEADERS, [_category_record(row) for row in bundle.categories])
    product_changed = _atomic_write_derived(paths.products_output, product_payload, paths.output_root)
    category_changed = _atomic_write_derived(paths.categories_output, category_payload, paths.output_root)
    return CatalogExportSummary(
        products_path=paths.products_output.relative_to(project_root.resolve()).as_posix(),
        categories_path=paths.categories_output.relative_to(project_root.resolve()).as_posix(),
        product_rows=len(bundle.products), category_rows=len(bundle.categories),
        collected_reviews=sum(row.collected_review_count for row in bundle.products),
        products_sha256=hashlib.sha256(product_payload).hexdigest(),
        categories_sha256=hashlib.sha256(category_payload).hexdigest(),
        products_changed=product_changed, categories_changed=category_changed,
    )


__all__ = [
    "CATEGORY_HEADERS", "PRODUCT_HEADERS", "CatalogExportBundle", "CatalogExportSummary",
    "build_catalog_export", "export_oliveyoung_catalog", "render_csv_bytes",
    "resolve_catalog_export_paths",
]
