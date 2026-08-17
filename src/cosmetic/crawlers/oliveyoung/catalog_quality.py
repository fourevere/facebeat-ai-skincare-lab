"""Read-only quality and provenance audit for an Olive Young catalog batch.

The audit deliberately works from the immutable checkpoint, interim JSONL,
product/article raw envelopes, and representative-image files already saved on
disk.  It never performs a network request and never writes an audit artifact.
Review-specific validation is delegated to :mod:`review_quality` so the two
audits cannot silently diverge on review identity or cursor semantics.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.common.raw_store import RawMeta, sanitize_meta
from cosmetic.crawlers.base import CrawlCheckpointV2, StageStatus


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DETAIL_NATURAL_KEY = ("source_product_id", "payload_sha256")
_ARTICLE_NATURAL_KEY = (
    "source_product_id",
    "payload_sha256",
    "parser_version",
)
_IMAGE_NATURAL_KEY = ("source_product_id", "source_url", "sha256")
_RANKING_NATURAL_KEY = (
    "source_category_id",
    "source_product_id",
    "payload_sha256",
)
_REQUIRED_EFFECTIVE_FIELDS = (
    "name",
    "brand",
    "price",
    "ingredients_raw",
    "volume",
    "functional_claims_raw",
    "url",
    "image_url",
    "local_file",
)
_PRIVACY_KEYS = frozenset(
    {
        "nickname",
        "membernickname",
        "profilekey",
        "profileimageurl",
        "memberid",
        "membernumber",
        "userid",
        "userkey",
        "email",
        "phone",
        "telephone",
        "mobile",
        "authorization",
        "cookie",
        "cookies",
        "token",
        "accesstoken",
        "refreshtoken",
        "session",
        "sessionid",
        "trueclientip",
        "xclientip",
        "xforwardedfor",
        "xrealip",
    }
)
_MIME_SUFFIXES: dict[str, frozenset[str]] = {
    "image/jpeg": frozenset({".jpg", ".jpeg"}),
    "image/png": frozenset({".png"}),
    "image/gif": frozenset({".gif"}),
    "image/webp": frozenset({".webp"}),
    "image/avif": frozenset({".avif"}),
}


class CatalogAuditIssue(BaseModel):
    """One aggregated finding without raw product or review content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    severity: Literal["error", "warning"]
    code: str = Field(pattern=r"^[a-z][a-z0-9_]{0,95}$")
    count: int = Field(default=1, ge=1)
    source_product_id: str | None = None
    raw_ref: str | None = None


class CatalogMissingnessMetric(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total: int = Field(ge=0)
    missing: int = Field(ge=0)
    rate: float = Field(ge=0, le=1)


class CatalogProductQuality(BaseModel):
    """Privacy-safe per-product completeness summary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    catalog_position: int = Field(ge=1)
    source_product_id: str
    ranking_occurrences: int = Field(ge=0)
    detail_rows: int = Field(ge=0)
    article_rows: int = Field(ge=0)
    image_rows: int = Field(ge=0)
    detail_status: str
    article_status: str
    image_status: str
    effective_required_fields_present: int = Field(ge=0)
    effective_required_fields_total: int = Field(ge=0)
    image_byte_size: int | None = Field(default=None, ge=0)


class CatalogAuditSample(BaseModel):
    """Three public, bounded product examples; no ingredients or review text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    catalog_position: int = Field(ge=1)
    source_product_id: str
    brand: str | None = None
    name: str | None = None
    price_original: int | None = Field(default=None, ge=0)
    price_sale: int | None = Field(default=None, ge=0)
    volume: str | None = None
    ingredient_char_count: int = Field(default=0, ge=0)
    functional_claims_present: bool = False
    image_byte_size: int | None = Field(default=None, ge=0)
    image_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class CatalogReviewAuditSummary(BaseModel):
    """A compact projection of the canonical review audit report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    target_product_count: int = Field(ge=0)
    stats_products: int = Field(ge=0)
    effective_review_rows: int = Field(ge=0)
    expected_review_rows: int = Field(ge=0)
    exact_storage_duplicate_rows: int = Field(ge=0)
    cross_product_review_id_groups: int = Field(ge=0)
    normalized_text_duplicate_rows: int = Field(ge=0)
    required_missing_rates: dict[str, float]
    raw_error_count: int = Field(ge=0)
    error_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)


class CatalogQualityReport(BaseModel):
    """Machine-readable offline first-N product audit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["oliveyoung-catalog-quality-v1"] = (
        "oliveyoung-catalog-quality-v1"
    )
    passed: bool
    target_product_count: int = Field(ge=0)
    ranking_occurrence_rows: int = Field(ge=0)
    ranking_products: int = Field(ge=0)
    detail_rows: int = Field(ge=0)
    detail_products: int = Field(ge=0)
    article_rows: int = Field(ge=0)
    article_products: int = Field(ge=0)
    image_rows: int = Field(ge=0)
    image_products: int = Field(ge=0)
    natural_key_duplicate_rows: dict[str, int]
    identity_revision_rows: dict[str, int]
    effective_missingness: dict[str, CatalogMissingnessMetric]
    checkpoint_stage_error_count: int = Field(ge=0)
    referenced_product_raw_count: int = Field(ge=0)
    raw_missing_count: int = Field(ge=0)
    raw_contract_error_count: int = Field(ge=0)
    raw_lineage_error_count: int = Field(ge=0)
    image_missing_count: int = Field(ge=0)
    image_size_error_count: int = Field(ge=0)
    image_hash_error_count: int = Field(ge=0)
    image_filename_error_count: int = Field(ge=0)
    image_mime_error_count: int = Field(ge=0)
    image_path_error_count: int = Field(ge=0)
    shared_image_hash_groups: int = Field(ge=0)
    privacy_key_violations: int = Field(ge=0)
    products: list[CatalogProductQuality]
    samples: list[CatalogAuditSample] = Field(max_length=3)
    review_summary: CatalogReviewAuditSummary | None = None
    error_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    issues: list[CatalogAuditIssue]


@dataclass(frozen=True, slots=True)
class CatalogAuditPaths:
    project_root: Path
    checkpoint: Path
    ranking: Path
    details: Path
    articles: Path
    images: Path
    raw_root: Path
    image_root: Path


@dataclass(frozen=True, slots=True)
class _RawSnapshot:
    ref: str
    path: Path
    meta: dict[str, Any]
    body: str


class _Issues:
    def __init__(self) -> None:
        self._counts: Counter[tuple[str, str, str | None, str | None]] = Counter()

    def add(
        self,
        severity: Literal["error", "warning"],
        code: str,
        *,
        count: int = 1,
        source_product_id: str | None = None,
        raw_ref: str | None = None,
    ) -> None:
        if count > 0:
            self._counts[(severity, code, source_product_id, raw_ref)] += count

    def rows(self) -> list[CatalogAuditIssue]:
        return [
            CatalogAuditIssue(
                severity=severity,
                code=code,
                count=count,
                source_product_id=product_id,
                raw_ref=raw_ref,
            )
            for (severity, code, product_id, raw_ref), count in sorted(
                self._counts.items(),
                key=lambda item: tuple("" if value is None else value for value in item[0]),
            )
        ]


def _safe_project_path(project_root: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        raise ValueError("configured audit path must be relative to project_root")
    resolved = (project_root / candidate).resolve()
    if not resolved.is_relative_to(project_root.resolve()):
        raise ValueError("configured audit path escapes project_root")
    return resolved


def _storage_mapping(config_path: Path) -> Mapping[str, Any]:
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, Mapping):
        raise ValueError("Olive Young config must be a mapping")
    storage = loaded.get("catalog_storage")
    if not isinstance(storage, Mapping):
        raise ValueError("Olive Young config is missing catalog_storage")
    return storage


def resolve_catalog_audit_paths(
    *,
    project_root: Path = PROJECT_ROOT,
    config_path: Path | None = None,
    checkpoint_path: Path | None = None,
    ranking_path: Path | None = None,
    details_path: Path | None = None,
    articles_path: Path | None = None,
    images_path: Path | None = None,
    raw_root: Path | None = None,
    image_root: Path | None = None,
) -> CatalogAuditPaths:
    """Resolve all inputs beneath one project root without creating them."""

    root = project_root.resolve()
    overrides = (
        checkpoint_path,
        ranking_path,
        details_path,
        articles_path,
        images_path,
        image_root,
    )
    storage: Mapping[str, Any] = {}
    if any(path is None for path in overrides):
        source_config = (config_path or root / "config/oliveyoung.yaml").resolve()
        storage = _storage_mapping(source_config)

    def choose(override: Path | None, key: str) -> Path:
        if override is not None:
            return override.resolve()
        value = storage.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"catalog_storage.{key} must be a relative path")
        return _safe_project_path(root, value)

    return CatalogAuditPaths(
        project_root=root,
        checkpoint=choose(checkpoint_path, "checkpoint"),
        ranking=choose(ranking_path, "interim_ranking"),
        details=choose(details_path, "interim_products"),
        articles=choose(articles_path, "interim_product_articles"),
        images=choose(images_path, "image_manifest"),
        raw_root=(raw_root or root / "data/raw").resolve(),
        image_root=choose(image_root, "image_dir"),
    )


def _read_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected one JSON object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"JSONL row {line_number} is not an object: {path}")
        rows.append(value)
    return rows


def _missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, dict, set)):
        return not value
    return False


def _first_present(*values: Any) -> Any:
    return next((value for value in values if not _missing(value)), None)


def _latest_by_product(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        product_id = row.get("source_product_id")
        if isinstance(product_id, str) and product_id:
            latest[product_id] = row
    return latest


def _natural_duplicate_count(
    rows: Sequence[dict[str, Any]], keys: Sequence[str]
) -> int:
    identities = [tuple(row.get(key) for key in keys) for row in rows]
    return len(identities) - len(set(identities))


def _normalized_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().casefold())


def _walk_keys(value: Any) -> Iterable[str]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            yield str(key)
            yield from _walk_keys(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk_keys(child)


def _privacy_key_count(rows: Iterable[Mapping[str, Any]]) -> int:
    return sum(
        _normalized_key(key) in _PRIVACY_KEYS
        for row in rows
        for key in _walk_keys(row)
    )


def _detect_image_mime(payload: bytes) -> str | None:
    if payload.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if payload.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(payload) >= 12 and payload[:4] == b"RIFF" and payload[8:12] == b"WEBP":
        return "image/webp"
    if len(payload) >= 12 and payload[4:8] == b"ftyp" and payload[8:12] in {
        b"avif",
        b"avis",
    }:
        return "image/avif"
    return None


def _public_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    parts = urlsplit(value)
    return parts.scheme in {"http", "https"} and bool(parts.netloc)


def _relative_project_ref(project_root: Path, path: Path) -> str:
    return path.resolve().relative_to(project_root.resolve()).as_posix()


def _load_product_raw(
    raw_ref: str,
    *,
    paths: CatalogAuditPaths,
    issues: _Issues,
    owner_product_id: str | None,
) -> tuple[_RawSnapshot | None, int, int, int]:
    """Load one targeted product raw and return error counter increments."""

    raw_missing = 0
    raw_contract = 0
    privacy = 0
    relative = Path(raw_ref)
    if relative.is_absolute():
        issues.add("error", "raw_ref_absolute", raw_ref=raw_ref)
        return None, 0, 1, 0
    raw_path = (paths.project_root / relative).resolve()
    source_root = (paths.raw_root / "oliveyoung").resolve()
    if not raw_path.is_relative_to(source_root):
        issues.add("error", "raw_ref_outside_source_root", raw_ref=raw_ref)
        return None, 0, 1, 0
    if not raw_path.is_file():
        issues.add("error", "raw_ref_missing", raw_ref=raw_ref)
        return None, 1, 0, 0
    try:
        envelope = _read_json_object(raw_path)
        if set(envelope) != {"_meta", "_body"}:
            raise ValueError("raw envelope keys")
        meta = envelope["_meta"]
        body = envelope["_body"]
        if not isinstance(meta, dict) or not isinstance(body, str):
            raise ValueError("raw meta/body type")
        if sanitize_meta(meta) != meta:
            privacy += 1
            issues.add(
                "error",
                "raw_meta_privacy_key",
                source_product_id=owner_product_id,
                raw_ref=raw_ref,
            )
            raise ValueError("raw meta contains a sensitive field")
        validated = RawMeta.model_validate(meta)
        relative_to_source = raw_path.relative_to(source_root)
        if len(relative_to_source.parts) != 3:
            raise ValueError("raw path depth")
        date_part, kind_part, _filename = relative_to_source.parts
        if kind_part != "product":
            raise ValueError("raw kind is not product")
        if date_part != validated.fetched_at.strftime("%Y%m%d"):
            raise ValueError("raw path date differs from fetched_at")
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        if meta.get("payload_sha256") != digest:
            raise ValueError("raw body hash mismatch")
    except (OSError, json.JSONDecodeError, ValidationError, ValueError):
        issues.add(
            "error",
            "raw_contract_invalid",
            source_product_id=owner_product_id,
            raw_ref=raw_ref,
        )
        raw_contract += 1
        return None, raw_missing, raw_contract, privacy
    return (
        _RawSnapshot(ref=raw_ref, path=raw_path, meta=meta, body=body),
        raw_missing,
        raw_contract,
        privacy,
    )


def _meta_product_id(meta: Mapping[str, Any], stage: str) -> str | None:
    params = meta.get("params")
    params = params if isinstance(params, Mapping) else {}
    if stage == "detail":
        query = params.get("query")
        query = query if isinstance(query, Mapping) else {}
        value = query.get("goodsNo")
        if isinstance(value, str) and value:
            return value
        url = meta.get("url")
        if isinstance(url, str):
            values = parse_qs(urlsplit(url).query).get("goodsNo", [])
            return values[0] if values else None
        return None
    request_json = params.get("json")
    request_json = request_json if isinstance(request_json, Mapping) else {}
    value = request_json.get("goodsNumber")
    return value if isinstance(value, str) and value else None


def _validate_row_raw_lineage(
    row: Mapping[str, Any],
    *,
    product_id: str,
    stage: Literal["detail", "article"],
    checkpoint_refs: set[str],
    raw_cache: Mapping[str, _RawSnapshot | None],
    issues: _Issues,
) -> int:
    errors = 0
    raw_ref = row.get("raw_ref")
    if not isinstance(raw_ref, str) or not raw_ref:
        issues.add("error", f"{stage}_row_raw_ref_missing", source_product_id=product_id)
        return 1
    snapshot = raw_cache.get(raw_ref)
    if raw_ref not in checkpoint_refs:
        issues.add(
            "error",
            f"{stage}_row_raw_not_checkpointed",
            source_product_id=product_id,
            raw_ref=raw_ref,
        )
        errors += 1
    expected_method = "GET" if stage == "detail" else "POST"
    if snapshot is None:
        return errors + 1
    if snapshot.meta.get("status") != 200 or snapshot.meta.get("method") != expected_method:
        issues.add(
            "error",
            f"{stage}_row_raw_not_success_{expected_method.casefold()}",
            source_product_id=product_id,
            raw_ref=raw_ref,
        )
        errors += 1
    if row.get("payload_sha256") != snapshot.meta.get("payload_sha256"):
        issues.add(
            "error",
            f"{stage}_row_payload_hash_mismatch",
            source_product_id=product_id,
            raw_ref=raw_ref,
        )
        errors += 1
    if _meta_product_id(snapshot.meta, stage) != product_id:
        issues.add(
            "error",
            f"{stage}_raw_product_mismatch",
            source_product_id=product_id,
            raw_ref=raw_ref,
        )
        errors += 1
    stem = snapshot.path.stem
    expected_prefix = product_id if stage == "detail" else f"{product_id}_article_v2"
    if stem != expected_prefix and not stem.startswith(f"{expected_prefix}_snapshot_"):
        issues.add(
            "error",
            f"{stage}_raw_filename_mismatch",
            source_product_id=product_id,
            raw_ref=raw_ref,
        )
        errors += 1
    if stage == "article":
        try:
            body = json.loads(snapshot.body)
            if not isinstance(body, dict):
                raise ValueError
        except (json.JSONDecodeError, ValueError):
            issues.add(
                "error",
                "article_raw_json_invalid",
                source_product_id=product_id,
                raw_ref=raw_ref,
            )
            errors += 1
        if row.get("content_origin") != "official_product_notice":
            issues.add(
                "error", "article_content_origin_invalid", source_product_id=product_id
            )
            errors += 1
    return errors


def _effective_fields(
    ranking: Mapping[str, Any] | None,
    detail: Mapping[str, Any] | None,
    article: Mapping[str, Any] | None,
    image: Mapping[str, Any] | None,
) -> dict[str, Any]:
    ranking = ranking or {}
    detail = detail or {}
    article = article or {}
    image = image or {}
    price_original = _first_present(
        detail.get("price_original"),
        detail.get("ranking_price_original"),
        ranking.get("price_original"),
    )
    price_sale = _first_present(
        detail.get("price_sale"),
        detail.get("ranking_price_sale"),
        ranking.get("price_sale"),
    )
    return {
        "name": _first_present(
            detail.get("name"), detail.get("ranking_name"), ranking.get("name")
        ),
        "brand": _first_present(
            detail.get("brand"), detail.get("ranking_brand"), ranking.get("brand")
        ),
        "price": _first_present(price_sale, price_original),
        "price_original": price_original,
        "price_sale": price_sale,
        "ingredients_raw": _first_present(
            detail.get("ingredients_raw"), article.get("ingredients_raw")
        ),
        "volume": _first_present(detail.get("volume"), article.get("volume")),
        "functional_claims_raw": _first_present(
            detail.get("functional_claims_raw"), article.get("functional_claims_raw")
        ),
        "url": _first_present(detail.get("url"), ranking.get("url")),
        "image_url": _first_present(
            detail.get("image_url"),
            detail.get("ranking_image_url"),
            ranking.get("image_url"),
        ),
        "representative_source_url": _first_present(
            detail.get("ranking_image_url"), ranking.get("image_url")
        ),
        "local_file": image.get("local_path"),
    }


def _sample_positions(count: int) -> list[int]:
    if count <= 0:
        return []
    return sorted({0, count // 2, count - 1})[:3]


def audit_oliveyoung_catalog(
    *,
    product_limit: int = 50,
    review_limit: int = 20,
    include_review_summary: bool = True,
    project_root: Path = PROJECT_ROOT,
    config_path: Path | None = None,
    checkpoint_path: Path | None = None,
    ranking_path: Path | None = None,
    details_path: Path | None = None,
    articles_path: Path | None = None,
    images_path: Path | None = None,
    raw_root: Path | None = None,
    image_root: Path | None = None,
) -> CatalogQualityReport:
    """Audit the first ``product_limit`` checkpoint products without writes."""

    if isinstance(product_limit, bool) or product_limit < 1:
        raise ValueError("product_limit must be an integer >= 1")
    if isinstance(review_limit, bool) or review_limit < 0:
        raise ValueError("review_limit must be an integer >= 0")

    paths = resolve_catalog_audit_paths(
        project_root=project_root,
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        ranking_path=ranking_path,
        details_path=details_path,
        articles_path=articles_path,
        images_path=images_path,
        raw_root=raw_root,
        image_root=image_root,
    )
    checkpoint = CrawlCheckpointV2.model_validate(_read_json_object(paths.checkpoint))
    target_ids = checkpoint.product_order[:product_limit]
    target_set = set(target_ids)
    issues = _Issues()
    if len(target_ids) != product_limit:
        issues.add(
            "error",
            "target_product_count_short",
            count=product_limit - len(target_ids),
        )

    ranking_rows = [
        row
        for row in _read_jsonl(paths.ranking)
        if row.get("source_product_id") in target_set
    ]
    detail_rows = [
        row
        for row in _read_jsonl(paths.details)
        if row.get("source_product_id") in target_set
    ]
    article_rows = [
        row
        for row in _read_jsonl(paths.articles)
        if row.get("source_product_id") in target_set
    ]
    image_rows = [
        row
        for row in _read_jsonl(paths.images)
        if row.get("source_product_id") in target_set
    ]

    rows_by_kind = {
        "ranking": ranking_rows,
        "detail": detail_rows,
        "article": article_rows,
        "image": image_rows,
    }
    privacy_violations = sum(_privacy_key_count(rows) for rows in rows_by_kind.values())
    if privacy_violations:
        issues.add("error", "interim_privacy_key", count=privacy_violations)

    natural_duplicates = {
        "ranking": _natural_duplicate_count(ranking_rows, _RANKING_NATURAL_KEY),
        "detail": _natural_duplicate_count(detail_rows, _DETAIL_NATURAL_KEY),
        "article": _natural_duplicate_count(article_rows, _ARTICLE_NATURAL_KEY),
        "image": _natural_duplicate_count(image_rows, _IMAGE_NATURAL_KEY),
    }
    for kind, count in natural_duplicates.items():
        if count:
            issues.add("error", f"{kind}_natural_key_duplicate", count=count)

    ranking_by_product: dict[str, list[dict[str, Any]]] = defaultdict(list)
    details_by_product: dict[str, list[dict[str, Any]]] = defaultdict(list)
    articles_by_product: dict[str, list[dict[str, Any]]] = defaultdict(list)
    images_by_product: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ranking_rows:
        ranking_by_product[str(row.get("source_product_id"))].append(row)
    for row in detail_rows:
        details_by_product[str(row.get("source_product_id"))].append(row)
    for row in article_rows:
        articles_by_product[str(row.get("source_product_id"))].append(row)
    for row in image_rows:
        images_by_product[str(row.get("source_product_id"))].append(row)

    effective_ranking = {
        product_id: next(
            (row for row in rows if row.get("is_sold_out") is not True),
            rows[0],
        )
        for product_id, rows in ranking_by_product.items()
        if rows
    }
    effective_details = _latest_by_product(detail_rows)
    effective_articles = _latest_by_product(article_rows)
    effective_images = _latest_by_product(image_rows)
    identity_revisions = {
        "detail": len(detail_rows) - len(effective_details),
        "article": len(article_rows) - len(effective_articles),
        "image": len(image_rows) - len(effective_images),
    }
    for kind, count in identity_revisions.items():
        if count:
            issues.add("warning", f"{kind}_identity_revision", count=count)

    raw_owners: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for product_id in target_ids:
        state = checkpoint.products[product_id]
        for stage_name in ("detail", "article"):
            stage = getattr(state, stage_name)
            for raw_ref in stage.raw_paths:
                raw_owners[raw_ref].add((product_id, stage_name))
    for stage_name, rows in (("detail", detail_rows), ("article", article_rows)):
        for row in rows:
            raw_ref = row.get("raw_ref")
            product_id = row.get("source_product_id")
            if isinstance(raw_ref, str) and isinstance(product_id, str):
                raw_owners[raw_ref].add((product_id, stage_name))

    raw_cache: dict[str, _RawSnapshot | None] = {}
    raw_missing = 0
    raw_contract_errors = 0
    for raw_ref, owners in raw_owners.items():
        owner_product_id = sorted(owners)[0][0] if owners else None
        snapshot, missing_count, contract_count, privacy_count = _load_product_raw(
            raw_ref,
            paths=paths,
            issues=issues,
            owner_product_id=owner_product_id,
        )
        raw_cache[raw_ref] = snapshot
        raw_missing += missing_count
        raw_contract_errors += contract_count
        privacy_violations += privacy_count

    raw_lineage_errors = 0
    for product_id in target_ids:
        state = checkpoint.products[product_id]
        for row in details_by_product.get(product_id, []):
            raw_lineage_errors += _validate_row_raw_lineage(
                row,
                product_id=product_id,
                stage="detail",
                checkpoint_refs=set(state.detail.raw_paths),
                raw_cache=raw_cache,
                issues=issues,
            )
        for row in articles_by_product.get(product_id, []):
            raw_lineage_errors += _validate_row_raw_lineage(
                row,
                product_id=product_id,
                stage="article",
                checkpoint_refs=set(state.article.raw_paths),
                raw_cache=raw_cache,
                issues=issues,
            )

    image_missing = 0
    image_size_errors = 0
    image_hash_errors = 0
    image_filename_errors = 0
    image_mime_errors = 0
    image_path_errors = 0
    image_hash_products: dict[str, set[str]] = defaultdict(set)
    image_root_resolved = paths.image_root.resolve()

    effective_rows: list[dict[str, Any]] = []
    product_quality: list[CatalogProductQuality] = []
    checkpoint_stage_errors = 0
    for position, product_id in enumerate(target_ids, 1):
        state = checkpoint.products[product_id]
        rankings = ranking_by_product.get(product_id, [])
        details = details_by_product.get(product_id, [])
        articles = articles_by_product.get(product_id, [])
        images = images_by_product.get(product_id, [])
        ranking = effective_ranking.get(product_id)
        detail = effective_details.get(product_id)
        article = effective_articles.get(product_id)
        image = effective_images.get(product_id)

        if ranking is None:
            issues.add("error", "ranking_product_missing", source_product_id=product_id)
        elif ranking.get("is_sold_out") is True:
            issues.add("error", "ranking_product_sold_out", source_product_id=product_id)
        else:
            matched_membership = any(
                membership.source_category_id == ranking.get("source_category_id")
                and membership.page == ranking.get("page")
                and membership.response_rank == ranking.get("page_rank")
                and not membership.is_temporarily_sold_out
                for membership in state.memberships
            )
            if not matched_membership:
                issues.add(
                    "error", "ranking_membership_mismatch", source_product_id=product_id
                )
        if not any(not membership.is_temporarily_sold_out for membership in state.memberships):
            issues.add(
                "error", "checkpoint_available_membership_missing", source_product_id=product_id
            )

        for kind, row in (("detail", detail), ("article", article), ("image", image)):
            if row is None:
                issues.add("error", f"{kind}_product_missing", source_product_id=product_id)

        detail_ok = state.detail.status in {StageStatus.SUCCESS, StageStatus.WARNING}
        if (
            not detail_ok
            or state.detail.collected != 1
            or state.detail.last_error is not None
            or not state.detail.raw_paths
        ):
            issues.add(
                "error", "detail_checkpoint_incomplete", source_product_id=product_id
            )
            checkpoint_stage_errors += 1
        if (
            state.article.status is not StageStatus.SUCCESS
            or state.article.collected != 1
            or state.article.last_error is not None
            or state.article.warnings
            or not state.article.raw_paths
        ):
            issues.add(
                "error", "article_checkpoint_incomplete", source_product_id=product_id
            )
            checkpoint_stage_errors += 1
        if (
            state.image.status is not StageStatus.SUCCESS
            or state.image.collected != 1
            or state.image.last_error is not None
            or state.image.warnings
            or not state.image.raw_paths
        ):
            issues.add("error", "image_checkpoint_incomplete", source_product_id=product_id)
            checkpoint_stage_errors += 1

        merged = _effective_fields(ranking, detail, article, image)
        effective_rows.append(merged)
        missing_fields = [
            field for field in _REQUIRED_EFFECTIVE_FIELDS if _missing(merged.get(field))
        ]
        for field in missing_fields:
            issues.add(
                "error",
                f"effective_field_missing_{field}",
                source_product_id=product_id,
            )

        image_byte_size: int | None = None
        if image is not None:
            if image.get("source") != "oliveyoung" or image.get("role") != "representative":
                issues.add(
                    "error", "image_manifest_identity_invalid", source_product_id=product_id
                )
            expected_source = merged.get("representative_source_url")
            if not _missing(expected_source) and image.get("source_url") != expected_source:
                issues.add(
                    "error", "image_source_url_mismatch", source_product_id=product_id
                )
            if not _public_url(image.get("source_url")) or not _public_url(
                image.get("final_url")
            ):
                issues.add("error", "image_url_invalid", source_product_id=product_id)

            local_value = image.get("local_path")
            local_path: Path | None = None
            if not isinstance(local_value, str) or not local_value or Path(local_value).is_absolute():
                issues.add("error", "image_path_invalid", source_product_id=product_id)
                image_path_errors += 1
            else:
                local_path = (paths.project_root / local_value).resolve()
                if not local_path.is_relative_to(image_root_resolved):
                    issues.add("error", "image_path_outside_root", source_product_id=product_id)
                    image_path_errors += 1
                    local_path = None

            expected_hash = image.get("sha256")
            expected_size = image.get("byte_size")
            declared_mime = str(image.get("mime_type") or "").split(";", 1)[0].casefold()
            if isinstance(expected_size, int) and not isinstance(expected_size, bool):
                image_byte_size = expected_size
            if not isinstance(expected_hash, str) or not _SHA256.fullmatch(expected_hash):
                issues.add("error", "image_sha256_invalid", source_product_id=product_id)
                image_hash_errors += 1
            else:
                image_hash_products[expected_hash].add(product_id)

            if local_path is not None and not local_path.is_file():
                issues.add("error", "image_file_missing", source_product_id=product_id)
                image_missing += 1
            elif local_path is not None:
                payload = local_path.read_bytes()
                actual_size = len(payload)
                actual_hash = hashlib.sha256(payload).hexdigest()
                detected_mime = _detect_image_mime(payload)
                if (
                    not isinstance(expected_size, int)
                    or isinstance(expected_size, bool)
                    or expected_size != actual_size
                    or expected_size < 100
                ):
                    issues.add("error", "image_size_mismatch", source_product_id=product_id)
                    image_size_errors += 1
                if expected_hash != actual_hash:
                    issues.add("error", "image_hash_mismatch", source_product_id=product_id)
                    image_hash_errors += 1
                if expected_hash != local_path.stem:
                    issues.add(
                        "error", "image_filename_hash_mismatch", source_product_id=product_id
                    )
                    image_filename_errors += 1
                if (
                    declared_mime not in _MIME_SUFFIXES
                    or detected_mime != declared_mime
                    or local_path.suffix.casefold()
                    not in _MIME_SUFFIXES.get(declared_mime, frozenset())
                ):
                    issues.add("error", "image_mime_mismatch", source_product_id=product_id)
                    image_mime_errors += 1
                portable_path = _relative_project_ref(paths.project_root, local_path)
                if portable_path not in state.image.raw_paths:
                    issues.add(
                        "error",
                        "image_manifest_not_checkpointed",
                        source_product_id=product_id,
                    )
                    checkpoint_stage_errors += 1

        product_quality.append(
            CatalogProductQuality(
                catalog_position=position,
                source_product_id=product_id,
                ranking_occurrences=len(rankings),
                detail_rows=len(details),
                article_rows=len(articles),
                image_rows=len(images),
                detail_status=state.detail.status.value,
                article_status=state.article.status.value,
                image_status=state.image.status.value,
                effective_required_fields_present=(
                    len(_REQUIRED_EFFECTIVE_FIELDS) - len(missing_fields)
                ),
                effective_required_fields_total=len(_REQUIRED_EFFECTIVE_FIELDS),
                image_byte_size=image_byte_size,
            )
        )

    missingness = {
        field: CatalogMissingnessMetric(
            total=len(effective_rows),
            missing=sum(_missing(row.get(field)) for row in effective_rows),
            rate=(
                round(
                    sum(_missing(row.get(field)) for row in effective_rows)
                    / len(effective_rows),
                    6,
                )
                if effective_rows
                else 0.0
            ),
        )
        for field in _REQUIRED_EFFECTIVE_FIELDS
    }

    shared_hash_groups = sum(len(products) > 1 for products in image_hash_products.values())
    if shared_hash_groups:
        issues.add("warning", "shared_image_content", count=shared_hash_groups)

    sample_rows: list[CatalogAuditSample] = []
    for index in _sample_positions(len(target_ids)):
        product_id = target_ids[index]
        merged = effective_rows[index]
        image = effective_images.get(product_id) or {}
        ingredients = merged.get("ingredients_raw")
        sample_rows.append(
            CatalogAuditSample(
                catalog_position=index + 1,
                source_product_id=product_id,
                brand=(str(merged["brand"]) if not _missing(merged.get("brand")) else None),
                name=(str(merged["name"]) if not _missing(merged.get("name")) else None),
                price_original=(
                    int(merged["price_original"])
                    if isinstance(merged.get("price_original"), int)
                    and not isinstance(merged.get("price_original"), bool)
                    else None
                ),
                price_sale=(
                    int(merged["price_sale"])
                    if isinstance(merged.get("price_sale"), int)
                    and not isinstance(merged.get("price_sale"), bool)
                    else None
                ),
                volume=(
                    str(merged["volume"]) if not _missing(merged.get("volume")) else None
                ),
                ingredient_char_count=(
                    len(ingredients) if isinstance(ingredients, str) else 0
                ),
                functional_claims_present=not _missing(
                    merged.get("functional_claims_raw")
                ),
                image_byte_size=(
                    int(image["byte_size"])
                    if isinstance(image.get("byte_size"), int)
                    and not isinstance(image.get("byte_size"), bool)
                    and image.get("byte_size", 0) >= 0
                    else None
                ),
                image_sha256=(
                    str(image["sha256"])
                    if isinstance(image.get("sha256"), str)
                    and _SHA256.fullmatch(str(image["sha256"]))
                    else None
                ),
            )
        )

    review_summary: CatalogReviewAuditSummary | None = None
    if include_review_summary:
        try:
            from cosmetic.crawlers.oliveyoung.review_quality import (
                audit_oliveyoung_reviews,
            )

            review = audit_oliveyoung_reviews(
                product_limit=product_limit,
                review_limit=review_limit,
                project_root=paths.project_root,
                config_path=config_path,
                checkpoint_path=paths.checkpoint,
                raw_root=paths.raw_root,
            )
            review_summary = CatalogReviewAuditSummary(
                passed=review.passed,
                target_product_count=review.target_product_count,
                stats_products=review.stats_products,
                effective_review_rows=review.effective_review_rows,
                expected_review_rows=review.expected_review_rows,
                exact_storage_duplicate_rows=review.exact_storage_duplicate_rows,
                cross_product_review_id_groups=review.cross_product_review_id_groups,
                normalized_text_duplicate_rows=review.normalized_text_duplicate_rows,
                required_missing_rates={
                    field: metric.rate
                    for field, metric in review.required_missingness.items()
                },
                raw_error_count=(
                    review.raw_missing_count
                    + review.raw_contract_error_count
                    + review.raw_lineage_error_count
                    + review.request_contract_error_count
                    + review.cursor_lineage_error_count
                ),
                error_count=review.error_count,
                warning_count=review.warning_count,
            )
            if review.error_count:
                issues.add("error", "review_audit_failed", count=review.error_count)
            if review.warning_count:
                issues.add("warning", "review_audit_warning", count=review.warning_count)
        except (OSError, ValueError, ValidationError, json.JSONDecodeError):
            issues.add("error", "review_audit_unavailable")

    issue_rows = issues.rows()
    error_count = sum(issue.count for issue in issue_rows if issue.severity == "error")
    warning_count = sum(issue.count for issue in issue_rows if issue.severity == "warning")
    return CatalogQualityReport(
        passed=error_count == 0,
        target_product_count=len(target_ids),
        ranking_occurrence_rows=len(ranking_rows),
        ranking_products=len(ranking_by_product),
        detail_rows=len(detail_rows),
        detail_products=len(effective_details),
        article_rows=len(article_rows),
        article_products=len(effective_articles),
        image_rows=len(image_rows),
        image_products=len(effective_images),
        natural_key_duplicate_rows=natural_duplicates,
        identity_revision_rows=identity_revisions,
        effective_missingness=missingness,
        checkpoint_stage_error_count=checkpoint_stage_errors,
        referenced_product_raw_count=len(raw_owners),
        raw_missing_count=raw_missing,
        raw_contract_error_count=raw_contract_errors,
        raw_lineage_error_count=raw_lineage_errors,
        image_missing_count=image_missing,
        image_size_error_count=image_size_errors,
        image_hash_error_count=image_hash_errors,
        image_filename_error_count=image_filename_errors,
        image_mime_error_count=image_mime_errors,
        image_path_error_count=image_path_errors,
        shared_image_hash_groups=shared_hash_groups,
        privacy_key_violations=privacy_violations,
        products=product_quality,
        samples=sample_rows,
        review_summary=review_summary,
        error_count=error_count,
        warning_count=warning_count,
        issues=issue_rows,
    )


__all__ = [
    "CatalogAuditIssue",
    "CatalogAuditPaths",
    "CatalogAuditSample",
    "CatalogMissingnessMetric",
    "CatalogProductQuality",
    "CatalogQualityReport",
    "CatalogReviewAuditSummary",
    "audit_oliveyoung_catalog",
    "resolve_catalog_audit_paths",
]
