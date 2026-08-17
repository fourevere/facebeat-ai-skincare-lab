"""Offline quality and provenance audit for an Olive Young review batch.

The audit is deliberately read-only.  It scopes every metric to the first
``product_limit`` IDs in the validated catalog checkpoint and only opens raw
snapshots referenced by those products or their interim rows.  Review bodies
and source profile identifiers are inspected in memory when lineage requires
it, but they are never included in the public report model.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from cosmetic.common.paths import OLIVEYOUNG_CONFIG_FILE, PROJECT_ROOT
from cosmetic.common.raw_store import RawMeta, sanitize_meta
from cosmetic.crawlers.base import CrawlCheckpointV2, stable_json_hash
from cosmetic.crawlers.oliveyoung.crawler import load_oliveyoung_config
from cosmetic.crawlers.oliveyoung.review_contract import (
    build_continuation_request,
    continuation_from_response,
    validate_review_request,
)
from cosmetic.parsers.oliveyoung import (
    OliveYoungReviewItem,
    parse_review_page_json,
    parse_review_stats_json,
)


_SEOUL = ZoneInfo("Asia/Seoul")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REVIEW_HASH_FIELDS = (
    "source_review_id",
    "rating",
    "text",
    "written_at",
    "review_type",
    "option_name",
    "author_skin_type",
    "author_skin_tone",
    "author_skin_concern",
    "helpful_count",
    "useful_score",
    "has_photo",
    "is_repurchase",
)
_REQUIRED_REVIEW_FIELDS = (
    "source",
    "source_product_id",
    "source_review_id",
    "rating",
    "text",
    "written_at",
    "review_type",
    "helpful_count",
    "has_photo",
    "is_repurchase",
    "review_content_sha256",
    "request_page",
    "response_rank",
    "request_sort",
    "raw_ref",
    "payload_sha256",
    "content_origin",
    "is_user_generated",
    "parser_version",
    "parsed_at",
)
_OPTIONAL_AUTHOR_FIELDS = (
    "author_skin_type",
    "author_skin_tone",
    "author_skin_concern",
    "author_age_group",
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


class AuditIssue(BaseModel):
    """A safe, aggregated audit finding with no source review content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    severity: Literal["error", "warning"]
    code: str = Field(pattern=r"^[a-z][a-z0-9_]{0,95}$")
    count: int = Field(default=1, ge=1)
    source_product_id: str | None = None
    raw_ref: str | None = None


class MissingnessMetric(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total: int = Field(ge=0)
    missing: int = Field(ge=0)
    rate: float = Field(ge=0, le=1)


class ProductReviewQuality(BaseModel):
    """Per-product counts and checkpoint state; never contains review text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_product_id: str
    stats_rows: int = Field(ge=0)
    review_rows: int = Field(ge=0)
    unique_review_ids: int = Field(ge=0)
    reported_review_count: int | None = Field(default=None, ge=0)
    expected_review_count: int | None = Field(default=None, ge=0)
    review_stats_status: str
    reviews_status: str
    reviews_collected: int = Field(ge=0)
    successful_review_raw_pages: int = Field(ge=0)


class ReviewAuditSample(BaseModel):
    """Privacy-safe sample identity used for the required three-row report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_product_id: str
    source_review_id: str
    rating: float | None = None
    written_at: str | None = None
    request_page: int | None = None
    review_content_sha256: str | None = None


class ReviewQualityReport(BaseModel):
    """Machine-readable result of one immutable offline audit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["oliveyoung-review-quality-v1"] = (
        "oliveyoung-review-quality-v1"
    )
    passed: bool
    target_product_count: int = Field(ge=0)
    review_limit: int = Field(ge=0)
    stats_rows: int = Field(ge=0)
    stats_products: int = Field(ge=0)
    review_rows: int = Field(ge=0)
    effective_review_rows: int = Field(ge=0)
    expected_review_rows: int = Field(ge=0)
    exact_storage_duplicate_rows: int = Field(ge=0)
    review_identity_revision_rows: int = Field(ge=0)
    cross_product_review_id_groups: int = Field(ge=0)
    normalized_text_duplicate_rows: int = Field(ge=0)
    invalid_rating_rows: int = Field(ge=0)
    invalid_written_at_rows: int = Field(ge=0)
    future_written_at_rows: int = Field(ge=0)
    date_order_violations: int = Field(ge=0)
    privacy_key_violations: int = Field(ge=0)
    review_image_policy_violations: int = Field(ge=0)
    referenced_raw_count: int = Field(ge=0)
    raw_missing_count: int = Field(ge=0)
    raw_contract_error_count: int = Field(ge=0)
    raw_lineage_error_count: int = Field(ge=0)
    request_contract_error_count: int = Field(ge=0)
    cursor_lineage_error_count: int = Field(ge=0)
    required_missingness: dict[str, MissingnessMetric]
    optional_author_missingness: dict[str, MissingnessMetric]
    products: list[ProductReviewQuality]
    samples: list[ReviewAuditSample] = Field(max_length=3)
    error_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    issues: list[AuditIssue]


@dataclass(frozen=True, slots=True)
class ReviewAuditPaths:
    project_root: Path
    checkpoint: Path
    review_stats: Path
    reviews: Path
    raw_root: Path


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
        source_product_id: str | None = None,
        raw_ref: str | None = None,
        count: int = 1,
    ) -> None:
        if count > 0:
            self._counts[(severity, code, source_product_id, raw_ref)] += count

    def rows(self) -> list[AuditIssue]:
        return [
            AuditIssue(
                severity=severity,
                code=code,
                count=count,
                source_product_id=product_id,
                raw_ref=raw_ref,
            )
            for (severity, code, product_id, raw_ref), count in sorted(
                self._counts.items(),
                key=lambda item: (
                    item[0][0],
                    item[0][1],
                    item[0][2] or "",
                    item[0][3] or "",
                ),
            )
        ]


def _safe_project_path(project_root: Path, value: str) -> Path:
    relative = Path(value)
    if relative.is_absolute():
        raise ValueError("configured audit path must be relative to project_root")
    root = project_root.resolve()
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("configured audit path escapes project_root")
    return resolved


def resolve_review_audit_paths(
    *,
    project_root: Path = PROJECT_ROOT,
    config_path: Path | None = None,
    checkpoint_path: Path | None = None,
    review_stats_path: Path | None = None,
    reviews_path: Path | None = None,
    raw_root: Path | None = None,
) -> ReviewAuditPaths:
    """Resolve configured catalog paths without creating any directories."""

    root = project_root.resolve()
    source_config = config_path or (
        OLIVEYOUNG_CONFIG_FILE if root == PROJECT_ROOT.resolve() else root / "config/oliveyoung.yaml"
    )
    config = load_oliveyoung_config(source_config)
    storage = config.catalog_storage
    return ReviewAuditPaths(
        project_root=root,
        checkpoint=(checkpoint_path or _safe_project_path(root, storage.checkpoint)).resolve(),
        review_stats=(
            review_stats_path or _safe_project_path(root, storage.interim_review_stats)
        ).resolve(),
        reviews=(reviews_path or _safe_project_path(root, storage.interim_reviews)).resolve(),
        raw_root=(raw_root or root / "data/raw").resolve(),
    )


def _read_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path.name}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL without invoking the repository's tail-repair writer."""

    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row must be an object: {path.name}:{line_number}")
            rows.append(value)
    return rows


def _datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(normalized)
    except ValueError:
        return None


def _latest_rows(
    rows: Sequence[dict[str, Any]], key_fields: Sequence[str]
) -> dict[tuple[str, ...], dict[str, Any]]:
    latest: dict[tuple[str, ...], tuple[tuple[datetime, int], dict[str, Any]]] = {}
    epoch = datetime.min
    for index, row in enumerate(rows):
        if any(row.get(field) is None for field in key_fields):
            continue
        identity = tuple(str(row[field]) for field in key_fields)
        parsed = _datetime(row.get("parsed_at"))
        if parsed is not None and parsed.tzinfo is not None:
            parsed = parsed.replace(tzinfo=None)
        order = (parsed or epoch, index)
        if identity not in latest or order > latest[identity][0]:
            latest[identity] = (order, row)
    return {key: value[1] for key, value in latest.items()}


def _missing(value: Any) -> bool:
    return (
        value is None
        or (isinstance(value, str) and not value.strip())
        or (isinstance(value, (list, tuple, set, dict)) and not value)
    )


def _missingness(
    rows: Sequence[Mapping[str, Any]], fields: Iterable[str]
) -> dict[str, MissingnessMetric]:
    total = len(rows)
    result: dict[str, MissingnessMetric] = {}
    for field in fields:
        missing = sum(field not in row or _missing(row.get(field)) for row in rows)
        result[field] = MissingnessMetric(
            total=total,
            missing=missing,
            rate=round(missing / total, 6) if total else 0.0,
        )
    return result


def _normalized_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def _walk_keys(value: Any) -> Iterable[str]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield str(key)
            yield from _walk_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_keys(item)


def _normalize_review_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = html.unescape(value)
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split())


def _json_body(snapshot: _RawSnapshot) -> dict[str, Any] | None:
    try:
        value = json.loads(snapshot.body)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _review_hash(row: Mapping[str, Any]) -> str:
    return stable_json_hash({field: row.get(field) for field in _REVIEW_HASH_FIELDS})


def _review_fields_match(
    row: Mapping[str, Any], parsed: OliveYoungReviewItem
) -> bool:
    expected = parsed.model_dump(mode="json")
    # Trial disclosure depends on configured phrases, while every other field
    # is a direct source mapping and can be checked without loading RAG policy.
    keys = tuple(field for field in expected if field != "is_trial_disclosed")
    return all(row.get(field) == expected.get(field) for field in keys)


def audit_oliveyoung_reviews(
    *,
    product_limit: int = 20,
    review_limit: int = 20,
    project_root: Path = PROJECT_ROOT,
    config_path: Path | None = None,
    checkpoint_path: Path | None = None,
    review_stats_path: Path | None = None,
    reviews_path: Path | None = None,
    raw_root: Path | None = None,
) -> ReviewQualityReport:
    """Audit one catalog review batch without network or filesystem writes."""

    if isinstance(product_limit, bool) or product_limit < 1:
        raise ValueError("product_limit must be an integer >= 1")
    if isinstance(review_limit, bool) or review_limit < 0:
        raise ValueError("review_limit must be an integer >= 0")

    paths = resolve_review_audit_paths(
        project_root=project_root,
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        review_stats_path=review_stats_path,
        reviews_path=reviews_path,
        raw_root=raw_root,
    )
    checkpoint = CrawlCheckpointV2.model_validate(_read_json_object(paths.checkpoint))
    if review_limit > checkpoint.job_scope.reviews_per_product:
        raise ValueError("review_limit exceeds the checkpoint job scope")
    target_ids = checkpoint.product_order[:product_limit]
    target_set = set(target_ids)
    issues = _Issues()
    if len(target_ids) != product_limit:
        issues.add(
            "error",
            "target_product_count_short",
            count=product_limit - len(target_ids),
        )

    all_stats = _read_jsonl(paths.review_stats)
    all_reviews = _read_jsonl(paths.reviews)
    stats_rows = [row for row in all_stats if row.get("source_product_id") in target_set]
    review_rows = [row for row in all_reviews if row.get("source_product_id") in target_set]
    latest_stats = {
        key[0]: row for key, row in _latest_rows(stats_rows, ("source_product_id",)).items()
    }
    effective_reviews = _latest_rows(
        review_rows, ("source_product_id", "source_review_id")
    )
    effective_rows = list(effective_reviews.values())

    storage_keys = [
        (
            str(row.get("source_product_id")),
            str(row.get("source_review_id")),
            str(row.get("review_content_sha256")),
        )
        for row in review_rows
    ]
    exact_storage_duplicates = len(storage_keys) - len(set(storage_keys))
    if exact_storage_duplicates:
        issues.add("error", "exact_storage_duplicate", count=exact_storage_duplicates)
    identity_revisions = len(review_rows) - len(effective_rows)
    if identity_revisions:
        issues.add("warning", "review_identity_revision", count=identity_revisions)

    review_ids_to_products: dict[str, set[str]] = defaultdict(set)
    for (product_id, review_id), _row in effective_reviews.items():
        review_ids_to_products[review_id].add(product_id)
    cross_product_groups = sum(
        len(product_ids) > 1 for product_ids in review_ids_to_products.values()
    )
    if cross_product_groups:
        issues.add(
            "warning", "cross_product_review_id", count=cross_product_groups
        )

    normalized_text_groups: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for identity, row in effective_reviews.items():
        normalized = _normalize_review_text(row.get("text"))
        if normalized:
            normalized_text_groups[hashlib.sha256(normalized.encode("utf-8")).hexdigest()].add(
                identity
            )
    normalized_text_duplicates = sum(
        max(0, len(identities) - 1)
        for identities in normalized_text_groups.values()
    )
    if normalized_text_duplicates:
        issues.add(
            "warning",
            "normalized_review_text_duplicate",
            count=normalized_text_duplicates,
        )

    required_missingness = _missingness(effective_rows, _REQUIRED_REVIEW_FIELDS)
    optional_missingness = _missingness(effective_rows, _OPTIONAL_AUTHOR_FIELDS)
    for field, metric in required_missingness.items():
        if not metric.missing:
            continue
        severity: Literal["error", "warning"] = "warning" if field == "text" else "error"
        issues.add(severity, f"required_field_missing_{field}", count=metric.missing)

    privacy_violations = 0
    image_policy_violations = 0
    for row in review_rows:
        for key in _walk_keys(row):
            normalized = _normalized_key(key)
            if normalized in _PRIVACY_KEYS:
                privacy_violations += 1
            if normalized != "hasphoto" and (
                "photo" in normalized or "image" in normalized
            ):
                image_policy_violations += 1
    if privacy_violations:
        issues.add("error", "interim_privacy_key", count=privacy_violations)
    if image_policy_violations:
        issues.add(
            "error", "interim_review_image_field", count=image_policy_violations
        )

    referenced: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for product_id in target_ids:
        product_state = checkpoint.products[product_id]
        for stage_name in ("review_stats", "reviews"):
            stage = getattr(product_state, stage_name)
            for ref in stage.raw_paths:
                referenced[ref].add((product_id, stage_name))
    for row in stats_rows:
        raw_ref = row.get("raw_ref")
        if isinstance(raw_ref, str) and raw_ref:
            referenced[raw_ref].add(
                (str(row.get("source_product_id")), "review_stats")
            )
    for row in review_rows:
        raw_ref = row.get("raw_ref")
        if isinstance(raw_ref, str) and raw_ref:
            referenced[raw_ref].add((str(row.get("source_product_id")), "reviews"))

    raw_cache: dict[str, _RawSnapshot | None] = {}
    raw_missing = 0
    raw_contract_errors = 0
    raw_lineage_errors = 0
    request_contract_errors = 0
    cursor_lineage_errors = 0
    project_root_resolved = paths.project_root.resolve()
    review_raw_root = (paths.raw_root / "oliveyoung").resolve()

    for raw_ref, owners in referenced.items():
        relative = Path(raw_ref)
        if relative.is_absolute():
            issues.add("error", "raw_ref_absolute", raw_ref=raw_ref)
            raw_contract_errors += 1
            raw_cache[raw_ref] = None
            continue
        raw_path = (project_root_resolved / relative).resolve()
        if not raw_path.is_relative_to(review_raw_root):
            issues.add("error", "raw_ref_outside_source_root", raw_ref=raw_ref)
            raw_contract_errors += 1
            raw_cache[raw_ref] = None
            continue
        if not raw_path.is_file():
            issues.add("error", "raw_ref_missing", raw_ref=raw_ref)
            raw_missing += 1
            raw_cache[raw_ref] = None
            continue
        try:
            envelope = _read_json_object(raw_path)
            if set(envelope) != {"_meta", "_body"}:
                raise ValueError("raw envelope keys")
            meta_value = envelope["_meta"]
            if not isinstance(meta_value, dict) or sanitize_meta(meta_value) != meta_value:
                raise ValueError("raw metadata")
            meta = RawMeta.model_validate(meta_value).model_dump(mode="json")
            body = envelope["_body"]
            if not isinstance(body, str):
                raise ValueError("raw body type")
            digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
            if meta.get("payload_sha256") != digest:
                raise ValueError("raw payload digest")
            params = meta.get("params")
            if not isinstance(params, Mapping):
                raise ValueError("raw request params")
            expected_request_fingerprint = stable_json_hash(
                {
                    "method": meta.get("method"),
                    "url": meta.get("url"),
                    "params": params.get("query", {}),
                    "json": params.get("json"),
                    "context": params.get("context"),
                }
            )
            if meta.get("request_fingerprint") != expected_request_fingerprint:
                raise ValueError("raw request fingerprint")
            snapshot = _RawSnapshot(ref=raw_ref, path=raw_path, meta=meta, body=body)
            raw_cache[raw_ref] = snapshot
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            issues.add("error", "raw_contract_invalid", raw_ref=raw_ref)
            raw_contract_errors += 1
            raw_cache[raw_ref] = None
            continue

        for product_id, stage_name in owners:
            expected_method = "GET" if stage_name == "review_stats" else "POST"
            if snapshot.meta.get("method") != expected_method:
                issues.add(
                    "error",
                    "raw_method_mismatch",
                    source_product_id=product_id,
                    raw_ref=raw_ref,
                )
                raw_lineage_errors += 1
            if stage_name == "review_stats":
                if not urlsplit(str(snapshot.meta.get("url"))).path.endswith(
                    f"/{product_id}/stats"
                ):
                    issues.add(
                        "error",
                        "stats_raw_product_mismatch",
                        source_product_id=product_id,
                        raw_ref=raw_ref,
                    )
                    raw_lineage_errors += 1
            else:
                params = snapshot.meta.get("params")
                request_json = params.get("json") if isinstance(params, Mapping) else None
                if not isinstance(request_json, Mapping) or str(
                    request_json.get("goodsNumber")
                ) != product_id:
                    issues.add(
                        "error",
                        "review_raw_product_mismatch",
                        source_product_id=product_id,
                        raw_ref=raw_ref,
                    )
                    raw_lineage_errors += 1
                if isinstance(request_json, Mapping):
                    try:
                        validate_review_request(request_json)
                    except (TypeError, ValueError):
                        issues.add(
                            "error",
                            "review_request_contract_invalid",
                            source_product_id=product_id,
                            raw_ref=raw_ref,
                        )
                        request_contract_errors += 1

    invalid_ratings = 0
    invalid_dates = 0
    future_dates = 0
    for row in effective_rows:
        product_id = str(row.get("source_product_id") or "")
        rating = row.get("rating")
        if (
            isinstance(rating, bool)
            or not isinstance(rating, (int, float))
            or not 1 <= float(rating) <= 5
        ):
            invalid_ratings += 1
        helpful = row.get("helpful_count")
        if isinstance(helpful, bool) or not isinstance(helpful, int) or helpful < 0:
            issues.add(
                "error", "helpful_count_invalid", source_product_id=product_id
            )
        written_at = _datetime(row.get("written_at"))
        if written_at is None or written_at.year < 2000:
            invalid_dates += 1
        raw_ref = row.get("raw_ref")
        snapshot = raw_cache.get(raw_ref) if isinstance(raw_ref, str) else None
        if written_at is not None and snapshot is not None:
            fetched_at = _datetime(snapshot.meta.get("fetched_at"))
            if fetched_at is not None:
                fetched_date = fetched_at.astimezone(_SEOUL).date()
                if written_at.date() > fetched_date:
                    future_dates += 1

        if row.get("source") != "oliveyoung":
            issues.add("error", "review_source_invalid", source_product_id=product_id)
        if row.get("request_sort") != "DATETIME_DESC":
            issues.add("error", "review_sort_invalid", source_product_id=product_id)
        if row.get("content_origin") != "user_review" or row.get(
            "is_user_generated"
        ) is not True:
            issues.add("error", "review_origin_invalid", source_product_id=product_id)
        digest = row.get("review_content_sha256")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            issues.add("error", "review_content_hash_invalid", source_product_id=product_id)
        elif digest != _review_hash(row):
            issues.add("error", "review_content_hash_mismatch", source_product_id=product_id)

        if snapshot is None:
            if isinstance(raw_ref, str) and raw_ref not in referenced:
                issues.add(
                    "error",
                    "review_row_raw_unreferenced",
                    source_product_id=product_id,
                    raw_ref=raw_ref,
                )
                raw_lineage_errors += 1
            continue
        if snapshot.meta.get("status") != 200 or snapshot.meta.get("method") != "POST":
            issues.add(
                "error",
                "review_row_raw_not_success_post",
                source_product_id=product_id,
                raw_ref=snapshot.ref,
            )
            raw_lineage_errors += 1
        if row.get("payload_sha256") != snapshot.meta.get("payload_sha256"):
            issues.add(
                "error",
                "review_row_payload_hash_mismatch",
                source_product_id=product_id,
                raw_ref=snapshot.ref,
            )
            raw_lineage_errors += 1
        if row.get("request_page") != snapshot.meta.get("page"):
            issues.add(
                "error",
                "review_row_page_mismatch",
                source_product_id=product_id,
                raw_ref=snapshot.ref,
            )
            raw_lineage_errors += 1
        if snapshot.ref not in checkpoint.products[product_id].reviews.raw_paths:
            issues.add(
                "error",
                "review_row_raw_not_checkpointed",
                source_product_id=product_id,
                raw_ref=snapshot.ref,
            )
            raw_lineage_errors += 1

        body = _json_body(snapshot)
        response_rank = row.get("response_rank")
        if body is None or isinstance(response_rank, bool) or not isinstance(
            response_rank, int
        ):
            issues.add(
                "error",
                "review_row_response_rank_invalid",
                source_product_id=product_id,
                raw_ref=snapshot.ref,
            )
            raw_lineage_errors += 1
        else:
            parsed = parse_review_page_json(body, source_product_id=product_id)
            offset = response_rank - 1
            if offset < 0 or offset >= len(parsed.reviews):
                issues.add(
                    "error",
                    "review_row_response_rank_out_of_range",
                    source_product_id=product_id,
                    raw_ref=snapshot.ref,
                )
                raw_lineage_errors += 1
            elif not _review_fields_match(row, parsed.reviews[offset]):
                issues.add(
                    "error",
                    "review_row_raw_fields_mismatch",
                    source_product_id=product_id,
                    raw_ref=snapshot.ref,
                )
                raw_lineage_errors += 1

    if invalid_ratings:
        issues.add("error", "rating_invalid", count=invalid_ratings)
    if invalid_dates:
        issues.add("error", "written_at_invalid", count=invalid_dates)
    if future_dates:
        issues.add("error", "written_at_future", count=future_dates)

    date_order_violations = 0
    effective_by_product: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (product_id, _review_id), row in effective_reviews.items():
        effective_by_product[product_id].append(row)
    for product_id, rows in effective_by_product.items():
        ordered = sorted(
            rows,
            key=lambda row: (
                int(row.get("request_page") or 0),
                int(row.get("response_rank") or 0),
            ),
        )
        previous: datetime | None = None
        for row in ordered:
            current = _datetime(row.get("written_at"))
            if current is None:
                continue
            if previous is not None and current > previous:
                date_order_violations += 1
            previous = current
        if any(
            int(row.get("request_page") or 0) < 1
            or int(row.get("response_rank") or 0) < 1
            for row in rows
        ):
            issues.add(
                "error", "review_position_invalid", source_product_id=product_id
            )
    if date_order_violations:
        issues.add(
            "error", "review_date_order_invalid", count=date_order_violations
        )

    # Choose one active success raw for each product/page.  Row-linked raw wins;
    # an empty terminal page falls back to the latest checkpoint success raw.
    active_refs: dict[tuple[str, int], list[str]] = defaultdict(list)
    for row in effective_rows:
        ref = row.get("raw_ref")
        page = row.get("request_page")
        product_id = row.get("source_product_id")
        if isinstance(ref, str) and isinstance(page, int) and isinstance(product_id, str):
            active_refs[(product_id, page)].append(ref)
    for product_id in target_ids:
        for ref in checkpoint.products[product_id].reviews.raw_paths:
            snapshot = raw_cache.get(ref)
            if snapshot is not None and snapshot.meta.get("status") == 200:
                active_refs[(product_id, int(snapshot.meta["page"]))].append(ref)

    active_pages: dict[tuple[str, int], _RawSnapshot] = {}
    for identity, refs in active_refs.items():
        candidates = [raw_cache[ref] for ref in dict.fromkeys(refs) if raw_cache.get(ref)]
        if not candidates:
            continue
        candidates.sort(key=lambda item: str(item.meta.get("fetched_at")))
        active_pages[identity] = candidates[-1]

    for product_id in target_ids:
        pages = sorted(page for pid, page in active_pages if pid == product_id)
        if pages and pages != list(range(1, max(pages) + 1)):
            issues.add(
                "error", "review_raw_page_gap", source_product_id=product_id
            )
            cursor_lineage_errors += 1
        for page in pages:
            current = active_pages[(product_id, page)]
            params = current.meta.get("params")
            request_json = params.get("json") if isinstance(params, Mapping) else None
            if not isinstance(request_json, Mapping):
                continue
            if page == 1:
                continue
            previous = active_pages.get((product_id, page - 1))
            previous_body = _json_body(previous) if previous is not None else None
            if previous is None or previous_body is None:
                issues.add(
                    "error",
                    "cursor_previous_raw_missing",
                    source_product_id=product_id,
                    raw_ref=current.ref,
                )
                cursor_lineage_errors += 1
                continue
            try:
                continuation = continuation_from_response(previous_body)
                if continuation is None:
                    raise ValueError("continuation absent")
                expected_request = build_continuation_request(
                    product_id, page, continuation
                )
                if dict(request_json) != expected_request:
                    raise ValueError("cursor differs")
            except (TypeError, ValueError):
                issues.add(
                    "error",
                    "cursor_lineage_mismatch",
                    source_product_id=product_id,
                    raw_ref=current.ref,
                )
                cursor_lineage_errors += 1

    products: list[ProductReviewQuality] = []
    expected_total = 0
    for product_id in target_ids:
        product_stats_rows = [
            row for row in stats_rows if row.get("source_product_id") == product_id
        ]
        product_review_rows = [
            row for row in review_rows if row.get("source_product_id") == product_id
        ]
        unique_count = len(effective_by_product.get(product_id, []))
        stats = latest_stats.get(product_id)
        reported_count: int | None = None
        expected_count: int | None = None
        if stats is None:
            issues.add("error", "review_stats_missing", source_product_id=product_id)
        else:
            value = stats.get("review_count")
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                issues.add(
                    "error", "review_stats_count_invalid", source_product_id=product_id
                )
            else:
                reported_count = value
                expected_count = min(review_limit, value)
                expected_total += expected_count

            raw_ref = stats.get("raw_ref")
            snapshot = raw_cache.get(raw_ref) if isinstance(raw_ref, str) else None
            state = checkpoint.products[product_id].review_stats
            if not isinstance(raw_ref, str) or raw_ref not in state.raw_paths:
                issues.add(
                    "error", "stats_row_raw_not_checkpointed", source_product_id=product_id
                )
                raw_lineage_errors += 1
            if snapshot is None or snapshot.meta.get("status") != 200 or snapshot.meta.get(
                "method"
            ) != "GET":
                issues.add(
                    "error", "stats_row_raw_not_success_get", source_product_id=product_id
                )
                raw_lineage_errors += 1
            else:
                if stats.get("payload_sha256") != snapshot.meta.get("payload_sha256"):
                    issues.add(
                        "error", "stats_row_payload_hash_mismatch", source_product_id=product_id
                    )
                    raw_lineage_errors += 1
                raw_body = _json_body(snapshot)
                if raw_body is None:
                    issues.add(
                        "error", "stats_raw_json_invalid", source_product_id=product_id
                    )
                    raw_lineage_errors += 1
                else:
                    parsed = parse_review_stats_json(
                        raw_body, source_product_id=product_id
                    ).items[0].model_dump(mode="json")
                    comparable = ("review_count", "rating_avg", "rating_distribution")
                    if any(stats.get(key) != parsed.get(key) for key in comparable):
                        issues.add(
                            "error",
                            "stats_row_raw_fields_mismatch",
                            source_product_id=product_id,
                        )
                        raw_lineage_errors += 1

        if expected_count is not None and unique_count != expected_count:
            issues.add(
                "error", "review_count_mismatch", source_product_id=product_id
            )

        product_state = checkpoint.products[product_id]
        stats_state = product_state.review_stats
        review_state = product_state.reviews
        if stats_state.status.value != "success":
            issues.add(
                "error", "review_stats_checkpoint_not_success", source_product_id=product_id
            )
        if review_state.status.value != "success":
            issues.add(
                "error", "reviews_checkpoint_not_success", source_product_id=product_id
            )
        if stats_state.warnings or stats_state.last_error is not None:
            issues.add(
                "error", "review_stats_checkpoint_dirty", source_product_id=product_id
            )
        if review_state.warnings or review_state.last_error is not None:
            issues.add(
                "error", "reviews_checkpoint_dirty", source_product_id=product_id
            )
        if stats_state.collected != 1:
            issues.add(
                "error", "review_stats_checkpoint_count", source_product_id=product_id
            )
        if review_state.collected != unique_count:
            issues.add(
                "error", "reviews_checkpoint_count", source_product_id=product_id
            )
        if review_state.page_offset != 0:
            issues.add(
                "error", "reviews_checkpoint_page_offset", source_product_id=product_id
            )
        if expected_count is not None and expected_count < review_limit and review_state.has_next:
            issues.add(
                "error",
                "reviews_checkpoint_unfinished_cursor",
                source_product_id=product_id,
            )

        success_pages = sum(
            1 for pid, _page in active_pages if pid == product_id
        )
        products.append(
            ProductReviewQuality(
                source_product_id=product_id,
                stats_rows=len(product_stats_rows),
                review_rows=len(product_review_rows),
                unique_review_ids=unique_count,
                reported_review_count=reported_count,
                expected_review_count=expected_count,
                review_stats_status=stats_state.status.value,
                reviews_status=review_state.status.value,
                reviews_collected=review_state.collected,
                successful_review_raw_pages=success_pages,
            )
        )

    safe_samples = sorted(
        effective_rows,
        key=lambda row: (
            target_ids.index(str(row.get("source_product_id")))
            if row.get("source_product_id") in target_set
            else len(target_ids),
            int(row.get("request_page") or 0),
            int(row.get("response_rank") or 0),
        ),
    )[:3]
    samples = [
        ReviewAuditSample(
            source_product_id=str(row.get("source_product_id") or ""),
            source_review_id=str(row.get("source_review_id") or ""),
            rating=(float(row["rating"]) if isinstance(row.get("rating"), (int, float)) else None),
            written_at=(str(row["written_at"]) if row.get("written_at") is not None else None),
            request_page=(
                int(row["request_page"])
                if isinstance(row.get("request_page"), int)
                and not isinstance(row.get("request_page"), bool)
                else None
            ),
            review_content_sha256=(
                str(row["review_content_sha256"])
                if row.get("review_content_sha256") is not None
                else None
            ),
        )
        for row in safe_samples
    ]

    issue_rows = issues.rows()
    error_count = sum(issue.count for issue in issue_rows if issue.severity == "error")
    warning_count = sum(issue.count for issue in issue_rows if issue.severity == "warning")
    return ReviewQualityReport(
        passed=error_count == 0,
        target_product_count=len(target_ids),
        review_limit=review_limit,
        stats_rows=len(stats_rows),
        stats_products=len(latest_stats),
        review_rows=len(review_rows),
        effective_review_rows=len(effective_rows),
        expected_review_rows=expected_total,
        exact_storage_duplicate_rows=exact_storage_duplicates,
        review_identity_revision_rows=identity_revisions,
        cross_product_review_id_groups=cross_product_groups,
        normalized_text_duplicate_rows=normalized_text_duplicates,
        invalid_rating_rows=invalid_ratings,
        invalid_written_at_rows=invalid_dates,
        future_written_at_rows=future_dates,
        date_order_violations=date_order_violations,
        privacy_key_violations=privacy_violations,
        review_image_policy_violations=image_policy_violations,
        referenced_raw_count=len(referenced),
        raw_missing_count=raw_missing,
        raw_contract_error_count=raw_contract_errors,
        raw_lineage_error_count=raw_lineage_errors,
        request_contract_error_count=request_contract_errors,
        cursor_lineage_error_count=cursor_lineage_errors,
        required_missingness=required_missingness,
        optional_author_missingness=optional_missingness,
        products=products,
        samples=samples,
        error_count=error_count,
        warning_count=warning_count,
        issues=issue_rows,
    )


__all__ = [
    "AuditIssue",
    "MissingnessMetric",
    "ProductReviewQuality",
    "ReviewAuditPaths",
    "ReviewAuditSample",
    "ReviewQualityReport",
    "audit_oliveyoung_reviews",
    "resolve_review_audit_paths",
]
