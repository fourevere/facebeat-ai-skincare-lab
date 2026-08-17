"""Offline coverage and integrity audit for Olive Young product ingredients.

The audit reads the catalog checkpoint, immutable product raw envelopes, and
the ranking/detail/article interim JSONL files.  It never performs network I/O
and never modifies source data.  Full ingredient text is used only for local
validation; reports expose character counts and hashes, not the text itself.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import unicodedata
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
from cosmetic.crawlers.base import (
    CrawlCheckpointV2,
    IngredientScopeExclusionReason,
    StageState,
    StageStatus,
    stable_json_hash,
)
from cosmetic.parsers.oliveyoung import (
    classify_product_article_scope,
    classify_product_detail_scope,
)


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_FAILED_STATUSES = frozenset(
    {StageStatus.RETRYABLE_FAILED, StageStatus.PERMANENT_FAILED}
)
_TERMINAL_OK_STATUSES = frozenset({StageStatus.SUCCESS, StageStatus.WARNING})
_PRODUCT_FAILURE_STAGES = frozenset(
    {"product", "product_detail", "detail", "article", "product_article"}
)
_REQUIRED_FIELDS = (
    "brand",
    "name",
    "price",
    "volume",
    "skin_spec_raw",
    "ingredients_raw",
    "functional_claims_raw",
    "url",
    "image_url",
    "category_path_raw",
)
_SENSITIVE_KEYS = frozenset(
    {
        "authorization",
        "cookie",
        "cookies",
        "setcookie",
        "token",
        "accesstoken",
        "refreshtoken",
        "idtoken",
        "session",
        "sessionid",
        "apikey",
        "xapikey",
        "xauthtoken",
        "xforwardedfor",
        "xrealip",
        "trueclientip",
        "email",
        "phone",
        "telephone",
        "mobile",
        "memberid",
        "membernumber",
        "userid",
        "userkey",
        "nickname",
        "profilekey",
        "profileimageurl",
    }
)


class AuditFinding(BaseModel):
    """Aggregated, privacy-safe finding with at most three example IDs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    severity: Literal["error", "warning"]
    code: str = Field(pattern=r"^[a-z][a-z0-9_]{0,95}$")
    count: int = Field(ge=1)
    sample_product_ids: list[str] = Field(default_factory=list, max_length=3)


class FieldCoverage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    target: int = Field(ge=0)
    present: int = Field(ge=0)
    missing: int = Field(ge=0)
    missing_rate: float = Field(ge=0, le=1)


class StageDedupMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_rows: int = Field(ge=0)
    target_rows: int = Field(ge=0)
    target_unique_products: int = Field(ge=0)
    exact_duplicate_rows: int = Field(ge=0)
    natural_key_duplicate_rows: int = Field(ge=0)
    active_rows: int = Field(ge=0)
    active_products: int = Field(ge=0)
    active_revision_rows: int = Field(ge=0)
    out_of_target_rows: int = Field(ge=0)


class RawLineageMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    checkpoint_refs: int = Field(ge=0)
    unique_checkpoint_refs: int = Field(ge=0)
    duplicate_checkpoint_refs: int = Field(ge=0)
    valid_envelopes: int = Field(ge=0)
    missing_files: int = Field(ge=0)
    contract_errors: int = Field(ge=0)
    body_hash_errors: int = Field(ge=0)
    status_200: int = Field(ge=0)
    status_non_200: int = Field(ge=0)
    selected_active_rows: int = Field(ge=0)
    selected_lineage_errors: int = Field(ge=0)
    unparsed_success_raws: int = Field(ge=0)


class IngredientTextMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    present_products: int = Field(ge=0)
    missing_products: int = Field(ge=0)
    min_chars: int | None = Field(default=None, ge=0)
    median_chars: float | None = Field(default=None, ge=0)
    mean_chars: float | None = Field(default=None, ge=0)
    p95_chars: int | None = Field(default=None, ge=0)
    max_chars: int | None = Field(default=None, ge=0)
    total_chars: int = Field(ge=0)
    invalid_utf8_products: int = Field(ge=0)
    replacement_character_products: int = Field(ge=0)
    nul_products: int = Field(ge=0)
    unexpected_control_character_products: int = Field(ge=0)
    non_nfc_products: int = Field(ge=0)


class CategoryCoverage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    category_key: str
    source_category_id: str
    category_name: str
    target_products: int = Field(ge=0)
    completed_products: int = Field(ge=0)
    pending_products: int = Field(ge=0)
    failed_products: int = Field(ge=0)
    ingredients_present_products: int = Field(ge=0)


class IngredientAuditSample(BaseModel):
    """Non-sensitive example; ingredient content is intentionally omitted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    catalog_position: int = Field(ge=1)
    source_product_id: str
    brand: str
    name: str
    price_original: int | None = Field(default=None, ge=0)
    price_sale: int | None = Field(default=None, ge=0)
    category_keys: list[str]
    ingredient_char_count: int = Field(ge=1)
    ingredient_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class IngredientCoverageReport(BaseModel):
    """Machine-readable full-target ingredient coverage report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["oliveyoung-ingredient-coverage-v2"] = (
        "oliveyoung-ingredient-coverage-v2"
    )
    checkpoint_updated_at: str
    target_product_count: int = Field(ge=0)
    effective_target_product_count: int = Field(ge=0)
    discovered_product_count: int = Field(ge=0)
    excluded_sold_out_count: int = Field(ge=0)
    excluded_late_unavailable_count: int = Field(ge=0)
    excluded_non_cosmetic_count: int = Field(ge=0)
    user_approved_skipped_count: int = Field(ge=0)
    completed_product_count: int = Field(ge=0)
    pending_product_count: int = Field(ge=0)
    failed_product_count: int = Field(ge=0)
    historical_failure_events: int = Field(ge=0)
    recovered_failure_products: int = Field(ge=0)
    multi_category_product_count: int = Field(ge=0)
    collection_complete: bool
    integrity_passed: bool
    ready_for_next_stage: bool
    actionable_target_product_count: int = Field(ge=0)
    actionable_completed_product_count: int = Field(ge=0)
    actionable_pending_product_count: int = Field(ge=0)
    actionable_collection_complete: bool
    actionable_ready_for_next_stage: bool
    field_coverage: dict[str, FieldCoverage]
    detail_dedup: StageDedupMetrics
    article_dedup: StageDedupMetrics
    raw_lineage: RawLineageMetrics
    ingredients: IngredientTextMetrics
    categories: list[CategoryCoverage]
    privacy_key_violations: int = Field(ge=0)
    samples: list[IngredientAuditSample] = Field(max_length=3)
    error_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    findings: list[AuditFinding]


@dataclass(frozen=True, slots=True)
class IngredientAuditPaths:
    project_root: Path
    config: Path
    checkpoint: Path
    ranking: Path
    details: Path
    articles: Path
    failures: Path
    raw_root: Path


@dataclass(frozen=True, slots=True)
class _RawCheck:
    raw_ref: str
    valid: bool
    missing: bool
    meta: dict[str, Any] | None
    status: int | None
    body_hash_valid: bool


class _Findings:
    def __init__(self) -> None:
        self._counts: Counter[tuple[str, str]] = Counter()
        self._examples: dict[tuple[str, str], list[str]] = defaultdict(list)

    def add(
        self,
        severity: Literal["error", "warning"],
        code: str,
        *,
        product_id: str | None = None,
        count: int = 1,
    ) -> None:
        if count < 1:
            return
        key = (severity, code)
        self._counts[key] += count
        if product_id and product_id not in self._examples[key]:
            if len(self._examples[key]) < 3:
                self._examples[key].append(product_id)

    def rows(self) -> list[AuditFinding]:
        return [
            AuditFinding(
                severity=severity,
                code=code,
                count=count,
                sample_product_ids=self._examples[(severity, code)],
            )
            for (severity, code), count in sorted(self._counts.items())
        ]


def _safe_project_path(project_root: Path, value: str) -> Path:
    relative = Path(value)
    if relative.is_absolute():
        raise ValueError("configured audit path must be relative")
    resolved = (project_root / relative).resolve()
    if not resolved.is_relative_to(project_root.resolve()):
        raise ValueError("configured audit path escapes project_root")
    return resolved


def resolve_ingredient_audit_paths(
    *,
    project_root: Path = PROJECT_ROOT,
    config_path: Path | None = None,
    checkpoint_path: Path | None = None,
    ranking_path: Path | None = None,
    details_path: Path | None = None,
    articles_path: Path | None = None,
    failures_path: Path | None = None,
    raw_root: Path | None = None,
) -> IngredientAuditPaths:
    """Resolve read-only inputs without creating directories or files."""

    root = project_root.resolve()
    source = (config_path or root / "config/oliveyoung.yaml").resolve()
    overrides = (
        checkpoint_path,
        ranking_path,
        details_path,
        articles_path,
        failures_path,
    )
    storage: Mapping[str, Any] = {}
    if any(value is None for value in overrides):
        config = yaml.safe_load(source.read_text(encoding="utf-8"))
        storage = config.get("catalog_storage") if isinstance(config, Mapping) else None
        if not isinstance(storage, Mapping):
            raise ValueError("catalog_storage mapping is required")

    def choose(override: Path | None, key: str) -> Path:
        if override is not None:
            return override.resolve()
        value = storage.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"catalog_storage.{key} must be a relative path")
        return _safe_project_path(root, value)

    return IngredientAuditPaths(
        project_root=root,
        config=source,
        checkpoint=choose(checkpoint_path, "checkpoint"),
        ranking=choose(ranking_path, "interim_ranking"),
        details=choose(details_path, "interim_products"),
        articles=choose(articles_path, "interim_product_articles"),
        failures=choose(failures_path, "failures"),
        raw_root=(raw_root or root / "data/raw").resolve(),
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
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row is not an object: {path}:{line_number}")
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


def _present(*values: Any) -> Any:
    return next((value for value in values if not _missing(value)), None)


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


def _privacy_count(rows: Iterable[Mapping[str, Any]]) -> int:
    return sum(
        _normalized_key(key) in _SENSITIVE_KEYS
        for row in rows
        for key in _walk_keys(row)
    )


def _exact_duplicate_count(rows: Sequence[Mapping[str, Any]]) -> int:
    identities = [
        json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        for row in rows
    ]
    return len(identities) - len(set(identities))


def _natural_duplicate_count(rows: Sequence[Mapping[str, Any]]) -> int:
    identities = [
        (
            row.get("source_product_id"),
            row.get("raw_ref"),
            row.get("payload_sha256"),
            row.get("parser_version"),
        )
        for row in rows
    ]
    return len(identities) - len(set(identities))


def _stage_dedup_metrics(
    rows: Sequence[dict[str, Any]],
    *,
    targets: set[str],
    checkpoint: CrawlCheckpointV2,
    stage_name: Literal["detail", "article"],
) -> StageDedupMetrics:
    target_rows = [row for row in rows if row.get("source_product_id") in targets]
    active_by_product: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in target_rows:
        product_id = str(row.get("source_product_id"))
        refs = set(getattr(checkpoint.products[product_id], stage_name).raw_paths)
        if row.get("raw_ref") in refs:
            active_by_product[product_id].append(row)
    active_count = sum(len(items) for items in active_by_product.values())
    return StageDedupMetrics(
        total_rows=len(rows),
        target_rows=len(target_rows),
        target_unique_products=len(
            {str(row.get("source_product_id")) for row in target_rows}
        ),
        exact_duplicate_rows=_exact_duplicate_count(target_rows),
        natural_key_duplicate_rows=_natural_duplicate_count(target_rows),
        active_rows=active_count,
        active_products=len(active_by_product),
        active_revision_rows=active_count - len(active_by_product),
        out_of_target_rows=len(rows) - len(target_rows),
    )


def _body_digest(body: Any) -> str:
    if not isinstance(body, str):
        raise TypeError("product raw body must be text")
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _validate_raw_ref(
    raw_ref: str,
    *,
    paths: IngredientAuditPaths,
    findings: _Findings,
    product_id: str,
) -> _RawCheck:
    relative = Path(raw_ref)
    if relative.is_absolute():
        findings.add("error", "raw_ref_absolute", product_id=product_id)
        return _RawCheck(raw_ref, False, False, None, None, False)
    path = (paths.project_root / relative).resolve()
    source_root = (paths.raw_root / "oliveyoung").resolve()
    if not path.is_relative_to(source_root):
        findings.add("error", "raw_ref_outside_source_root", product_id=product_id)
        return _RawCheck(raw_ref, False, False, None, None, False)
    if not path.is_file():
        findings.add("error", "raw_ref_missing", product_id=product_id)
        return _RawCheck(raw_ref, False, True, None, None, False)

    meta: dict[str, Any] | None = None
    status: int | None = None
    try:
        envelope = _read_json_object(path)
        if set(envelope) != {"_meta", "_body"}:
            raise ValueError("raw envelope keys")
        candidate_meta = envelope.get("_meta")
        if not isinstance(candidate_meta, dict):
            raise ValueError("raw metadata type")
        if sanitize_meta(candidate_meta) != candidate_meta:
            findings.add("error", "raw_meta_privacy_key", product_id=product_id)
            raise ValueError("raw metadata contains sensitive data")
        validated = RawMeta.model_validate(candidate_meta)
        meta = candidate_meta
        status = validated.status
        relative_source = path.relative_to(source_root)
        if len(relative_source.parts) != 3 or relative_source.parts[1] != "product":
            raise ValueError("raw path contract")
        if relative_source.parts[0] != validated.fetched_at.strftime("%Y%m%d"):
            raise ValueError("raw date contract")
        actual_hash = _body_digest(envelope.get("_body"))
        declared_hash = candidate_meta.get("payload_sha256")
        if not isinstance(declared_hash, str) or not _SHA256.fullmatch(declared_hash):
            findings.add("error", "raw_payload_hash_invalid", product_id=product_id)
            return _RawCheck(raw_ref, True, False, meta, status, False)
        if declared_hash != actual_hash:
            findings.add("error", "raw_payload_hash_mismatch", product_id=product_id)
            return _RawCheck(raw_ref, True, False, meta, status, False)
        return _RawCheck(raw_ref, True, False, meta, status, True)
    except (OSError, UnicodeError, json.JSONDecodeError, ValidationError, ValueError, TypeError):
        findings.add("error", "raw_contract_invalid", product_id=product_id)
        return _RawCheck(raw_ref, False, False, meta, status, False)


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
    payload = params.get("json")
    payload = payload if isinstance(payload, Mapping) else {}
    value = payload.get("goodsNumber")
    return value if isinstance(value, str) and value else None


def _selected_lineage_valid(
    row: Mapping[str, Any] | None,
    *,
    product_id: str,
    stage_name: Literal["detail", "article"],
    stage: StageState,
    raw_checks: Mapping[str, _RawCheck],
    findings: _Findings,
) -> bool:
    if row is None:
        findings.add("error", f"{stage_name}_active_row_missing", product_id=product_id)
        return False
    raw_ref = row.get("raw_ref")
    if not isinstance(raw_ref, str) or raw_ref not in set(stage.raw_paths):
        findings.add(
            "error", f"{stage_name}_row_not_checkpointed", product_id=product_id
        )
        return False
    raw = raw_checks.get(raw_ref)
    valid = raw is not None and raw.valid and raw.body_hash_valid and raw.meta is not None
    if not valid:
        findings.add("error", f"{stage_name}_raw_invalid", product_id=product_id)
        return False
    assert raw is not None and raw.meta is not None
    expected_method = "GET" if stage_name == "detail" else "POST"
    if raw.status != 200:
        findings.add("error", f"{stage_name}_raw_status_not_200", product_id=product_id)
        valid = False
    if raw.meta.get("method") != expected_method:
        findings.add("error", f"{stage_name}_raw_method_mismatch", product_id=product_id)
        valid = False
    if _meta_product_id(raw.meta, stage_name) != product_id:
        findings.add("error", f"{stage_name}_raw_product_mismatch", product_id=product_id)
        valid = False
    if row.get("payload_sha256") != raw.meta.get("payload_sha256"):
        findings.add("error", f"{stage_name}_row_hash_mismatch", product_id=product_id)
        valid = False
    if row.get("source") != "oliveyoung":
        findings.add("error", f"{stage_name}_row_source_mismatch", product_id=product_id)
        valid = False
    if stage_name == "article" and row.get("content_origin") != "official_product_notice":
        findings.add("error", "article_content_origin_invalid", product_id=product_id)
        valid = False
    return valid


def _effective_fields(
    ranking: Mapping[str, Any] | None,
    detail: Mapping[str, Any] | None,
    article: Mapping[str, Any] | None,
) -> dict[str, Any]:
    ranking = ranking or {}
    detail = detail or {}
    article = article or {}
    price_original = _present(
        detail.get("price_original"),
        detail.get("ranking_price_original"),
        ranking.get("price_original"),
    )
    price_sale = _present(
        detail.get("price_sale"),
        detail.get("ranking_price_sale"),
        ranking.get("price_sale"),
    )
    return {
        "brand": _present(
            detail.get("brand"), detail.get("ranking_brand"), ranking.get("brand")
        ),
        "name": _present(
            detail.get("name"), detail.get("ranking_name"), ranking.get("name")
        ),
        "price": _present(price_sale, price_original),
        "price_original": price_original,
        "price_sale": price_sale,
        "volume": _present(detail.get("volume"), article.get("volume")),
        "skin_spec_raw": _present(
            detail.get("skin_spec_raw"), article.get("skin_spec_raw")
        ),
        "ingredients_raw": _present(
            detail.get("ingredients_raw"), article.get("ingredients_raw")
        ),
        "functional_claims_raw": _present(
            detail.get("functional_claims_raw"),
            article.get("functional_claims_raw"),
        ),
        "url": _present(detail.get("url"), ranking.get("url")),
        "image_url": _present(
            detail.get("image_url"),
            detail.get("ranking_image_url"),
            ranking.get("image_url"),
        ),
        "category_path_raw": detail.get("category_path_raw"),
    }


def _ingredient_encoding_codes(value: str) -> set[str]:
    codes: set[str] = set()
    try:
        if value.encode("utf-8").decode("utf-8") != value:
            codes.add("invalid_utf8")
    except UnicodeError:
        codes.add("invalid_utf8")
    if "\ufffd" in value:
        codes.add("replacement_character")
    if "\x00" in value:
        codes.add("nul")
    if any(
        unicodedata.category(character) == "Cc"
        and character not in {"\t", "\n", "\r"}
        for character in value
    ):
        codes.add("unexpected_control_character")
    if unicodedata.normalize("NFC", value) != value:
        codes.add("non_nfc")
    return codes


def _percentile_95(lengths: Sequence[int]) -> int | None:
    if not lengths:
        return None
    ordered = sorted(lengths)
    index = max(0, (95 * len(ordered) + 99) // 100 - 1)
    return ordered[index]


def _sample_indexes(count: int) -> list[int]:
    if count == 0:
        return []
    return sorted({0, count // 2, count - 1})[:3]


def audit_oliveyoung_ingredient_coverage(
    *,
    project_root: Path = PROJECT_ROOT,
    config_path: Path | None = None,
    checkpoint_path: Path | None = None,
    ranking_path: Path | None = None,
    details_path: Path | None = None,
    articles_path: Path | None = None,
    failures_path: Path | None = None,
    raw_root: Path | None = None,
) -> IngredientCoverageReport:
    """Audit all saleable checkpoint targets from saved files only."""

    paths = resolve_ingredient_audit_paths(
        project_root=project_root,
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        ranking_path=ranking_path,
        details_path=details_path,
        articles_path=articles_path,
        failures_path=failures_path,
        raw_root=raw_root,
    )
    checkpoint = CrawlCheckpointV2.model_validate(_read_json_object(paths.checkpoint))
    ranking_rows = _read_jsonl(paths.ranking)
    detail_rows = _read_jsonl(paths.details)
    article_rows = _read_jsonl(paths.articles)
    failure_rows = _read_jsonl(paths.failures)
    target_ids = list(checkpoint.product_order)
    targets = set(target_ids)
    findings = _Findings()
    derived_scope = checkpoint.ingredient_scope
    exclusions = derived_scope.exclusions if derived_scope is not None else {}
    excluded_ids = set(exclusions)
    effective_target_ids = [
        product_id for product_id in target_ids if product_id not in excluded_ids
    ]
    continuation = checkpoint.ingredient_tail_skip_continuation
    user_approved_skipped_ids = (
        {continuation.product_id} if continuation is not None else set()
    )
    actionable_target_ids = [
        product_id
        for product_id in effective_target_ids
        if product_id not in user_approved_skipped_ids
    ]
    scope_rules: Mapping[str, Any] | None = None
    if derived_scope is not None:
        try:
            source_config = yaml.safe_load(paths.config.read_text(encoding="utf-8"))
            ingredient_config = (
                source_config.get("catalog_ingredients")
                if isinstance(source_config, Mapping)
                else None
            )
            candidate_rules = (
                ingredient_config.get("scope_exclusion_rules")
                if isinstance(ingredient_config, Mapping)
                else None
            )
            if not isinstance(candidate_rules, Mapping):
                raise ValueError("scope_exclusion_rules mapping is missing")
            scope_rules = candidate_rules
            expected_policy = stable_json_hash(
                {
                    "policy_version": "oliveyoung-ingredient-scope-v1",
                    "rules": dict(candidate_rules),
                }
            )
            if derived_scope.policy_fingerprint != expected_policy:
                findings.add("error", "ingredient_scope_policy_fingerprint_mismatch")
        except (OSError, UnicodeError, yaml.YAMLError, ValueError):
            findings.add("error", "ingredient_scope_policy_config_invalid")

    detail_dedup = _stage_dedup_metrics(
        detail_rows, targets=targets, checkpoint=checkpoint, stage_name="detail"
    )
    article_dedup = _stage_dedup_metrics(
        article_rows, targets=targets, checkpoint=checkpoint, stage_name="article"
    )
    for stage_name, metrics in (("detail", detail_dedup), ("article", article_dedup)):
        if metrics.exact_duplicate_rows:
            findings.add(
                "error",
                f"{stage_name}_exact_duplicate_rows",
                count=metrics.exact_duplicate_rows,
            )
        if metrics.natural_key_duplicate_rows:
            findings.add(
                "error",
                f"{stage_name}_natural_key_duplicate_rows",
                count=metrics.natural_key_duplicate_rows,
            )
        if metrics.active_revision_rows:
            findings.add(
                "warning",
                f"{stage_name}_active_revision_rows",
                count=metrics.active_revision_rows,
            )

    privacy_violations = _privacy_count(
        [
            *[row for row in detail_rows if row.get("source_product_id") in targets],
            *[row for row in article_rows if row.get("source_product_id") in targets],
            *[row for row in failure_rows if row.get("source_product_id") in targets],
        ]
    )
    if privacy_violations:
        findings.add("error", "interim_privacy_key", count=privacy_violations)

    ranking_by_product: dict[str, list[dict[str, Any]]] = defaultdict(list)
    details_by_product: dict[str, list[dict[str, Any]]] = defaultdict(list)
    articles_by_product: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ranking_rows:
        product_id = row.get("source_product_id")
        if isinstance(product_id, str) and product_id in targets:
            ranking_by_product[product_id].append(row)
    for row in detail_rows:
        product_id = row.get("source_product_id")
        if isinstance(product_id, str) and product_id in targets:
            details_by_product[product_id].append(row)
    for row in article_rows:
        product_id = row.get("source_product_id")
        if isinstance(product_id, str) and product_id in targets:
            articles_by_product[product_id].append(row)

    checkpoint_ref_count = 0
    checkpoint_refs: list[tuple[str, str, str]] = []
    for product_id in target_ids:
        state = checkpoint.products[product_id]
        for stage_name in ("detail", "article"):
            refs = getattr(state, stage_name).raw_paths
            checkpoint_ref_count += len(refs)
            for raw_ref in refs:
                checkpoint_refs.append((product_id, stage_name, raw_ref))
    unique_refs: dict[str, tuple[str, str]] = {}
    for product_id, stage_name, raw_ref in checkpoint_refs:
        unique_refs.setdefault(raw_ref, (product_id, stage_name))
    duplicate_ref_count = checkpoint_ref_count - len(unique_refs)
    if duplicate_ref_count:
        findings.add(
            "warning", "checkpoint_duplicate_raw_refs", count=duplicate_ref_count
        )

    raw_checks: dict[str, _RawCheck] = {}
    for raw_ref, (product_id, _stage_name) in unique_refs.items():
        raw_checks[raw_ref] = _validate_raw_ref(
            raw_ref, paths=paths, findings=findings, product_id=product_id
        )
    raw_privacy_findings = sum(
        finding.count
        for finding in findings.rows()
        if finding.code == "raw_meta_privacy_key"
    )
    privacy_violations += raw_privacy_findings

    if continuation is not None:
        raw = raw_checks.get(continuation.final_failure_raw_ref)
        meta = raw.meta if raw is not None else None
        response_headers = meta.get("response_headers") if isinstance(meta, Mapping) else None
        cf_mitigated = ""
        if isinstance(response_headers, Mapping):
            cf_mitigated = next(
                (
                    str(value)
                    for key, value in response_headers.items()
                    if str(key).casefold() == "cf-mitigated"
                ),
                "",
            )
        if (
            raw is None
            or not raw.valid
            or not raw.body_hash_valid
            or raw.status != 403
            or not isinstance(meta, Mapping)
            or meta.get("method") != "POST"
            or meta.get("payload_sha256")
            != continuation.final_failure_payload_sha256
            or meta.get("request_fingerprint")
            != continuation.final_failure_request_fingerprint
            or _meta_product_id(meta, "article") != continuation.product_id
            or cf_mitigated.casefold() != "challenge"
        ):
            findings.add(
                "error",
                "user_approved_skip_evidence_raw_invalid",
                product_id=continuation.product_id,
            )

    for product_id, exclusion in exclusions.items():
        product = checkpoint.products[product_id]
        stage = (
            product.detail if exclusion.evidence_stage == "detail" else product.article
        )
        if exclusion.raw_ref not in set(stage.raw_paths):
            findings.add(
                "error",
                "ingredient_scope_evidence_not_checkpointed",
                product_id=product_id,
            )
            continue
        raw = raw_checks.get(exclusion.raw_ref)
        if (
            raw is None
            or not raw.valid
            or not raw.body_hash_valid
            or raw.status != 200
            or raw.meta is None
            or raw.meta.get("method")
            != ("GET" if exclusion.evidence_stage == "detail" else "POST")
            or raw.meta.get("payload_sha256") != exclusion.payload_sha256
            or _meta_product_id(raw.meta, exclusion.evidence_stage) != product_id
        ):
            findings.add(
                "error", "ingredient_scope_evidence_raw_invalid", product_id=product_id
            )
            continue
        if scope_rules is None:
            continue
        evidence_path = (paths.project_root / Path(exclusion.raw_ref)).resolve()
        try:
            evidence_body = _read_json_object(evidence_path)["_body"]
            if not isinstance(evidence_body, str):
                raise ValueError("scope evidence body is not text")
            if exclusion.evidence_stage == "detail":
                observed_code = classify_product_detail_scope(
                    evidence_body,
                    rules=scope_rules,
                )
                observed_legal = None
                observed_material = None
            else:
                parsed_body = json.loads(evidence_body)
                if not isinstance(parsed_body, Mapping):
                    raise ValueError("article scope evidence body is not an object")
                observed_code, observed_legal, observed_material = (
                    classify_product_article_scope(
                        parsed_body,
                        rules=scope_rules,
                    )
                )
            if (
                observed_code != exclusion.evidence_code
                or observed_legal != exclusion.legal_class_raw
                or observed_material != exclusion.material_composition_raw
            ):
                findings.add(
                    "error",
                    "ingredient_scope_evidence_semantics_mismatch",
                    product_id=product_id,
                )
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError, ValueError):
            findings.add(
                "error",
                "ingredient_scope_evidence_semantics_invalid",
                product_id=product_id,
            )

    selected_refs: set[str] = set()
    selected_row_count = 0
    selected_lineage_errors = 0
    unparsed_success_raws = 0
    effective_by_product: dict[str, dict[str, Any]] = {}
    classification: dict[str, str] = {}
    ingredient_encoding_by_product: dict[str, set[str]] = {}

    for product_id in target_ids:
        product = checkpoint.products[product_id]
        rankings = ranking_by_product.get(product_id, [])
        ranking = next(
            (row for row in rankings if row.get("is_sold_out") is not True),
            rankings[-1] if rankings else None,
        )
        detail_matches = [
            row
            for row in details_by_product.get(product_id, [])
            if row.get("raw_ref") in set(product.detail.raw_paths)
        ]
        article_matches = [
            row
            for row in articles_by_product.get(product_id, [])
            if row.get("raw_ref") in set(product.article.raw_paths)
        ]
        detail = detail_matches[-1] if detail_matches else None
        article = article_matches[-1] if article_matches else None
        for row in (detail, article):
            if row is not None and isinstance(row.get("raw_ref"), str):
                selected_refs.add(str(row["raw_ref"]))
                selected_row_count += 1

        available_memberships = [
            membership
            for membership in product.memberships
            if not membership.is_temporarily_sold_out
        ]
        if not available_memberships:
            findings.add(
                "error", "target_available_membership_missing", product_id=product_id
            )
        if ranking is None or ranking.get("is_sold_out") is True:
            findings.add(
                "error", "target_available_ranking_row_missing", product_id=product_id
            )
        scope_ok = bool(available_memberships) and ranking is not None and (
            ranking.get("is_sold_out") is not True
        )

        if product_id in exclusions:
            exclusion = exclusions[product_id]
            merged = _effective_fields(ranking, detail, article)
            effective_by_product[product_id] = merged
            ingredient_encoding_by_product[product_id] = set()
            if exclusion.reason in {
                IngredientScopeExclusionReason.LEGAL_NON_COSMETIC_MEDICAL_DEVICE,
                IngredientScopeExclusionReason.LEGAL_NON_COSMETIC_QUASI_DRUG,
            } and any(
                isinstance(row, Mapping)
                and isinstance(row.get("ingredients_raw"), str)
                and bool(str(row.get("ingredients_raw")).strip())
                for row in (detail, article)
            ):
                findings.add(
                    "error",
                    "excluded_non_cosmetic_cosmetic_ingredients_present",
                    product_id=product_id,
                )
            classification[product_id] = (
                "excluded_late_unavailable"
                if exclusion.reason is IngredientScopeExclusionReason.LATE_UNAVAILABLE
                else "excluded_non_cosmetic"
            )
            continue

        statuses_failed = (
            product.detail.status in _FAILED_STATUSES
            or product.article.status in _FAILED_STATUSES
            or product.detail.last_error is not None
            or product.article.last_error is not None
        )
        stages_ready = (
            product.detail.status in _TERMINAL_OK_STATUSES
            and product.article.status in _TERMINAL_OK_STATUSES
        )
        stage_contract_ok = True
        for stage_name, stage in (
            ("detail", product.detail),
            ("article", product.article),
        ):
            if stage.status in _TERMINAL_OK_STATUSES:
                if stage.collected != 1 or not stage.raw_paths:
                    findings.add(
                        "error",
                        f"{stage_name}_checkpoint_terminal_incomplete",
                        product_id=product_id,
                    )
                    stage_contract_ok = False
                if stage.status is StageStatus.WARNING:
                    findings.add(
                        "warning", f"{stage_name}_checkpoint_warning", product_id=product_id
                    )

        detail_lineage_ok = True
        article_lineage_ok = True
        if stages_ready:
            detail_lineage_ok = _selected_lineage_valid(
                detail,
                product_id=product_id,
                stage_name="detail",
                stage=product.detail,
                raw_checks=raw_checks,
                findings=findings,
            )
            article_lineage_ok = _selected_lineage_valid(
                article,
                product_id=product_id,
                stage_name="article",
                stage=product.article,
                raw_checks=raw_checks,
                findings=findings,
            )
            selected_lineage_errors += int(not detail_lineage_ok) + int(
                not article_lineage_ok
            )

        merged = _effective_fields(ranking, detail, article)
        effective_by_product[product_id] = merged
        missing_fields = [field for field in _REQUIRED_FIELDS if _missing(merged[field])]
        quality_ok = True
        if stages_ready:
            for field in missing_fields:
                findings.add(
                    "error", f"required_field_missing_{field}", product_id=product_id
                )
                quality_ok = False

        ingredients = merged.get("ingredients_raw")
        encoding_codes: set[str] = set()
        if isinstance(ingredients, str) and ingredients.strip():
            encoding_codes = _ingredient_encoding_codes(ingredients)
            for code in encoding_codes:
                severity: Literal["error", "warning"] = (
                    "warning" if code == "non_nfc" else "error"
                )
                findings.add(
                    severity,
                    f"ingredients_{code}",
                    product_id=product_id,
                )
            if encoding_codes - {"non_nfc"}:
                quality_ok = False
        ingredient_encoding_by_product[product_id] = encoding_codes

        if statuses_failed:
            classification[product_id] = "failed"
        elif not scope_ok:
            classification[product_id] = "failed"
        elif not stages_ready:
            classification[product_id] = "pending"
        elif not (
            stage_contract_ok and detail_lineage_ok and article_lineage_ok and quality_ok
        ):
            classification[product_id] = "failed"
        else:
            classification[product_id] = "completed"

    for raw_ref, raw in raw_checks.items():
        if raw.status == 200 and raw_ref not in selected_refs:
            unparsed_success_raws += 1
    if unparsed_success_raws:
        findings.add(
            "warning", "success_raw_without_selected_row", count=unparsed_success_raws
        )

    field_coverage: dict[str, FieldCoverage] = {}
    for field in _REQUIRED_FIELDS:
        present = sum(
            not _missing(effective_by_product[product_id][field])
            for product_id in effective_target_ids
        )
        missing = len(effective_target_ids) - present
        field_coverage[field] = FieldCoverage(
            target=len(effective_target_ids),
            present=present,
            missing=missing,
            missing_rate=(
                round(missing / len(effective_target_ids), 6)
                if effective_target_ids
                else 0.0
            ),
        )

    ingredient_lengths = [
        len(str(effective_by_product[product_id]["ingredients_raw"]))
        for product_id in effective_target_ids
        if not _missing(effective_by_product[product_id]["ingredients_raw"])
    ]
    ingredient_metrics = IngredientTextMetrics(
        present_products=len(ingredient_lengths),
        missing_products=len(effective_target_ids) - len(ingredient_lengths),
        min_chars=min(ingredient_lengths) if ingredient_lengths else None,
        median_chars=(
            round(float(statistics.median(ingredient_lengths)), 2)
            if ingredient_lengths
            else None
        ),
        mean_chars=(
            round(float(statistics.fmean(ingredient_lengths)), 2)
            if ingredient_lengths
            else None
        ),
        p95_chars=_percentile_95(ingredient_lengths),
        max_chars=max(ingredient_lengths) if ingredient_lengths else None,
        total_chars=sum(ingredient_lengths),
        invalid_utf8_products=sum(
            "invalid_utf8" in codes for codes in ingredient_encoding_by_product.values()
        ),
        replacement_character_products=sum(
            "replacement_character" in codes
            for codes in ingredient_encoding_by_product.values()
        ),
        nul_products=sum(
            "nul" in codes for codes in ingredient_encoding_by_product.values()
        ),
        unexpected_control_character_products=sum(
            "unexpected_control_character" in codes
            for codes in ingredient_encoding_by_product.values()
        ),
        non_nfc_products=sum(
            "non_nfc" in codes for codes in ingredient_encoding_by_product.values()
        ),
    )

    categories: list[CategoryCoverage] = []
    for scope_category in checkpoint.job_scope.categories:
        category_ids = [
            product_id
            for product_id in effective_target_ids
            if any(
                membership.category_key == scope_category.key
                and not membership.is_temporarily_sold_out
                for membership in checkpoint.products[product_id].memberships
            )
        ]
        categories.append(
            CategoryCoverage(
                category_key=scope_category.key,
                source_category_id=scope_category.source_category_id,
                category_name=scope_category.name,
                target_products=len(category_ids),
                completed_products=sum(
                    classification[product_id] == "completed" for product_id in category_ids
                ),
                pending_products=sum(
                    classification[product_id] == "pending" for product_id in category_ids
                ),
                failed_products=sum(
                    classification[product_id] == "failed" for product_id in category_ids
                ),
                ingredients_present_products=sum(
                    not _missing(effective_by_product[product_id]["ingredients_raw"])
                    for product_id in category_ids
                ),
            )
        )

    completed_ids = [
        product_id
        for product_id in target_ids
        if classification[product_id] == "completed"
    ]
    position_by_id = {product_id: index for index, product_id in enumerate(target_ids, 1)}
    samples: list[IngredientAuditSample] = []
    for sample_index in _sample_indexes(len(completed_ids)):
        product_id = completed_ids[sample_index]
        merged = effective_by_product[product_id]
        ingredients = str(merged["ingredients_raw"])
        samples.append(
            IngredientAuditSample(
                catalog_position=position_by_id[product_id],
                source_product_id=product_id,
                brand=str(merged["brand"]),
                name=str(merged["name"]),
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
                category_keys=sorted(
                    {
                        membership.category_key
                        for membership in checkpoint.products[product_id].memberships
                        if not membership.is_temporarily_sold_out
                    }
                ),
                ingredient_char_count=len(ingredients),
                ingredient_sha256=hashlib.sha256(ingredients.encode("utf-8")).hexdigest(),
            )
        )

    historical_target_failures = [
        row
        for row in failure_rows
        if row.get("source_product_id") in targets
        and str(row.get("stage") or "").casefold() in _PRODUCT_FAILURE_STAGES
    ]
    historical_failed_products = {
        str(row["source_product_id"])
        for row in historical_target_failures
        if isinstance(row.get("source_product_id"), str)
    }
    recovered_failures = sum(
        classification.get(product_id) == "completed"
        for product_id in historical_failed_products
    )
    completed_count = sum(value == "completed" for value in classification.values())
    pending_count = sum(value == "pending" for value in classification.values())
    failed_count = sum(value == "failed" for value in classification.values())
    late_unavailable_count = sum(
        value == "excluded_late_unavailable" for value in classification.values()
    )
    non_cosmetic_count = sum(
        value == "excluded_non_cosmetic" for value in classification.values()
    )
    multi_category_count = sum(
        len(
            {
                membership.category_key
                for membership in checkpoint.products[product_id].memberships
                if not membership.is_temporarily_sold_out
            }
        )
        > 1
        for product_id in target_ids
    )

    finding_rows = findings.rows()
    error_count = sum(item.count for item in finding_rows if item.severity == "error")
    warning_count = sum(
        item.count for item in finding_rows if item.severity == "warning"
    )
    raw_valid = sum(raw.valid for raw in raw_checks.values())
    raw_missing = sum(raw.missing for raw in raw_checks.values())
    raw_contract_errors = sum(
        not raw.valid and not raw.missing for raw in raw_checks.values()
    )
    raw_hash_errors = sum(raw.valid and not raw.body_hash_valid for raw in raw_checks.values())
    sold_out_excluded = sum(
        bool(state.memberships)
        and all(membership.is_temporarily_sold_out for membership in state.memberships)
        for product_id, state in checkpoint.products.items()
        if product_id not in targets
    )
    unselected_available = sum(
        any(not membership.is_temporarily_sold_out for membership in state.memberships)
        for product_id, state in checkpoint.products.items()
        if product_id not in targets
    )
    if unselected_available:
        findings.add(
            "error", "available_product_missing_from_target", count=unselected_available
        )
        finding_rows = findings.rows()
        error_count = sum(
            item.count for item in finding_rows if item.severity == "error"
        )
        warning_count = sum(
            item.count for item in finding_rows if item.severity == "warning"
        )
    collection_complete = (
        completed_count == len(effective_target_ids)
        and pending_count == 0
        and failed_count == 0
        and late_unavailable_count + non_cosmetic_count == len(excluded_ids)
    )
    integrity_passed = error_count == 0
    actionable_completed_count = sum(
        classification.get(product_id) == "completed"
        for product_id in actionable_target_ids
    )
    actionable_pending_count = (
        len(actionable_target_ids) - actionable_completed_count
    )
    actionable_collection_complete = bool(
        continuation is not None
        and continuation.phase == "tail_succeeded"
        and actionable_pending_count == 0
    )

    return IngredientCoverageReport(
        checkpoint_updated_at=checkpoint.updated_at.isoformat(),
        target_product_count=len(target_ids),
        effective_target_product_count=len(effective_target_ids),
        discovered_product_count=len(checkpoint.products),
        excluded_sold_out_count=sold_out_excluded,
        excluded_late_unavailable_count=late_unavailable_count,
        excluded_non_cosmetic_count=non_cosmetic_count,
        user_approved_skipped_count=len(user_approved_skipped_ids),
        completed_product_count=completed_count,
        pending_product_count=pending_count,
        failed_product_count=failed_count,
        historical_failure_events=len(historical_target_failures),
        recovered_failure_products=recovered_failures,
        multi_category_product_count=multi_category_count,
        collection_complete=collection_complete,
        integrity_passed=integrity_passed,
        ready_for_next_stage=collection_complete and integrity_passed,
        actionable_target_product_count=len(actionable_target_ids),
        actionable_completed_product_count=actionable_completed_count,
        actionable_pending_product_count=actionable_pending_count,
        actionable_collection_complete=actionable_collection_complete,
        actionable_ready_for_next_stage=(
            actionable_collection_complete and integrity_passed
        ),
        field_coverage=field_coverage,
        detail_dedup=detail_dedup,
        article_dedup=article_dedup,
        raw_lineage=RawLineageMetrics(
            checkpoint_refs=checkpoint_ref_count,
            unique_checkpoint_refs=len(unique_refs),
            duplicate_checkpoint_refs=duplicate_ref_count,
            valid_envelopes=raw_valid,
            missing_files=raw_missing,
            contract_errors=raw_contract_errors,
            body_hash_errors=raw_hash_errors,
            status_200=sum(raw.status == 200 for raw in raw_checks.values()),
            status_non_200=sum(
                raw.status is not None and raw.status != 200 for raw in raw_checks.values()
            ),
            selected_active_rows=selected_row_count,
            selected_lineage_errors=selected_lineage_errors,
            unparsed_success_raws=unparsed_success_raws,
        ),
        ingredients=ingredient_metrics,
        categories=categories,
        privacy_key_violations=privacy_violations,
        samples=samples,
        error_count=error_count,
        warning_count=warning_count,
        findings=finding_rows,
    )


__all__ = [
    "AuditFinding",
    "CategoryCoverage",
    "FieldCoverage",
    "IngredientAuditPaths",
    "IngredientAuditSample",
    "IngredientCoverageReport",
    "IngredientTextMetrics",
    "RawLineageMetrics",
    "StageDedupMetrics",
    "audit_oliveyoung_ingredient_coverage",
    "resolve_ingredient_audit_paths",
]
