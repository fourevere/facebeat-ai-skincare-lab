"""Resumable Olive Young skincare TOP100 collection pipeline."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlencode, urljoin

import yaml
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cosmetic.common.http import HttpStatusError, PoliteHttpClient
from cosmetic.common.io import (
    AppendSummary,
    append_jsonl_idempotent,
    atomic_write_json,
    load_jsonl_keys,
    read_json,
)
from cosmetic.common.paths import CONFIG_FILE, OLIVEYOUNG_CONFIG_FILE, PROJECT_ROOT, RAW_DATA_DIR
from cosmetic.common.raw_store import RawKind, find_raw_path
from cosmetic.crawlers.base import (
    CrawlCheckpoint,
    CrawlSummary,
    ProductCrawlState,
    StageState,
    StageStatus,
    archive_response,
    response_payload_hash,
    stable_json_hash,
)
from cosmetic.crawlers.oliveyoung.assets import archive_representative_image
from cosmetic.crawlers.oliveyoung.review_contract import (
    build_review_request,
    continuation_from_response,
    validate_review_request,
)
from cosmetic.parsers.oliveyoung import (
    OliveYoungRankingItem,
    ParseWarning,
    extract_product_article_request,
    parse_product_article_json,
    parse_product_html,
    parse_ranking_html,
    parse_review_page_json,
    parse_review_stats_json,
)

PARSER_VERSION = "oliveyoung-0.2.2"
ARTICLE_STAGE_VERSION = "article-v2-charset-verified"
_COMPATIBLE_ARTICLE_PARSERS = {
    "oliveyoung-0.2.0",
    "oliveyoung-0.2.1",
    PARSER_VERSION,
}
_TERMINAL_STAGE_STATUSES = {
    StageStatus.SUCCESS,
    StageStatus.WARNING,
    StageStatus.PERMANENT_FAILED,
}


@dataclass(frozen=True, slots=True)
class SavedRawResponse:
    """A previously committed 2xx raw response eligible for offline parsing."""

    body: str
    path: Path
    payload_sha256: str
    page: int
    url: str
    request_json: dict[str, Any] | None = None
    request_fingerprint: str | None = None


class CrawlHttpClient(Protocol):
    """Narrow transport protocol shared by the real client and offline fakes."""

    request_count: int

    def request(self, method: str, url: str, **kwargs: Any) -> Any: ...

    def bootstrap_browser_session(self, warm_url: str) -> int: ...

    def close(self) -> None: ...


class CategoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    category_l1: str


class CatalogCategoryConfig(CategoryConfig):
    """One user-approved skincare leaf category."""

    category_l2: str


class ScopeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    categories: dict[str, CategoryConfig]
    default_category: str
    max_products: int = Field(ge=1)
    default_review_limit_per_product: int = Field(ge=0)
    max_review_pages_per_product: int = Field(ge=1)


class CatalogSampleSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: str = Field(pattern=r"^[0-9]{8}$")
    displayed_total: int = Field(ge=0)
    page_total: int = Field(ge=0)
    category_totals: dict[str, int]


class CatalogScopeConfig(BaseModel):
    """Validated full-catalog contract approved by the user."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    contract_version: str
    product_scope: str
    availability_policy: str
    image_policy: str
    categories: dict[str, CatalogCategoryConfig]
    rows_per_page: int = Field(ge=1)
    sort_code: str
    reviews_per_product: int = Field(ge=0)
    review_sort_type: str
    review_type: str
    review_page_size: int = Field(ge=1)
    max_review_pages_per_product: int = Field(ge=1)
    default_product_batch_limit: int = Field(ge=1)
    max_products: int = Field(ge=1)
    sample_snapshot: CatalogSampleSnapshot


class CatalogExpansionConfig(BaseModel):
    """Runtime safety bounds for one explicitly approved cumulative expansion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    previous_limit: int = Field(ge=1)
    target_limit: int = Field(ge=2)
    max_consecutive_product_failures: int = Field(ge=1)
    max_verified_product_403_reopens: int = Field(ge=1)

    @model_validator(mode="after")
    def require_strictly_larger_target(self) -> CatalogExpansionConfig:
        if self.target_limit <= self.previous_limit:
            raise ValueError("target_limit must be greater than previous_limit")
        return self


class CatalogIngredientScopeRules(BaseModel):
    """Exact source labels used only to derive the ingredient target."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    product_not_found_titles: tuple[str, ...] = Field(min_length=1)
    sale_end_description_markers: tuple[str, ...] = Field(min_length=1)
    medical_device_group_titles: tuple[str, ...] = Field(min_length=1)
    certification_labels: tuple[str, ...] = Field(min_length=1)
    quasi_drug_value_markers: tuple[str, ...] = Field(min_length=1)
    material_composition_prefixes: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def require_nonempty_unique_labels(self) -> CatalogIngredientScopeRules:
        for field_name in self.__class__.model_fields:
            values = getattr(self, field_name)
            normalized = [" ".join(value.split()).casefold() for value in values]
            if any(not value for value in normalized) or len(normalized) != len(
                set(normalized)
            ):
                raise ValueError(
                    f"catalog ingredient scope rule {field_name} must be nonempty and unique"
                )
        return self


class CatalogH016DetailRetryConfig(BaseModel):
    """Runtime-only bounds for the next supervised ingredient detail 403."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    previous_target_limit: int = Field(ge=1)
    target_limit: int = Field(ge=2)
    max_verified_product_403_reopens: int = Field(default=1, ge=1, le=1)

    @model_validator(mode="after")
    def require_larger_target(self) -> CatalogH016DetailRetryConfig:
        if self.target_limit <= self.previous_target_limit:
            raise ValueError("H-016 target must exceed its previous target")
        return self


class CatalogH017ArticleRetryConfig(BaseModel):
    """Runtime-only bounds for the final supervised ingredient article 403."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    previous_target_limit: int = Field(ge=1)
    target_limit: int = Field(ge=2)
    max_verified_article_403_reopens: int = Field(default=1, ge=1, le=1)

    @model_validator(mode="after")
    def require_larger_target(self) -> CatalogH017ArticleRetryConfig:
        if self.target_limit <= self.previous_target_limit:
            raise ValueError("H-017 target must exceed its previous target")
        return self


class CatalogH018ArticleProbeConfig(BaseModel):
    """Cooldown and request bounds for the browserless final article probe."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    previous_target_limit: int = Field(ge=1)
    target_limit: int = Field(ge=2)
    minimum_cooldown_seconds: int = Field(default=3600, ge=3600)
    max_physical_requests: int = Field(default=1, ge=1, le=1)

    @model_validator(mode="after")
    def require_larger_target(self) -> CatalogH018ArticleProbeConfig:
        if self.target_limit <= self.previous_target_limit:
            raise ValueError("H-018 target must exceed its previous target")
        return self


class CatalogH019SkipTailConfig(BaseModel):
    """Bounds for the user-approved skip of one failed article and final tail."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    previous_target_limit: int = Field(ge=1)
    intermediate_target_limit: int = Field(ge=2)
    target_limit: int = Field(ge=2)
    max_products_per_chunk: int = Field(default=100, ge=1, le=100)
    expected_tail_product_count: int = Field(ge=1)

    @model_validator(mode="after")
    def require_exact_tail(self) -> CatalogH019SkipTailConfig:
        if not (
            self.previous_target_limit
            < self.intermediate_target_limit
            < self.target_limit
        ):
            raise ValueError("H-019 target bounds must define two ordered chunks")
        if self.expected_tail_product_count != (
            self.target_limit - self.previous_target_limit
        ):
            raise ValueError("H-019 expected tail count is inconsistent")
        if (
            self.intermediate_target_limit - self.previous_target_limit
            != self.max_products_per_chunk
            or not 0
            < self.target_limit - self.intermediate_target_limit
            <= self.max_products_per_chunk
        ):
            raise ValueError("H-019 must split the tail into exact bounded chunks")
        return self


class CatalogIngredientsConfig(BaseModel):
    """Runtime-only bounds for approved detail/article-only catalog batches."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    completed_prefix: int = Field(ge=1)
    target_limit: int = Field(ge=2)
    max_products_per_run: int = Field(ge=1, le=100)
    max_consecutive_product_failures: int = Field(default=2, ge=1)
    max_verified_product_403_reopens: int = Field(default=1, ge=1, le=1)
    max_verified_article_403_reopens: int = Field(default=1, ge=1, le=1)
    h016_detail_retry: CatalogH016DetailRetryConfig
    h017_article_retry: CatalogH017ArticleRetryConfig
    h018_article_probe: CatalogH018ArticleProbeConfig
    # Nullable solely for old offline fixtures/checkpoints. Live H-019 refuses
    # to start unless the explicit two-chunk contract is configured.
    h019_skip_tail: CatalogH019SkipTailConfig | None = None
    scope_exclusion_rules: CatalogIngredientScopeRules

    @model_validator(mode="after")
    def require_larger_target(self) -> CatalogIngredientsConfig:
        if self.target_limit <= self.completed_prefix:
            raise ValueError("catalog ingredients target must exceed completed prefix")
        h016 = self.h016_detail_retry
        if h016.target_limit > self.target_limit:
            raise ValueError("H-016 target exceeds the catalog ingredients target")
        if h016.target_limit - h016.previous_target_limit > 100:
            raise ValueError("H-016 batch cannot exceed 100 products")
        h017 = self.h017_article_retry
        if h017.target_limit != self.target_limit:
            raise ValueError("H-017 target must equal the catalog ingredients target")
        if h017.previous_target_limit >= h017.target_limit:
            raise ValueError("H-017 previous target must precede its target")
        h018 = self.h018_article_probe
        if (
            h018.previous_target_limit != h017.previous_target_limit
            or h018.target_limit != h017.target_limit
        ):
            raise ValueError("H-018 bounds must exactly match its source H-017")
        if h018.target_limit != self.target_limit:
            raise ValueError("H-018 target must equal the catalog ingredients target")
        h019 = self.h019_skip_tail
        if h019 is not None:
            if (
                h019.previous_target_limit != h018.previous_target_limit
                or h019.target_limit != h018.target_limit
            ):
                raise ValueError("H-019 bounds must exactly match its source H-018")
            if h019.max_products_per_chunk != self.max_products_per_run:
                raise ValueError("H-019 chunk size must match the ingredient run bound")
        return self


class StorageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_source: str
    image_dir: str
    interim_ranking: str
    interim_products: str
    interim_product_articles: str
    interim_review_stats: str
    interim_reviews: str
    image_manifest: str
    warnings: str
    checkpoint: str
    failures: str


class OliveYoungConfig(BaseModel):
    """Validated top-level source configuration; flexible endpoint internals stay in YAML."""

    model_config = ConfigDict(extra="forbid")

    version: int
    scope: ScopeConfig
    catalog_scope: CatalogScopeConfig
    catalog_expansion: CatalogExpansionConfig
    catalog_ingredients: CatalogIngredientsConfig
    endpoints: dict[str, Any]
    http: dict[str, Any]
    browser_fallback: dict[str, Any]
    review: dict[str, Any]
    selectors: dict[str, Any]
    validation: dict[str, Any]
    storage: StorageConfig
    catalog_storage: StorageConfig


def load_oliveyoung_config(path: Path = OLIVEYOUNG_CONFIG_FILE) -> OliveYoungConfig:
    """Load and validate the source YAML without making a request."""

    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    return OliveYoungConfig.model_validate(value)


def _project_path(relative: str, *, project_root: Path = PROJECT_ROOT) -> Path:
    path = Path(relative)
    if path.is_absolute():
        raise ValueError(f"configured project path must be relative: {relative}")
    resolved_root = project_root.resolve()
    resolved = (resolved_root / path).resolve()
    if not resolved.is_relative_to(resolved_root):
        raise ValueError(f"configured path escapes project root: {relative}")
    return resolved


def _json_object(text: str, *, context: str) -> Mapping[str, Any]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{context} response is not JSON: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} response must be a JSON object")
    return value


def _relative(path: Path, *, project_root: Path = PROJECT_ROOT) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


class OliveYoungCrawler:
    """Collect ranking, product detail, review metadata/text, and representative images."""

    def __init__(
        self,
        *,
        category: str = "skincare",
        limit: int = 10,
        review_limit: int = 20,
        download_images: bool = True,
        allow_network: bool = False,
        allow_browser_fallback: bool = False,
        config_path: Path = OLIVEYOUNG_CONFIG_FILE,
        policy_config_path: Path = CONFIG_FILE,
        project_root: Path = PROJECT_ROOT,
        raw_root: Path = RAW_DATA_DIR,
        _test_client: CrawlHttpClient | None = None,
    ) -> None:
        self.config_path = config_path
        self.config = load_oliveyoung_config(config_path)
        if (
            category != "skincare"
            or self.config.scope.default_category != "skincare"
            or set(self.config.scope.categories) != {"skincare"}
        ):
            raise ValueError("this collector is locked to the skincare scope")
        if limit < 1 or limit > self.config.scope.max_products:
            raise ValueError(f"limit must be between 1 and {self.config.scope.max_products}")
        if review_limit < 0:
            raise ValueError("review_limit must be zero or greater")
        if allow_browser_fallback and not allow_network:
            raise ValueError("browser fallback requires --allow-network")
        if allow_network:
            policy = yaml.safe_load(policy_config_path.read_text(encoding="utf-8"))
            crawling_enabled = bool(
                isinstance(policy, Mapping)
                and isinstance(policy.get("crawling"), Mapping)
                and policy["crawling"].get("enabled") is True
            )
            crawling = policy.get("crawling") if isinstance(policy, Mapping) else None
            compliance = crawling.get("compliance") if isinstance(crawling, Mapping) else None
            authorization_confirmed = bool(
                isinstance(compliance, Mapping)
                and compliance.get("authorization_confirmed") is True
            )
            sources = policy.get("sources") if isinstance(policy, Mapping) else None
            source_enabled = bool(
                isinstance(sources, Mapping)
                and isinstance(sources.get("oliveyoung"), Mapping)
                and sources["oliveyoung"].get("enabled") is True
            )
            if not crawling_enabled or not source_enabled or not authorization_confirmed:
                raise PermissionError(
                    "live Olive Young collection is disabled by config/config.yaml; "
                    "complete docs/07_todo_for_human.md H-002 before enabling it"
                )
        self.category_key = category
        self.category = self.config.scope.categories[category]
        self.limit = limit
        self.review_limit = review_limit
        self.download_images = download_images
        self.allow_browser_fallback = allow_browser_fallback
        http_config = dict(self.config.http)
        browser_config = dict(self.config.browser_fallback)
        browser_config["enabled"] = bool(browser_config.get("enabled", False)) and bool(
            allow_browser_fallback
        )
        http_config["browser_fallback"] = browser_config
        if _test_client is not None:
            if allow_network or allow_browser_fallback:
                raise ValueError("offline test client cannot be combined with live opt-ins")
            if getattr(_test_client, "is_offline_test_double", False) is not True:
                raise ValueError("_test_client must declare is_offline_test_double=True")
            self.client: CrawlHttpClient = _test_client
        else:
            self.client = PoliteHttpClient(http_config, allow_network=allow_network)
        self.project_root = project_root.resolve()
        self.raw_root = raw_root.resolve()
        self.storage = self.config.storage
        self.paths = {
            field: _project_path(getattr(self.storage, field), project_root=self.project_root)
            for field in (
                "image_dir",
                "interim_ranking",
                "interim_products",
                "interim_product_articles",
                "interim_review_stats",
                "interim_reviews",
                "image_manifest",
                "warnings",
                "checkpoint",
                "failures",
            )
        }
        self.config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
        self.checkpoint = self._load_checkpoint()
        self.summary = CrawlSummary(category=category)

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> OliveYoungCrawler:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _load_checkpoint(self) -> CrawlCheckpoint:
        value = read_json(self.paths["checkpoint"], None)
        if value is None:
            return CrawlCheckpoint(category=self.category_key, config_sha256=self.config_sha256)
        checkpoint = CrawlCheckpoint.model_validate(value)
        if checkpoint.category != self.category_key:
            raise ValueError(
                "checkpoint category differs from this run; finish it or move the checkpoint "
                "before changing category"
            )
        if checkpoint.config_sha256 != self.config_sha256:
            logger.warning("설정 파일이 변경됨: 기존 체크포인트를 보존하면서 새 설정으로 계속합니다")
            checkpoint.config_sha256 = self.config_sha256
        return checkpoint

    def _save_checkpoint(self) -> None:
        self.checkpoint.updated_at = datetime.now(timezone.utc)
        atomic_write_json(
            self.paths["checkpoint"], self.checkpoint.model_dump(mode="json")
        )

    def _append_jsonl(
        self,
        path: Path,
        rows: Sequence[Mapping[str, Any]],
        *,
        key_fields: Sequence[str],
    ) -> AppendSummary:
        """Append with one in-memory key index per output file and key contract."""

        cache = getattr(self, "_jsonl_key_cache", None)
        if cache is None:
            cache = {}
            self._jsonl_key_cache = cache
        identity = (str(path.resolve()), tuple(key_fields))
        seen = cache.get(identity)
        if seen is None:
            seen = load_jsonl_keys(path, key_fields)
            cache[identity] = seen
        return append_jsonl_idempotent(
            path,
            rows,
            key_fields=key_fields,
            seen_keys=seen,
        )

    def _record_warnings(
        self,
        warnings: Sequence[ParseWarning],
        *,
        stage: str,
        source_product_id: str | None,
        raw_path: Path | None,
    ) -> None:
        if not warnings:
            return
        now = datetime.now(timezone.utc).isoformat()
        rows = [
            {
                "source": "oliveyoung",
                "source_product_id": source_product_id,
                "stage": stage,
                "code": warning.code,
                "message": warning.message,
                "location": warning.location,
                "raw_ref": _relative(raw_path, project_root=self.project_root) if raw_path else None,
                "parser_version": PARSER_VERSION,
                "recorded_at": now,
            }
            for warning in warnings
        ]
        self._append_jsonl(
            self.paths["warnings"],
            rows,
            key_fields=("stage", "source_product_id", "code", "raw_ref"),
        )
        self.summary.parser_warnings += len(warnings)

    def _record_failure(self, product_id: str, stage: str, exc: Exception) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._append_jsonl(
            self.paths["failures"],
            [
                {
                    "source": "oliveyoung",
                    "source_product_id": product_id,
                    "stage": stage,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:500],
                    "failed_at": now,
                }
            ],
            key_fields=("source_product_id", "stage", "failed_at"),
        )
        self.summary.failures += 1

    def _archive_http_failure(
        self,
        exc: Exception,
        *,
        kind: RawKind,
        id: str,
        page: int,
        state: StageState,
    ) -> None:
        """Preserve a non-2xx response under a collision-free quarantine ID."""

        if not isinstance(exc, HttpStatusError):
            return
        response = exc.response
        digest = response_payload_hash(response)
        raw = archive_response(
            response,
            kind=kind,
            id=f"{id}_http{response.status}_{digest[:12]}",
            page=page,
            root=self.raw_root,
            request_context={"failed_status": response.status},
        )
        raw_ref = _relative(raw.path, project_root=self.project_root)
        if raw_ref not in state.raw_paths:
            state.raw_paths.append(raw_ref)

    @staticmethod
    def _failure_status(exc: Exception) -> StageStatus:
        if isinstance(exc, HttpStatusError):
            status = exc.response.status
            if 400 <= status < 500 and status not in {408, 425, 429}:
                return StageStatus.PERMANENT_FAILED
        return StageStatus.RETRYABLE_FAILED

    def _load_saved_success(self, path: Path) -> SavedRawResponse | None:
        if not path.is_file() or path.suffix.casefold() != ".json":
            return None
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(envelope, Mapping):
            return None
        meta = envelope.get("_meta")
        body = envelope.get("_body")
        if not isinstance(meta, Mapping) or not isinstance(body, str):
            return None
        status = meta.get("status")
        digest = meta.get("payload_sha256")
        page = meta.get("page")
        url = meta.get("url")
        if (
            not isinstance(status, int)
            or not 200 <= status < 300
            or not isinstance(digest, str)
            or not digest
            or isinstance(page, bool)
            or not isinstance(page, int)
            or page < 1
            or not isinstance(url, str)
            or not url
        ):
            return None
        params = meta.get("params")
        request_json: dict[str, Any] | None = None
        if isinstance(params, Mapping) and isinstance(params.get("json"), Mapping):
            request_json = dict(params["json"])
        request_fingerprint = meta.get("request_fingerprint")
        if not isinstance(request_fingerprint, str):
            request_fingerprint = None
        return SavedRawResponse(
            body=body,
            path=path,
            payload_sha256=digest,
            page=page,
            url=url,
            request_json=request_json,
            request_fingerprint=request_fingerprint,
        )

    def _saved_success_response(
        self,
        state: StageState,
        *,
        page: int | None = None,
    ) -> SavedRawResponse | None:
        for raw_ref in reversed(state.raw_paths):
            path = Path(raw_ref)
            if not path.is_absolute():
                path = self.project_root / path
            saved = self._load_saved_success(path)
            if saved is not None and (page is None or saved.page == page):
                return saved
        return None

    def _remember_success_raw(self, state: StageState, path: Path) -> SavedRawResponse:
        """Checkpoint a committed raw path before any parser can fail."""

        raw_ref = _relative(path, project_root=self.project_root)
        if raw_ref not in state.raw_paths:
            state.raw_paths.append(raw_ref)
        self._save_checkpoint()
        saved = self._load_saved_success(path)
        if saved is None:
            raise ValueError(f"committed raw is not a valid 2xx text snapshot: {path}")
        return saved

    def _cached_success_response(
        self,
        state: StageState,
        *,
        kind: RawKind,
        id: str,
        page: int,
    ) -> SavedRawResponse | None:
        """Resolve checkpointed or crash-orphaned 2xx raw without a request."""

        saved = self._saved_success_response(state, page=page)
        if saved is not None:
            return saved
        path = find_raw_path("oliveyoung", kind, id, page, root=self.raw_root)
        if path is None:
            return None
        saved = self._load_saved_success(path)
        if saved is None:
            return None
        return self._remember_success_raw(state, path)

    def _endpoint_url(self, endpoint: str) -> str:
        endpoint_config = self.config.endpoints[endpoint]
        base_key = "mobile_base" if endpoint.startswith("review_") else "web_base"
        return urljoin(str(self.config.endpoints[base_key]), str(endpoint_config["path"]))

    def _allow_browser_fallback(self, endpoint: str) -> bool:
        allowlist = {
            str(value) for value in self.config.browser_fallback.get("endpoint_allowlist", [])
        }
        return self.allow_browser_fallback and endpoint in allowlist

    def _ranking_items_from_interim(self) -> list[OliveYoungRankingItem]:
        path = self.paths["interim_ranking"]
        wanted = set(self.checkpoint.product_order[: self.limit])
        rows: dict[str, OliveYoungRankingItem] = {}
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    raw = json.loads(line)
                    product_id = raw.get("source_product_id")
                    if product_id in wanted and product_id not in rows:
                        source_fields = {
                            key: raw[key]
                            for key in OliveYoungRankingItem.model_fields
                            if key in raw
                        }
                        rows[product_id] = OliveYoungRankingItem.model_validate(source_fields)
        missing = [product_id for product_id in self.checkpoint.product_order[: self.limit] if product_id not in rows]
        if missing:
            raise ValueError(
                f"checkpoint references {len(missing)} ranking products absent from interim JSONL"
            )
        return [rows[product_id] for product_id in self.checkpoint.product_order[: self.limit]]

    def _persist_ranking_snapshot(
        self,
        body: str,
        *,
        raw_path: Path,
        payload_sha256: str,
    ) -> list[OliveYoungRankingItem]:
        """Parse one saved ranking body and append any newly requested scope."""

        state = self.checkpoint.ranking
        raw_ref = _relative(raw_path, project_root=self.project_root)
        if raw_ref not in state.raw_paths:
            state.raw_paths.append(raw_ref)
        result = parse_ranking_html(
            body,
            category_id=self.category.id,
            category_name=self.category.name,
            selectors=self.config.selectors["ranking"],
            web_base=str(self.config.endpoints["web_base"]),
            product_path=str(self.config.endpoints["product"]["path"]),
        )
        warnings = list(result.warnings)
        pattern_text = str(self.config.validation["product_id_pattern"])
        try:
            product_pattern = re.compile(pattern_text)
        except re.error as exc:
            raise ValueError(f"invalid configured product_id_pattern: {exc}") from exc
        observed_prefixes = {
            str(value) for value in self.config.validation.get("observed_product_prefixes", [])
        }
        validated_items: list[OliveYoungRankingItem] = []
        for item in result.items:
            if product_pattern.fullmatch(item.source_product_id) is None:
                warnings.append(
                    ParseWarning(
                        code="ranking_product_id_invalid",
                        message="product ID does not match the configured source contract",
                        location=item.source_product_id,
                    )
                )
                continue
            if observed_prefixes and item.source_product_id[0] not in observed_prefixes:
                warnings.append(
                    ParseWarning(
                        code="ranking_product_prefix_unobserved",
                        message="product ID prefix is valid but not in the observed prefix set",
                        location=item.source_product_id,
                    )
                )
            validated_items.append(item)
        minimum = int(self.config.validation.get("minimum_ranking_items", 1))
        maximum = int(
            self.config.validation.get(
                "maximum_ranking_items", self.config.scope.max_products
            )
        )
        if len(validated_items) < minimum:
            raise ValueError(
                f"ranking parser returned {len(validated_items)} valid products; "
                f"minimum is {minimum}"
            )
        available = validated_items[:maximum]
        items = available[: self.limit]
        if len(items) < self.limit:
            warnings.append(
                ParseWarning(
                    code="ranking_requested_limit_not_reached",
                    message=(
                        f"requested {self.limit} products but the saved response contained "
                        f"{len(items)} usable items"
                    ),
                    location=self.category.id,
                )
            )
        rows = [
            {
                **item.model_dump(mode="json"),
                "raw_ref": raw_ref,
                "payload_sha256": payload_sha256,
                "parser_version": PARSER_VERSION,
                "parsed_at": datetime.now(timezone.utc).isoformat(),
            }
            for item in items
        ]
        self._append_jsonl(
            self.paths["interim_ranking"],
            rows,
            key_fields=("source_category_id", "source_product_id", "payload_sha256"),
        )
        state.warnings = [warning.code for warning in warnings]
        state.status = StageStatus.WARNING if warnings else StageStatus.SUCCESS
        state.last_error = None
        state.collected = len(items)
        state.implementation_version = f"ranking-{PARSER_VERSION}-limit-{self.limit}"
        self.checkpoint.product_order = [item.source_product_id for item in items]
        self.checkpoint.products = {
            product_id: self.checkpoint.products.get(product_id, ProductCrawlState())
            for product_id in self.checkpoint.product_order
        }
        self._record_warnings(
            warnings,
            stage="ranking",
            source_product_id=None,
            raw_path=raw_path,
        )
        self._save_checkpoint()
        return items

    def _collect_ranking(self) -> list[OliveYoungRankingItem]:
        state = self.checkpoint.ranking
        if state.status in _TERMINAL_STAGE_STATUSES:
            if len(self.checkpoint.product_order) >= self.limit:
                items = self._ranking_items_from_interim()
                state.collected = len(items)
                return items
            requested_version = f"ranking-{PARSER_VERSION}-limit-{self.limit}"
            if (
                state.status in {StageStatus.SUCCESS, StageStatus.WARNING}
                and state.implementation_version != requested_version
            ):
                saved = self._saved_success_response(state, page=1)
                if saved is not None:
                    return self._persist_ranking_snapshot(
                        saved.body,
                        raw_path=saved.path,
                        payload_sha256=saved.payload_sha256,
                    )
            items = self._ranking_items_from_interim()
            state.collected = len(items)
            return items
        endpoint = self.config.endpoints["ranking"]
        params = dict(endpoint.get("params", {}))
        params["fltDispCatNo"] = self.category.id
        try:
            cached = self._cached_success_response(
                state,
                kind=RawKind.RANKING,
                id=f"{self.category.id}_1",
                page=1,
            )
            if cached is not None:
                return self._persist_ranking_snapshot(
                    cached.body,
                    raw_path=cached.path,
                    payload_sha256=cached.payload_sha256,
                )
            state.attempts += 1
            response = self.client.request(
                str(endpoint["method"]),
                self._endpoint_url("ranking"),
                params=params,
                allow_browser_fallback=self._allow_browser_fallback("ranking"),
            )
            raw = archive_response(
                response,
                kind=RawKind.RANKING,
                id=f"{self.category.id}_1",
                page=1,
                root=self.raw_root,
                request_context={"category": self.category_key},
            )
            saved = self._remember_success_raw(state, raw.path)
            return self._persist_ranking_snapshot(
                saved.body,
                raw_path=saved.path,
                payload_sha256=saved.payload_sha256,
            )
        except Exception as exc:
            state.status = self._failure_status(exc)
            state.last_error = str(exc)[:500]
            self._archive_http_failure(
                exc,
                kind=RawKind.RANKING,
                id=f"{self.category.id}_1",
                page=1,
                state=state,
            )
            self._record_failure(self.category.id, "ranking", exc)
            self._save_checkpoint()
            raise

    def _persist_detail_snapshot(
        self,
        item: OliveYoungRankingItem,
        state: StageState,
        saved: SavedRawResponse,
    ) -> None:
        parsed = parse_product_html(
            saved.body,
            source_product_id=item.source_product_id,
            request_url=saved.url,
            selectors=self.config.selectors["product"],
            scope_rules=self.config.catalog_ingredients.scope_exclusion_rules.model_dump(
                mode="python"
            ),
        )
        detail = parsed.items[0]
        raw_ref = _relative(saved.path, project_root=self.project_root)
        appended = self._append_jsonl(
            self.paths["interim_products"],
            [
                {
                    **detail.model_dump(mode="json"),
                    "source_category_id": item.source_category_id,
                    "source_category_name": item.source_category_name,
                    "ranking_brand": item.brand,
                    "ranking_name": item.name,
                    "ranking_price_original": item.price_original,
                    "ranking_price_sale": item.price_sale,
                    "ranking_image_url": item.image_url,
                    "raw_ref": raw_ref,
                    "payload_sha256": saved.payload_sha256,
                    "parser_version": PARSER_VERSION,
                    "parsed_at": datetime.now(timezone.utc).isoformat(),
                }
            ],
            key_fields=("source_product_id", "payload_sha256"),
        )
        state.warnings = [warning.code for warning in parsed.warnings]
        state.status = StageStatus.WARNING if parsed.warnings else StageStatus.SUCCESS
        state.last_error = None
        state.collected = 1
        state.implementation_version = PARSER_VERSION
        self.summary.product_details_written += appended.written
        if detail.ingredients_raw is None:
            self.summary.product_details_missing_ingredients += 1
        self._record_warnings(
            parsed.warnings,
            stage="product",
            source_product_id=item.source_product_id,
            raw_path=saved.path,
        )

    def _collect_detail(self, item: OliveYoungRankingItem, state: StageState) -> None:
        if state.status in _TERMINAL_STAGE_STATUSES:
            if state.status in {StageStatus.SUCCESS, StageStatus.WARNING} and state.raw_paths:
                state.collected = 1
            return
        try:
            cached = self._cached_success_response(
                state,
                kind=RawKind.PRODUCT,
                id=item.source_product_id,
                page=1,
            )
            if cached is not None:
                self._persist_detail_snapshot(item, state, cached)
                return
            endpoint = self.config.endpoints["product"]
            params = dict(endpoint.get("params", {}))
            params["goodsNo"] = item.source_product_id
            state.attempts += 1
            response = self.client.request(
                str(endpoint["method"]),
                self._endpoint_url("product"),
                params=params,
                allow_browser_fallback=self._allow_browser_fallback("product"),
            )
            raw = archive_response(
                response,
                kind=RawKind.PRODUCT,
                id=item.source_product_id,
                page=1,
                root=self.raw_root,
            )
            saved = self._remember_success_raw(state, raw.path)
            self._persist_detail_snapshot(item, state, saved)
        except Exception as exc:
            state.status = self._failure_status(exc)
            state.last_error = str(exc)[:500]
            self._archive_http_failure(
                exc,
                kind=RawKind.PRODUCT,
                id=item.source_product_id,
                page=1,
                state=state,
            )
            self._record_failure(item.source_product_id, "product", exc)
        finally:
            self._save_checkpoint()

    def _existing_article_record(self, source_product_id: str) -> Mapping[str, Any] | None:
        path = self.paths["interim_product_articles"]
        if not path.exists():
            return None
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return None
        for line in reversed(lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, Mapping):
                continue
            if row.get("source_product_id") != source_product_id:
                continue
            if row.get("parser_version") not in _COMPATIBLE_ARTICLE_PARSERS:
                continue
            ingredients = row.get("ingredients_raw")
            if not isinstance(ingredients, str) or not ingredients.strip():
                continue
            if "\ufffd" in ingredients:
                continue
            raw_ref = row.get("raw_ref")
            if not isinstance(raw_ref, str) or not raw_ref:
                continue
            raw_path = Path(raw_ref)
            if not raw_path.is_absolute():
                raw_path = self.project_root / raw_path
            if not raw_path.is_file():
                continue
            return row
        return None

    def _persist_article_snapshot(
        self,
        item: OliveYoungRankingItem,
        state: StageState,
        saved: SavedRawResponse,
    ) -> None:
        parsed = parse_product_article_json(
            _json_object(saved.body, context="product article"),
            source_product_id=item.source_product_id,
            label_aliases=self.config.selectors["product"].get("label_aliases", {}),
            scope_rules=self.config.catalog_ingredients.scope_exclusion_rules.model_dump(
                mode="python"
            ),
        )
        article = parsed.items[0]
        raw_ref = _relative(saved.path, project_root=self.project_root)
        appended = self._append_jsonl(
            self.paths["interim_product_articles"],
            [
                {
                    **article.model_dump(mode="json"),
                    "raw_ref": raw_ref,
                    "payload_sha256": saved.payload_sha256,
                    "content_origin": "official_product_notice",
                    "parser_version": PARSER_VERSION,
                    "parsed_at": datetime.now(timezone.utc).isoformat(),
                }
            ],
            key_fields=("source_product_id", "payload_sha256", "parser_version"),
        )
        state.warnings = [warning.code for warning in parsed.warnings]
        state.status = StageStatus.WARNING if parsed.warnings else StageStatus.SUCCESS
        state.last_error = None
        state.collected = 1
        state.implementation_version = ARTICLE_STAGE_VERSION
        self.summary.product_articles_written += appended.written
        if article.ingredients_raw is None and article.scope_evidence_code is None:
            self.summary.product_articles_missing_ingredients += 1
        self._record_warnings(
            parsed.warnings,
            stage="product_article",
            source_product_id=item.source_product_id,
            raw_path=saved.path,
        )

    def _collect_article(
        self,
        item: OliveYoungRankingItem,
        state: StageState,
        *,
        require_official: bool = False,
    ) -> None:
        """Collect product-notice JSON, optionally requiring its complete official row."""

        existing = self._existing_article_record(item.source_product_id)
        if require_official and existing is not None:
            required = (
                existing.get("volume"),
                existing.get("ingredients_raw"),
                existing.get("functional_claims_raw"),
            )
            if (
                existing.get("content_origin") != "official_product_notice"
                or not all(
                    isinstance(value, str) and value.strip() for value in required
                )
            ):
                existing = None
        if existing is not None:
            state.status = StageStatus.SUCCESS
            state.last_error = None
            state.warnings = []
            state.collected = 1
            state.implementation_version = ARTICLE_STAGE_VERSION
            raw_ref = str(existing["raw_ref"])
            if raw_ref not in state.raw_paths:
                state.raw_paths.append(raw_ref)
            self._save_checkpoint()
            return
        if require_official and state.status in {
            StageStatus.SUCCESS,
            StageStatus.WARNING,
        }:
            # Legacy runs can mark this stage complete solely because the
            # detail HTML contained ingredients.  The ingredients-first mode
            # has a stricter contract and reopens only that non-official state.
            state.status = StageStatus.PENDING
            state.last_error = None
            state.warnings = []
        if state.implementation_version != ARTICLE_STAGE_VERSION:
            # Parser/transport migrations reopen this stage exactly once while
            # retaining old immutable raw paths for auditability.
            state.status = StageStatus.PENDING
            state.last_error = None
            state.warnings = []
            state.implementation_version = ARTICLE_STAGE_VERSION
        if state.status in _TERMINAL_STAGE_STATUSES:
            if state.status is StageStatus.SUCCESS and state.raw_paths:
                state.collected = 1
            return
        try:
            cached_article = self._cached_success_response(
                state,
                kind=RawKind.PRODUCT,
                id=f"{item.source_product_id}_article_v2",
                page=1,
            )
            if cached_article is not None:
                self._persist_article_snapshot(item, state, cached_article)
                self._save_checkpoint()
                return
        except Exception as exc:
            state.status = StageStatus.RETRYABLE_FAILED
            state.last_error = str(exc)[:500]
            state.implementation_version = ARTICLE_STAGE_VERSION
            self._record_failure(item.source_product_id, "product_article", exc)
            self._save_checkpoint()
            return
        detail_state = self.checkpoint.products[item.source_product_id].detail
        if detail_state.status not in {StageStatus.SUCCESS, StageStatus.WARNING}:
            state.status = (
                StageStatus.PERMANENT_FAILED
                if detail_state.status is StageStatus.PERMANENT_FAILED
                else StageStatus.RETRYABLE_FAILED
            )
            state.last_error = "product detail must be parsed before article collection"
            state.implementation_version = ARTICLE_STAGE_VERSION
            self._save_checkpoint()
            return
        if (
            not require_official
            and "product_ingredients_raw_missing" not in detail_state.warnings
        ):
            state.status = StageStatus.SUCCESS
            state.last_error = None
            state.implementation_version = ARTICLE_STAGE_VERSION
            self._save_checkpoint()
            return
        saved = self._saved_success_response(detail_state, page=1)
        if saved is None:
            warning = ParseWarning(
                code="product_article_request_source_missing",
                message="saved product HTML is unavailable; article request was not attempted",
                location=item.source_product_id,
            )
            state.status = StageStatus.WARNING
            state.warnings = [warning.code]
            state.implementation_version = ARTICLE_STAGE_VERSION
            self._record_warnings(
                [warning],
                stage="product_article",
                source_product_id=item.source_product_id,
                raw_path=None,
            )
            self._save_checkpoint()
            return
        request_body = extract_product_article_request(
            saved.body, source_product_id=item.source_product_id
        )
        if request_body is None:
            warning = ParseWarning(
                code="product_article_request_unavailable",
                message="saved product payload has no usable option data for the article API",
                location=item.source_product_id,
            )
            state.status = StageStatus.WARNING
            state.warnings = [warning.code]
            state.implementation_version = ARTICLE_STAGE_VERSION
            self._record_warnings(
                [warning],
                stage="product_article",
                source_product_id=item.source_product_id,
                raw_path=saved.path,
            )
            self._save_checkpoint()
            return

        endpoint = self.config.endpoints["product_article"]
        headers = dict(self.config.http.get("article_headers", {}))
        headers["Referer"] = (
            f"{self._endpoint_url('product')}?"
            f"{urlencode({'goodsNo': item.source_product_id})}"
        )
        state.attempts += 1
        try:
            response = self.client.request(
                str(endpoint["method"]),
                self._endpoint_url("product_article"),
                json_body=request_body,
                headers=headers,
                allow_browser_fallback=self._allow_browser_fallback("product_article"),
            )
            raw = archive_response(
                response,
                kind=RawKind.PRODUCT,
                id=f"{item.source_product_id}_article_v2",
                page=1,
                root=self.raw_root,
                request_context={"content_origin": "official_product_notice"},
            )
            saved_article = self._remember_success_raw(state, raw.path)
            self._persist_article_snapshot(item, state, saved_article)
        except Exception as exc:
            state.status = self._failure_status(exc)
            state.last_error = str(exc)[:500]
            state.implementation_version = ARTICLE_STAGE_VERSION
            self._archive_http_failure(
                exc,
                kind=RawKind.PRODUCT,
                id=f"{item.source_product_id}_article_v2",
                page=1,
                state=state,
            )
            self._record_failure(item.source_product_id, "product_article", exc)
        finally:
            self._save_checkpoint()

    def _persist_review_stats_snapshot(
        self,
        item: OliveYoungRankingItem,
        state: StageState,
        saved: SavedRawResponse,
    ) -> None:
        parsed = parse_review_stats_json(
            _json_object(saved.body, context="review stats"),
            source_product_id=item.source_product_id,
        )
        raw_ref = _relative(saved.path, project_root=self.project_root)
        appended = self._append_jsonl(
            self.paths["interim_review_stats"],
            [
                {
                    **parsed.items[0].model_dump(mode="json"),
                    "raw_ref": raw_ref,
                    "payload_sha256": saved.payload_sha256,
                    "parser_version": PARSER_VERSION,
                    "parsed_at": datetime.now(timezone.utc).isoformat(),
                }
            ],
            key_fields=("source_product_id", "payload_sha256"),
        )
        state.warnings = [warning.code for warning in parsed.warnings]
        state.status = StageStatus.WARNING if parsed.warnings else StageStatus.SUCCESS
        state.last_error = None
        state.collected = 1
        state.implementation_version = PARSER_VERSION
        self.summary.review_stats_written += appended.written
        self._record_warnings(
            parsed.warnings,
            stage="review_stats",
            source_product_id=item.source_product_id,
            raw_path=saved.path,
        )

    def _collect_review_stats(self, item: OliveYoungRankingItem, state: StageState) -> None:
        if state.status in _TERMINAL_STAGE_STATUSES:
            return
        try:
            cached = self._cached_success_response(
                state,
                kind=RawKind.REVIEW,
                id=f"{item.source_product_id}_stats",
                page=1,
            )
            if cached is not None:
                self._persist_review_stats_snapshot(item, state, cached)
                return
            endpoint = self.config.endpoints["review_stats"]
            path = str(endpoint["path"]).format(product_id=item.source_product_id)
            url = urljoin(str(self.config.endpoints["mobile_base"]), path)
            state.attempts += 1
            response = self.client.request(
                str(endpoint["method"]),
                url,
                headers=self.config.http.get("review_headers", {}),
                allow_browser_fallback=self._allow_browser_fallback("review_stats"),
            )
            raw = archive_response(
                response,
                kind=RawKind.REVIEW,
                id=f"{item.source_product_id}_stats",
                page=1,
                root=self.raw_root,
            )
            saved = self._remember_success_raw(state, raw.path)
            self._persist_review_stats_snapshot(item, state, saved)
        except Exception as exc:
            state.status = self._failure_status(exc)
            state.last_error = str(exc)[:500]
            self._archive_http_failure(
                exc,
                kind=RawKind.REVIEW,
                id=f"{item.source_product_id}_stats",
                page=1,
                state=state,
            )
            self._record_failure(item.source_product_id, "review_stats", exc)
        finally:
            self._save_checkpoint()

    @staticmethod
    def _review_content_hash(row: Mapping[str, Any]) -> str:
        fields = {
            key: row.get(key)
            for key in (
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
        }
        return stable_json_hash(fields)

    def _review_identity_index(self) -> dict[str, set[str]]:
        cached = getattr(self, "_review_ids_by_product", None)
        if cached is not None:
            return cached
        path = self.paths["interim_reviews"]
        by_product: dict[str, set[str]] = {}
        for product_id, review_id in load_jsonl_keys(
            path, ("source_product_id", "source_review_id")
        ):
            by_product.setdefault(product_id, set()).add(review_id)
        self._review_ids_by_product = by_product
        return by_product

    def _existing_review_count(self, source_product_id: str) -> int:
        return len(self._review_identity_index().get(source_product_id, set()))

    def _max_review_pages_per_product(self) -> int:
        """Return the page cap belonging to the active checkpoint contract.

        The legacy TOP100 job and catalog-v2 job intentionally coexist in this
        class hierarchy.  Select by the validated checkpoint schema rather
        than by a mutable CLI category string so a catalog run cannot silently
        inherit the legacy cap.
        """

        schema_version = getattr(self.checkpoint, "schema_version", None)
        if schema_version == "1.0":
            return self.config.scope.max_review_pages_per_product
        if schema_version == "2.0":
            return self.config.catalog_scope.max_review_pages_per_product
        raise ValueError("unsupported checkpoint schema for review page limit")

    @staticmethod
    def _review_request_context(request_body: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "sort_type": request_body.get("sortType"),
            "review_type": request_body.get("reviewType"),
            "page_size": request_body.get("size"),
        }

    def _validate_cached_review_request(
        self,
        saved: SavedRawResponse,
        *,
        endpoint: Mapping[str, Any],
        url: str,
        request_body: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Fail closed unless cached raw proves the exact active request."""

        if saved.request_json is None:
            raise ValueError("saved review raw is missing request_json provenance")
        cached_request = validate_review_request(saved.request_json)
        if cached_request != dict(request_body):
            raise ValueError("saved review request differs from the active HAR contract")
        if saved.request_fingerprint is not None:
            expected_fingerprint = stable_json_hash(
                {
                    "method": str(endpoint["method"]),
                    "url": url,
                    "params": {},
                    "json": dict(request_body),
                    "context": self._review_request_context(request_body),
                }
            )
            if saved.request_fingerprint != expected_fingerprint:
                raise ValueError(
                    "saved review request fingerprint differs from the active contract"
                )
        return cached_request

    def _persist_review_page_snapshot(
        self,
        item: OliveYoungRankingItem,
        state: StageState,
        saved: SavedRawResponse,
        *,
        request_body: Mapping[str, Any],
        trial_keywords: Sequence[str],
    ) -> int:
        """Parse one saved cursor page and advance state only after persistence."""

        if saved.page != state.page:
            raise ValueError(
                f"saved review page {saved.page} does not match checkpoint page {state.page}"
            )
        response_body = _json_object(saved.body, context="review cursor")
        continuation = continuation_from_response(response_body)
        parsed = parse_review_page_json(
            response_body,
            source_product_id=item.source_product_id,
            trial_keywords=trial_keywords,
        )
        if state.page_offset > len(parsed.reviews):
            raise ValueError(
                f"review page offset {state.page_offset} exceeds page size "
                f"{len(parsed.reviews)}"
            )
        remaining = self.review_limit - state.collected
        start_offset = state.page_offset
        chosen = parsed.reviews[start_offset : start_offset + remaining]
        raw_ref = _relative(saved.path, project_root=self.project_root)
        rows: list[dict[str, Any]] = []
        for response_rank, review in enumerate(chosen, start=start_offset + 1):
            row = review.model_dump(mode="json")
            row.update(
                {
                    "review_content_sha256": self._review_content_hash(row),
                    "request_page": state.page,
                    "response_rank": response_rank,
                    "request_sort": request_body.get("sortType"),
                    "raw_ref": raw_ref,
                    "payload_sha256": saved.payload_sha256,
                    "content_origin": "user_review",
                    "is_user_generated": True,
                    "parser_version": PARSER_VERSION,
                    "parsed_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            rows.append(row)
        appended = self._append_jsonl(
            self.paths["interim_reviews"],
            rows,
            key_fields=("source_product_id", "source_review_id", "review_content_sha256"),
        )
        self.summary.reviews_written += appended.written
        self.summary.reviews_skipped += appended.skipped
        review_index = self._review_identity_index()
        product_review_ids = review_index.setdefault(item.source_product_id, set())
        product_review_ids.update(
            str(row["source_review_id"])
            for row in rows
            if row.get("source_review_id") is not None
        )
        # Quota is based on distinct native review IDs.  A changed review body
        # may append a versioned row, but it must not consume another slot.
        state.collected = self._existing_review_count(item.source_product_id)
        state.warnings.extend(warning.code for warning in parsed.warnings)
        state.implementation_version = PARSER_VERSION
        self._record_warnings(
            parsed.warnings,
            stage="reviews",
            source_product_id=item.source_product_id,
            raw_path=saved.path,
        )
        state.page_offset = start_offset + len(chosen)
        if state.page_offset < len(parsed.reviews):
            # The caller's logical limit cut through this response page.  Keep
            # the same request cursor/page so a later larger limit consumes the
            # untouched tail from immutable raw without another HTTP request.
            state.has_next = True
            state.last_error = None
            return len(chosen)

        state.page_offset = 0
        request_cursor_key = stable_json_hash(
            {
                "id": request_body.get("cursorId"),
                "score": request_body.get("cursorScore"),
                "count": request_body.get("cursorCount"),
            }
        )
        next_cursor_id = continuation.cursor_id if continuation is not None else None
        next_cursor_score = continuation.cursor_score if continuation is not None else None
        next_cursor_count = continuation.cursor_count if continuation is not None else None
        next_key = stable_json_hash(
            {
                "id": next_cursor_id,
                "score": next_cursor_score,
                "count": next_cursor_count,
            }
        )
        state.has_next = continuation is not None
        state.next_cursor_id = next_cursor_id
        state.next_cursor_score = next_cursor_score
        state.next_cursor_count = next_cursor_count
        state.page += 1
        if state.has_next and next_key == request_cursor_key:
            state.warnings.append("repeated_next_cursor")
            state.status = StageStatus.WARNING
            state.has_next = False
        if not parsed.reviews and state.has_next:
            state.warnings.append("empty_page_with_has_next")
            state.status = StageStatus.WARNING
            state.has_next = False
        state.last_error = None
        return len(parsed.reviews)

    def _collect_reviews(self, item: OliveYoungRankingItem, state: StageState) -> None:
        if self.review_limit == 0:
            state.status = StageStatus.SUCCESS
            self._save_checkpoint()
            return
        existing_count = self._existing_review_count(item.source_product_id)
        state.collected = existing_count
        if state.status in {StageStatus.WARNING, StageStatus.PERMANENT_FAILED}:
            return
        if state.status is StageStatus.SUCCESS and existing_count >= self.review_limit:
            return
        if (
            state.status is StageStatus.SUCCESS
            and existing_count == 0
            and state.page == 1
            and not state.raw_paths
        ):
            # A prior ``review_limit=0`` run intentionally skipped pages.  A
            # later positive limit must reopen the untouched cursor state.
            state.has_next = True
            state.next_cursor_id = None
            state.next_cursor_score = None
            state.next_cursor_count = None
        state.status = StageStatus.PENDING
        state.last_error = None
        endpoint = self.config.endpoints["review_cursor_current"]
        url = self._endpoint_url("review_cursor_current")
        max_pages = self._max_review_pages_per_product()
        trial_keywords = tuple(
            str(value)
            for value in self.config.review.get("trial_disclosure_keywords", [])
        )
        seen_cursor: set[str] = set()
        while state.collected < self.review_limit and state.page <= max_pages and state.has_next:
            request_cursor_key = stable_json_hash(
                {
                    "id": state.next_cursor_id,
                    "score": state.next_cursor_score,
                    "count": state.next_cursor_count,
                    "page_offset": state.page_offset,
                }
            )
            if request_cursor_key in seen_cursor:
                state.warnings.append("repeated_request_cursor")
                state.status = StageStatus.WARNING
                break
            seen_cursor.add(request_cursor_key)
            request_body = build_review_request(
                item.source_product_id,
                state.page,
                state.next_cursor_id,
                state.next_cursor_score,
                state.next_cursor_count,
            )
            try:
                cached = self._cached_success_response(
                    state,
                    kind=RawKind.REVIEW,
                    id=item.source_product_id,
                    page=state.page,
                )
                if cached is not None:
                    cached_request = self._validate_cached_review_request(
                        cached,
                        endpoint=endpoint,
                        url=url,
                        request_body=request_body,
                    )
                    parsed_count = self._persist_review_page_snapshot(
                        item,
                        state,
                        cached,
                        request_body=cached_request,
                        trial_keywords=trial_keywords,
                    )
                    self._save_checkpoint()
                    if parsed_count == 0:
                        break
                    continue
                state.attempts += 1
                response = self.client.request(
                    str(endpoint["method"]),
                    url,
                    json_body=request_body,
                    headers=self.config.http.get("review_headers", {}),
                    allow_browser_fallback=self._allow_browser_fallback(
                        "review_cursor_current"
                    ),
                )
                raw = archive_response(
                    response,
                    kind=RawKind.REVIEW,
                    id=item.source_product_id,
                    page=state.page,
                    root=self.raw_root,
                    request_context={
                        **self._review_request_context(request_body),
                    },
                )
                saved_page = self._remember_success_raw(state, raw.path)
                parsed_count = self._persist_review_page_snapshot(
                    item,
                    state,
                    saved_page,
                    request_body=request_body,
                    trial_keywords=trial_keywords,
                )
                self._save_checkpoint()
                if parsed_count == 0:
                    break
            except Exception as exc:
                state.status = self._failure_status(exc)
                state.last_error = str(exc)[:500]
                self._archive_http_failure(
                    exc,
                    kind=RawKind.REVIEW,
                    id=item.source_product_id,
                    page=state.page,
                    state=state,
                )
                self._record_failure(item.source_product_id, "reviews", exc)
                self._save_checkpoint()
                return
        if state.warnings:
            state.status = StageStatus.WARNING
        elif state.collected >= self.review_limit or not state.has_next:
            state.status = StageStatus.SUCCESS
        else:
            state.status = StageStatus.WARNING
            state.warnings.append("review_page_limit_reached")
        state.last_error = None
        self._save_checkpoint()

    def _collect_image(self, item: OliveYoungRankingItem, state: StageState) -> None:
        if not self.download_images:
            # A later no-image run must not downgrade an image that was already
            # collected successfully.  This is especially important for resume
            # and local inspection runs against a completed checkpoint.
            if state.status in _TERMINAL_STAGE_STATUSES:
                if state.status is StageStatus.SUCCESS and state.raw_paths:
                    state.collected = 1
                return
            state.status = StageStatus.WARNING
            state.warnings = ["image_download_disabled"]
            self._save_checkpoint()
            return
        if state.status is StageStatus.WARNING and state.warnings == ["image_download_disabled"]:
            state.status = StageStatus.PENDING
            state.warnings = []
        if state.status in _TERMINAL_STAGE_STATUSES:
            if state.status is StageStatus.SUCCESS and state.raw_paths:
                state.collected = 1
            return
        manifest_path = self.paths["image_manifest"]
        if manifest_path.exists():
            for line in reversed(manifest_path.read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    not isinstance(record, Mapping)
                    or record.get("source_product_id") != item.source_product_id
                    or record.get("source_url") != item.image_url
                ):
                    continue
                local_value = record.get("local_path")
                expected_hash = record.get("sha256")
                expected_size = record.get("byte_size")
                if not isinstance(local_value, str) or not isinstance(expected_hash, str):
                    continue
                local_path = Path(local_value)
                if not local_path.is_absolute():
                    local_path = self.project_root / local_path
                if not local_path.is_file() or local_path.stat().st_size != expected_size:
                    continue
                actual_hash = hashlib.sha256(local_path.read_bytes()).hexdigest()
                if actual_hash != expected_hash:
                    continue
                raw_ref = _relative(local_path, project_root=self.project_root)
                if raw_ref not in state.raw_paths:
                    state.raw_paths.append(raw_ref)
                state.status = StageStatus.SUCCESS
                state.last_error = None
                state.collected = 1
                self._save_checkpoint()
                return
        if not item.image_url:
            state.status = StageStatus.WARNING
            state.warnings = ["representative_image_url_missing"]
            self._save_checkpoint()
            return
        state.attempts += 1
        try:
            response = self.client.request(
                "GET",
                item.image_url,
                headers={"Referer": self._endpoint_url("ranking")},
                allow_browser_fallback=self._allow_browser_fallback("image"),
            )
            archived = archive_representative_image(
                response,
                source_product_id=item.source_product_id,
                source_url=item.image_url,
                image_root=self.paths["image_dir"],
                manifest_path=self.paths["image_manifest"],
                project_root=self.project_root,
            )
            state.raw_paths = [_relative(archived.path, project_root=self.project_root)]
            state.status = StageStatus.SUCCESS
            state.last_error = None
            state.collected = 1
            if archived.written:
                self.summary.images_written += 1
            else:
                self.summary.images_skipped += 1
        except Exception as exc:
            state.status = self._failure_status(exc)
            state.last_error = str(exc)[:500]
            self._archive_http_failure(
                exc,
                kind=RawKind.PRODUCT,
                id=f"{item.source_product_id}_image",
                page=1,
                state=state,
            )
            self._record_failure(item.source_product_id, "image", exc)
        finally:
            self._save_checkpoint()

    def run(self) -> CrawlSummary:
        """Run or resume the selected skincare crawl."""

        started = time.monotonic()
        try:
            ranking_items = self._collect_ranking()
            self.summary.products_discovered = len(ranking_items)
            for position, item in enumerate(ranking_items, start=1):
                logger.info(
                    "상품 {}/{} 처리: {}",
                    position,
                    len(ranking_items),
                    item.source_product_id,
                )
                product_state = self.checkpoint.products.setdefault(
                    item.source_product_id, ProductCrawlState()
                )
                self._collect_detail(item, product_state.detail)
                self._collect_article(item, product_state.article)
                self._collect_review_stats(item, product_state.review_stats)
                self._collect_reviews(item, product_state.reviews)
                self._collect_image(item, product_state.image)
        finally:
            self.summary.network_requests = self.client.request_count
            self.summary.elapsed_seconds = round(time.monotonic() - started, 3)
            self._save_checkpoint()
        return self.summary
