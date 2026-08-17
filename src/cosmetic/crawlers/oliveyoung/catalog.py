"""Approved four-category Olive Young catalog collection pipeline.

This module keeps the historical TOP100 smoke collector intact and adds a
separate checkpoint-v2 job for the complete displayed skincare catalog.  A
category listing must be complete and internally consistent before any product
detail, review, or image stage is allowed to run.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import yaml
from loguru import logger
from pydantic import ConfigDict, Field

from cosmetic.common.http import PoliteHttpClient
from cosmetic.common.io import read_json
from cosmetic.common.paths import CONFIG_FILE, OLIVEYOUNG_CONFIG_FILE, PROJECT_ROOT, RAW_DATA_DIR
from cosmetic.common.raw_store import RawKind, find_raw_path, ranking_raw_id
from cosmetic.crawlers.base import (
    CrawlCheckpointV2,
    CrawlSummary,
    DerivedIngredientScope,
    IngredientArticleBrowserRecovery,
    IngredientArticleNoBrowserRecovery,
    IngredientDetailBrowserRecovery,
    IngredientScopeExclusion,
    IngredientScopeExclusionReason,
    IngredientTailSkipContinuation,
    JobScope,
    ProductCategoryMembership,
    ProductCrawlStateV2,
    RankingPageState,
    ScopeCategory,
    StageState,
    StageStatus,
    archive_response,
    stable_json_hash,
)
from cosmetic.crawlers.oliveyoung.crawler import (
    ARTICLE_STAGE_VERSION,
    PARSER_VERSION,
    CrawlHttpClient,
    OliveYoungCrawler,
    SavedRawResponse,
    _COMPATIBLE_ARTICLE_PARSERS,
    _project_path,
    _relative,
    load_oliveyoung_config,
)
from cosmetic.crawlers.oliveyoung.review_contract import (
    build_review_request,
    continuation_from_response,
)
from cosmetic.parsers.oliveyoung import (
    OliveYoungRankingItem,
    classify_product_article_scope,
    classify_product_detail_scope,
    extract_product_article_request,
    parse_category_page_html,
)


CATALOG_CATEGORY_KEYS = (
    "skin_toner",
    "essence_serum_ampoule",
    "cream",
    "lotion",
)
_LEGACY_REVIEW_DATE_PARSER_VERSION = "oliveyoung-0.2.1"
_REVIEW_406_BATCH_RETRY_VERSION = "review-406-batch-v1"
_H013_PRODUCT_403_RETRY_MARKER = "h013_visible_browser_retry"
_H014_INGREDIENTS_403_RETRY_MARKER = "h014_ingredients_visible_browser_retry"
_H015_INGREDIENTS_ARTICLE_403_RETRY_MARKER = (
    "h015_ingredients_article_visible_browser_retry"
)
_H015_BOOTSTRAP_CONSUMED_MARKER = "h015_visible_browser_bootstrap_consumed"
_H016_INGREDIENTS_DETAIL_403_RETRY_MARKER = (
    "h016_ingredients_detail_visible_browser_retry"
)
_H016_RECOVERY_POLICY_VERSION = "h016-ingredient-detail-403-v1"
_H017_RECOVERY_POLICY_VERSION = "h017-ingredient-article-403-v1"
_H018_RECOVERY_POLICY_VERSION = "h018-ingredient-article-probe-v1"
_H018_ARTICLE_PROBE_RESERVED = "h018_article_probe_reserved"
_H019_CONTINUATION_POLICY_VERSION = "h019-user-approved-skip-tail-v1"
_INGREDIENT_SCOPE_POLICY_VERSION = "oliveyoung-ingredient-scope-v1"
_RUNTIME_ONLY_REVIEW_KEYS = frozenset({"batch_max_consecutive_product_failures"})


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class CatalogCrawlSummary(CrawlSummary):
    """Full-catalog counters in addition to the shared product-stage summary."""

    model_config = ConfigDict(extra="forbid")

    categories_completed: int = Field(default=0, ge=0)
    category_pages_collected: int = Field(default=0, ge=0)
    listing_occurrences: int = Field(default=0, ge=0)
    products_excluded_sold_out: int = Field(default=0, ge=0)
    products_excluded_late_unavailable: int = Field(default=0, ge=0)
    products_excluded_non_cosmetic: int = Field(default=0, ge=0)
    products_user_approved_skipped: int = Field(default=0, ge=0)
    effective_ingredient_target: int = Field(default=0, ge=0)
    actionable_ingredient_target: int = Field(default=0, ge=0)
    actionable_products_completed: int = Field(default=0, ge=0)
    actionable_collection_complete: bool = False
    products_selected_for_processing: int = Field(default=0, ge=0)
    products_completed: int = Field(default=0, ge=0)
    products_incomplete: int = Field(default=0, ge=0)
    batch_complete: bool = False


def _catalog_config_payload(
    config: Any,
    *,
    parser_version: str = PARSER_VERSION,
) -> dict[str, Any]:
    """Select every value that can change catalog request or parse semantics."""

    endpoint_names = (
        "web_base",
        "mobile_base",
        "category_listing",
        "product",
        "product_article",
        "review_stats",
        "review_cursor_current",
    )
    http_payload = json.loads(json.dumps(config.http))
    review_payload = json.loads(json.dumps(config.review))
    for key in _RUNTIME_ONLY_REVIEW_KEYS:
        review_payload.pop(key, None)
    review_headers = http_payload.get("review_headers")
    if (
        isinstance(review_headers, dict)
        and review_headers.get("Accept") == "application/json, text/plain, */*"
    ):
        # The former YAML scalar accidentally transported quotes around */*.
        # Preserve the already-committed catalog/job fingerprint for this one
        # formatting-only correction; live requests use the fixed value above.
        review_headers["Accept"] = 'application/json, text/plain, "*/*"'
    return {
        "catalog_scope": config.catalog_scope.model_dump(mode="json"),
        "endpoints": {name: config.endpoints[name] for name in endpoint_names},
        "http": http_payload,
        "browser_fallback": config.browser_fallback,
        "review": review_payload,
        "selectors": {
            "category_listing": config.selectors["category_listing"],
            "product": config.selectors["product"],
        },
        "validation": config.validation,
        "catalog_storage": config.catalog_storage.model_dump(mode="json"),
        "parser_version": parser_version,
    }


def _validate_live_policy(path: Path) -> None:
    policy = yaml.safe_load(path.read_text(encoding="utf-8"))
    crawling = policy.get("crawling") if isinstance(policy, Mapping) else None
    compliance = crawling.get("compliance") if isinstance(crawling, Mapping) else None
    sources = policy.get("sources") if isinstance(policy, Mapping) else None
    oliveyoung = sources.get("oliveyoung") if isinstance(sources, Mapping) else None
    enabled = bool(isinstance(crawling, Mapping) and crawling.get("enabled") is True)
    authorized = bool(
        isinstance(compliance, Mapping)
        and compliance.get("authorization_confirmed") is True
    )
    source_enabled = bool(
        isinstance(oliveyoung, Mapping) and oliveyoung.get("enabled") is True
    )
    if not (enabled and authorized and source_enabled):
        raise PermissionError(
            "live Olive Young collection remains disabled; all three policy gates "
            "must be true before an explicitly supervised --allow-network run"
        )


class OliveYoungCatalogCrawler(OliveYoungCrawler):
    """Resume-safe collector for the four approved skincare leaf categories."""

    def __init__(
        self,
        *,
        product_batch_limit: int | None = None,
        review_limit: int | None = None,
        download_images: bool = True,
        allow_network: bool = False,
        allow_browser_fallback: bool = False,
        retry_review_406_probe: bool = False,
        retry_review_406_batch: bool = False,
        reparse_review_date_probe: bool = False,
        expand_cumulative_50: bool = False,
        retry_product_403_browser: bool = False,
        ingredients_first: bool = False,
        retry_ingredients_403_browser: bool = False,
        retry_ingredients_article_403_browser: bool = False,
        retry_ingredients_next_detail_403_browser: bool = False,
        retry_ingredients_final_article_403_browser: bool = False,
        retry_ingredients_final_article_403_no_browser: bool = False,
        skip_ingredients_blocked_article_continue_tail: bool = False,
        config_path: Path = OLIVEYOUNG_CONFIG_FILE,
        policy_config_path: Path = CONFIG_FILE,
        project_root: Path = PROJECT_ROOT,
        raw_root: Path = RAW_DATA_DIR,
        _test_client: CrawlHttpClient | None = None,
    ) -> None:
        self.config_path = config_path
        self.config = load_oliveyoung_config(config_path)
        scope = self.config.catalog_scope
        if tuple(scope.categories) != CATALOG_CATEGORY_KEYS:
            raise ValueError(
                "catalog categories must exactly match the approved ordered skincare scope"
            )
        if scope.product_scope != "current_displayed_unique_goods":
            raise ValueError("unsupported catalog product scope")
        if scope.availability_policy != "exclude_temporarily_sold_out":
            raise ValueError("unsupported catalog availability policy")
        if scope.image_policy != "representative_only_no_review_images":
            raise ValueError("unsupported catalog image policy")

        requested_batch = product_batch_limit or scope.default_product_batch_limit
        if requested_batch < 1 or requested_batch > scope.max_products:
            raise ValueError(f"product_batch_limit must be between 1 and {scope.max_products}")
        requested_reviews = scope.reviews_per_product if review_limit is None else review_limit
        if requested_reviews < 0 or requested_reviews > scope.reviews_per_product:
            raise ValueError(
                f"review_limit must be between 0 and {scope.reviews_per_product}"
            )
        if allow_browser_fallback and not allow_network:
            raise ValueError("browser fallback requires --allow-network")
        if sum(
            (
                retry_review_406_probe,
                retry_review_406_batch,
                reparse_review_date_probe,
                expand_cumulative_50,
                ingredients_first,
            )
        ) > 1:
            raise ValueError("special catalog modes are mutually exclusive")
        if retry_review_406_probe:
            if allow_browser_fallback:
                raise ValueError("review 406 probe forbids browser fallback")
            if requested_batch != 1:
                raise ValueError("review 406 probe requires product_batch_limit=1")
            if not 1 <= requested_reviews <= scope.review_page_size:
                raise ValueError(
                    "review 406 probe requires review_limit between 1 and one page"
                )
            if not allow_network and _test_client is None:
                raise ValueError("review 406 probe requires --allow-network")
        review_batch_failure_limit = self.config.review.get(
            "batch_max_consecutive_product_failures",
            2,
        )
        if (
            isinstance(review_batch_failure_limit, bool)
            or not isinstance(review_batch_failure_limit, int)
            or review_batch_failure_limit < 1
        ):
            raise ValueError(
                "review.batch_max_consecutive_product_failures must be an integer >= 1"
            )
        if retry_review_406_batch:
            if allow_browser_fallback:
                raise ValueError("review 406 batch forbids browser fallback")
            if requested_batch != scope.default_product_batch_limit:
                raise ValueError(
                    "review 406 batch requires the configured default product batch limit"
                )
            if requested_reviews != scope.reviews_per_product:
                raise ValueError(
                    "review 406 batch requires the configured approved review limit"
                )
            if not allow_network and _test_client is None:
                raise ValueError("review 406 batch requires --allow-network")
        if reparse_review_date_probe:
            if allow_network:
                raise ValueError("review date reparse probe forbids --allow-network")
            if allow_browser_fallback:
                raise ValueError("review date reparse probe forbids browser fallback")
            if requested_batch != 1:
                raise ValueError("review date reparse probe requires product_batch_limit=1")
            if not 1 <= requested_reviews <= scope.review_page_size:
                raise ValueError(
                    "review date reparse probe requires review_limit between 1 and one page"
                )
        expansion = self.config.catalog_expansion
        if retry_product_403_browser and not expand_cumulative_50:
            raise ValueError(
                "product 403 browser retry requires cumulative-50 expansion"
            )
        if retry_product_403_browser and not allow_browser_fallback:
            raise ValueError(
                "product 403 browser retry requires browser fallback"
            )
        ingredients = self.config.catalog_ingredients
        if (
            skip_ingredients_blocked_article_continue_tail
            and ingredients.h019_skip_tail is None
        ):
            raise ValueError("H-019 skip-tail continuation is not configured")
        if retry_ingredients_403_browser and not ingredients_first:
            raise ValueError(
                "ingredients 403 browser retry requires ingredients-first mode"
            )
        if retry_ingredients_403_browser and not allow_browser_fallback:
            raise ValueError(
                "ingredients 403 browser retry requires browser fallback"
            )
        if retry_ingredients_article_403_browser and not ingredients_first:
            raise ValueError(
                "ingredients article 403 browser retry requires ingredients-first mode"
            )
        if retry_ingredients_article_403_browser and not allow_browser_fallback:
            raise ValueError(
                "ingredients article 403 browser retry requires browser fallback"
            )
        if retry_ingredients_next_detail_403_browser and not ingredients_first:
            raise ValueError(
                "H-016 ingredients detail 403 retry requires ingredients-first mode"
            )
        if retry_ingredients_next_detail_403_browser and not allow_browser_fallback:
            raise ValueError(
                "H-016 ingredients detail 403 retry requires browser fallback"
            )
        if retry_ingredients_final_article_403_browser and not ingredients_first:
            raise ValueError(
                "H-017 ingredients article 403 retry requires ingredients-first mode"
            )
        if retry_ingredients_final_article_403_browser and not allow_browser_fallback:
            raise ValueError(
                "H-017 ingredients article 403 retry requires browser fallback"
            )
        if retry_ingredients_final_article_403_no_browser and any(
            (
                retry_ingredients_403_browser,
                retry_ingredients_article_403_browser,
                retry_ingredients_next_detail_403_browser,
                retry_ingredients_final_article_403_browser,
                skip_ingredients_blocked_article_continue_tail,
            )
        ):
            raise ValueError(
                "H-014 through H-019 ingredients modes are mutually exclusive"
            )
        if retry_ingredients_final_article_403_no_browser and not ingredients_first:
            raise ValueError(
                "H-018 ingredients article probe requires ingredients-first mode"
            )
        if retry_ingredients_final_article_403_no_browser and allow_browser_fallback:
            raise ValueError("H-018 ingredients article probe forbids browser fallback")
        if skip_ingredients_blocked_article_continue_tail and not ingredients_first:
            raise ValueError("H-019 skip-tail continuation requires ingredients-first mode")
        if skip_ingredients_blocked_article_continue_tail and allow_browser_fallback:
            raise ValueError("H-019 skip-tail continuation forbids browser fallback")
        if sum(
            (
                retry_ingredients_403_browser,
                retry_ingredients_article_403_browser,
                retry_ingredients_next_detail_403_browser,
                retry_ingredients_final_article_403_browser,
                retry_ingredients_final_article_403_no_browser,
                skip_ingredients_blocked_article_continue_tail,
            )
        ) > 1:
            raise ValueError(
                "H-014 through H-019 ingredients modes are mutually exclusive"
            )
        if ingredients_first:
            if allow_browser_fallback and not (
                retry_ingredients_403_browser
                or retry_ingredients_article_403_browser
                or retry_ingredients_next_detail_403_browser
                or retry_ingredients_final_article_403_browser
                or retry_ingredients_final_article_403_no_browser
                or skip_ingredients_blocked_article_continue_tail
            ):
                raise ValueError("ingredients-first mode forbids browser fallback")
            if requested_reviews != 0:
                raise ValueError("ingredients-first mode requires review_limit=0")
            if download_images:
                raise ValueError("ingredients-first mode forbids image downloads")
            if not ingredients.completed_prefix < requested_batch <= ingredients.target_limit:
                raise ValueError(
                    "ingredients-first target must be above the completed prefix and "
                    "at or below the approved target"
                )
            if not allow_network and _test_client is None:
                raise ValueError("ingredients-first mode requires --allow-network")
            if (
                (retry_ingredients_403_browser or retry_ingredients_article_403_browser)
                and requested_batch != ingredients.target_limit
            ):
                raise ValueError(
                    "ingredients 403 browser retry requires the configured full target"
                )
            if (
                retry_ingredients_next_detail_403_browser
                and requested_batch != ingredients.h016_detail_retry.target_limit
            ):
                raise ValueError(
                    "H-016 ingredients detail retry requires its configured target"
                )
            if (
                retry_ingredients_final_article_403_browser
                and requested_batch != ingredients.h017_article_retry.target_limit
            ):
                raise ValueError(
                    "H-017 ingredients article retry requires its configured target"
                )
            if (
                retry_ingredients_final_article_403_no_browser
                and requested_batch != ingredients.h018_article_probe.target_limit
            ):
                raise ValueError(
                    "H-018 ingredients article probe requires its configured target"
                )
            if (
                skip_ingredients_blocked_article_continue_tail
                and ingredients.h019_skip_tail is not None
                and requested_batch
                not in {
                    ingredients.h019_skip_tail.intermediate_target_limit,
                    ingredients.h019_skip_tail.target_limit,
                }
            ):
                raise ValueError(
                    "H-019 continuation requires its configured intermediate or final target"
                )
        if expand_cumulative_50:
            if expansion.previous_limit != scope.default_product_batch_limit:
                raise ValueError(
                    "catalog_expansion.previous_limit must equal the default product batch limit"
                )
            if expansion.target_limit > scope.max_products:
                raise ValueError("catalog_expansion.target_limit exceeds catalog max_products")
            if allow_browser_fallback and not retry_product_403_browser:
                raise ValueError("cumulative-50 expansion forbids browser fallback")
            if not download_images:
                raise ValueError("cumulative-50 expansion requires representative images")
            if requested_batch != expansion.target_limit:
                raise ValueError(
                    "cumulative-50 expansion requires the configured target product limit"
                )
            if requested_reviews != scope.reviews_per_product:
                raise ValueError(
                    "cumulative-50 expansion requires the configured approved review limit"
                )
            if not allow_network and _test_client is None:
                raise ValueError("cumulative-50 expansion requires --allow-network")
        if allow_network:
            _validate_live_policy(policy_config_path)

        self.category_key = "approved_skincare_catalog"
        self.category = next(iter(scope.categories.values()))
        self.limit = requested_batch
        self.product_batch_limit = requested_batch
        self.review_limit = requested_reviews
        self.download_images = download_images
        self.allow_browser_fallback = allow_browser_fallback
        self.retry_review_406_probe = retry_review_406_probe
        self.retry_review_406_batch = retry_review_406_batch
        self.review_batch_failure_limit = review_batch_failure_limit
        self._review_batch_preflight_passed = False
        self.reparse_review_date_probe = reparse_review_date_probe
        self.expand_cumulative_50 = expand_cumulative_50
        self.retry_product_403_browser = retry_product_403_browser
        self.ingredients_first = ingredients_first
        self.retry_ingredients_403_browser = retry_ingredients_403_browser
        self.retry_ingredients_article_403_browser = (
            retry_ingredients_article_403_browser
        )
        self.retry_ingredients_next_detail_403_browser = (
            retry_ingredients_next_detail_403_browser
        )
        self.retry_ingredients_final_article_403_browser = (
            retry_ingredients_final_article_403_browser
        )
        self.retry_ingredients_final_article_403_no_browser = (
            retry_ingredients_final_article_403_no_browser
        )
        self.skip_ingredients_blocked_article_continue_tail = (
            skip_ingredients_blocked_article_continue_tail
        )
        self.expansion_previous_limit = expansion.previous_limit
        self.expansion_target_limit = expansion.target_limit
        self.expansion_failure_limit = expansion.max_consecutive_product_failures
        self.expansion_verified_403_reopen_limit = (
            expansion.max_verified_product_403_reopens
        )
        self._expansion_preflight_passed = False
        self.ingredients_completed_prefix = ingredients.completed_prefix
        self.ingredients_target_limit = ingredients.target_limit
        self.ingredients_max_products_per_run = ingredients.max_products_per_run
        self.ingredients_failure_limit = ingredients.max_consecutive_product_failures
        self.ingredients_verified_403_reopen_limit = (
            ingredients.max_verified_product_403_reopens
        )
        self.ingredients_verified_article_403_reopen_limit = (
            ingredients.max_verified_article_403_reopens
        )
        self.h016_previous_target_limit = (
            ingredients.h016_detail_retry.previous_target_limit
        )
        self.h016_target_limit = ingredients.h016_detail_retry.target_limit
        self.h016_verified_403_reopen_limit = (
            ingredients.h016_detail_retry.max_verified_product_403_reopens
        )
        self.h017_previous_target_limit = (
            ingredients.h017_article_retry.previous_target_limit
        )
        self.h017_target_limit = ingredients.h017_article_retry.target_limit
        self.h017_verified_article_403_reopen_limit = (
            ingredients.h017_article_retry.max_verified_article_403_reopens
        )
        self.h018_previous_target_limit = (
            ingredients.h018_article_probe.previous_target_limit
        )
        self.h018_target_limit = ingredients.h018_article_probe.target_limit
        self.h018_minimum_cooldown_seconds = (
            ingredients.h018_article_probe.minimum_cooldown_seconds
        )
        self.h018_max_physical_requests = (
            ingredients.h018_article_probe.max_physical_requests
        )
        h019 = ingredients.h019_skip_tail
        if skip_ingredients_blocked_article_continue_tail and h019 is None:
            raise ValueError("H-019 skip-tail continuation is not configured")
        self.h019_previous_target_limit = (
            h019.previous_target_limit
            if h019 is not None
            else ingredients.h018_article_probe.previous_target_limit
        )
        self.h019_intermediate_target_limit = (
            h019.intermediate_target_limit
            if h019 is not None
            else min(
                self.h019_previous_target_limit + ingredients.max_products_per_run,
                ingredients.target_limit - 1,
            )
        )
        self.h019_target_limit = (
            h019.target_limit if h019 is not None else ingredients.target_limit
        )
        self.h019_max_products_per_chunk = (
            h019.max_products_per_chunk
            if h019 is not None
            else ingredients.max_products_per_run
        )
        self.h019_expected_tail_product_count = (
            h019.expected_tail_product_count
            if h019 is not None
            else self.h019_target_limit - self.h019_previous_target_limit
        )
        self._ingredients_preflight_passed = False
        self._prepared_ingredient_scope: DerivedIngredientScope | None = None
        self._h015_retry_product_id: str | None = None
        self._h016_retry_product_id: str | None = None
        self._h017_retry_product_id: str | None = None
        self._h018_probe_product_id: str | None = None
        self._h019_skipped_product_id: str | None = None
        self.project_root = project_root.resolve()
        self.raw_root = raw_root.resolve()
        self.storage = self.config.catalog_storage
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

        browser_config = dict(self.config.browser_fallback)
        browser_config["enabled"] = bool(browser_config.get("enabled", False)) and bool(
            allow_browser_fallback
        )
        http_config = dict(self.config.http)
        if allow_browser_fallback:
            # H-010 through H-017 use separate one-bootstrap authorizations.
            # exceptions. Each
            # invocation selects exactly one human-visible HTML endpoint.
            allowed_endpoint = (
                "product"
                if (
                    retry_product_403_browser
                    or retry_ingredients_403_browser
                    or retry_ingredients_article_403_browser
                    or retry_ingredients_next_detail_403_browser
                    or retry_ingredients_final_article_403_browser
                )
                else "category_listing"
            )
            browser_config["endpoint_allowlist"] = [allowed_endpoint]
            browser_config["max_bootstraps_per_run"] = 1
            if not (
                retry_ingredients_403_browser
                or retry_ingredients_article_403_browser
                or retry_ingredients_next_detail_403_browser
                or retry_ingredients_final_article_403_browser
            ):
                http_config["normal_403_retries_before_browser"] = 0
        http_config["browser_fallback"] = browser_config
        if _test_client is not None:
            if allow_network or allow_browser_fallback:
                raise ValueError("offline test client cannot be combined with live opt-ins")
            if getattr(_test_client, "is_offline_test_double", False) is not True:
                raise ValueError("_test_client must declare is_offline_test_double=True")
            self.client = _test_client
        else:
            self.client = PoliteHttpClient(http_config, allow_network=allow_network)

        self.job_scope = JobScope(
            categories=tuple(
                ScopeCategory(
                    key=key,
                    source_category_id=category.id,
                    name=category.name,
                )
                for key, category in scope.categories.items()
            ),
            product_scope=scope.product_scope,
            reviews_per_product=scope.reviews_per_product,
            review_sort=scope.review_sort_type,
            review_type=scope.review_type,
            review_page_size=scope.review_page_size,
            image_policy=scope.image_policy,
            availability_policy=scope.availability_policy,
        )
        self.config_sha256 = stable_json_hash(_catalog_config_payload(self.config))
        self.checkpoint = self._load_checkpoint()
        self.summary = CatalogCrawlSummary(category=self.category_key)

    def _allow_browser_fallback(self, endpoint_name: str) -> bool:
        """Keep each visible-browser exception on its single HTML endpoint."""

        if not self.allow_browser_fallback:
            return False
        if (
            self.retry_ingredients_final_article_403_no_browser
            or self.skip_ingredients_blocked_article_continue_tail
        ):
            return False
        if self.retry_ingredients_next_detail_403_browser:
            # H-016 acquires cookies explicitly before the sole product GET;
            # no ordinary request may trigger a second browser launch.
            return False
        if self.retry_ingredients_final_article_403_browser:
            # H-017 uses one explicit product-page bootstrap. No request may
            # trigger an implicit second browser launch.
            return False
        if (
            self.retry_product_403_browser
            or self.retry_ingredients_403_browser
            or self.retry_ingredients_article_403_browser
        ):
            return endpoint_name == "product"
        return endpoint_name == "category_listing"

    def _load_checkpoint(self) -> CrawlCheckpointV2:
        scope = self.config.catalog_scope
        value = read_json(self.paths["checkpoint"], None)
        if value is None:
            checkpoint = CrawlCheckpointV2.create(
                job_id=scope.job_id,
                contract_version=scope.contract_version,
                job_scope=self.job_scope,
                config_fingerprint=self.config_sha256,
            )
            for state in checkpoint.categories.values():
                state.rows_per_page = scope.rows_per_page
            return checkpoint
        if not isinstance(value, Mapping) or value.get("schema_version") != "2.0":
            raise ValueError(
                "catalog checkpoint is not schema v2; preserve it and start an explicit v2 job"
            )
        checkpoint = CrawlCheckpointV2.model_validate(value)
        scope_fingerprint = self.job_scope.fingerprint()
        expected_job = CrawlCheckpointV2.calculate_job_fingerprint(
            job_id=scope.job_id,
            contract_version=scope.contract_version,
            scope_fingerprint=scope_fingerprint,
            config_fingerprint=self.config_sha256,
        )
        if checkpoint.config_fingerprint == self.config_sha256:
            checkpoint.assert_compatible(
                job_fingerprint=expected_job,
                scope_fingerprint=scope_fingerprint,
                config_fingerprint=self.config_sha256,
            )
        else:
            # One-version compatibility for the 0.2.1 dotted review-date bug.
            # Existing catalog JSONL rows are keyed by job_fingerprint, so the
            # immutable job identity must not be rewritten merely to reparse a
            # saved 200 response.  Fresh jobs still fingerprint PARSER_VERSION.
            legacy_config = stable_json_hash(
                _catalog_config_payload(
                    self.config,
                    parser_version=_LEGACY_REVIEW_DATE_PARSER_VERSION,
                )
            )
            legacy_job = CrawlCheckpointV2.calculate_job_fingerprint(
                job_id=scope.job_id,
                contract_version=scope.contract_version,
                scope_fingerprint=scope_fingerprint,
                config_fingerprint=legacy_config,
            )
            checkpoint.assert_compatible(
                job_fingerprint=legacy_job,
                scope_fingerprint=scope_fingerprint,
                config_fingerprint=legacy_config,
            )
            logger.warning(
                "preserving the existing 0.2.1 catalog fingerprint while using "
                "the 0.2.2 review-date parser"
            )
        if any(
            state.rows_per_page != scope.rows_per_page
            for state in checkpoint.categories.values()
        ):
            raise ValueError("checkpoint rows_per_page differs from active catalog contract")
        return checkpoint

    def _listing_request(
        self,
        category_key: str,
        page: int,
    ) -> tuple[dict[str, Any], str, str, dict[str, Any]]:
        category = self.config.catalog_scope.categories[category_key]
        endpoint = self.config.endpoints["category_listing"]
        params = dict(endpoint.get("params", {}))
        params.update(
            {
                "dispCatNo": category.id,
                "pageIdx": page,
                "rowsPerPage": self.config.catalog_scope.rows_per_page,
                "prdSort": self.config.catalog_scope.sort_code,
            }
        )
        method = str(endpoint["method"])
        url = self._endpoint_url("category_listing")
        context = {
            "category": category_key,
            "contract_version": self.config.catalog_scope.contract_version,
        }
        return params, method, url, context

    def _expected_listing_fingerprint(
        self,
        category_key: str,
        page: int,
    ) -> str:
        params, method, url, context = self._listing_request(category_key, page)
        return stable_json_hash(
            {
                "method": method,
                "url": url,
                "params": params,
                "json": None,
                "context": context,
            }
        )

    def _cached_listing_response(
        self,
        category_key: str,
        page_state: RankingPageState,
    ) -> SavedRawResponse | None:
        expected = self._expected_listing_fingerprint(category_key, page_state.page)
        for raw_ref in reversed(page_state.raw_paths):
            path = Path(raw_ref)
            if not path.is_absolute():
                path = self.project_root / path
            saved = self._load_saved_success(path)
            if saved is not None and saved.request_fingerprint == expected:
                return saved
        category = self.config.catalog_scope.categories[category_key]
        path = find_raw_path(
            "oliveyoung",
            RawKind.RANKING,
            ranking_raw_id(category.id, page_state.page),
            page_state.page,
            root=self.raw_root,
        )
        if path is None:
            return None
        saved = self._load_saved_success(path)
        if saved is None or saved.request_fingerprint != expected:
            return None
        raw_ref = _relative(path, project_root=self.project_root)
        if raw_ref not in page_state.raw_paths:
            page_state.raw_paths.append(raw_ref)
        self._save_checkpoint()
        return saved

    def _reopen_h010_category_403(
        self,
        category_key: str,
        page_state: RankingPageState,
    ) -> bool:
        """Reopen exactly the approved first-page 403 once.

        A permanent failure is normally terminal.  H-010 is a deliberately
        narrow exception backed by the immutable 403 envelope from the first
        supervised attempt.  A second failure increments ``attempts`` to two,
        so this predicate can never reopen it again.
        """

        if not self.allow_browser_fallback or self.retry_product_403_browser:
            return False
        if category_key != CATALOG_CATEGORY_KEYS[0] or page_state.page != 1:
            return False
        if page_state.status is not StageStatus.PERMANENT_FAILED:
            return False
        if page_state.attempts != 1 or page_state.last_error != "HTTP 403":
            return False

        category = self.config.catalog_scope.categories[category_key]
        base_id = ranking_raw_id(category.id, page_state.page)
        filename_pattern = re.compile(
            rf"^{re.escape(base_id)}_http403_[0-9a-f]{{12}}\.json$"
        )
        expected_root = (self.raw_root / "oliveyoung").resolve()
        for raw_ref in page_state.raw_paths:
            path = Path(raw_ref)
            if not path.is_absolute():
                path = self.project_root / path
            path = path.resolve()
            try:
                path.relative_to(expected_root)
            except ValueError:
                continue
            filename_match = filename_pattern.fullmatch(path.name)
            if filename_match is None:
                continue
            value = read_json(path, None)
            if not isinstance(value, Mapping):
                continue
            meta = value.get("_meta")
            if not isinstance(meta, Mapping):
                continue
            params = meta.get("params")
            query = params.get("query") if isinstance(params, Mapping) else None
            if not isinstance(query, Mapping):
                continue
            try:
                raw_page = int(meta.get("page", 0))
                query_page = int(query.get("pageIdx", 0))
            except (TypeError, ValueError):
                continue
            digest = str(meta.get("payload_sha256", ""))
            digest_suffix = path.stem.rsplit("_", 1)[-1]
            if (
                meta.get("status") != 403
                or meta.get("method") != "GET"
                or raw_page != page_state.page
                or str(query.get("dispCatNo")) != category.id
                or query_page != page_state.page
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or not digest.startswith(digest_suffix)
            ):
                continue
            page_state.status = StageStatus.PENDING
            page_state.last_error = None
            if "h010_visible_browser_retry" not in page_state.warnings:
                page_state.warnings.append("h010_visible_browser_retry")
            self._save_checkpoint()
            logger.info(
                "H-010 승인에 따라 {} page {}의 403을 브라우저 1회 재시도로 재개",
                category_key,
                page_state.page,
            )
            return True
        return False

    def _verified_review_406_raw(
        self,
        product_id: str,
        state: StageState,
        *,
        stage: str,
        require_first_attempt_state: bool = True,
    ) -> bool:
        """Prove that a terminal first-attempt 406 belongs to this product/stage."""

        if require_first_attempt_state:
            if (
                state.status is not StageStatus.PERMANENT_FAILED
                or state.attempts != 1
                or state.last_error != "HTTP 406"
                or state.page != 1
            ):
                return False
        elif state.attempts < 1:
            return False
        if stage == "review_stats":
            raw_id = f"{product_id}_stats"
            expected_method = "GET"
            expected_url = self._endpoint_url("review_stats").format(
                product_id=product_id
            )
        elif stage == "reviews":
            raw_id = product_id
            expected_method = "POST"
            expected_url = self._endpoint_url("review_cursor_current")
        else:
            raise ValueError(f"unsupported review 406 stage: {stage}")

        filename_pattern = re.compile(
            rf"^{re.escape(raw_id)}_http406_[0-9a-f]{{12}}\.json$"
        )
        expected_root = (self.raw_root / "oliveyoung").resolve()
        for raw_ref in state.raw_paths:
            path = Path(raw_ref)
            if not path.is_absolute():
                path = self.project_root / path
            path = path.resolve()
            try:
                path.relative_to(expected_root)
            except ValueError:
                continue
            if filename_pattern.fullmatch(path.name) is None:
                continue
            value = read_json(path, None)
            if not isinstance(value, Mapping):
                continue
            meta = value.get("_meta")
            if not isinstance(meta, Mapping):
                continue
            digest = str(meta.get("payload_sha256", ""))
            suffix = path.stem.rsplit("_", 1)[-1]
            if (
                meta.get("status") != 406
                or meta.get("method") != expected_method
                or meta.get("url") != expected_url
                or meta.get("page") != 1
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or not digest.startswith(suffix)
            ):
                continue
            params = meta.get("params")
            if not isinstance(params, Mapping):
                continue
            if stage == "reviews":
                request_json = params.get("json")
                if (
                    not isinstance(request_json, Mapping)
                    or request_json.get("goodsNumber") != product_id
                    or request_json.get("page") != 0
                ):
                    continue
            return True
        return False

    def _prepare_review_406_probe(self) -> OliveYoungRankingItem:
        """Atomically reopen only the first available product's two proven 406s."""

        if not self.checkpoint.product_order:
            raise ValueError("review 406 probe requires an existing completed catalog order")
        product_id = self.checkpoint.product_order[0]
        product_state = self.checkpoint.products.get(product_id)
        if product_state is None or not any(
            not membership.is_temporarily_sold_out
            for membership in product_state.memberships
        ):
            raise ValueError("first catalog product is not proven available")
        if not self._verified_review_406_raw(
            product_id, product_state.review_stats, stage="review_stats"
        ) or not self._verified_review_406_raw(
            product_id, product_state.reviews, stage="reviews"
        ):
            raise ValueError(
                "first product does not have both eligible first-attempt HTTP 406 envelopes"
            )

        for state in (product_state.review_stats, product_state.reviews):
            state.status = StageStatus.PENDING
            state.last_error = None
        self._save_checkpoint()
        items = self._catalog_items_from_interim()
        if not items or items[0].source_product_id != product_id:
            raise ValueError("first catalog product is absent from the active interim job")
        return items[0]

    def _verified_first_product_partial_reviews(
        self,
        product_id: str,
        state: StageState,
    ) -> bool:
        """Verify the saved 10-review page and its cursor before continuing to 20."""

        existing_count = self._existing_review_count(product_id)
        page_size = self.config.catalog_scope.review_page_size
        if (
            state.status is not StageStatus.SUCCESS
            or state.attempts < 1
            or existing_count != page_size
            or state.collected != existing_count
            or state.page != 2
            or state.page_offset != 0
            or not state.has_next
            or state.next_cursor_id is None
            or state.warnings
            or state.implementation_version != PARSER_VERSION
        ):
            return False
        saved = self._saved_success_response(state, page=1)
        if saved is None:
            return False
        endpoint = self.config.endpoints["review_cursor_current"]
        url = self._endpoint_url("review_cursor_current")
        request_body = build_review_request(product_id, 1, None, None, None)
        try:
            self._validate_cached_review_request(
                saved,
                endpoint=endpoint,
                url=url,
                request_body=request_body,
            )
            body = json.loads(saved.body)
            if not isinstance(body, Mapping):
                return False
            continuation = continuation_from_response(body)
        except (TypeError, ValueError, json.JSONDecodeError):
            return False
        return bool(
            continuation is not None
            and continuation.cursor_id == state.next_cursor_id
            and continuation.cursor_score == state.next_cursor_score
            and continuation.cursor_count == state.next_cursor_count
        )

    def _prepare_review_406_batch(self) -> list[OliveYoungRankingItem]:
        """Atomically validate and reopen only the approved review-stage batch."""

        if not self.checkpoint.categories or not all(
            state.complete for state in self.checkpoint.categories.values()
        ):
            raise ValueError("review 406 batch requires a completed catalog checkpoint")
        if len(self.checkpoint.product_order) < self.product_batch_limit:
            raise ValueError("review 406 batch exceeds the completed catalog order")

        selected = self._catalog_items_from_interim()[: self.product_batch_limit]
        if len(selected) != self.product_batch_limit:
            raise ValueError("review 406 batch cannot resolve its exact selected product set")

        reopen: list[StageState] = []
        resumable_statuses = {StageStatus.PENDING, StageStatus.RETRYABLE_FAILED}
        acceptable_stats = {StageStatus.SUCCESS, StageStatus.WARNING}
        for position, item in enumerate(selected):
            product_id = item.source_product_id
            product_state = self.checkpoint.products.get(product_id)
            if product_state is None or not any(
                not membership.is_temporarily_sold_out
                for membership in product_state.memberships
            ):
                raise ValueError(
                    f"review 406 batch product is not proven available: {product_id}"
                )

            stats = product_state.review_stats
            if stats.status is StageStatus.PERMANENT_FAILED:
                if not self._verified_review_406_raw(
                    product_id,
                    stats,
                    stage="review_stats",
                ):
                    raise ValueError(
                        f"review stats lacks eligible first-attempt 406 evidence: {product_id}"
                    )
                reopen.append(stats)
            elif stats.status in resumable_statuses:
                if (
                    stats.implementation_version != _REVIEW_406_BATCH_RETRY_VERSION
                    or not self._verified_review_406_raw(
                        product_id,
                        stats,
                        stage="review_stats",
                        require_first_attempt_state=False,
                    )
                ):
                    raise ValueError(
                        f"review stats is not a verified batch resume state: {product_id}"
                    )
            elif stats.status not in acceptable_stats:
                raise ValueError(f"unsupported review stats state: {product_id}")

            reviews = product_state.reviews
            if reviews.status is StageStatus.PERMANENT_FAILED:
                if not self._verified_review_406_raw(
                    product_id,
                    reviews,
                    stage="reviews",
                ):
                    raise ValueError(
                        f"reviews lacks eligible first-attempt 406 evidence: {product_id}"
                    )
                reopen.append(reviews)
            elif reviews.status in resumable_statuses:
                if (
                    reviews.implementation_version
                    not in {_REVIEW_406_BATCH_RETRY_VERSION, PARSER_VERSION}
                    or not self._verified_review_406_raw(
                        product_id,
                        reviews,
                        stage="reviews",
                        require_first_attempt_state=False,
                    )
                ):
                    raise ValueError(
                        f"reviews is not a verified batch resume state: {product_id}"
                    )
            elif reviews.status is StageStatus.SUCCESS:
                existing_count = self._existing_review_count(product_id)
                source_exhausted = (
                    existing_count == reviews.collected and not reviews.has_next
                )
                quota_met = existing_count >= self.review_limit
                approved_partial = (
                    position == 0
                    and self._verified_first_product_partial_reviews(product_id, reviews)
                )
                if not (source_exhausted or quota_met or approved_partial):
                    raise ValueError(
                        f"successful reviews cannot safely resume to the approved quota: {product_id}"
                    )
            else:
                raise ValueError(f"unsupported reviews state: {product_id}")

        # No checkpoint mutation occurs until every selected product and raw
        # envelope has passed.  One atomic checkpoint replace precedes any HTTP.
        for state in reopen:
            state.status = StageStatus.PENDING
            state.last_error = None
            state.implementation_version = _REVIEW_406_BATCH_RETRY_VERSION
        if reopen:
            self._save_checkpoint()
        self._review_batch_preflight_passed = True
        return selected

    def _verified_review_date_success_raw(
        self,
        product_id: str,
        state: StageState,
    ) -> SavedRawResponse | None:
        """Return the exact page-1 POST 200 that triggered the 0.2.1 date bug."""

        if (
            state.status is not StageStatus.WARNING
            or state.attempts != 2
            or state.collected != 0
            or state.page != 2
            or state.page_offset != 0
            or state.has_next
            or "review_item_invalid" not in state.warnings
        ):
            return None
        if self._existing_review_count(product_id) != 0:
            return None
        endpoint = self.config.endpoints["review_cursor_current"]
        method = str(endpoint["method"])
        url = self._endpoint_url("review_cursor_current")
        request_body = build_review_request(product_id, 1, None, None, None)
        request_context = self._review_request_context(request_body)
        expected_fingerprint = stable_json_hash(
            {
                "method": method,
                "url": url,
                "params": {},
                "json": request_body,
                "context": request_context,
            }
        )
        expected_root = (self.raw_root / "oliveyoung").resolve()
        for raw_ref in reversed(state.raw_paths):
            path = Path(raw_ref)
            if not path.is_absolute():
                path = self.project_root / path
            path = path.resolve()
            try:
                path.relative_to(expected_root)
            except ValueError:
                continue
            if path.name != f"{product_id}.json":
                continue
            envelope = read_json(path, None)
            if not isinstance(envelope, Mapping):
                continue
            meta = envelope.get("_meta")
            body = envelope.get("_body")
            if not isinstance(meta, Mapping) or not isinstance(body, str):
                continue
            params = meta.get("params")
            digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
            if (
                meta.get("status") != 200
                or meta.get("method") != method
                or meta.get("url") != url
                or meta.get("page") != 1
                or not isinstance(params, Mapping)
                or params.get("query") != {}
                or params.get("json") != request_body
                or params.get("context") != request_context
                or meta.get("payload_sha256") != digest
                or meta.get("request_fingerprint") != expected_fingerprint
            ):
                continue
            saved = self._load_saved_success(path)
            if saved is not None:
                return saved
        return None

    def _prepare_review_date_reparse_probe(
        self,
    ) -> tuple[OliveYoungRankingItem, SavedRawResponse]:
        """Reopen only the first product's proven 0.2.1 dotted-date warning."""

        if not self.checkpoint.product_order:
            raise ValueError("review date reparse probe requires a completed catalog order")
        product_id = self.checkpoint.product_order[0]
        product_state = self.checkpoint.products.get(product_id)
        if product_state is None or not any(
            not membership.is_temporarily_sold_out
            for membership in product_state.memberships
        ):
            raise ValueError("first catalog product is not proven available")
        saved = self._verified_review_date_success_raw(product_id, product_state.reviews)
        if saved is None:
            raise ValueError(
                "first product lacks the exact eligible page-1 POST 200 date-warning state"
            )
        items = self._catalog_items_from_interim()
        if not items or items[0].source_product_id != product_id:
            raise ValueError("first catalog product is absent from the active interim job")

        state = product_state.reviews
        state.status = StageStatus.PENDING
        state.last_error = None
        state.page = 1
        state.page_offset = 0
        state.next_cursor_id = None
        state.next_cursor_score = None
        state.next_cursor_count = None
        state.has_next = True
        state.collected = 0
        state.warnings = []
        self._save_checkpoint()
        return items[0], saved

    def _persist_listing_page(
        self,
        category_key: str,
        page_state: RankingPageState,
        saved: SavedRawResponse,
    ) -> None:
        category_config = self.config.catalog_scope.categories[category_key]
        category_state = self.checkpoint.categories[category_key]
        parsed = parse_category_page_html(
            saved.body,
            category_id=category_config.id,
            category_name=category_config.name,
            selectors=self.config.selectors["category_listing"],
            web_base=str(self.config.endpoints["web_base"]),
            product_path=str(self.config.endpoints["product"]["path"]),
            expected_page=page_state.page,
            expected_rows_per_page=self.config.catalog_scope.rows_per_page,
            expected_prd_sort=self.config.catalog_scope.sort_code,
        )
        if category_state.expected_total is None:
            category_state.expected_total = parsed.total_count
            category_state.expected_pages = parsed.total_pages
        elif (
            category_state.expected_total != parsed.total_count
            or category_state.expected_pages != parsed.total_pages
        ):
            raise ValueError("category total/page count changed during one catalog job")

        signature = stable_json_hash(
            [
                {"id": item.source_product_id, "sold_out": item.is_sold_out}
                for item in parsed.items
            ]
        )
        for other_page, other in category_state.pages.items():
            if (
                other_page != page_state.page
                and other.page_signature is not None
                and other.page_signature == signature
            ):
                raise ValueError(
                    f"category {category_key} repeated the same product page signature"
                )
        existing_ids = {
            product_id
            for other_page, other in category_state.pages.items()
            if other_page != page_state.page
            for product_id in other.product_ids
        }
        overlap = sorted(
            existing_ids.intersection(item.source_product_id for item in parsed.items)
        )
        if overlap:
            raise ValueError(
                f"category {category_key} has {len(overlap)} product IDs repeated "
                "across response pages"
            )

        raw_ref = _relative(saved.path, project_root=self.project_root)
        rows: list[dict[str, Any]] = []
        for item in parsed.items:
            rows.append(
                {
                    **item.model_dump(mode="json"),
                    "category_key": category_key,
                    "job_id": self.checkpoint.job_id,
                    "job_fingerprint": self.checkpoint.job_fingerprint,
                    "raw_ref": raw_ref,
                    "payload_sha256": saved.payload_sha256,
                    "parser_version": PARSER_VERSION,
                    "parsed_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            product_state = self.checkpoint.products.setdefault(
                item.source_product_id, ProductCrawlStateV2()
            )
            membership = ProductCategoryMembership(
                category_key=category_key,
                source_category_id=category_config.id,
                page=parsed.page,
                response_rank=item.page_rank or 1,
                category_rank=item.global_rank or item.rank,
                is_temporarily_sold_out=item.is_sold_out,
            )
            if membership not in product_state.memberships:
                product_state.memberships.append(membership)

        self._append_jsonl(
            self.paths["interim_ranking"],
            rows,
            key_fields=(
                "job_fingerprint",
                "source_category_id",
                "page",
                "source_product_id",
                "payload_sha256",
            ),
        )
        page_state.raw_paths = list(dict.fromkeys([*page_state.raw_paths, raw_ref]))
        page_state.request_fingerprint = self._expected_listing_fingerprint(
            category_key, page_state.page
        )
        page_state.payload_sha256 = saved.payload_sha256
        page_state.page_signature = signature
        page_state.product_ids = [item.source_product_id for item in parsed.items]
        page_state.item_count = len(parsed.items)
        page_state.warnings = [warning.code for warning in parsed.warnings]
        page_state.last_error = None
        page_state.status = (
            StageStatus.WARNING if parsed.warnings else StageStatus.SUCCESS
        )
        for item in parsed.items:
            if item.source_product_id not in category_state.product_order:
                category_state.product_order.append(item.source_product_id)
        category_state.next_page = parsed.page + 1
        category_state.complete = False
        if parsed.page >= parsed.total_pages:
            self._validate_category_completion(category_key)
            category_state.complete = True
        self._record_warnings(
            parsed.warnings,
            stage="category_listing",
            source_product_id=None,
            raw_path=saved.path,
        )
        self._save_checkpoint()

    def _validate_category_completion(self, category_key: str) -> None:
        """Prove that every advertised occurrence was captured exactly once."""

        state = self.checkpoint.categories[category_key]
        if state.expected_total is None or state.expected_pages is None:
            raise ValueError(f"category {category_key} has no advertised totals")
        expected_page_numbers = set(range(1, state.expected_pages + 1))
        if set(state.pages) != expected_page_numbers:
            missing = sorted(expected_page_numbers.difference(state.pages))
            raise ValueError(
                f"category {category_key} is missing response pages: {missing[:10]}"
            )
        allowed = {StageStatus.SUCCESS, StageStatus.WARNING}
        unfinished = sorted(
            number for number, page in state.pages.items() if page.status not in allowed
        )
        if unfinished:
            raise ValueError(
                f"category {category_key} has unfinished response pages: {unfinished[:10]}"
            )
        occurrences = [
            product_id
            for number in sorted(state.pages)
            for product_id in state.pages[number].product_ids
        ]
        unique_count = len(set(occurrences))
        if len(occurrences) != state.expected_total or unique_count != state.expected_total:
            raise ValueError(
                f"category {category_key} completeness mismatch: "
                f"advertised={state.expected_total}, occurrences={len(occurrences)}, "
                f"unique={unique_count}"
            )
        if state.product_order != list(dict.fromkeys(occurrences)):
            raise ValueError(
                f"category {category_key} product order differs from completed pages"
            )

    def _collect_category(self, category_key: str) -> None:
        category_config = self.config.catalog_scope.categories[category_key]
        category_state = self.checkpoint.categories[category_key]
        while not category_state.complete:
            completed_statuses = {StageStatus.SUCCESS, StageStatus.WARNING}
            unfinished_earlier = sorted(
                page_number
                for page_number, saved_state in category_state.pages.items()
                if page_number < category_state.next_page
                and saved_state.status not in completed_statuses
            )
            # A crash or Windows file-lock error can happen after an immutable
            # page and its JSONL rows are committed but before the success
            # checkpoint is replaced.  Replay that cached raw before advancing.
            page = unfinished_earlier[0] if unfinished_earlier else category_state.next_page
            if category_state.expected_pages is not None and page > category_state.expected_pages:
                self._validate_category_completion(category_key)
                category_state.complete = True
                self._save_checkpoint()
                break
            page_state = category_state.pages.setdefault(page, RankingPageState(page=page))
            if page_state.status in {StageStatus.SUCCESS, StageStatus.WARNING}:
                category_state.next_page = page + 1
                if category_state.expected_pages is not None and page >= category_state.expected_pages:
                    self._validate_category_completion(category_key)
                    category_state.complete = True
                self._save_checkpoint()
                continue
            if page_state.status is StageStatus.PERMANENT_FAILED:
                if not self._reopen_h010_category_403(category_key, page_state):
                    raise RuntimeError(
                        f"category {category_key} page {page} has a permanent failure; "
                        "start an explicit new job after correcting the contract"
                    )
            params, method, url, context = self._listing_request(category_key, page)
            try:
                saved = self._cached_listing_response(category_key, page_state)
                if saved is None:
                    page_state.attempts += 1
                    response = self.client.request(
                        method,
                        url,
                        params=params,
                        allow_browser_fallback=(
                            category_key == CATALOG_CATEGORY_KEYS[0]
                            and page == 1
                            and self._allow_browser_fallback("category_listing")
                        ),
                    )
                    raw = archive_response(
                        response,
                        kind=RawKind.RANKING,
                        id=ranking_raw_id(category_config.id, page),
                        page=page,
                        root=self.raw_root,
                        request_context=context,
                    )
                    raw_ref = _relative(raw.path, project_root=self.project_root)
                    if raw_ref not in page_state.raw_paths:
                        page_state.raw_paths.append(raw_ref)
                    self._save_checkpoint()
                    saved = self._load_saved_success(raw.path)
                    if saved is None:
                        raise ValueError("committed category raw is not a valid 2xx snapshot")
                    expected = self._expected_listing_fingerprint(category_key, page)
                    if saved.request_fingerprint != expected:
                        raise ValueError(
                            "saved category raw request fingerprint differs from active contract"
                        )
                self._persist_listing_page(category_key, page_state, saved)
            except Exception as exc:
                page_state.status = self._failure_status(exc)
                page_state.last_error = str(exc)[:500]
                self._archive_http_failure(
                    exc,
                    kind=RawKind.RANKING,
                    id=ranking_raw_id(category_config.id, page),
                    page=page,
                    state=page_state,  # structurally compatible checkpoint state
                )
                self._record_failure(category_config.id, "category_listing", exc)
                self._save_checkpoint()
                raise

    def _rebuild_global_product_order(self) -> None:
        order: list[str] = []
        for category_key in CATALOG_CATEGORY_KEYS:
            for product_id in self.checkpoint.categories[category_key].product_order:
                if product_id in order:
                    continue
                state = self.checkpoint.products[product_id]
                if any(
                    not membership.is_temporarily_sold_out
                    for membership in state.memberships
                ):
                    order.append(product_id)
        self.checkpoint.product_order = order
        self._save_checkpoint()

    def _catalog_items_from_interim(self) -> list[OliveYoungRankingItem]:
        wanted = set(self.checkpoint.product_order)
        rows: dict[str, OliveYoungRankingItem] = {}
        path = self.paths["interim_ranking"]
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                raw = json.loads(line)
                product_id = str(raw.get("source_product_id") or "")
                if (
                    raw.get("job_fingerprint") != self.checkpoint.job_fingerprint
                    or product_id not in wanted
                    or raw.get("is_sold_out") is True
                    or product_id in rows
                ):
                    continue
                fields = {
                    key: raw[key]
                    for key in OliveYoungRankingItem.model_fields
                    if key in raw
                }
                rows[product_id] = OliveYoungRankingItem.model_validate(fields)
        missing = [product_id for product_id in self.checkpoint.product_order if product_id not in rows]
        if missing:
            raise ValueError(
                f"catalog checkpoint references {len(missing)} products absent from its interim job"
            )
        return [rows[product_id] for product_id in self.checkpoint.product_order]

    def _product_batch_is_complete(self, product_id: str) -> bool:
        """Return whether every stage required by this invocation finished safely."""

        state = self.checkpoint.products[product_id]
        acceptable_metadata = {StageStatus.SUCCESS, StageStatus.WARNING}
        if state.detail.status not in acceptable_metadata:
            return False
        if state.article.status is not StageStatus.SUCCESS:
            return False
        if state.review_stats.status not in acceptable_metadata:
            return False
        if state.reviews.status is not StageStatus.SUCCESS:
            return False
        if self.download_images and state.image.status is not StageStatus.SUCCESS:
            return False
        return True

    @staticmethod
    def _expansion_stage_is_resumable(
        state: StageState,
        *,
        allow_warning: bool,
    ) -> bool:
        """Accept only untouched, retryable, or already complete stage states."""

        accepted = {
            StageStatus.PENDING,
            StageStatus.RETRYABLE_FAILED,
            StageStatus.SUCCESS,
        }
        if allow_warning:
            accepted.add(StageStatus.WARNING)
        return state.status in accepted

    def _existing_product_meets_expansion_prerequisite(self, product_id: str) -> bool:
        """Require a completed product plus a proven review quota/exhaustion state."""

        if not self._product_batch_is_complete(product_id):
            return False
        review_state = self.checkpoint.products[product_id].reviews
        existing_reviews = self._existing_review_count(product_id)
        return bool(
            existing_reviews >= self.review_limit
            or (
                review_state.status is StageStatus.SUCCESS
                and review_state.collected == existing_reviews
                and not review_state.has_next
            )
        )

    @staticmethod
    def _stage_is_untouched(state: StageState) -> bool:
        """Return whether a downstream stage is still its exact default state."""

        return state.model_dump(mode="json") == StageState().model_dump(mode="json")

    def _verified_product_detail_403_raw(
        self,
        product_id: str,
        state: StageState,
    ) -> bool:
        """Verify one immutable product-detail GET 403 down to its body digest."""

        raw_id = product_id
        filename_pattern = re.compile(
            rf"^{re.escape(raw_id)}_http403_[0-9a-f]{{12}}\.json$"
        )
        expected_root = (self.raw_root / "oliveyoung").resolve()
        request_url = self._endpoint_url("product")
        expected_url = f"{request_url}?goodsNo={product_id}"
        expected_request_fingerprint = stable_json_hash(
            {
                "method": "GET",
                "url": request_url,
                "params": {"goodsNo": product_id},
                "json": None,
                "context": {"failed_status": 403},
            }
        )
        for raw_ref in state.raw_paths:
            path = Path(raw_ref)
            if not path.is_absolute():
                path = self.project_root / path
            path = path.resolve()
            try:
                path.relative_to(expected_root)
            except ValueError:
                continue
            if filename_pattern.fullmatch(path.name) is None:
                continue
            value = read_json(path, None)
            if not isinstance(value, Mapping):
                continue
            meta = value.get("_meta")
            body = value.get("_body")
            if not isinstance(meta, Mapping) or not isinstance(body, str):
                continue
            params = meta.get("params")
            query = params.get("query") if isinstance(params, Mapping) else None
            context = params.get("context") if isinstance(params, Mapping) else None
            if not isinstance(query, Mapping) or not isinstance(context, Mapping):
                continue
            response_headers = meta.get("response_headers")
            if not isinstance(response_headers, Mapping):
                continue
            cf_mitigated = next(
                (
                    str(value)
                    for key, value in response_headers.items()
                    if str(key).casefold() == "cf-mitigated"
                ),
                "",
            )
            digest = str(meta.get("payload_sha256") or "")
            suffix = path.stem.rsplit("_", 1)[-1]
            body_digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
            if (
                isinstance(meta.get("page"), bool)
                or meta.get("status") != 403
                or meta.get("method") != "GET"
                or meta.get("url") != expected_url
                or meta.get("page") != 1
                or meta.get("request_fingerprint")
                != expected_request_fingerprint
                or query != {"goodsNo": product_id}
                or params.get("json") is not None
                or context != {"failed_status": 403}
                or cf_mitigated.casefold() != "challenge"
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or digest != body_digest
                or not digest.startswith(suffix)
            ):
                continue
            return True
        return False

    def _prepare_h013_product_403_retry(
        self,
        selected: list[OliveYoungRankingItem],
    ) -> None:
        """Atomically reopen only the configured leading verified 403 states."""

        authorized = selected[: self.expansion_verified_403_reopen_limit]
        if len(authorized) != self.expansion_verified_403_reopen_limit:
            raise ValueError("H-013 verified reopen limit exceeds the expansion slice")

        reopen: list[StageState] = []
        for item in authorized:
            product_id = item.source_product_id
            product_state = self.checkpoint.products[product_id]
            detail = product_state.detail
            if not self._verified_product_detail_403_raw(product_id, detail):
                raise ValueError(
                    f"H-013 product lacks its verified immutable detail 403: {product_id}"
                )

            downstream = (
                product_state.article,
                product_state.review_stats,
                product_state.reviews,
                product_state.image,
            )
            if detail.status is StageStatus.PERMANENT_FAILED:
                if detail.attempts != 1 or detail.last_error != "HTTP 403":
                    raise ValueError(
                        f"H-013 cannot reopen a second permanent detail failure: {product_id}"
                    )
                if len(detail.raw_paths) != 1:
                    raise ValueError(
                        "H-013 initial permanent detail failure requires exactly "
                        f"one raw path: {product_id}"
                    )
                if not all(self._stage_is_untouched(stage) for stage in downstream):
                    raise ValueError(
                        f"H-013 detail failure has touched downstream stages: {product_id}"
                    )
                reopen.append(detail)
            elif detail.status in {
                StageStatus.PENDING,
                StageStatus.RETRYABLE_FAILED,
            }:
                if (
                    _H013_PRODUCT_403_RETRY_MARKER not in detail.warnings
                    or detail.attempts < 1
                    or not all(self._stage_is_untouched(stage) for stage in downstream)
                ):
                    raise ValueError(
                        f"H-013 detail is not a marked resume state: {product_id}"
                    )
            elif detail.status not in {StageStatus.SUCCESS, StageStatus.WARNING}:
                raise ValueError(f"H-013 detail state is not resumable: {product_id}")

        # No state changes until both configured products and all downstream
        # stages have passed. One atomic checkpoint replace precedes any HTTP.
        for detail in reopen:
            detail.status = StageStatus.PENDING
            detail.last_error = None
            if _H013_PRODUCT_403_RETRY_MARKER not in detail.warnings:
                detail.warnings.append(_H013_PRODUCT_403_RETRY_MARKER)
        if reopen:
            self._save_checkpoint()

    def _prepare_cumulative_50_expansion(self) -> list[OliveYoungRankingItem]:
        """Validate the existing 20 and resolve exactly catalog positions 20:50.

        This preflight is deliberately read-only.  A failed assertion must not
        update ``checkpoint.updated_at`` or issue a category/product request.
        """

        if not self.checkpoint.categories or not all(
            state.complete for state in self.checkpoint.categories.values()
        ):
            raise ValueError("cumulative-50 expansion requires completed category listings")
        if len(self.checkpoint.product_order) < self.expansion_target_limit:
            raise ValueError("cumulative-50 expansion exceeds the completed catalog order")

        items = self._catalog_items_from_interim()
        prior = items[: self.expansion_previous_limit]
        selected = items[
            self.expansion_previous_limit : self.expansion_target_limit
        ]
        if len(prior) != self.expansion_previous_limit:
            raise ValueError("cumulative-50 expansion cannot resolve the existing product set")
        expected_new = self.expansion_target_limit - self.expansion_previous_limit
        if len(selected) != expected_new:
            raise ValueError("cumulative-50 expansion cannot resolve its exact new product set")

        for item in prior:
            product_id = item.source_product_id
            state = self.checkpoint.products.get(product_id)
            if state is None or not self._existing_product_meets_expansion_prerequisite(
                product_id
            ):
                raise ValueError(
                    f"cumulative-50 expansion prerequisite product is incomplete: {product_id}"
                )

        for position, item in enumerate(selected):
            product_id = item.source_product_id
            state = self.checkpoint.products.get(product_id)
            if state is None or not any(
                not membership.is_temporarily_sold_out
                for membership in state.memberships
            ):
                raise ValueError(
                    f"cumulative-50 expansion product is not proven available: {product_id}"
                )
            stage_rules = (
                ("detail", state.detail, True),
                ("article", state.article, False),
                ("review_stats", state.review_stats, True),
                ("reviews", state.reviews, False),
                ("image", state.image, False),
            )
            for stage_name, stage, allow_warning in stage_rules:
                h013_verified_detail_candidate = bool(
                    self.retry_product_403_browser
                    and stage_name == "detail"
                    and position < self.expansion_verified_403_reopen_limit
                    and stage.status is StageStatus.PERMANENT_FAILED
                )
                if h013_verified_detail_candidate:
                    continue
                if not self._expansion_stage_is_resumable(
                    stage,
                    allow_warning=allow_warning,
                ):
                    raise ValueError(
                        "cumulative-50 expansion product has a non-resumable "
                        f"{stage_name} stage: {product_id}"
                    )

        if self.retry_product_403_browser:
            self._prepare_h013_product_403_retry(selected)
        self._expansion_preflight_passed = True
        return selected

    def _process_cumulative_expansion_product(
        self,
        item: OliveYoungRankingItem,
    ) -> bool:
        """Run one new product as a strict prerequisite chain."""

        state = self.checkpoint.products[item.source_product_id]
        acceptable_metadata = {StageStatus.SUCCESS, StageStatus.WARNING}

        self._collect_detail(item, state.detail)
        if state.detail.status not in acceptable_metadata:
            return False
        self._collect_article(item, state.article)
        if state.article.status is not StageStatus.SUCCESS:
            return False
        self._collect_review_stats(item, state.review_stats)
        if state.review_stats.status not in acceptable_metadata:
            return False
        self._collect_reviews(item, state.reviews)
        if state.reviews.status is not StageStatus.SUCCESS:
            return False
        self._collect_image(item, state.image)
        return self._product_batch_is_complete(item.source_product_id)

    def _strict_official_article_complete(self, product_id: str) -> bool:
        """Require an active complete article using one incremental JSONL index."""

        self._refresh_article_indexes()
        state = self.checkpoint.products[product_id].article
        return bool(
            state.status is StageStatus.SUCCESS
            and state.raw_paths
            and product_id in self._strict_article_ids
        )

    def _refresh_article_indexes(self) -> None:
        """Index append-only article rows once, then consume only appended bytes."""

        path = self.paths["interim_product_articles"]
        if not path.is_file():
            self._article_rows_by_product = {}
            self._strict_article_ids = set()
            self._strict_article_offset = 0
            return
        cached_rows = getattr(self, "_article_rows_by_product", None)
        cached = getattr(self, "_strict_article_ids", None)
        offset = getattr(self, "_strict_article_offset", 0)
        if cached_rows is None or cached is None or path.stat().st_size < offset:
            cached_rows = {}
            cached = set()
            offset = 0
        with path.open("rb") as handle:
            handle.seek(offset)
            for raw_line in handle:
                if not raw_line.strip():
                    continue
                try:
                    row = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if not isinstance(row, Mapping):
                    continue
                row_product_id = str(row.get("source_product_id") or "")
                raw_ref = row.get("raw_ref")
                ingredients = row.get("ingredients_raw")
                raw_path = Path(str(raw_ref or ""))
                if raw_ref and not raw_path.is_absolute():
                    raw_path = self.project_root / raw_path
                if (
                    row_product_id
                    and row.get("parser_version") in _COMPATIBLE_ARTICLE_PARSERS
                    and isinstance(ingredients, str)
                    and ingredients.strip()
                    and "\ufffd" not in ingredients
                    and isinstance(raw_ref, str)
                    and raw_ref
                    and raw_path.is_file()
                ):
                    cached_rows[row_product_id] = row
                product_state = self.checkpoint.products.get(row_product_id)
                if (
                    product_state is None
                    or row.get("raw_ref") not in set(product_state.article.raw_paths)
                    or row.get("content_origin") != "official_product_notice"
                ):
                    continue
                required = (
                    row.get("volume"),
                    row.get("ingredients_raw"),
                    row.get("functional_claims_raw"),
                )
                if all(isinstance(value, str) and value.strip() for value in required):
                    cached.add(row_product_id)
                else:
                    cached.discard(row_product_id)
            offset = handle.tell()
        self._strict_article_ids = cached
        self._article_rows_by_product = cached_rows
        self._strict_article_offset = offset

    def _existing_article_record(
        self, source_product_id: str
    ) -> Mapping[str, Any] | None:
        """O(1) catalog override of the legacy reverse full-file scan."""

        self._refresh_article_indexes()
        return self._article_rows_by_product.get(source_product_id)

    def _ingredient_scope_rules(self) -> dict[str, Any]:
        return self.config.catalog_ingredients.scope_exclusion_rules.model_dump(
            mode="python"
        )

    def _ingredient_scope_policy_fingerprint(self) -> str:
        return stable_json_hash(
            {
                "policy_version": _INGREDIENT_SCOPE_POLICY_VERSION,
                "rules": self.config.catalog_ingredients.scope_exclusion_rules.model_dump(
                    mode="json"
                ),
            }
        )

    def _scope_raw_envelope(
        self,
        raw_ref: str,
        *,
        filename_pattern: re.Pattern[str],
    ) -> tuple[SavedRawResponse, Mapping[str, Any]] | None:
        path = Path(raw_ref)
        if not path.is_absolute():
            path = self.project_root / path
        path = path.resolve()
        try:
            path.relative_to((self.raw_root / "oliveyoung").resolve())
        except ValueError:
            return None
        if filename_pattern.fullmatch(path.name) is None:
            return None
        saved = self._load_saved_success(path)
        value = read_json(path, None)
        if saved is None or not isinstance(value, Mapping):
            return None
        meta = value.get("_meta")
        digest = hashlib.sha256(saved.body.encode("utf-8")).hexdigest()
        if (
            not isinstance(meta, Mapping)
            or not re.fullmatch(r"[0-9a-f]{64}", saved.payload_sha256)
            or digest != saved.payload_sha256
            or saved.page != 1
        ):
            return None
        response_headers = meta.get("response_headers")
        if isinstance(response_headers, Mapping) and any(
            str(key).casefold() == "cf-mitigated"
            and str(header_value).casefold() == "challenge"
            for key, header_value in response_headers.items()
        ):
            return None
        challenge_text = saved.body.casefold()
        if any(
            marker in challenge_text
            for marker in ("just a moment...", "cf-chl-", "challenge-platform")
        ):
            return None
        return saved, meta

    def _verified_scope_detail_raw(
        self,
        product_id: str,
        raw_ref: str,
    ) -> SavedRawResponse | None:
        loaded = self._scope_raw_envelope(
            raw_ref,
            filename_pattern=re.compile(
                rf"^{re.escape(product_id)}(?:_snapshot_[0-9a-f]{{12}})?\.json$"
            ),
        )
        if loaded is None:
            return None
        saved, meta = loaded
        params = meta.get("params")
        request_url = self._endpoint_url("product")
        expected_fingerprint = stable_json_hash(
            {
                "method": "GET",
                "url": request_url,
                "params": {"goodsNo": product_id},
                "json": None,
                "context": None,
            }
        )
        observed_url = urlsplit(saved.url)
        expected_url = urlsplit(request_url)
        if (
            not isinstance(params, Mapping)
            or meta.get("method") != "GET"
            or (observed_url.scheme, observed_url.netloc, observed_url.path)
            != (expected_url.scheme, expected_url.netloc, expected_url.path)
            or parse_qs(observed_url.query) != {"goodsNo": [product_id]}
            or params.get("query") != {"goodsNo": product_id}
            or params.get("json") is not None
            or params.get("context") is not None
            or saved.request_fingerprint != expected_fingerprint
        ):
            return None
        return saved

    def _verified_scope_article_raw(
        self,
        product_id: str,
        raw_ref: str,
    ) -> SavedRawResponse | None:
        loaded = self._scope_raw_envelope(
            raw_ref,
            filename_pattern=re.compile(
                rf"^{re.escape(product_id)}_article_v2(?:_snapshot_[0-9a-f]{{12}})?\.json$"
            ),
        )
        if loaded is None:
            return None
        saved, meta = loaded
        product_state = self.checkpoint.products[product_id]
        request_body: dict[str, Any] | None = None
        for detail_ref in reversed(product_state.detail.raw_paths):
            detail_saved = self._verified_scope_detail_raw(product_id, detail_ref)
            if detail_saved is None:
                continue
            extracted = extract_product_article_request(
                detail_saved.body,
                source_product_id=product_id,
            )
            if extracted is not None:
                request_body = dict(extracted)
                break
        if request_body is None:
            return None
        request_url = self._endpoint_url("product_article")
        expected_context = {"content_origin": "official_product_notice"}
        expected_fingerprint = stable_json_hash(
            {
                "method": "POST",
                "url": request_url,
                "params": {},
                "json": request_body,
                "context": expected_context,
            }
        )
        params = meta.get("params")
        if (
            not isinstance(params, Mapping)
            or meta.get("method") != "POST"
            or saved.url != request_url
            or params.get("query") != {}
            or params.get("json") != request_body
            or params.get("context") != expected_context
            or saved.request_fingerprint != expected_fingerprint
        ):
            return None
        return saved

    def _derive_ingredient_scope_exclusion(
        self,
        product_id: str,
    ) -> IngredientScopeExclusion | None:
        """Derive one exclusion from immutable, strictly revalidated 200 raws."""

        product = self.checkpoint.products[product_id]
        rules = self._ingredient_scope_rules()
        decisions: list[IngredientScopeExclusion] = []
        for raw_ref in reversed(product.detail.raw_paths):
            basic = self._scope_raw_envelope(
                raw_ref,
                filename_pattern=re.compile(
                    rf"^{re.escape(product_id)}(?:_snapshot_[0-9a-f]{{12}})?\.json$"
                ),
            )
            if basic is None:
                continue
            basic_saved, _ = basic
            code = classify_product_detail_scope(basic_saved.body, rules=rules)
            if code is None:
                continue
            saved = self._verified_scope_detail_raw(product_id, raw_ref)
            if saved is None:
                raise ValueError(
                    f"ingredient scope detail evidence failed strict verification: {product_id}"
                )
            decisions.append(
                IngredientScopeExclusion(
                    reason=IngredientScopeExclusionReason.LATE_UNAVAILABLE,
                    evidence_stage="detail",
                    raw_ref=_relative(saved.path, project_root=self.project_root),
                    payload_sha256=saved.payload_sha256,
                    evidence_code=code,
                )
            )
        for raw_ref in reversed(product.article.raw_paths):
            basic = self._scope_raw_envelope(
                raw_ref,
                filename_pattern=re.compile(
                    rf"^{re.escape(product_id)}_article_v2(?:_snapshot_[0-9a-f]{{12}})?\.json$"
                ),
            )
            if basic is None:
                continue
            basic_saved, _ = basic
            try:
                body = json.loads(basic_saved.body)
            except json.JSONDecodeError:
                continue
            if not isinstance(body, Mapping):
                continue
            code, legal_class, material = classify_product_article_scope(
                body,
                rules=rules,
            )
            if code is None:
                continue
            saved = self._verified_scope_article_raw(product_id, raw_ref)
            if saved is None:
                raise ValueError(
                    f"ingredient scope article evidence failed strict verification: {product_id}"
                )
            reason = (
                IngredientScopeExclusionReason.LEGAL_NON_COSMETIC_MEDICAL_DEVICE
                if code == "article_legal_medical_device"
                else IngredientScopeExclusionReason.LEGAL_NON_COSMETIC_QUASI_DRUG
            )
            decisions.append(
                IngredientScopeExclusion(
                    reason=reason,
                    evidence_stage="article",
                    raw_ref=_relative(saved.path, project_root=self.project_root),
                    payload_sha256=saved.payload_sha256,
                    evidence_code=code,
                    legal_class_raw=legal_class,
                    material_composition_raw=material,
                )
            )
        unique = {decision.model_dump_json(): decision for decision in decisions}
        if len(unique) > 1:
            raise ValueError(
                f"conflicting immutable ingredient scope evidence: {product_id}"
            )
        return next(iter(unique.values()), None)

    def _ingredient_scope_value(
        self,
        exclusions: Mapping[str, IngredientScopeExclusion],
    ) -> DerivedIngredientScope:
        return DerivedIngredientScope(
            policy_version=_INGREDIENT_SCOPE_POLICY_VERSION,
            policy_fingerprint=self._ingredient_scope_policy_fingerprint(),
            product_order_sha256=stable_json_hash(self.checkpoint.product_order),
            target_limit=len(self.checkpoint.product_order),
            effective_target_count=len(self.checkpoint.product_order) - len(exclusions),
            exclusions=dict(exclusions),
        )

    def _ensure_ingredient_scope(
        self,
        *,
        commit: bool = True,
    ) -> DerivedIngredientScope:
        """Validate/migrate all saved evidence, then commit once or do nothing."""

        current = self.checkpoint.ingredient_scope
        if current is not None:
            expected_contract = self._ingredient_scope_value(current.exclusions)
            if (
                current.policy_version != expected_contract.policy_version
                or current.policy_fingerprint != expected_contract.policy_fingerprint
                or current.product_order_sha256
                != expected_contract.product_order_sha256
                or current.target_limit != expected_contract.target_limit
                or current.effective_target_count
                != expected_contract.effective_target_count
            ):
                raise ValueError("derived ingredient scope contract is stale")
            for product_id, expected in current.exclusions.items():
                observed = self._derive_ingredient_scope_exclusion(product_id)
                if observed != expected:
                    raise ValueError(
                        "derived ingredient scope evidence no longer verifies: "
                        f"{product_id}"
                    )

        exclusions = dict(current.exclusions) if current is not None else {}
        for product_id in self.checkpoint.product_order:
            observed = self._derive_ingredient_scope_exclusion(product_id)
            if observed is None:
                continue
            previous = exclusions.get(product_id)
            if previous is not None and previous != observed:
                raise ValueError(
                    f"derived ingredient scope conflicts with saved evidence: {product_id}"
                )
            exclusions[product_id] = observed
        derived = self._ingredient_scope_value(exclusions)
        self._prepared_ingredient_scope = derived
        if commit and current != derived:
            self.checkpoint.ingredient_scope = derived
            self._save_checkpoint()
        return derived

    def _commit_ingredient_scope_exclusion(self, product_id: str) -> bool:
        observed = self._derive_ingredient_scope_exclusion(product_id)
        if observed is None:
            return False
        current = self.checkpoint.ingredient_scope
        if current is None:
            raise RuntimeError("ingredient scope was not initialized by preflight")
        previous = current.exclusions.get(product_id)
        if previous is not None:
            if previous != observed:
                raise ValueError(
                    f"derived ingredient scope conflicts with saved evidence: {product_id}"
                )
            self._prepared_ingredient_scope = current
            return True
        exclusions = dict(current.exclusions)
        exclusions[product_id] = observed
        updated = self._ingredient_scope_value(exclusions)
        self.checkpoint.ingredient_scope = updated
        # Chunk gates call ``_ingredients_product_is_settled`` immediately
        # after this commit. Keep the preflight cache in lockstep so a newly
        # discovered exclusion is resolved in the same chunk, not one run late.
        self._prepared_ingredient_scope = updated
        self._save_checkpoint()
        return True

    def _ingredients_product_is_excluded(self, product_id: str) -> bool:
        # A live-like chunk can add exclusions after preflight. The committed
        # scope is therefore authoritative; the prepared value exists only for
        # a deferred, pre-network bounded-recovery compatibility path.
        scope = self.checkpoint.ingredient_scope or self._prepared_ingredient_scope
        return bool(scope is not None and product_id in scope.exclusions)

    def _ingredients_product_is_complete(self, product_id: str) -> bool:
        state = self.checkpoint.products[product_id]
        return bool(
            state.detail.status in {StageStatus.SUCCESS, StageStatus.WARNING}
            and state.detail.last_error is None
            and state.detail.raw_paths
            and self._strict_official_article_complete(product_id)
        )

    def _ingredients_product_is_settled(self, product_id: str) -> bool:
        return self._ingredients_product_is_excluded(
            product_id
        ) or self._ingredients_product_is_complete(product_id)

    def _first_pending_ingredients_item(
        self,
        items: list[OliveYoungRankingItem],
    ) -> OliveYoungRankingItem | None:
        """Return the first incomplete sellable product in the approved order."""

        for item in items[
            self.ingredients_completed_prefix : self.ingredients_target_limit
        ]:
            if not self._ingredients_product_is_settled(item.source_product_id):
                return item
        return None

    def _configure_ingredients_product_warm_url(self, product_id: str) -> None:
        """Bind an ingredients retry's single warm-up to one exact product page."""

        client_config = getattr(self.client, "config", None)
        if not isinstance(client_config, dict):
            raise ValueError(
                "ingredients retry client does not expose its bounded runtime config"
            )
        fallback = client_config.get("browser_fallback")
        if not isinstance(fallback, Mapping):
            raise ValueError("ingredients browser fallback runtime config is unavailable")
        bounded = dict(fallback)
        bounded["warm_url"] = (
            f"{self._endpoint_url('product')}?goodsNo={product_id}"
        )
        bounded["endpoint_allowlist"] = ["product"]
        bounded["max_bootstraps_per_run"] = 1
        client_config["browser_fallback"] = bounded

    def _prepare_h014_ingredients_403_retry(
        self,
        items: list[OliveYoungRankingItem],
        selected: list[OliveYoungRankingItem],
    ) -> None:
        """Verify and atomically reopen only the current first detail 403."""

        if self.ingredients_verified_403_reopen_limit != 1:
            raise ValueError("H-014 permits exactly one verified product 403 reopen")
        first_pending = self._first_pending_ingredients_item(items)
        if first_pending is None:
            raise ValueError("H-014 has no incomplete ingredients product to reopen")
        product_id = first_pending.source_product_id
        selected_ids = {item.source_product_id for item in selected}
        if product_id not in selected_ids:
            raise ValueError("H-014 first pending product is outside the configured target")
        expected_position = self.checkpoint.product_order.index(product_id)
        if (
            expected_position < self.ingredients_completed_prefix
            or items[expected_position].source_product_id != product_id
        ):
            raise ValueError("H-014 first pending product order is inconsistent")

        product_state = self.checkpoint.products[product_id]
        detail = product_state.detail
        downstream = (
            product_state.article,
            product_state.review_stats,
            product_state.reviews,
            product_state.image,
        )
        if len(detail.raw_paths) != 1:
            raise ValueError(
                f"H-014 initial detail 403 requires exactly one raw path: {product_id}"
            )
        if not self._verified_product_detail_403_raw(product_id, detail):
            raise ValueError(
                f"H-014 product lacks its verified immutable detail 403: {product_id}"
            )
        if not all(self._stage_is_untouched(stage) for stage in downstream):
            raise ValueError(
                f"H-014 detail failure has touched downstream stages: {product_id}"
            )

        should_reopen = False
        if detail.status is StageStatus.PERMANENT_FAILED:
            if (
                detail.attempts != 1
                or detail.last_error != "HTTP 403"
                or _H014_INGREDIENTS_403_RETRY_MARKER in detail.warnings
            ):
                raise ValueError(
                    f"H-014 cannot reopen a second detail failure: {product_id}"
                )
            should_reopen = True
        elif detail.status is StageStatus.PENDING:
            if (
                detail.attempts != 1
                or detail.last_error is not None
                or _H014_INGREDIENTS_403_RETRY_MARKER not in detail.warnings
            ):
                raise ValueError(
                    f"H-014 detail is not an atomically marked resume state: {product_id}"
                )
        else:
            raise ValueError(
                f"H-014 first pending detail is not the verified initial 403: {product_id}"
            )

        self._configure_ingredients_product_warm_url(product_id)
        if should_reopen:
            detail.status = StageStatus.PENDING
            detail.last_error = None
            detail.warnings.append(_H014_INGREDIENTS_403_RETRY_MARKER)
            # ``_save_checkpoint`` uses one fsync + os.replace transaction. No
            # request is possible until this durable marker has committed.
            self._save_checkpoint()

    def _verified_product_detail_200_article_request(
        self,
        product_id: str,
        state: StageState,
    ) -> dict[str, Any] | None:
        """Return the article request extracted from a strictly verified detail 200."""

        if (
            state.status not in {StageStatus.SUCCESS, StageStatus.WARNING}
            or state.last_error is not None
            or not state.raw_paths
        ):
            return None
        filename_pattern = re.compile(
            rf"^{re.escape(product_id)}(?:_snapshot_[0-9a-f]{{12}})?\.json$"
        )
        expected_root = (self.raw_root / "oliveyoung").resolve()
        request_url = self._endpoint_url("product")
        expected_url = f"{request_url}?goodsNo={product_id}"
        expected_fingerprint = stable_json_hash(
            {
                "method": "GET",
                "url": request_url,
                "params": {"goodsNo": product_id},
                "json": None,
                "context": None,
            }
        )
        for raw_ref in reversed(state.raw_paths):
            path = Path(raw_ref)
            if not path.is_absolute():
                path = self.project_root / path
            path = path.resolve()
            try:
                path.relative_to(expected_root)
            except ValueError:
                continue
            if filename_pattern.fullmatch(path.name) is None:
                continue
            value = read_json(path, None)
            if not isinstance(value, Mapping):
                continue
            meta = value.get("_meta")
            body = value.get("_body")
            if not isinstance(meta, Mapping) or not isinstance(body, str):
                continue
            params = meta.get("params")
            if not isinstance(params, Mapping):
                continue
            digest = str(meta.get("payload_sha256") or "")
            body_digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
            if (
                isinstance(meta.get("page"), bool)
                or meta.get("status") != 200
                or meta.get("method") != "GET"
                or meta.get("url") != expected_url
                or meta.get("page") != 1
                or params.get("query") != {"goodsNo": product_id}
                or params.get("json") is not None
                or params.get("context") is not None
                or meta.get("request_fingerprint") != expected_fingerprint
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or digest != body_digest
            ):
                continue
            request_body = extract_product_article_request(
                body,
                source_product_id=product_id,
            )
            if request_body is not None:
                return dict(request_body)
        return None

    def _verified_product_article_403_raw(
        self,
        product_id: str,
        state: StageState,
        request_body: Mapping[str, Any],
    ) -> bool:
        """Verify the one immutable official-article POST 403 and CF challenge."""

        if len(state.raw_paths) != 1:
            return False
        filename_pattern = re.compile(
            rf"^{re.escape(product_id)}_article_v2_http403_[0-9a-f]{{12}}\.json$"
        )
        expected_root = (self.raw_root / "oliveyoung").resolve()
        request_url = self._endpoint_url("product_article")
        expected_context = {"failed_status": 403}
        expected_fingerprint = stable_json_hash(
            {
                "method": "POST",
                "url": request_url,
                "params": {},
                "json": dict(request_body),
                "context": expected_context,
            }
        )
        path = Path(state.raw_paths[0])
        if not path.is_absolute():
            path = self.project_root / path
        path = path.resolve()
        try:
            path.relative_to(expected_root)
        except ValueError:
            return False
        if filename_pattern.fullmatch(path.name) is None:
            return False
        value = read_json(path, None)
        if not isinstance(value, Mapping):
            return False
        meta = value.get("_meta")
        body = value.get("_body")
        if not isinstance(meta, Mapping) or not isinstance(body, str):
            return False
        params = meta.get("params")
        if not isinstance(params, Mapping):
            return False
        response_headers = meta.get("response_headers")
        if not isinstance(response_headers, Mapping):
            return False
        cf_mitigated = next(
            (
                str(value)
                for key, value in response_headers.items()
                if str(key).casefold() == "cf-mitigated"
            ),
            "",
        )
        digest = str(meta.get("payload_sha256") or "")
        suffix = path.stem.rsplit("_", 1)[-1]
        body_digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        return bool(
            not isinstance(meta.get("page"), bool)
            and meta.get("status") == 403
            and meta.get("method") == "POST"
            and meta.get("url") == request_url
            and meta.get("page") == 1
            and params.get("query") == {}
            and params.get("json") == dict(request_body)
            and params.get("context") == expected_context
            and meta.get("request_fingerprint") == expected_fingerprint
            and cf_mitigated.casefold() == "challenge"
            and re.fullmatch(r"[0-9a-f]{64}", digest)
            and digest == body_digest
            and digest.startswith(suffix)
        )

    def _prepare_h015_ingredients_article_403_retry(
        self,
        items: list[OliveYoungRankingItem],
        selected: list[OliveYoungRankingItem],
    ) -> None:
        """Strictly verify and atomically reopen only the earliest article 403."""

        if self.ingredients_verified_article_403_reopen_limit != 1:
            raise ValueError("H-015 permits exactly one verified article 403 reopen")
        first_pending = self._first_pending_ingredients_item(items)
        if first_pending is None:
            raise ValueError("H-015 has no incomplete ingredients product to reopen")
        product_id = first_pending.source_product_id
        if product_id not in {item.source_product_id for item in selected}:
            raise ValueError("H-015 first pending product is outside the configured target")
        expected_position = self.checkpoint.product_order.index(product_id)
        if (
            expected_position < self.ingredients_completed_prefix
            or items[expected_position].source_product_id != product_id
        ):
            raise ValueError("H-015 first pending product order is inconsistent")

        product_state = self.checkpoint.products[product_id]
        detail = product_state.detail
        article = product_state.article
        if article.status is StageStatus.PERMANENT_FAILED and (
            article.attempts != 1
            or article.last_error != "HTTP 403"
            or _H015_INGREDIENTS_ARTICLE_403_RETRY_MARKER in article.warnings
        ):
            raise ValueError(
                f"H-015 cannot reopen a second article failure: {product_id}"
            )
        request_body = self._verified_product_detail_200_article_request(
            product_id,
            detail,
        )
        if request_body is None:
            raise ValueError(
                f"H-015 product lacks its verified immutable detail 200: {product_id}"
            )
        if not self._verified_product_article_403_raw(
            product_id,
            article,
            request_body,
        ):
            raise ValueError(
                f"H-015 product lacks its verified immutable article 403: {product_id}"
            )
        if not all(
            self._stage_is_untouched(stage)
            for stage in (
                product_state.review_stats,
                product_state.reviews,
                product_state.image,
            )
        ):
            raise ValueError(
                f"H-015 article failure has touched review/image stages: {product_id}"
            )

        should_reopen = False
        if article.status is StageStatus.PERMANENT_FAILED:
            should_reopen = True
        elif article.status is StageStatus.PENDING:
            if (
                article.attempts != 1
                or article.last_error is not None
                or _H015_INGREDIENTS_ARTICLE_403_RETRY_MARKER
                not in article.warnings
            ):
                raise ValueError(
                    f"H-015 article is not an atomically marked resume state: {product_id}"
                )
            if _H015_BOOTSTRAP_CONSUMED_MARKER in article.warnings:
                raise ValueError(
                    f"H-015 visible browser bootstrap was already consumed: {product_id}"
                )
        else:
            raise ValueError(
                f"H-015 first pending article is not the verified initial 403: {product_id}"
            )

        self._configure_ingredients_product_warm_url(product_id)
        if should_reopen:
            article.status = StageStatus.PENDING
            article.last_error = None
            article.warnings.append(_H015_INGREDIENTS_ARTICLE_403_RETRY_MARKER)
            # One atomic fsync + replace commits the authorization marker
            # before the visible browser is ever opened.
            self._save_checkpoint()
        self._h015_retry_product_id = product_id

    def _bootstrap_h015_article_retry(self) -> None:
        """Consume the sole visible product-page bootstrap before article POST."""

        product_id = self._h015_retry_product_id
        if product_id is None:
            raise ValueError("H-015 preflight did not bind its exact product")
        warm_url = f"{self._endpoint_url('product')}?goodsNo={product_id}"
        article = self.checkpoint.products[product_id].article
        if _H015_BOOTSTRAP_CONSUMED_MARKER in article.warnings:
            raise ValueError("H-015 visible browser bootstrap was already consumed")
        bootstrap = getattr(self.client, "bootstrap_browser_session", None)
        if not callable(bootstrap):
            raise ValueError("H-015 client does not support explicit browser bootstrap")
        article.warnings.append(_H015_BOOTSTRAP_CONSUMED_MARKER)
        # Persist consumption immediately before the external action. A crash
        # or failed browser launch can therefore never launch a second browser
        # on an ordinary resume; separate authorization would be required.
        self._save_checkpoint()
        cookie_count = bootstrap(warm_url)
        if (
            isinstance(cookie_count, bool)
            or not isinstance(cookie_count, int)
            or cookie_count < 1
        ):
            raise RuntimeError("H-015 visible product-page cookie bootstrap failed")

    def _verified_product_detail_403_evidence(
        self,
        product_id: str,
        state: StageState,
    ) -> tuple[str, str, str] | None:
        """Return H-016's immutable raw ref, payload digest and request digest."""

        if len(state.raw_paths) != 1 or not self._verified_product_detail_403_raw(
            product_id,
            state,
        ):
            return None
        raw_ref = state.raw_paths[0]
        path = Path(raw_ref)
        if not path.is_absolute():
            path = self.project_root / path
        value = read_json(path.resolve(), None)
        if not isinstance(value, Mapping):
            return None
        meta = value.get("_meta")
        if not isinstance(meta, Mapping):
            return None
        payload_sha256 = meta.get("payload_sha256")
        request_fingerprint = meta.get("request_fingerprint")
        if not isinstance(payload_sha256, str) or not isinstance(
            request_fingerprint,
            str,
        ):
            return None
        return raw_ref, payload_sha256, request_fingerprint

    def _prepare_h016_ingredients_detail_403_retry(
        self,
        items: list[OliveYoungRankingItem],
        selected: list[OliveYoungRankingItem],
        derived_scope: DerivedIngredientScope,
        *,
        pending: int,
    ) -> None:
        """Verify and atomically authorize only the first product in one batch."""

        recovery = self.checkpoint.ingredient_detail_browser_recovery
        if recovery is not None and recovery.phase == "bootstrap_consumed":
            raise ValueError("H-016 visible browser bootstrap was already consumed")
        if self.h016_verified_403_reopen_limit != 1:
            raise ValueError("H-016 permits exactly one verified product 403 reopen")
        if self.product_batch_limit != self.h016_target_limit:
            raise ValueError("H-016 target does not match its configured batch")
        expected_batch_size = self.h016_target_limit - self.h016_previous_target_limit
        if len(selected) != expected_batch_size or pending != expected_batch_size:
            raise ValueError("H-016 requires one exact unresolved ingredient chunk")

        first_pending = self._first_pending_ingredients_item(items)
        if first_pending is None:
            raise ValueError("H-016 has no incomplete ingredients product to reopen")
        product_id = first_pending.source_product_id
        if not selected or selected[0].source_product_id != product_id:
            raise ValueError("H-016 must bind the first product in its configured batch")
        catalog_position = self.checkpoint.product_order.index(product_id) + 1
        if (
            catalog_position != self.h016_previous_target_limit + 1
            or items[catalog_position - 1].source_product_id != product_id
        ):
            raise ValueError("H-016 first pending product order is inconsistent")

        product_state = self.checkpoint.products[product_id]
        detail = product_state.detail
        if not all(
            self._stage_is_untouched(stage)
            for stage in (
                product_state.article,
                product_state.review_stats,
                product_state.reviews,
                product_state.image,
            )
        ):
            raise ValueError("H-016 detail failure has touched downstream stages")
        evidence = self._verified_product_detail_403_evidence(product_id, detail)
        if evidence is None:
            raise ValueError(
                f"H-016 product lacks its verified immutable detail 403: {product_id}"
            )
        raw_ref, payload_sha256, request_fingerprint = evidence
        expected_recovery = IngredientDetailBrowserRecovery(
            policy_version=_H016_RECOVERY_POLICY_VERSION,
            phase="reopened",
            product_id=product_id,
            catalog_position=catalog_position,
            previous_target_limit=self.h016_previous_target_limit,
            target_limit=self.h016_target_limit,
            failure_raw_ref=raw_ref,
            failure_payload_sha256=payload_sha256,
            failure_request_fingerprint=request_fingerprint,
            initial_attempts=1,
        )

        should_reopen = recovery is None
        if should_reopen:
            if (
                detail.status is not StageStatus.PERMANENT_FAILED
                or detail.attempts != 1
                or detail.last_error != "HTTP 403"
                or _H016_INGREDIENTS_DETAIL_403_RETRY_MARKER in detail.warnings
            ):
                raise ValueError("H-016 first detail is not the verified initial 403")
            if (
                self.checkpoint.ingredient_scope is not None
                and self.checkpoint.ingredient_scope != derived_scope
            ):
                raise ValueError("H-016 ingredient scope changed before authorization")
        else:
            if recovery != expected_recovery:
                raise ValueError("H-016 persisted recovery evidence is inconsistent")
            if (
                detail.status is not StageStatus.PENDING
                or detail.attempts != 1
                or detail.last_error is not None
                or detail.warnings != [_H016_INGREDIENTS_DETAIL_403_RETRY_MARKER]
            ):
                raise ValueError("H-016 detail is not an atomically reopened state")
            if self.checkpoint.ingredient_scope != derived_scope:
                raise ValueError("H-016 reopened ingredient scope is inconsistent")

        self._configure_ingredients_product_warm_url(product_id)
        if should_reopen:
            detail.status = StageStatus.PENDING
            detail.last_error = None
            detail.warnings.append(_H016_INGREDIENTS_DETAIL_403_RETRY_MARKER)
            self.checkpoint.ingredient_scope = derived_scope
            self.checkpoint.ingredient_detail_browser_recovery = expected_recovery
            # Detail reopen, immutable evidence and the effective scope enter
            # the checkpoint in one fsync + replace transaction.
            self._save_checkpoint()
        self._h016_retry_product_id = product_id

    def _bootstrap_h016_detail_retry(self) -> None:
        """Consume H-016 durably, then acquire cookies from its exact product."""

        product_id = self._h016_retry_product_id
        recovery = self.checkpoint.ingredient_detail_browser_recovery
        if product_id is None or recovery is None or recovery.product_id != product_id:
            raise ValueError("H-016 preflight did not bind its exact product")
        if recovery.phase != "reopened":
            raise ValueError("H-016 visible browser bootstrap was already consumed")
        bootstrap = getattr(self.client, "bootstrap_browser_session", None)
        if not callable(bootstrap):
            raise ValueError("H-016 client does not support explicit browser bootstrap")
        warm_url = f"{self._endpoint_url('product')}?goodsNo={product_id}"
        self.checkpoint.ingredient_detail_browser_recovery = recovery.model_copy(
            update={"phase": "bootstrap_consumed"}
        )
        # Persist consumption immediately before the external action. Neither
        # a crash nor a successful parser can authorize another visible page.
        self._save_checkpoint()
        cookie_count = bootstrap(warm_url)
        if (
            isinstance(cookie_count, bool)
            or not isinstance(cookie_count, int)
            or cookie_count < 1
        ):
            raise RuntimeError("H-016 visible product-page cookie bootstrap failed")

    def _verified_product_detail_200_article_evidence(
        self,
        product_id: str,
        state: StageState,
    ) -> tuple[dict[str, Any], str, str, str] | None:
        """Bind one strict detail 200 raw to its extracted article request."""

        for raw_ref in reversed(state.raw_paths):
            candidate = state.model_copy(deep=True)
            candidate.raw_paths = [raw_ref]
            request_body = self._verified_product_detail_200_article_request(
                product_id,
                candidate,
            )
            if request_body is None:
                continue
            path = Path(raw_ref)
            if not path.is_absolute():
                path = self.project_root / path
            value = read_json(path.resolve(), None)
            meta = value.get("_meta") if isinstance(value, Mapping) else None
            if not isinstance(meta, Mapping):
                continue
            payload_sha256 = meta.get("payload_sha256")
            request_fingerprint = meta.get("request_fingerprint")
            if not isinstance(payload_sha256, str) or not isinstance(
                request_fingerprint,
                str,
            ):
                continue
            return request_body, raw_ref, payload_sha256, request_fingerprint
        return None

    def _verified_product_article_403_evidence(
        self,
        product_id: str,
        state: StageState,
        request_body: Mapping[str, Any],
    ) -> tuple[str, str, str] | None:
        """Return immutable article failure evidence after the strict verifier."""

        if not self._verified_product_article_403_raw(
            product_id,
            state,
            request_body,
        ):
            return None
        raw_ref = state.raw_paths[0]
        path = Path(raw_ref)
        if not path.is_absolute():
            path = self.project_root / path
        value = read_json(path.resolve(), None)
        meta = value.get("_meta") if isinstance(value, Mapping) else None
        if not isinstance(meta, Mapping):
            return None
        payload_sha256 = meta.get("payload_sha256")
        request_fingerprint = meta.get("request_fingerprint")
        if not isinstance(payload_sha256, str) or not isinstance(
            request_fingerprint,
            str,
        ):
            return None
        return raw_ref, payload_sha256, request_fingerprint

    def _prepare_h017_ingredients_article_403_retry(
        self,
        items: list[OliveYoungRankingItem],
        selected: list[OliveYoungRankingItem],
        derived_scope: DerivedIngredientScope,
        *,
        pending: int,
    ) -> None:
        """Atomically authorize one final article recovery plus the tail target."""

        recovery = self.checkpoint.ingredient_article_browser_recovery
        if recovery is not None and recovery.phase == "bootstrap_consumed":
            raise ValueError("H-017 visible browser bootstrap was already consumed")
        if self.h017_verified_article_403_reopen_limit != 1:
            raise ValueError("H-017 permits exactly one verified article 403 reopen")
        if self.product_batch_limit != self.h017_target_limit:
            raise ValueError("H-017 target does not match its configured final target")
        expected_size = 1 + self.h017_target_limit - self.h017_previous_target_limit
        if len(selected) != expected_size or pending != expected_size:
            raise ValueError("H-017 requires its exact unresolved recovery and tail")

        first_pending = self._first_pending_ingredients_item(items)
        if first_pending is None or not selected:
            raise ValueError("H-017 has no incomplete article product to reopen")
        product_id = first_pending.source_product_id
        if selected[0].source_product_id != product_id:
            raise ValueError("H-017 selected order does not start at first pending")
        catalog_position = self.checkpoint.product_order.index(product_id) + 1
        if (
            catalog_position <= self.ingredients_completed_prefix
            or catalog_position > self.h017_previous_target_limit
            or items[catalog_position - 1].source_product_id != product_id
        ):
            raise ValueError("H-017 first pending product order is inconsistent")
        expected_tail = [
            item.source_product_id
            for item in items[self.h017_previous_target_limit : self.h017_target_limit]
        ]
        if [item.source_product_id for item in selected[1:]] != expected_tail:
            raise ValueError("H-017 final positional tail is inconsistent")
        for tail_product_id in expected_tail:
            tail_state = self.checkpoint.products[tail_product_id]
            if not all(
                self._stage_is_untouched(stage)
                for stage in (
                    tail_state.detail,
                    tail_state.article,
                    tail_state.review_stats,
                    tail_state.reviews,
                    tail_state.image,
                )
            ):
                raise ValueError(
                    "H-017 final positional tail is not exactly untouched: "
                    f"{tail_product_id}"
                )

        product_state = self.checkpoint.products[product_id]
        if (
            product_state.detail.status
            not in {StageStatus.SUCCESS, StageStatus.WARNING}
            or product_state.detail.attempts != 1
            or len(product_state.detail.raw_paths) != 1
            or product_state.detail.last_error is not None
        ):
            raise ValueError("H-017 detail is not the single verified initial 200")
        if not all(
            self._stage_is_untouched(stage)
            for stage in (
                product_state.review_stats,
                product_state.reviews,
                product_state.image,
            )
        ):
            raise ValueError("H-017 article failure has touched downstream stages")
        detail_evidence = self._verified_product_detail_200_article_evidence(
            product_id,
            product_state.detail,
        )
        if detail_evidence is None:
            raise ValueError(
                f"H-017 product lacks its verified immutable detail 200: {product_id}"
            )
        request_body, detail_ref, detail_sha256, detail_fingerprint = detail_evidence
        failure_evidence = self._verified_product_article_403_evidence(
            product_id,
            product_state.article,
            request_body,
        )
        if failure_evidence is None:
            raise ValueError(
                f"H-017 product lacks its verified immutable article 403: {product_id}"
            )
        failure_ref, failure_sha256, failure_fingerprint = failure_evidence
        expected_recovery = IngredientArticleBrowserRecovery(
            policy_version=_H017_RECOVERY_POLICY_VERSION,
            stage="article",
            phase="reopened",
            product_id=product_id,
            catalog_position=catalog_position,
            previous_target_limit=self.h017_previous_target_limit,
            target_limit=self.h017_target_limit,
            detail_raw_ref=detail_ref,
            detail_payload_sha256=detail_sha256,
            detail_request_fingerprint=detail_fingerprint,
            failure_raw_ref=failure_ref,
            failure_payload_sha256=failure_sha256,
            failure_request_fingerprint=failure_fingerprint,
            article_request_sha256=stable_json_hash(request_body),
            initial_attempts=1,
        )

        article = product_state.article
        should_reopen = recovery is None
        if should_reopen:
            if (
                article.status is not StageStatus.PERMANENT_FAILED
                or article.attempts != 1
                or article.last_error != "HTTP 403"
                or article.warnings
            ):
                raise ValueError("H-017 article is not the verified initial 403")
            if (
                self.checkpoint.ingredient_scope is not None
                and self.checkpoint.ingredient_scope != derived_scope
            ):
                raise ValueError("H-017 ingredient scope changed before authorization")
        else:
            if recovery != expected_recovery:
                raise ValueError("H-017 persisted recovery evidence is inconsistent")
            if (
                article.status is not StageStatus.PENDING
                or article.attempts != 1
                or article.last_error is not None
                or article.warnings
            ):
                raise ValueError("H-017 article is not an atomically reopened state")
            if self.checkpoint.ingredient_scope != derived_scope:
                raise ValueError("H-017 reopened ingredient scope is inconsistent")

        self._configure_ingredients_product_warm_url(product_id)
        if should_reopen:
            article.status = StageStatus.PENDING
            article.last_error = None
            self.checkpoint.ingredient_scope = derived_scope
            self.checkpoint.ingredient_article_browser_recovery = expected_recovery
            self._save_checkpoint()
        self._h017_retry_product_id = product_id

    def _bootstrap_h017_article_retry(self) -> None:
        """Consume H-017 durably before its one exact visible product page."""

        product_id = self._h017_retry_product_id
        recovery = self.checkpoint.ingredient_article_browser_recovery
        if product_id is None or recovery is None or recovery.product_id != product_id:
            raise ValueError("H-017 preflight did not bind its exact product")
        if recovery.phase != "reopened":
            raise ValueError("H-017 visible browser bootstrap was already consumed")
        bootstrap = getattr(self.client, "bootstrap_browser_session", None)
        if not callable(bootstrap):
            raise ValueError("H-017 client does not support explicit browser bootstrap")
        warm_url = f"{self._endpoint_url('product')}?goodsNo={product_id}"
        self.checkpoint.ingredient_article_browser_recovery = recovery.model_copy(
            update={"phase": "bootstrap_consumed"}
        )
        self._save_checkpoint()
        cookie_count = bootstrap(warm_url)
        if (
            isinstance(cookie_count, bool)
            or not isinstance(cookie_count, int)
            or cookie_count < 1
        ):
            raise RuntimeError("H-017 visible product-page cookie bootstrap failed")

    def _h018_tail_stage_digest(self) -> str:
        """Fingerprint every stage in the final tail that H-018 must not touch."""

        return stable_json_hash(
            {
                product_id: {
                    stage_name: getattr(self.checkpoint.products[product_id], stage_name)
                    .model_dump(mode="json")
                    for stage_name in (
                        "detail",
                        "article",
                        "review_stats",
                        "reviews",
                        "image",
                    )
                }
                for product_id in self.checkpoint.product_order[
                    self.h018_previous_target_limit : self.h018_target_limit
                ]
            }
        )

    def _assert_h018_global_gate(self) -> None:
        """Block every route around consumed H-017/H-018 one-shot authority."""

        h017 = self.checkpoint.ingredient_article_browser_recovery
        h018 = self.checkpoint.ingredient_article_no_browser_recovery
        if h017 is None or h017.phase != "bootstrap_consumed":
            if (
                self.retry_ingredients_final_article_403_no_browser
                or self.skip_ingredients_blocked_article_continue_tail
            ):
                raise ValueError("H-018/H-019 requires a consumed H-017 recovery")
            return
        if self.skip_ingredients_blocked_article_continue_tail:
            if h018 is None or h018.phase != "probe_consumed":
                raise ValueError("H-019 requires the failed consumed H-018 probe")
            continuation = self.checkpoint.ingredient_tail_skip_continuation
            if continuation is not None and continuation.phase == "tail_succeeded":
                raise ValueError("H-019 final tail was already completed")
            return
        if not self.retry_ingredients_final_article_403_no_browser:
            if self.retry_ingredients_final_article_403_browser:
                raise ValueError(
                    "H-017 visible browser bootstrap was already consumed; "
                    "only H-018 is allowed"
                )
            if h018 is not None and h018.phase == "probe_succeeded":
                raise ValueError(
                    "H-018 probe succeeded but final tail requires separate authorization"
                )
            raise ValueError(
                "consumed H-017 blocks ingredients-first; only H-018 is allowed"
            )
        if self.retry_ingredients_final_article_403_no_browser and h018 is not None:
            if h018.phase in {"probe_consumed", "probe_succeeded"}:
                raise ValueError("H-018 one-shot article probe was already consumed")

    def _assert_persistent_recovery_run_gate(self) -> None:
        """Reject every live crawl route outside the one authorized recovery mode."""

        if not bool(getattr(self.client, "allow_network", False)):
            return
        h017 = self.checkpoint.ingredient_article_browser_recovery
        if h017 is None:
            return
        if h017.phase == "bootstrap_consumed":
            if h018 := self.checkpoint.ingredient_article_no_browser_recovery:
                if h018.phase == "probe_succeeded":
                    raise ValueError(
                        "H-018 probe succeeded but final tail requires separate "
                        "authorization"
                    )
            if (
                self.skip_ingredients_blocked_article_continue_tail
                and self.checkpoint.ingredient_tail_skip_continuation is not None
                and self.checkpoint.ingredient_tail_skip_continuation.phase
                == "tail_succeeded"
            ):
                raise ValueError("H-019 final tail was already completed")
            if (
                self.ingredients_first
                and self.retry_ingredients_final_article_403_no_browser
            ):
                return
            if (
                self.ingredients_first
                and self.skip_ingredients_blocked_article_continue_tail
                and h018 is not None
                and h018.phase == "probe_consumed"
                and (
                    self.checkpoint.ingredient_tail_skip_continuation is None
                    or self.checkpoint.ingredient_tail_skip_continuation.phase
                    != "tail_succeeded"
                )
            ):
                return
            raise ValueError(
                "H-017 recovery was already consumed; consumed H-017 blocks "
                "every live catalog route except exact H-018/H-019 modes"
            )
        if not (
            self.ingredients_first
            and self.retry_ingredients_final_article_403_browser
        ):
            raise ValueError(
                "reopened H-017 blocks every live catalog route except H-017"
            )

    def _prepare_h018_ingredients_article_probe(
        self,
        items: list[OliveYoungRankingItem],
        selected: list[OliveYoungRankingItem],
        derived_scope: DerivedIngredientScope,
        *,
        pending: int,
    ) -> None:
        """Authorize one cooldown-gated, browserless article POST and no tail."""

        h017 = self.checkpoint.ingredient_article_browser_recovery
        recovery = self.checkpoint.ingredient_article_no_browser_recovery
        if h017 is None or h017.phase != "bootstrap_consumed":
            raise ValueError("H-018 requires the immutable consumed H-017 ledger")
        if self.h018_max_physical_requests != 1:
            raise ValueError("H-018 permits exactly one physical article request")
        if self.h018_minimum_cooldown_seconds < 3600:
            raise ValueError("H-018 cooldown must be at least 3600 seconds")
        if self.product_batch_limit != self.h018_target_limit:
            raise ValueError("H-018 target does not match its configured final target")
        if len(selected) != 1 or pending != 1:
            raise ValueError("H-018 requires exactly one unresolved article probe")

        first_pending = self._first_pending_ingredients_item(items)
        if first_pending is None or selected[0].source_product_id != first_pending.source_product_id:
            raise ValueError("H-018 selected product is not the structural first pending")
        product_id = first_pending.source_product_id
        catalog_position = self.checkpoint.product_order.index(product_id) + 1
        if (
            product_id != h017.product_id
            or catalog_position != h017.catalog_position
            or catalog_position > self.h018_previous_target_limit
        ):
            raise ValueError("H-018 first pending product is not its bound H-017 product")

        expected_tail = self.checkpoint.product_order[
            self.h018_previous_target_limit : self.h018_target_limit
        ]
        for tail_product_id in expected_tail:
            tail_state = self.checkpoint.products[tail_product_id]
            if not all(
                self._stage_is_untouched(stage)
                for stage in (
                    tail_state.detail,
                    tail_state.article,
                    tail_state.review_stats,
                    tail_state.reviews,
                    tail_state.image,
                )
            ):
                raise ValueError(
                    "H-018 final positional tail is not exactly untouched: "
                    f"{tail_product_id}"
                )

        product_state = self.checkpoint.products[product_id]
        detail_evidence = self._verified_product_detail_200_article_evidence(
            product_id,
            product_state.detail,
        )
        if detail_evidence is None:
            raise ValueError("H-018 lacks its verified immutable detail 200")
        request_body, detail_ref, detail_sha256, detail_fingerprint = detail_evidence
        failure_evidence = self._verified_product_article_403_evidence(
            product_id,
            product_state.article,
            request_body,
        )
        if failure_evidence is None:
            raise ValueError("H-018 lacks its verified immutable article 403")
        failure_ref, failure_sha256, failure_fingerprint = failure_evidence
        h017_hash = stable_json_hash(h017.model_dump(mode="json"))
        if (
            detail_ref != h017.detail_raw_ref
            or detail_sha256 != h017.detail_payload_sha256
            or detail_fingerprint != h017.detail_request_fingerprint
            or failure_ref != h017.failure_raw_ref
            or failure_sha256 != h017.failure_payload_sha256
            or failure_fingerprint != h017.failure_request_fingerprint
            or stable_json_hash(request_body) != h017.article_request_sha256
        ):
            raise ValueError("H-018 raw evidence differs from its consumed H-017")
        if not all(
            self._stage_is_untouched(stage)
            for stage in (
                product_state.review_stats,
                product_state.reviews,
                product_state.image,
            )
        ):
            raise ValueError("H-018 bound product has touched downstream stages")
        if find_raw_path(
            "oliveyoung",
            RawKind.PRODUCT,
            f"{product_id}_article_v2",
            1,
            root=self.raw_root,
        ) is not None:
            raise ValueError("H-018 found an uncommitted article success raw")
        if self._existing_article_record(product_id) is not None:
            raise ValueError("H-018 found an uncommitted article output row")

        article = product_state.article
        should_authorize = recovery is None
        if should_authorize:
            if (
                article.status is not StageStatus.PENDING
                or article.attempts != 1
                or len(article.raw_paths) != 1
                or article.last_error is not None
                or article.warnings
            ):
                raise ValueError("H-018 article is not the untouched H-017 reopen state")
            if self.checkpoint.ingredient_scope != derived_scope:
                raise ValueError("H-018 ingredient scope changed before authorization")
            consumed_at = self.checkpoint.updated_at
            not_before = consumed_at + timedelta(
                seconds=self.h018_minimum_cooldown_seconds
            )
            if _utc_now() < not_before:
                raise ValueError(
                    "H-018 cooldown has not elapsed; not before "
                    f"{not_before.isoformat()}"
                )
            source_checkpoint = read_json(self.paths["checkpoint"], None)
            if not isinstance(source_checkpoint, Mapping):
                raise ValueError("H-018 source checkpoint is unavailable")
            expected_recovery = IngredientArticleNoBrowserRecovery(
                policy_version=_H018_RECOVERY_POLICY_VERSION,
                phase="authorized",
                product_id=product_id,
                catalog_position=catalog_position,
                previous_target_limit=self.h018_previous_target_limit,
                target_limit=self.h018_target_limit,
                detail_raw_ref=detail_ref,
                detail_payload_sha256=detail_sha256,
                detail_request_fingerprint=detail_fingerprint,
                failure_raw_ref=failure_ref,
                failure_payload_sha256=failure_sha256,
                failure_request_fingerprint=failure_fingerprint,
                article_request_sha256=stable_json_hash(request_body),
                h017_recovery_sha256=h017_hash,
                source_checkpoint_sha256=self._sha256_file(self.paths["checkpoint"]),
                source_checkpoint_h018_field_present=(
                    "ingredient_article_no_browser_recovery" in source_checkpoint
                ),
                prior_checkpoint_updated_at=consumed_at,
                minimum_cooldown_seconds=self.h018_minimum_cooldown_seconds,
                cooldown_not_before=not_before,
                tail_product_count=len(expected_tail),
                tail_order_sha256=stable_json_hash(expected_tail),
            )
        else:
            expected_recovery = recovery.model_copy()
            if (
                recovery.policy_version != _H018_RECOVERY_POLICY_VERSION
                or recovery.phase != "authorized"
                or recovery.product_id != product_id
                or recovery.catalog_position != catalog_position
                or recovery.previous_target_limit != self.h018_previous_target_limit
                or recovery.target_limit != self.h018_target_limit
                or recovery.detail_raw_ref != detail_ref
                or recovery.detail_payload_sha256 != detail_sha256
                or recovery.detail_request_fingerprint != detail_fingerprint
                or recovery.failure_raw_ref != failure_ref
                or recovery.failure_payload_sha256 != failure_sha256
                or recovery.failure_request_fingerprint != failure_fingerprint
                or recovery.article_request_sha256 != stable_json_hash(request_body)
                or recovery.h017_recovery_sha256 != h017_hash
                or recovery.minimum_cooldown_seconds
                != self.h018_minimum_cooldown_seconds
                or recovery.tail_product_count != len(expected_tail)
                or recovery.tail_order_sha256 != stable_json_hash(expected_tail)
                or _utc_now() < recovery.cooldown_not_before
                or not self._h018_authorized_source_checkpoint_matches(recovery)
            ):
                raise ValueError("H-018 persisted authorization is inconsistent")
            if (
                article.status is not StageStatus.PENDING
                or article.attempts != 1
                or len(article.raw_paths) != 1
                or article.last_error != _H018_ARTICLE_PROBE_RESERVED
                or article.warnings
            ):
                raise ValueError("H-018 article reservation is inconsistent")

        if should_authorize:
            article.last_error = _H018_ARTICLE_PROBE_RESERVED
            self.checkpoint.ingredient_article_no_browser_recovery = expected_recovery
            self._save_checkpoint()
        self._h018_probe_product_id = product_id

    def _h018_authorized_source_checkpoint_matches(
        self,
        recovery: IngredientArticleNoBrowserRecovery,
    ) -> bool:
        """Rebuild the exact pre-authorization checkpoint and verify its digest."""

        value = read_json(self.paths["checkpoint"], None)
        if not isinstance(value, Mapping):
            return False
        current = json.loads(json.dumps(value, ensure_ascii=False))
        ledger = current.get("ingredient_article_no_browser_recovery")
        products = current.get("products")
        if not isinstance(ledger, Mapping) or not isinstance(products, Mapping):
            return False
        product = products.get(recovery.product_id)
        article = product.get("article") if isinstance(product, Mapping) else None
        prior_updated_at = ledger.get("prior_checkpoint_updated_at")
        if not isinstance(article, dict) or not isinstance(prior_updated_at, str):
            return False
        current["updated_at"] = prior_updated_at
        article["last_error"] = None
        if recovery.source_checkpoint_h018_field_present:
            current["ingredient_article_no_browser_recovery"] = None
        else:
            current.pop("ingredient_article_no_browser_recovery", None)
        serialized = (
            json.dumps(current, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode("utf-8")
        reconstructed_sha256 = hashlib.sha256(serialized).hexdigest()
        return reconstructed_sha256 == recovery.source_checkpoint_sha256

    def _consume_h018_article_probe(self) -> None:
        """Consume the sole H-018 request before any external side effect."""

        product_id = self._h018_probe_product_id
        recovery = self.checkpoint.ingredient_article_no_browser_recovery
        if product_id is None or recovery is None or recovery.product_id != product_id:
            raise ValueError("H-018 preflight did not bind its exact product")
        if recovery.phase != "authorized":
            raise ValueError("H-018 one-shot article probe was already consumed")
        article = self.checkpoint.products[product_id].article
        if article.last_error != _H018_ARTICLE_PROBE_RESERVED:
            raise ValueError("H-018 article reservation disappeared before consumption")
        self.checkpoint.ingredient_article_no_browser_recovery = recovery.model_copy(
            update={"phase": "probe_consumed"}
        )
        self._save_checkpoint()

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _ingredients_protected_path_snapshot(self, path: Path) -> Any:
        if not path.exists():
            return None
        if path.is_file():
            return {
                "size": path.stat().st_size,
                "sha256": self._sha256_file(path),
            }
        return [
            {
                "path": child.relative_to(path).as_posix(),
                "size": child.stat().st_size,
                "sha256": self._sha256_file(child),
            }
            for child in sorted(candidate for candidate in path.rglob("*") if candidate.is_file())
        ]

    def _ingredients_protected_scope_digest(self) -> str:
        """Fingerprint every listing/review/image state and output file."""

        protected_paths = (
            "interim_ranking",
            "interim_review_stats",
            "interim_reviews",
            "image_manifest",
            "image_dir",
        )
        payload = {
            "product_order": self.checkpoint.product_order,
            "categories": {
                key: state.model_dump(mode="json")
                for key, state in self.checkpoint.categories.items()
            },
            "memberships_and_downstream": {
                product_id: {
                    "memberships": [
                        membership.model_dump(mode="json")
                        for membership in state.memberships
                    ],
                    "review_stats": state.review_stats.model_dump(mode="json"),
                    "reviews": state.reviews.model_dump(mode="json"),
                    "image": state.image.model_dump(mode="json"),
                }
                for product_id, state in self.checkpoint.products.items()
            },
            "files": {
                name: self._ingredients_protected_path_snapshot(self.paths[name])
                for name in protected_paths
            },
        }
        return stable_json_hash(payload)

    def _collect_detail(self, item: OliveYoungRankingItem, state: StageState) -> None:
        """Use 0 plain 403 retries only for bounded H-014/H-016 product GETs."""

        if (
            self.skip_ingredients_blocked_article_continue_tail
            and item.source_product_id == self._h019_skipped_product_id
        ):
            raise RuntimeError("H-019 forbids a detail request for its skipped product")
        if not (
            self.retry_ingredients_403_browser
            or self.retry_ingredients_next_detail_403_browser
        ):
            super()._collect_detail(item, state)
            return
        client_config = getattr(self.client, "config", None)
        if not isinstance(client_config, dict):
            raise ValueError("bounded ingredient retry client does not expose its config")
        previous = client_config.get("normal_403_retries_before_browser")
        if isinstance(previous, bool) or not isinstance(previous, int) or previous < 1:
            raise ValueError(
                "bounded ingredient retry requires ordinary article 403 retry enabled"
            )
        client_config["normal_403_retries_before_browser"] = 0
        try:
            super()._collect_detail(item, state)
        finally:
            client_config["normal_403_retries_before_browser"] = previous

    def _collect_article(
        self,
        item: OliveYoungRankingItem,
        state: StageState,
        *,
        require_official: bool = False,
    ) -> None:
        """Give only H-017's recovered article POST zero plain 403 retries."""

        if (
            self.skip_ingredients_blocked_article_continue_tail
            and item.source_product_id == self._h019_skipped_product_id
        ):
            raise RuntimeError("H-019 forbids an article request for its skipped product")
        is_h017 = bool(
            self.retry_ingredients_final_article_403_browser
            and item.source_product_id == self._h017_retry_product_id
        )
        is_h018 = bool(
            self.retry_ingredients_final_article_403_no_browser
            and item.source_product_id == self._h018_probe_product_id
        )
        if not (is_h017 or is_h018):
            super()._collect_article(item, state, require_official=require_official)
            return
        client_config = getattr(self.client, "config", None)
        if not isinstance(client_config, dict):
            raise ValueError("bounded article recovery client has no retry config")
        previous_403 = client_config.get("normal_403_retries_before_browser")
        previous_attempts = client_config.get("max_attempts")
        if (
            isinstance(previous_403, bool)
            or not isinstance(previous_403, int)
            or previous_403 < 1
        ):
            raise ValueError("bounded article recovery requires a restorable 403 policy")
        if (
            isinstance(previous_attempts, bool)
            or not isinstance(previous_attempts, int)
            or previous_attempts < 1
        ):
            raise ValueError("bounded article recovery requires a restorable attempt policy")
        if is_h018:
            recovery = self.checkpoint.ingredient_article_no_browser_recovery
            if (
                recovery is None
                or recovery.phase != "probe_consumed"
                or recovery.product_id != item.source_product_id
                or self.allow_browser_fallback
            ):
                raise ValueError("H-018 request is not durably consumed and browserless")
        client_config["normal_403_retries_before_browser"] = 0
        if is_h018:
            client_config["max_attempts"] = 1
        try:
            super()._collect_article(item, state, require_official=require_official)
        finally:
            client_config["normal_403_retries_before_browser"] = previous_403
            client_config["max_attempts"] = previous_attempts

    def _process_h018_article_probe(self, item: OliveYoungRankingItem) -> bool:
        """Issue exactly one article POST and finish without entering the tail."""

        if item.source_product_id != self._h018_probe_product_id:
            raise ValueError("H-018 attempted a product outside its exact probe")
        state = self.checkpoint.products[item.source_product_id]
        before_requests = getattr(self.client, "request_count", None)
        if isinstance(before_requests, bool) or not isinstance(before_requests, int):
            raise ValueError("H-018 client does not expose a physical request counter")
        article_path = self.paths["interim_product_articles"]
        before_size = article_path.stat().st_size if article_path.is_file() else 0
        before_refs = tuple(state.article.raw_paths)
        self._collect_article(item, state.article, require_official=True)
        after_size = article_path.stat().st_size if article_path.is_file() else 0
        if tuple(state.article.raw_paths) != before_refs and after_size != before_size:
            self._strict_article_ids = set()
            self._strict_article_offset = 0
        after_requests = getattr(self.client, "request_count", None)
        if (
            isinstance(after_requests, bool)
            or not isinstance(after_requests, int)
            or after_requests - before_requests != 1
        ):
            raise RuntimeError("H-018 did not issue exactly one physical article request")

        recovery = self.checkpoint.ingredient_article_no_browser_recovery
        if recovery is None or recovery.phase != "probe_consumed":
            raise ValueError("H-018 consumed ledger disappeared after its request")
        if self._strict_official_article_complete(item.source_product_id):
            self.checkpoint.ingredient_article_no_browser_recovery = recovery.model_copy(
                update={"phase": "probe_succeeded"}
            )
            self._save_checkpoint()
            return True

        article = state.article
        failure = article.last_error or "H-018 strict official article probe failed"
        article.status = StageStatus.PERMANENT_FAILED
        article.last_error = failure
        self._save_checkpoint()
        return False

    def _verified_h019_final_article_403_evidence(
        self,
        product_id: str,
        state: StageState,
        request_body: Mapping[str, Any],
    ) -> tuple[str, str, str] | None:
        """Verify H-018's second immutable 403 independently of its first raw."""

        if len(state.raw_paths) != 2:
            return None
        raw_ref = state.raw_paths[-1]
        candidate = state.model_copy(deep=True)
        candidate.raw_paths = [raw_ref]
        if not self._verified_product_article_403_raw(
            product_id,
            candidate,
            request_body,
        ):
            return None
        path = Path(raw_ref)
        if not path.is_absolute():
            path = self.project_root / path
        value = read_json(path.resolve(), None)
        meta = value.get("_meta") if isinstance(value, Mapping) else None
        if not isinstance(meta, Mapping):
            return None
        payload_sha256 = meta.get("payload_sha256")
        request_fingerprint = meta.get("request_fingerprint")
        if not isinstance(payload_sha256, str) or not isinstance(
            request_fingerprint,
            str,
        ):
            return None
        return raw_ref, payload_sha256, request_fingerprint

    def _assert_h019_tail_progress(
        self,
        tail: list[str],
        *,
        initial: bool,
        effective_exclusions: Mapping[str, IngredientScopeExclusion],
    ) -> None:
        """Allow only a settled prefix, one resumable item, then untouched tail."""

        saw_unsettled = False
        for product_id in tail:
            state = self.checkpoint.products[product_id]
            settled = bool(
                product_id in effective_exclusions
                or self._ingredients_product_is_complete(product_id)
            )
            if settled:
                if initial:
                    raise ValueError(f"H-019 initial tail is not untouched: {product_id}")
                if saw_unsettled:
                    raise ValueError("H-019 tail progress is not a contiguous prefix")
                continue
            all_untouched = all(
                self._stage_is_untouched(stage)
                for stage in (
                    state.detail,
                    state.article,
                    state.review_stats,
                    state.reviews,
                    state.image,
                )
            )
            if (initial or saw_unsettled) and not all_untouched:
                raise ValueError(f"H-019 initial tail is not untouched: {product_id}")
            if not initial and not saw_unsettled and not all_untouched:
                if not all(
                    self._stage_is_untouched(stage)
                    for stage in (state.review_stats, state.reviews, state.image)
                ):
                    raise ValueError(
                        f"H-019 tail touched a downstream stage: {product_id}"
                    )
                if state.detail.status is StageStatus.PERMANENT_FAILED or (
                    state.article.status is StageStatus.PERMANENT_FAILED
                ):
                    raise ValueError(
                        f"H-019 tail contains a permanent failure: {product_id}"
                    )
            saw_unsettled = True

    def _h019_skipped_product_digest(self) -> str:
        """Bind every mutable field of the explicitly skipped product."""

        product_id = self._h019_skipped_product_id
        if product_id is None:
            raise ValueError("H-019 preflight did not bind its skipped product")
        return stable_json_hash(
            self.checkpoint.products[product_id].model_dump(mode="json")
        )

    def _prepare_h019_skip_and_tail(
        self,
        items: list[OliveYoungRankingItem],
        selected: list[OliveYoungRankingItem],
        derived_scope: DerivedIngredientScope,
        *,
        pending: int,
    ) -> None:
        """Bind the failed H-018 product, preserve it, and authorize one tail chunk."""

        h017 = self.checkpoint.ingredient_article_browser_recovery
        h018 = self.checkpoint.ingredient_article_no_browser_recovery
        continuation = self.checkpoint.ingredient_tail_skip_continuation
        if h017 is None or h017.phase != "bootstrap_consumed":
            raise ValueError("H-019 requires the immutable consumed H-017 ledger")
        if h018 is None or h018.phase != "probe_consumed":
            raise ValueError("H-019 requires the immutable failed H-018 ledger")
        if self.allow_browser_fallback:
            raise ValueError("H-019 forbids browser fallback")
        if (
            self.h019_previous_target_limit != h018.previous_target_limit
            or self.h019_target_limit != h018.target_limit
            or self.h019_expected_tail_product_count
            != self.h019_target_limit - self.h019_previous_target_limit
            or self.h019_intermediate_target_limit - self.h019_previous_target_limit
            != self.h019_max_products_per_chunk
            or self.h019_target_limit - self.h019_intermediate_target_limit
            > self.h019_max_products_per_chunk
        ):
            raise ValueError("H-019 configured bounds are inconsistent")

        product_id = h018.product_id
        catalog_position = self.checkpoint.product_order.index(product_id) + 1
        first_pending = self._first_pending_ingredients_item(items)
        if (
            first_pending is None
            or first_pending.source_product_id != product_id
            or catalog_position != h018.catalog_position
            or catalog_position > self.h019_previous_target_limit
            or items[catalog_position - 1].source_product_id != product_id
        ):
            raise ValueError("H-019 blocked product is not the structural first pending")

        tail = self.checkpoint.product_order[
            self.h019_previous_target_limit : self.h019_target_limit
        ]
        if (
            len(tail) != self.h019_expected_tail_product_count
            or stable_json_hash(tail) != h018.tail_order_sha256
            or product_id in tail
        ):
            raise ValueError("H-019 final positional tail differs from H-018")
        expected_start = (
            self.h019_previous_target_limit
            if self.product_batch_limit == self.h019_intermediate_target_limit
            else self.h019_intermediate_target_limit
        )
        expected_selected = self.checkpoint.product_order[
            expected_start : self.product_batch_limit
        ]
        if [item.source_product_id for item in selected] != expected_selected:
            raise ValueError("H-019 selected slice is not its exact authorized chunk")
        if pending > self.h019_max_products_per_chunk:
            raise ValueError("H-019 pending chunk exceeds its configured request bound")

        product = self.checkpoint.products[product_id]
        detail = product.detail
        article = product.article
        if (
            detail.status not in {StageStatus.SUCCESS, StageStatus.WARNING}
            or detail.attempts != 1
            or len(detail.raw_paths) != 1
            or detail.last_error is not None
            or detail.collected != 1
            or detail.implementation_version != PARSER_VERSION
        ):
            raise ValueError("H-019 skipped detail is not the exact H-018 source state")
        expected_article = StageState(
            status=StageStatus.PERMANENT_FAILED,
            attempts=2,
            raw_paths=list(article.raw_paths),
            last_error="HTTP 403",
            implementation_version=ARTICLE_STAGE_VERSION,
        )
        if (
            article != expected_article
            or len(article.raw_paths) != 2
            or len(set(article.raw_paths)) != 2
        ):
            raise ValueError("H-019 skipped article is not the exact failed H-018 state")
        if not all(
            self._stage_is_untouched(stage)
            for stage in (product.review_stats, product.reviews, product.image)
        ):
            raise ValueError("H-019 skipped product has touched downstream stages")
        detail_evidence = self._verified_product_detail_200_article_evidence(
            product_id,
            product.detail,
        )
        if detail_evidence is None:
            raise ValueError("H-019 skipped product lacks its verified detail 200")
        request_body, detail_ref, detail_sha256, detail_fingerprint = detail_evidence
        if (
            detail_ref != h018.detail_raw_ref
            or detail_sha256 != h018.detail_payload_sha256
            or detail_fingerprint != h018.detail_request_fingerprint
            or stable_json_hash(request_body) != h018.article_request_sha256
            or article.raw_paths[0] != h018.failure_raw_ref
        ):
            raise ValueError("H-019 detail/initial failure differs from H-018")
        initial_candidate = article.model_copy(deep=True)
        initial_candidate.raw_paths = [article.raw_paths[0]]
        initial_failure = self._verified_product_article_403_evidence(
            product_id,
            initial_candidate,
            request_body,
        )
        if (
            initial_failure is None
            or initial_failure[0] != h018.failure_raw_ref
            or initial_failure[1] != h018.failure_payload_sha256
            or initial_failure[2] != h018.failure_request_fingerprint
        ):
            raise ValueError("H-019 initial immutable article 403 no longer verifies")
        final_failure = self._verified_h019_final_article_403_evidence(
            product_id,
            article,
            request_body,
        )
        if final_failure is None:
            raise ValueError("H-019 skipped product lacks its second immutable article 403")
        final_ref, final_sha256, final_fingerprint = final_failure
        if (
            final_ref == h018.failure_raw_ref
            or final_fingerprint != h018.failure_request_fingerprint
        ):
            raise ValueError("H-019 final article request differs from H-018")
        if find_raw_path(
            "oliveyoung",
            RawKind.PRODUCT,
            f"{product_id}_article_v2",
            1,
            root=self.raw_root,
        ) is not None or self._existing_article_record(product_id) is not None:
            raise ValueError("H-019 found an uncommitted article success for its skip")

        scope = self.checkpoint.ingredient_scope
        if scope is None or product_id in derived_scope.exclusions:
            raise ValueError("H-019 must preserve the semantic ingredient scope")
        if continuation is None:
            if scope != derived_scope:
                raise ValueError("H-019 initial semantic scope changed before authorization")
        else:
            current_exclusions = scope.exclusions
            derived_exclusions = derived_scope.exclusions
            if any(
                derived_exclusions.get(key) != value
                for key, value in current_exclusions.items()
            ):
                raise ValueError("H-019 semantic scope is not an additive resume")
            allowed_tail = set(tail)
            prior_ids = set(continuation.prior_ingredient_exclusions)
            if (
                not set(current_exclusions).difference(prior_ids).issubset(allowed_tail)
                or not set(derived_exclusions).difference(current_exclusions).issubset(
                    allowed_tail
                )
            ):
                raise ValueError("H-019 found a non-tail ingredient-scope mutation")
        self._assert_h019_tail_progress(
            tail,
            initial=continuation is None,
            effective_exclusions=derived_scope.exclusions,
        )
        chunks = (
            self.h019_intermediate_target_limit - self.h019_previous_target_limit,
            self.h019_target_limit - self.h019_intermediate_target_limit,
        )
        h017_hash = stable_json_hash(h017.model_dump(mode="json"))
        h018_hash = stable_json_hash(h018.model_dump(mode="json"))
        article_state_hash = stable_json_hash(article.model_dump(mode="json"))
        if continuation is None:
            if self.product_batch_limit != self.h019_intermediate_target_limit:
                raise ValueError("H-019 must authorize its first 100-product chunk first")
            continuation = IngredientTailSkipContinuation(
                policy_version=_H019_CONTINUATION_POLICY_VERSION,
                phase="first_chunk_in_progress",
                authorized_at=_utc_now(),
                product_id=product_id,
                catalog_position=catalog_position,
                previous_target_limit=self.h019_previous_target_limit,
                intermediate_target_limit=self.h019_intermediate_target_limit,
                target_limit=self.h019_target_limit,
                final_failure_raw_ref=final_ref,
                final_failure_payload_sha256=final_sha256,
                final_failure_request_fingerprint=final_fingerprint,
                article_request_sha256=stable_json_hash(request_body),
                failed_article_state_sha256=article_state_hash,
                skipped_product_state_sha256=stable_json_hash(
                    product.model_dump(mode="json")
                ),
                h017_recovery_sha256=h017_hash,
                h018_recovery_sha256=h018_hash,
                prior_ingredient_scope_sha256=stable_json_hash(
                    scope.model_dump(mode="json")
                ),
                prior_ingredient_exclusions=dict(scope.exclusions),
                tail_product_count=len(tail),
                tail_order_sha256=stable_json_hash(tail),
                max_products_per_chunk=self.h019_max_products_per_chunk,
                chunk_sizes=chunks,
            )
            self.checkpoint.ingredient_tail_skip_continuation = continuation
            self._save_checkpoint()
        else:
            immutable_expected = {
                "policy_version": _H019_CONTINUATION_POLICY_VERSION,
                "product_id": product_id,
                "catalog_position": catalog_position,
                "previous_target_limit": self.h019_previous_target_limit,
                "intermediate_target_limit": self.h019_intermediate_target_limit,
                "target_limit": self.h019_target_limit,
                "final_failure_raw_ref": final_ref,
                "final_failure_payload_sha256": final_sha256,
                "final_failure_request_fingerprint": final_fingerprint,
                "article_request_sha256": stable_json_hash(request_body),
                "failed_article_state_sha256": article_state_hash,
                "skipped_product_state_sha256": stable_json_hash(
                    product.model_dump(mode="json")
                ),
                "h017_recovery_sha256": h017_hash,
                "h018_recovery_sha256": h018_hash,
                "tail_product_count": len(tail),
                "tail_order_sha256": stable_json_hash(tail),
                "max_products_per_chunk": self.h019_max_products_per_chunk,
                "chunk_sizes": chunks,
            }
            observed = continuation.model_dump(mode="python")
            if any(observed[key] != value for key, value in immutable_expected.items()):
                raise ValueError("H-019 persisted continuation evidence is inconsistent")
            reconstructed_prior = self._ingredient_scope_value(
                continuation.prior_ingredient_exclusions
            )
            if (
                stable_json_hash(reconstructed_prior.model_dump(mode="json"))
                != continuation.prior_ingredient_scope_sha256
            ):
                raise ValueError("H-019 prior semantic scope lineage is inconsistent")
            checkpoint_changed = scope != derived_scope
            if checkpoint_changed:
                self.checkpoint.ingredient_scope = derived_scope
                self._prepared_ingredient_scope = derived_scope
            if self.product_batch_limit == self.h019_intermediate_target_limit:
                if continuation.phase != "first_chunk_in_progress":
                    raise ValueError("H-019 first chunk is not resumable")
            else:
                if continuation.phase == "first_chunk_succeeded":
                    continuation = continuation.model_copy(
                        update={"phase": "final_chunk_in_progress"}
                    )
                    self.checkpoint.ingredient_tail_skip_continuation = continuation
                    checkpoint_changed = True
                elif continuation.phase != "final_chunk_in_progress":
                    raise ValueError("H-019 final chunk is not authorized")
            if checkpoint_changed:
                self._save_checkpoint()
        self._h019_skipped_product_id = product_id

    def _prepare_ingredients_first_batch(self) -> list[OliveYoungRankingItem]:
        """Resolve one exact cumulative target without entering listing stages."""

        if not self.checkpoint.categories or not all(
            state.complete for state in self.checkpoint.categories.values()
        ):
            raise ValueError("ingredients-first mode requires completed category listings")
        if len(self.checkpoint.product_order) != self.ingredients_target_limit:
            raise ValueError("ingredients-first mode requires the exact approved product order")
        # This gate is deliberately before scope derivation or any checkpoint
        # save: a consumed browser authorization cannot be bypassed through a
        # normal cumulative limit or an older special retry mode.
        self._assert_h018_global_gate()
        if (
            self.retry_ingredients_final_article_403_browser
            and self.checkpoint.ingredient_article_browser_recovery is not None
            and self.checkpoint.ingredient_article_browser_recovery.phase
            == "bootstrap_consumed"
        ):
            raise ValueError("H-017 visible browser bootstrap was already consumed")
        items = self._catalog_items_from_interim()
        if (
            self.retry_ingredients_final_article_403_browser
            or self.retry_ingredients_final_article_403_no_browser
            or self.skip_ingredients_blocked_article_continue_tail
        ):
            prior: list[OliveYoungRankingItem] = []
            selected: list[OliveYoungRankingItem] = []
        else:
            batch_start = (
                self.h016_previous_target_limit
                if self.retry_ingredients_next_detail_403_browser
                else self.ingredients_completed_prefix
            )
            prior = items[:batch_start]
            selected = items[batch_start : self.product_batch_limit]
            if len(prior) != batch_start:
                raise ValueError("ingredients-first completed prefix cannot be resolved")
            expected = self.product_batch_limit - batch_start
            if len(selected) != expected:
                raise ValueError("ingredients-first target slice length mismatch")
        # Revalidate every previously committed exclusion before any request,
        # then atomically migrate newly discovered saved-200 evidence.
        defer_new_scope = bool(
            self.retry_ingredients_next_detail_403_browser
            or self.retry_ingredients_final_article_403_browser
            or self.retry_ingredients_final_article_403_no_browser
            or self.skip_ingredients_blocked_article_continue_tail
            or (
                self.checkpoint.ingredient_scope is None
                and (
                    self.retry_ingredients_403_browser
                    or self.retry_ingredients_article_403_browser
                )
            )
        )
        derived_scope = self._ensure_ingredient_scope(commit=not defer_new_scope)
        first_pending = self._first_pending_ingredients_item(items)
        if self.retry_ingredients_final_article_403_browser:
            if first_pending is None:
                raise ValueError("H-017 has no incomplete product to recover")
            first_id = first_pending.source_product_id
            first_position = self.checkpoint.product_order.index(first_id) + 1
            if first_position > self.h017_previous_target_limit:
                raise ValueError("H-017 first pending product is outside the previous target")
            prior = [
                item
                for item in items[: self.h017_previous_target_limit]
                if item.source_product_id != first_id
            ]
            selected = [
                first_pending,
                *items[self.h017_previous_target_limit : self.h017_target_limit],
            ]
        if self.retry_ingredients_final_article_403_no_browser:
            if first_pending is None:
                raise ValueError("H-018 has no incomplete product to probe")
            first_id = first_pending.source_product_id
            first_position = self.checkpoint.product_order.index(first_id) + 1
            if first_position > self.h018_previous_target_limit:
                raise ValueError("H-018 first pending product is outside the previous target")
            prior = [
                item
                for item in items[: self.h018_previous_target_limit]
                if item.source_product_id != first_id
            ]
            selected = [first_pending]
        if self.skip_ingredients_blocked_article_continue_tail:
            h018 = self.checkpoint.ingredient_article_no_browser_recovery
            if h018 is None:
                raise ValueError("H-019 has no bound H-018 product to skip")
            continuation = self.checkpoint.ingredient_tail_skip_continuation
            if (
                continuation is None
                and self.product_batch_limit != self.h019_intermediate_target_limit
            ):
                raise ValueError("H-019 must authorize its first 100-product chunk first")
            first_id = h018.product_id
            batch_start = (
                self.h019_previous_target_limit
                if self.product_batch_limit == self.h019_intermediate_target_limit
                else self.h019_intermediate_target_limit
            )
            prior = [
                item
                for item in items[:batch_start]
                if item.source_product_id != first_id
            ]
            selected = items[batch_start : self.product_batch_limit]
        retry_candidate_id = (
            first_pending.source_product_id
            if (
                (
                    self.retry_ingredients_403_browser
                    or self.retry_ingredients_article_403_browser
                    or self.retry_ingredients_next_detail_403_browser
                    or self.retry_ingredients_final_article_403_browser
                    or self.retry_ingredients_final_article_403_no_browser
                )
                and first_pending is not None
            )
            else None
        )
        for item in prior:
            if not (
                self._ingredients_product_is_settled(item.source_product_id)
                or (
                    self.skip_ingredients_blocked_article_continue_tail
                    and item.source_product_id in derived_scope.exclusions
                )
            ):
                raise ValueError(
                    "ingredients-first prefix product is incomplete: "
                    f"{item.source_product_id}"
                )
        pending = 0
        for item in selected:
            state = self.checkpoint.products[item.source_product_id]
            if not any(not membership.is_temporarily_sold_out for membership in state.memberships):
                raise ValueError(
                    f"ingredients-first product is not proven available: {item.source_product_id}"
                )
            if self._ingredients_product_is_settled(item.source_product_id) or (
                self.skip_ingredients_blocked_article_continue_tail
                and item.source_product_id in derived_scope.exclusions
            ):
                continue
            pending += 1
            if state.detail.status not in {
                StageStatus.PENDING,
                StageStatus.RETRYABLE_FAILED,
                StageStatus.SUCCESS,
                StageStatus.WARNING,
            }:
                if not (
                    item.source_product_id == retry_candidate_id
                    and state.detail.status is StageStatus.PERMANENT_FAILED
                ):
                    raise ValueError(
                        f"ingredients-first detail is not resumable: {item.source_product_id}"
                    )
            if state.article.status not in {
                StageStatus.PENDING,
                StageStatus.RETRYABLE_FAILED,
                StageStatus.SUCCESS,
                StageStatus.WARNING,
            }:
                if not (
                    (
                        self.retry_ingredients_article_403_browser
                        or self.retry_ingredients_final_article_403_browser
                    )
                    and item.source_product_id == retry_candidate_id
                    and state.article.status is StageStatus.PERMANENT_FAILED
                ):
                    raise ValueError(
                        "ingredients-first article is not resumable: "
                        f"{item.source_product_id}"
                    )
        if (
            pending > self.ingredients_max_products_per_run
            and not (
                self.retry_ingredients_403_browser
                or self.retry_ingredients_article_403_browser
                or self.retry_ingredients_next_detail_403_browser
                or self.retry_ingredients_final_article_403_browser
                or self.retry_ingredients_final_article_403_no_browser
                or self.skip_ingredients_blocked_article_continue_tail
            )
        ):
            raise ValueError(
                "ingredients-first target contains more pending products than the configured "
                "per-run maximum"
            )
        if self.retry_ingredients_403_browser:
            self._prepare_h014_ingredients_403_retry(items, selected)
        if self.retry_ingredients_article_403_browser:
            self._prepare_h015_ingredients_article_403_retry(items, selected)
        if self.retry_ingredients_next_detail_403_browser:
            self._prepare_h016_ingredients_detail_403_retry(
                items,
                selected,
                derived_scope,
                pending=pending,
            )
        if self.retry_ingredients_final_article_403_browser:
            self._prepare_h017_ingredients_article_403_retry(
                items,
                selected,
                derived_scope,
                pending=pending,
            )
        if self.retry_ingredients_final_article_403_no_browser:
            self._prepare_h018_ingredients_article_probe(
                items,
                selected,
                derived_scope,
                pending=pending,
            )
        if self.skip_ingredients_blocked_article_continue_tail:
            self._prepare_h019_skip_and_tail(
                items,
                selected,
                derived_scope,
                pending=pending,
            )
        if defer_new_scope and not (
            self.retry_ingredients_next_detail_403_browser
            or self.retry_ingredients_final_article_403_browser
            or self.retry_ingredients_final_article_403_no_browser
            or self.skip_ingredients_blocked_article_continue_tail
        ):
            # The bounded H-014/H-015 evidence verifier has now passed. Commit
            # the additive migration only after corrupt retry evidence can no
            # longer cause a byte-changing preflight failure.
            self.checkpoint.ingredient_scope = derived_scope
            self._save_checkpoint()
        self._ingredients_preflight_passed = True
        return selected

    def _process_ingredients_product(self, item: OliveYoungRankingItem) -> bool:
        """Run only detail then official article; never enter reviews or images."""

        product_id = item.source_product_id
        if self._ingredients_product_is_settled(product_id):
            return True
        state = self.checkpoint.products[product_id]
        self._collect_detail(item, state.detail)
        if state.detail.status not in {StageStatus.SUCCESS, StageStatus.WARNING}:
            return False
        if self._commit_ingredient_scope_exclusion(product_id):
            return True
        article_path = self.paths["interim_product_articles"]
        before_size = article_path.stat().st_size if article_path.is_file() else 0
        before_refs = tuple(state.article.raw_paths)
        self._collect_article(item, state.article, require_official=True)
        after_size = article_path.stat().st_size if article_path.is_file() else 0
        if tuple(state.article.raw_paths) != before_refs and after_size == before_size:
            # A pre-existing compatible row was attached to the checkpoint;
            # rebuild once so that old physical row can become active.
            self._strict_article_ids = set()
            self._strict_article_offset = 0
        if self._commit_ingredient_scope_exclusion(product_id):
            return True
        if self._strict_official_article_complete(product_id):
            return True
        if state.article.status not in {StageStatus.SUCCESS, StageStatus.WARNING}:
            # Preserve retryability/permanence (especially immutable HTTP 403)
            # instead of masking transport failure as a parse warning.
            return False
        marker = "official_article_required_fields_missing"
        if marker not in state.article.warnings:
            state.article.warnings.append(marker)
        state.article.status = StageStatus.WARNING
        state.article.last_error = marker
        self._save_checkpoint()
        return False

    @staticmethod
    def _has_ingredients_stage_http_403(state: ProductCrawlStateV2) -> bool:
        """Fail closed when either allowed network stage records HTTP 403."""

        return any(
            stage.status is StageStatus.PERMANENT_FAILED
            and stage.last_error is not None
            and "HTTP 403" in stage.last_error
            for stage in (state.detail, state.article)
        )

    def _run_ingredients_first_batch(self) -> None:
        selected = self._prepare_ingredients_first_batch()
        if self.retry_ingredients_article_403_browser:
            self._bootstrap_h015_article_retry()
        if self.retry_ingredients_next_detail_403_browser:
            self._bootstrap_h016_detail_retry()
        if self.retry_ingredients_final_article_403_browser:
            self._bootstrap_h017_article_retry()
        if self.retry_ingredients_final_article_403_no_browser:
            self._consume_h018_article_probe()
        h019_authority_before = (
            stable_json_hash(
                {
                    "h017": self.checkpoint.ingredient_article_browser_recovery.model_dump(
                        mode="json"
                    ),
                    "h018": self.checkpoint.ingredient_article_no_browser_recovery.model_dump(
                        mode="json"
                    ),
                    "skipped_product": self._h019_skipped_product_digest(),
                }
            )
            if self.skip_ingredients_blocked_article_continue_tail
            else None
        )
        h018_tail_before = (
            self._h018_tail_stage_digest()
            if self.retry_ingredients_final_article_403_no_browser
            else None
        )
        self.summary.categories_completed = sum(
            state.complete for state in self.checkpoint.categories.values()
        )
        self.summary.category_pages_collected = sum(
            len(state.pages) for state in self.checkpoint.categories.values()
        )
        self.summary.listing_occurrences = sum(
            page.item_count
            for category in self.checkpoint.categories.values()
            for page in category.pages.values()
        )
        self.summary.products_discovered = len(self.checkpoint.product_order)
        self.summary.products_selected_for_processing = len(selected)

        consecutive_incomplete = 0
        halted = False
        chunk_size = self.ingredients_max_products_per_run
        for chunk_number, chunk_start in enumerate(
            range(0, len(selected), chunk_size),
            start=1,
        ):
            chunk = selected[chunk_start : chunk_start + chunk_size]
            protected_before = self._ingredients_protected_scope_digest()
            for offset, item in enumerate(chunk):
                batch_start = (
                    self.h016_previous_target_limit
                    if self.retry_ingredients_next_detail_403_browser
                    else self.ingredients_completed_prefix
                )
                catalog_position = (
                    self.checkpoint.product_order.index(item.source_product_id) + 1
                    if (
                        self.retry_ingredients_final_article_403_browser
                        or self.retry_ingredients_final_article_403_no_browser
                        or self.skip_ingredients_blocked_article_continue_tail
                    )
                    else batch_start + chunk_start + offset + 1
                )
                logger.info(
                    "ingredients-first catalog position {}/{}: {}",
                    catalog_position,
                    self.product_batch_limit,
                    item.source_product_id,
                )
                complete = (
                    self._process_h018_article_probe(item)
                    if self.retry_ingredients_final_article_403_no_browser
                    else self._process_ingredients_product(item)
                )
                if self._has_ingredients_stage_http_403(
                    self.checkpoint.products[item.source_product_id]
                ):
                    logger.error(
                        "ingredients-first stopped at product detail/article HTTP 403: {}",
                        item.source_product_id,
                    )
                    halted = True
                    break
                if (
                    self.retry_ingredients_next_detail_403_browser
                    or self.retry_ingredients_final_article_403_browser
                    or self.retry_ingredients_final_article_403_no_browser
                    or self.skip_ingredients_blocked_article_continue_tail
                ) and not complete:
                    logger.error(
                        "bounded recovery stopped at the first unresolved quality issue: {}",
                        item.source_product_id,
                    )
                    halted = True
                    break
                consecutive_incomplete = (
                    0 if complete else consecutive_incomplete + 1
                )
                if consecutive_incomplete >= self.ingredients_failure_limit:
                    logger.error(
                        "ingredients-first stopped after {} consecutive incomplete products",
                        consecutive_incomplete,
                    )
                    halted = True
                    break

            protected_after = self._ingredients_protected_scope_digest()
            if protected_after != protected_before:
                raise RuntimeError(
                    "ingredients-first scope guard detected listing/review/image mutation"
                )
            if (
                h018_tail_before is not None
                and self._h018_tail_stage_digest() != h018_tail_before
            ):
                raise RuntimeError("H-018 probe mutated the protected final tail")
            if h019_authority_before is not None:
                observed_authority = stable_json_hash(
                    {
                        "h017": self.checkpoint.ingredient_article_browser_recovery.model_dump(
                            mode="json"
                        ),
                        "h018": self.checkpoint.ingredient_article_no_browser_recovery.model_dump(
                            mode="json"
                        ),
                        "skipped_product": self._h019_skipped_product_digest(),
                    }
                )
                if observed_authority != h019_authority_before:
                    raise RuntimeError("H-019 mutated its skipped product or source ledgers")
            self._save_checkpoint()
            chunk_resolved = sum(
                self._ingredients_product_is_settled(item.source_product_id)
                for item in chunk
            )
            if not halted and chunk_resolved != len(chunk):
                logger.error(
                    "ingredients-first chunk {} failed strict detail/article quality "
                    "gate: resolved={}/{}",
                    chunk_number,
                    chunk_resolved,
                    len(chunk),
                )
                halted = True
            logger.info(
                "ingredients-first chunk {} committed: selected={}, resolved={}, halted={}",
                chunk_number,
                len(chunk),
                chunk_resolved,
                halted,
            )
            if halted:
                break

        if self.skip_ingredients_blocked_article_continue_tail and not halted:
            if not all(
                self._ingredients_product_is_settled(item.source_product_id)
                for item in selected
            ):
                raise RuntimeError("H-019 chunk ended without resolving every selected item")
            continuation = self.checkpoint.ingredient_tail_skip_continuation
            if continuation is None:
                raise ValueError("H-019 continuation ledger disappeared")
            expected_phase = (
                "first_chunk_in_progress"
                if self.product_batch_limit == self.h019_intermediate_target_limit
                else "final_chunk_in_progress"
            )
            next_phase = (
                "first_chunk_succeeded"
                if self.product_batch_limit == self.h019_intermediate_target_limit
                else "tail_succeeded"
            )
            if continuation.phase != expected_phase:
                raise ValueError("H-019 chunk phase changed unexpectedly")
            self.checkpoint.ingredient_tail_skip_continuation = continuation.model_copy(
                update={"phase": next_phase}
            )
            self._save_checkpoint()

        completed = sum(
            self._ingredients_product_is_complete(item.source_product_id)
            for item in selected
        )
        selected_excluded = sum(
            self._ingredients_product_is_excluded(item.source_product_id)
            for item in selected
        )
        scope = self.checkpoint.ingredient_scope
        exclusions = scope.exclusions if scope is not None else {}
        self.summary.products_excluded_late_unavailable = sum(
            exclusion.reason is IngredientScopeExclusionReason.LATE_UNAVAILABLE
            for exclusion in exclusions.values()
        )
        self.summary.products_excluded_non_cosmetic = sum(
            exclusion.reason
            in {
                IngredientScopeExclusionReason.LEGAL_NON_COSMETIC_MEDICAL_DEVICE,
                IngredientScopeExclusionReason.LEGAL_NON_COSMETIC_QUASI_DRUG,
            }
            for exclusion in exclusions.values()
        )
        self.summary.effective_ingredient_target = (
            scope.effective_target_count
            if scope is not None
            else len(self.checkpoint.product_order)
        )
        continuation = self.checkpoint.ingredient_tail_skip_continuation
        skipped_id = continuation.product_id if continuation is not None else None
        self.summary.products_user_approved_skipped = int(skipped_id is not None)
        self.summary.actionable_ingredient_target = max(
            0,
            self.summary.effective_ingredient_target
            - self.summary.products_user_approved_skipped,
        )
        self.summary.actionable_products_completed = sum(
            product_id != skipped_id
            and product_id not in exclusions
            and self._ingredients_product_is_complete(product_id)
            for product_id in self.checkpoint.product_order
        )
        self.summary.actionable_collection_complete = bool(
            continuation is not None
            and continuation.phase == "tail_succeeded"
            and self.summary.actionable_products_completed
            == self.summary.actionable_ingredient_target
        )
        self.summary.products_completed = completed
        self.summary.products_incomplete = len(selected) - completed - selected_excluded
        self.summary.batch_complete = self.summary.products_incomplete == 0

    def _run_cumulative_50_expansion(self) -> None:
        """Process only new catalog positions with a two-product circuit breaker."""

        selected = self._prepare_cumulative_50_expansion()
        self.summary.categories_completed = sum(
            state.complete for state in self.checkpoint.categories.values()
        )
        self.summary.category_pages_collected = sum(
            len(state.pages) for state in self.checkpoint.categories.values()
        )
        self.summary.listing_occurrences = sum(
            page.item_count
            for category in self.checkpoint.categories.values()
            for page in category.pages.values()
        )
        self.summary.products_discovered = len(self.checkpoint.product_order)
        self.summary.products_selected_for_processing = len(selected)

        consecutive_incomplete = 0
        for catalog_position, item in enumerate(
            selected,
            start=self.expansion_previous_limit + 1,
        ):
            logger.info(
                "cumulative-50 expansion catalog position {}/{}: {}",
                catalog_position,
                self.expansion_target_limit,
                item.source_product_id,
            )
            complete = self._process_cumulative_expansion_product(item)
            consecutive_incomplete = 0 if complete else consecutive_incomplete + 1
            if consecutive_incomplete >= self.expansion_failure_limit:
                logger.error(
                    "cumulative-50 expansion stopped after {} consecutive incomplete products",
                    consecutive_incomplete,
                )
                break

        completed = sum(
            self._product_batch_is_complete(item.source_product_id)
            for item in selected
        )
        self.summary.products_completed = completed
        self.summary.products_incomplete = len(selected) - completed
        self.summary.batch_complete = self.summary.products_incomplete == 0

    def _max_review_pages_per_product(self) -> int:
        if self.retry_review_406_probe:
            return 1
        return super()._max_review_pages_per_product()

    def _run_review_406_probe(self) -> None:
        """Issue only one stats GET and one cursor POST for one proven product."""

        item = self._prepare_review_406_probe()
        product_state = self.checkpoint.products[item.source_product_id]
        self.summary.categories_completed = sum(
            state.complete for state in self.checkpoint.categories.values()
        )
        self.summary.category_pages_collected = sum(
            len(state.pages) for state in self.checkpoint.categories.values()
        )
        self.summary.listing_occurrences = sum(
            page.item_count
            for category in self.checkpoint.categories.values()
            for page in category.pages.values()
        )
        self.summary.products_discovered = len(self.checkpoint.product_order)
        self.summary.products_selected_for_processing = 1
        self._collect_review_stats(item, product_state.review_stats)
        self._collect_reviews(item, product_state.reviews)
        acceptable = {StageStatus.SUCCESS, StageStatus.WARNING}
        complete = (
            product_state.review_stats.status in acceptable
            and product_state.reviews.status in acceptable
        )
        self.summary.products_completed = int(complete)
        self.summary.products_incomplete = int(not complete)
        self.summary.batch_complete = complete

    def _run_review_406_batch(self) -> None:
        """Resume only review metadata/text for the exact approved product batch."""

        selected = self._prepare_review_406_batch()
        self.summary.categories_completed = sum(
            state.complete for state in self.checkpoint.categories.values()
        )
        self.summary.category_pages_collected = sum(
            len(state.pages) for state in self.checkpoint.categories.values()
        )
        self.summary.listing_occurrences = sum(
            page.item_count
            for category in self.checkpoint.categories.values()
            for page in category.pages.values()
        )
        self.summary.products_discovered = len(self.checkpoint.product_order)
        self.summary.products_selected_for_processing = len(selected)

        consecutive_failures = 0
        acceptable_stats = {StageStatus.SUCCESS, StageStatus.WARNING}
        for position, item in enumerate(selected, start=1):
            product_state = self.checkpoint.products[item.source_product_id]
            logger.info(
                "review-only batch {}/{}: {}",
                position,
                len(selected),
                item.source_product_id,
            )
            self._collect_review_stats(item, product_state.review_stats)
            if product_state.review_stats.status in acceptable_stats:
                self._collect_reviews(item, product_state.reviews)
            complete = (
                product_state.review_stats.status in acceptable_stats
                and product_state.reviews.status is StageStatus.SUCCESS
            )
            consecutive_failures = 0 if complete else consecutive_failures + 1
            if consecutive_failures >= self.review_batch_failure_limit:
                logger.error(
                    "review-only batch stopped after {} consecutive product failures",
                    consecutive_failures,
                )
                break

        completed = sum(
            self.checkpoint.products[item.source_product_id].review_stats.status
            in acceptable_stats
            and self.checkpoint.products[item.source_product_id].reviews.status
            is StageStatus.SUCCESS
            for item in selected
        )
        self.summary.products_completed = completed
        self.summary.products_incomplete = len(selected) - completed
        self.summary.batch_complete = self.summary.products_incomplete == 0

    def _run_review_date_reparse_probe(self) -> None:
        """Reparse one verified cached page without entering any transport path."""

        item, saved = self._prepare_review_date_reparse_probe()
        state = self.checkpoint.products[item.source_product_id].reviews
        endpoint = self.config.endpoints["review_cursor_current"]
        url = self._endpoint_url("review_cursor_current")
        request_body = build_review_request(item.source_product_id, 1, None, None, None)
        cached_request = self._validate_cached_review_request(
            saved,
            endpoint=endpoint,
            url=url,
            request_body=request_body,
        )
        trial_keywords = tuple(
            str(value)
            for value in self.config.review.get("trial_disclosure_keywords", [])
        )
        self._persist_review_page_snapshot(
            item,
            state,
            saved,
            request_body=cached_request,
            trial_keywords=trial_keywords,
        )
        if state.warnings:
            state.status = StageStatus.WARNING
        elif state.collected >= self.review_limit or not state.has_next:
            state.status = StageStatus.SUCCESS
        else:
            state.status = StageStatus.WARNING
            state.warnings.append("review_page_limit_reached")
        state.last_error = None
        self.summary.categories_completed = sum(
            category.complete for category in self.checkpoint.categories.values()
        )
        self.summary.products_discovered = len(self.checkpoint.product_order)
        self.summary.products_selected_for_processing = 1
        self.summary.products_completed = int(state.status is StageStatus.SUCCESS)
        self.summary.products_incomplete = int(state.status is not StageStatus.SUCCESS)
        self.summary.batch_complete = state.status is StageStatus.SUCCESS
        self._save_checkpoint()

    def migrate_ingredient_scope_offline(self) -> CatalogCrawlSummary:
        """Atomically derive typed exclusions from saved raws without transport."""

        started = time.monotonic()
        if self.client.request_count != 0:
            raise RuntimeError("offline ingredient-scope migration requires a fresh client")
        if not self.checkpoint.categories or not all(
            state.complete for state in self.checkpoint.categories.values()
        ):
            raise ValueError("ingredient-scope migration requires completed category listings")
        if len(self.checkpoint.product_order) != self.ingredients_target_limit:
            raise ValueError("ingredient-scope migration requires the exact full product order")

        protected_before = self._ingredients_protected_scope_digest()
        stage_before = stable_json_hash(
            {
                product_id: {
                    "detail": state.detail.model_dump(mode="json"),
                    "article": state.article.model_dump(mode="json"),
                }
                for product_id, state in self.checkpoint.products.items()
            }
        )
        scope = self._ensure_ingredient_scope()
        protected_after = self._ingredients_protected_scope_digest()
        stage_after = stable_json_hash(
            {
                product_id: {
                    "detail": state.detail.model_dump(mode="json"),
                    "article": state.article.model_dump(mode="json"),
                }
                for product_id, state in self.checkpoint.products.items()
            }
        )
        if protected_after != protected_before or stage_after != stage_before:
            raise RuntimeError("ingredient-scope migration changed protected crawl state")
        if self.client.request_count != 0:
            raise RuntimeError("ingredient-scope migration unexpectedly used transport")

        completed = sum(
            self._ingredients_product_is_complete(product_id)
            for product_id in self.checkpoint.product_order
            if product_id not in scope.exclusions
        )
        self.summary.categories_completed = len(self.checkpoint.categories)
        self.summary.category_pages_collected = sum(
            len(state.pages) for state in self.checkpoint.categories.values()
        )
        self.summary.products_discovered = len(self.checkpoint.product_order)
        self.summary.products_selected_for_processing = len(self.checkpoint.product_order)
        self.summary.products_excluded_late_unavailable = sum(
            exclusion.reason is IngredientScopeExclusionReason.LATE_UNAVAILABLE
            for exclusion in scope.exclusions.values()
        )
        self.summary.products_excluded_non_cosmetic = sum(
            exclusion.reason
            in {
                IngredientScopeExclusionReason.LEGAL_NON_COSMETIC_MEDICAL_DEVICE,
                IngredientScopeExclusionReason.LEGAL_NON_COSMETIC_QUASI_DRUG,
            }
            for exclusion in scope.exclusions.values()
        )
        self.summary.effective_ingredient_target = scope.effective_target_count
        self.summary.products_completed = completed
        self.summary.products_incomplete = scope.effective_target_count - completed
        self.summary.batch_complete = self.summary.products_incomplete == 0
        self.summary.network_requests = 0
        self.summary.elapsed_seconds = round(time.monotonic() - started, 3)
        return self.summary

    def run(self) -> CatalogCrawlSummary:
        """Collect listings first, then process a cumulative available-product batch."""

        started = time.monotonic()
        # This check must precede every branch and every finally block that can
        # save the checkpoint. Offline test/reparse clients remain unaffected.
        self._assert_persistent_recovery_run_gate()
        if self.reparse_review_date_probe:
            # Eligibility failures are a strict no-op: in particular, a
            # second invocation must not even refresh checkpoint.updated_at.
            self._run_review_date_reparse_probe()
            self.summary.network_requests = self.client.request_count
            self.summary.elapsed_seconds = round(time.monotonic() - started, 3)
            return self.summary
        if self.retry_review_406_batch:
            # Preflight errors are strict no-ops: _prepare_review_406_batch
            # validates the entire selected set before its single checkpoint
            # replace, and this branch never enters category/product stages.
            try:
                self._run_review_406_batch()
            finally:
                self.summary.network_requests = self.client.request_count
                self.summary.elapsed_seconds = round(time.monotonic() - started, 3)
                if self._review_batch_preflight_passed:
                    self._save_checkpoint()
            return self.summary
        if self.ingredients_first:
            # This branch never enters category, review, or image collection.
            # Every stage persists independently and a passed preflight permits
            # the final checkpoint summary replace.
            try:
                self._run_ingredients_first_batch()
            finally:
                self.summary.network_requests = self.client.request_count
                self.summary.elapsed_seconds = round(time.monotonic() - started, 3)
                if self._ingredients_preflight_passed:
                    self._save_checkpoint()
            return self.summary
        if self.expand_cumulative_50:
            # The preflight is a strict no-op on failure.  Once it passes,
            # each individual stage persists its own resume checkpoint and
            # the final replace records the breaker outcome.
            try:
                self._run_cumulative_50_expansion()
            finally:
                self.summary.network_requests = self.client.request_count
                self.summary.elapsed_seconds = round(time.monotonic() - started, 3)
                if self._expansion_preflight_passed:
                    self._save_checkpoint()
            return self.summary
        try:
            if self.retry_review_406_probe:
                self._run_review_406_probe()
                return self.summary
            for category_key in CATALOG_CATEGORY_KEYS:
                self._collect_category(category_key)
            if not all(state.complete for state in self.checkpoint.categories.values()):
                raise RuntimeError("all category listings must complete before product stages")
            self._rebuild_global_product_order()
            items = self._catalog_items_from_interim()
            self.summary.categories_completed = len(self.checkpoint.categories)
            self.summary.category_pages_collected = sum(
                len(state.pages) for state in self.checkpoint.categories.values()
            )
            self.summary.listing_occurrences = sum(
                page.item_count
                for category in self.checkpoint.categories.values()
                for page in category.pages.values()
            )
            excluded = [
                state
                for state in self.checkpoint.products.values()
                if state.memberships
                and all(item.is_temporarily_sold_out for item in state.memberships)
            ]
            self.summary.products_excluded_sold_out = len(excluded)
            self.summary.products_discovered = len(items)
            selected = items[: self.product_batch_limit]
            self.summary.products_selected_for_processing = len(selected)
            for position, item in enumerate(selected, start=1):
                logger.info(
                    "전수 상품 batch {}/{} 처리: {}",
                    position,
                    len(selected),
                    item.source_product_id,
                )
                state = self.checkpoint.products[item.source_product_id]
                self._collect_detail(item, state.detail)
                self._collect_article(item, state.article)
                self._collect_review_stats(item, state.review_stats)
                self._collect_reviews(item, state.reviews)
                self._collect_image(item, state.image)
            completed = sum(
                self._product_batch_is_complete(item.source_product_id) for item in selected
            )
            self.summary.products_completed = completed
            self.summary.products_incomplete = len(selected) - completed
            self.summary.batch_complete = self.summary.products_incomplete == 0
        finally:
            self.summary.network_requests = self.client.request_count
            self.summary.elapsed_seconds = round(time.monotonic() - started, 3)
            self._save_checkpoint()
        return self.summary
