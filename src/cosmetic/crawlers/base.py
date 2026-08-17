"""Shared state and raw-capture primitives for resumable collection pipelines."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from cosmetic.common.compat import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cosmetic.common.http import CapturedResponse
from cosmetic.common.raw_store import RawKind, RawWriteResult, write_raw


class StageStatus(StrEnum):
    PENDING = "pending"
    SUCCESS = "success"
    WARNING = "warning"
    RETRYABLE_FAILED = "retryable_failed"
    PERMANENT_FAILED = "permanent_failed"


class StageState(BaseModel):
    """Checkpoint state for one independently resumable product stage."""

    model_config = ConfigDict(extra="forbid")

    status: StageStatus = StageStatus.PENDING
    attempts: int = Field(default=0, ge=0)
    raw_paths: list[str] = Field(default_factory=list)
    last_error: str | None = None
    page: int = Field(default=1, ge=1)
    page_offset: int = Field(default=0, ge=0)
    next_cursor_id: Any = None
    next_cursor_score: Any = None
    next_cursor_count: int | None = Field(default=None, ge=0)
    has_next: bool = True
    collected: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)
    implementation_version: str | None = None


class ProductCrawlState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detail: StageState = Field(default_factory=StageState)
    article: StageState = Field(default_factory=StageState)
    review_stats: StageState = Field(default_factory=StageState)
    reviews: StageState = Field(default_factory=StageState)
    image: StageState = Field(default_factory=StageState)


class LegacyCrawlCheckpoint(BaseModel):
    """Version 1 checkpoint retained only for backward-compatible readers."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    source: str = "oliveyoung"
    category: str
    config_sha256: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    ranking: StageState = Field(default_factory=StageState)
    product_order: list[str] = Field(default_factory=list)
    products: dict[str, ProductCrawlState] = Field(default_factory=dict)


# Keep the old public name until the main crawler explicitly switches to v2.
# This prevents an accidental in-place interpretation of a v1 checkpoint as a
# v2 job while preserving all existing callers and serialized checkpoints.
CrawlCheckpoint = LegacyCrawlCheckpoint


class ScopeCategory(BaseModel):
    """One approved source category in deterministic traversal order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    source_category_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
    name: str = Field(min_length=1)


class JobScope(BaseModel):
    """Canonical, fingerprintable contract for the approved full collection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    categories: tuple[ScopeCategory, ...] = Field(min_length=4, max_length=4)
    product_scope: Literal["current_displayed_unique_goods"] = (
        "current_displayed_unique_goods"
    )
    reviews_per_product: int = Field(default=20, ge=0)
    review_sort: Literal["DATETIME_DESC"] = "DATETIME_DESC"
    review_type: Literal["ALL"] = "ALL"
    review_page_size: int = Field(default=10, ge=1)
    image_policy: Literal["representative_only_no_review_images"] = (
        "representative_only_no_review_images"
    )
    availability_policy: Literal["exclude_temporarily_sold_out"] = (
        "exclude_temporarily_sold_out"
    )

    @model_validator(mode="after")
    def require_unique_categories(self) -> JobScope:
        keys = [category.key for category in self.categories]
        source_ids = [category.source_category_id for category in self.categories]
        if len(keys) != len(set(keys)):
            raise ValueError("job scope category keys must be unique")
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("job scope source category IDs must be unique")
        return self

    def fingerprint(self) -> str:
        """Return a stable digest whose category order is intentionally significant."""

        return stable_json_hash(self.model_dump(mode="json"))


class RankingPageState(BaseModel):
    """Resume state and provenance for one immutable category response page."""

    model_config = ConfigDict(extra="forbid")

    page: int = Field(ge=1)
    status: StageStatus = StageStatus.PENDING
    attempts: int = Field(default=0, ge=0)
    raw_paths: list[str] = Field(default_factory=list)
    request_fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    payload_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    page_signature: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    item_count: int = Field(default=0, ge=0)
    product_ids: list[str] = Field(default_factory=list)
    last_error: str | None = None
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_unique_product_ids(self) -> RankingPageState:
        if len(self.product_ids) != len(set(self.product_ids)):
            raise ValueError("ranking page product_ids must be unique")
        if self.item_count and self.product_ids and self.item_count != len(self.product_ids):
            raise ValueError("ranking page item_count must match product_ids length")
        return self


class CategoryCrawlState(BaseModel):
    """Independent paginated state for one of the four approved categories."""

    model_config = ConfigDict(extra="forbid")

    source_category_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
    rows_per_page: int = Field(default=24, ge=1)
    expected_total: int | None = Field(default=None, ge=0)
    expected_pages: int | None = Field(default=None, ge=0)
    next_page: int = Field(default=1, ge=1)
    pages: dict[int, RankingPageState] = Field(default_factory=dict)
    product_order: list[str] = Field(default_factory=list)
    complete: bool = False

    @model_validator(mode="after")
    def validate_page_map(self) -> CategoryCrawlState:
        for page_number, page_state in self.pages.items():
            if page_number < 1 or page_number != page_state.page:
                raise ValueError("category page key must equal RankingPageState.page")
        if len(self.product_order) != len(set(self.product_order)):
            raise ValueError("category product_order must contain unique product IDs")
        if self.expected_pages is not None and any(
            page_number > self.expected_pages for page_number in self.pages
        ):
            raise ValueError("category page exceeds expected_pages")
        return self


class ProductCategoryMembership(BaseModel):
    """One product occurrence retained for category and availability auditing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    category_key: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    source_category_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
    page: int = Field(ge=1)
    response_rank: int = Field(ge=1)
    category_rank: int = Field(ge=1)
    is_temporarily_sold_out: bool = False


class IngredientScopeExclusionReason(StrEnum):
    """Source-evidenced reasons a displayed item is not a saleable cosmetic."""

    LATE_UNAVAILABLE = "late_unavailable"
    LEGAL_NON_COSMETIC_MEDICAL_DEVICE = "legal_non_cosmetic_medical_device"
    LEGAL_NON_COSMETIC_QUASI_DRUG = "legal_non_cosmetic_quasi_drug"


class IngredientScopeExclusion(BaseModel):
    """Immutable lineage for one semantic exclusion from ingredient coverage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reason: IngredientScopeExclusionReason
    evidence_stage: Literal["detail", "article"]
    raw_ref: str = Field(min_length=1)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evidence_code: Literal[
        "product_not_found_sale_ended",
        "article_legal_medical_device",
        "article_legal_quasi_drug",
    ]
    legal_class_raw: str | None = None
    material_composition_raw: str | None = None

    @model_validator(mode="after")
    def validate_reason_contract(self) -> IngredientScopeExclusion:
        if self.reason is IngredientScopeExclusionReason.LATE_UNAVAILABLE:
            if (
                self.evidence_stage != "detail"
                or self.evidence_code != "product_not_found_sale_ended"
                or self.legal_class_raw is not None
                or self.material_composition_raw is not None
            ):
                raise ValueError("late-unavailable exclusion evidence is inconsistent")
            return self
        if self.evidence_stage != "article" or not self.legal_class_raw:
            raise ValueError("legal non-cosmetic exclusion requires article legal class")
        expected_code = (
            "article_legal_medical_device"
            if self.reason
            is IngredientScopeExclusionReason.LEGAL_NON_COSMETIC_MEDICAL_DEVICE
            else "article_legal_quasi_drug"
        )
        if self.evidence_code != expected_code:
            raise ValueError("legal non-cosmetic exclusion code is inconsistent")
        return self


class DerivedIngredientScope(BaseModel):
    """Atomic, reproducible effective-target derivation for ingredient batches."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_version: Literal["oliveyoung-ingredient-scope-v1"] = (
        "oliveyoung-ingredient-scope-v1"
    )
    policy_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    product_order_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    target_limit: int = Field(ge=1)
    effective_target_count: int = Field(ge=0)
    exclusions: dict[str, IngredientScopeExclusion] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_effective_count(self) -> DerivedIngredientScope:
        if self.effective_target_count != self.target_limit - len(self.exclusions):
            raise ValueError("derived ingredient-scope effective count is inconsistent")
        return self


class IngredientDetailBrowserRecovery(BaseModel):
    """Durable authorization and consumption evidence for bounded H-016."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_version: Literal["h016-ingredient-detail-403-v1"] = (
        "h016-ingredient-detail-403-v1"
    )
    phase: Literal["reopened", "bootstrap_consumed"]
    product_id: str = Field(pattern=r"^A[0-9]{12}$")
    catalog_position: int = Field(ge=1)
    previous_target_limit: int = Field(ge=1)
    target_limit: int = Field(ge=2)
    failure_raw_ref: str = Field(min_length=1)
    failure_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    failure_request_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    initial_attempts: Literal[1] = 1

    @model_validator(mode="after")
    def validate_bounded_position(self) -> IngredientDetailBrowserRecovery:
        if self.target_limit <= self.previous_target_limit:
            raise ValueError("H-016 recovery target must exceed its previous target")
        if self.catalog_position != self.previous_target_limit + 1:
            raise ValueError("H-016 recovery must bind the first position in its batch")
        if self.catalog_position > self.target_limit:
            raise ValueError("H-016 recovery product is outside its target")
        return self


class IngredientArticleBrowserRecovery(BaseModel):
    """Durable evidence and one-shot consumption ledger for bounded H-017."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_version: Literal["h017-ingredient-article-403-v1"] = (
        "h017-ingredient-article-403-v1"
    )
    stage: Literal["article"] = "article"
    phase: Literal["reopened", "bootstrap_consumed"]
    product_id: str = Field(pattern=r"^A[0-9]{12}$")
    catalog_position: int = Field(ge=1)
    previous_target_limit: int = Field(ge=1)
    target_limit: int = Field(ge=2)
    detail_raw_ref: str = Field(min_length=1)
    detail_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    detail_request_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    failure_raw_ref: str = Field(min_length=1)
    failure_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    failure_request_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    article_request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    initial_attempts: Literal[1] = 1

    @model_validator(mode="after")
    def validate_bounded_position(self) -> IngredientArticleBrowserRecovery:
        if self.target_limit <= self.previous_target_limit:
            raise ValueError("H-017 recovery target must exceed its previous target")
        if self.catalog_position > self.previous_target_limit:
            raise ValueError("H-017 recovery must originate in the previous target")
        return self


class IngredientArticleNoBrowserRecovery(BaseModel):
    """Durable one-shot ledger for the cooldown-gated H-018 article probe."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_version: Literal["h018-ingredient-article-probe-v1"] = (
        "h018-ingredient-article-probe-v1"
    )
    stage: Literal["article"] = "article"
    phase: Literal["authorized", "probe_consumed", "probe_succeeded"]
    product_id: str = Field(pattern=r"^A[0-9]{12}$")
    catalog_position: int = Field(ge=1)
    previous_target_limit: int = Field(ge=1)
    target_limit: int = Field(ge=2)
    detail_raw_ref: str = Field(min_length=1)
    detail_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    detail_request_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    failure_raw_ref: str = Field(min_length=1)
    failure_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    failure_request_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    article_request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    h017_recovery_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_h018_field_present: bool
    prior_checkpoint_updated_at: datetime
    minimum_cooldown_seconds: int = Field(ge=3600)
    cooldown_not_before: datetime
    tail_product_count: int = Field(ge=1)
    tail_order_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    initial_article_attempts: Literal[1] = 1
    initial_article_raw_count: Literal[1] = 1
    max_physical_requests: Literal[1] = 1
    plain_403_retries: Literal[0] = 0
    browser_bootstraps: Literal[0] = 0

    @model_validator(mode="after")
    def validate_probe_bounds_and_cooldown(self) -> IngredientArticleNoBrowserRecovery:
        if self.target_limit <= self.previous_target_limit:
            raise ValueError("H-018 target must exceed its previous target")
        if self.catalog_position > self.previous_target_limit:
            raise ValueError("H-018 product must originate in the previous target")
        if self.tail_product_count != self.target_limit - self.previous_target_limit:
            raise ValueError("H-018 tail count does not match its positional bounds")
        if (
            self.prior_checkpoint_updated_at.tzinfo is None
            or self.cooldown_not_before.tzinfo is None
        ):
            raise ValueError("H-018 cooldown timestamps must be timezone-aware")
        earliest = self.prior_checkpoint_updated_at + timedelta(
            seconds=self.minimum_cooldown_seconds
        )
        if self.cooldown_not_before != earliest:
            raise ValueError("H-018 cooldown must exactly equal its configured minimum")
        return self


class IngredientTailSkipContinuation(BaseModel):
    """Durable H-019 decision to skip one bound failure and collect only its tail."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_version: Literal["h019-user-approved-skip-tail-v1"] = (
        "h019-user-approved-skip-tail-v1"
    )
    phase: Literal[
        "first_chunk_in_progress",
        "first_chunk_succeeded",
        "final_chunk_in_progress",
        "tail_succeeded",
    ]
    decision: Literal["user_approved_skip_failed_product_and_continue_tail"] = (
        "user_approved_skip_failed_product_and_continue_tail"
    )
    exclusion_reason: Literal["user_approved_collection_blocked"] = (
        "user_approved_collection_blocked"
    )
    authorized_at: datetime
    product_id: str = Field(pattern=r"^A[0-9]{12}$")
    catalog_position: int = Field(ge=1)
    previous_target_limit: int = Field(ge=1)
    intermediate_target_limit: int = Field(ge=2)
    target_limit: int = Field(ge=2)
    final_failure_raw_ref: str = Field(min_length=1)
    final_failure_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    final_failure_request_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    article_request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    failed_article_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    skipped_product_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    failed_article_attempts: Literal[2] = 2
    failed_article_raw_count: Literal[2] = 2
    h017_recovery_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    h018_recovery_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prior_ingredient_scope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prior_ingredient_exclusions: dict[str, IngredientScopeExclusion]
    tail_product_count: int = Field(ge=1)
    tail_order_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    max_products_per_chunk: int = Field(ge=1, le=100)
    chunk_sizes: tuple[int, ...] = Field(min_length=1)
    skipped_product_network_requests: Literal[0] = 0
    browser_bootstraps: Literal[0] = 0

    @model_validator(mode="after")
    def validate_skip_and_tail_bounds(self) -> IngredientTailSkipContinuation:
        if self.target_limit <= self.previous_target_limit:
            raise ValueError("H-019 target must exceed its previous target")
        if not (
            self.previous_target_limit
            < self.intermediate_target_limit
            < self.target_limit
        ):
            raise ValueError("H-019 intermediate target must split its final tail")
        if self.catalog_position > self.previous_target_limit:
            raise ValueError("H-019 skipped product must originate in the prior target")
        if self.tail_product_count != self.target_limit - self.previous_target_limit:
            raise ValueError("H-019 tail count does not match its positional bounds")
        remaining = self.tail_product_count
        expected_chunks: list[int] = []
        while remaining:
            size = min(remaining, self.max_products_per_chunk)
            expected_chunks.append(size)
            remaining -= size
        if self.chunk_sizes != tuple(expected_chunks):
            raise ValueError("H-019 chunk sizes do not exactly cover the final tail")
        if self.authorized_at.tzinfo is None:
            raise ValueError("H-019 authorization timestamp must be timezone-aware")
        return self


class ProductCrawlStateV2(ProductCrawlState):
    """Product stages plus every category occurrence that discovered the product."""

    memberships: list[ProductCategoryMembership] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_unique_memberships(self) -> ProductCrawlStateV2:
        identities = [
            (membership.category_key, membership.page, membership.response_rank)
            for membership in self.memberships
        ]
        if len(identities) != len(set(identities)):
            raise ValueError("product category memberships must be unique")
        return self


class CrawlCheckpointV2(BaseModel):
    """Fail-closed multi-category checkpoint for one immutable job contract."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["2.0"] = "2.0"
    source: Literal["oliveyoung"] = "oliveyoung"
    job_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    contract_version: str = Field(min_length=1, max_length=128)
    job_scope: JobScope
    job_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    scope_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    categories: dict[str, CategoryCrawlState]
    product_order: list[str] = Field(default_factory=list)
    products: dict[str, ProductCrawlStateV2] = Field(default_factory=dict)
    # Additive/nullable by design: every pre-derived-scope schema-v2 checkpoint
    # loads unchanged, while a partially written scope fails validation.
    ingredient_scope: DerivedIngredientScope | None = None
    # Kept outside ProductCrawlStateV2 so a successful detail parse cannot
    # erase the one-shot browser authorization/consumption ledger.
    ingredient_detail_browser_recovery: IngredientDetailBrowserRecovery | None = None
    ingredient_article_browser_recovery: IngredientArticleBrowserRecovery | None = None
    ingredient_article_no_browser_recovery: (
        IngredientArticleNoBrowserRecovery | None
    ) = None
    ingredient_tail_skip_continuation: IngredientTailSkipContinuation | None = None

    @staticmethod
    def calculate_job_fingerprint(
        *,
        job_id: str,
        contract_version: str,
        scope_fingerprint: str,
        config_fingerprint: str,
    ) -> str:
        return stable_json_hash(
            {
                "source": "oliveyoung",
                "job_id": job_id,
                "contract_version": contract_version,
                "scope_fingerprint": scope_fingerprint,
                "config_fingerprint": config_fingerprint,
            }
        )

    @classmethod
    def create(
        cls,
        *,
        job_id: str,
        contract_version: str,
        job_scope: JobScope,
        config_fingerprint: str,
    ) -> CrawlCheckpointV2:
        """Create a fresh v2 checkpoint; legacy terminal states are never imported."""

        scope_fingerprint = job_scope.fingerprint()
        job_fingerprint = cls.calculate_job_fingerprint(
            job_id=job_id,
            contract_version=contract_version,
            scope_fingerprint=scope_fingerprint,
            config_fingerprint=config_fingerprint,
        )
        categories = {
            category.key: CategoryCrawlState(
                source_category_id=category.source_category_id
            )
            for category in job_scope.categories
        }
        return cls(
            job_id=job_id,
            contract_version=contract_version,
            job_scope=job_scope,
            job_fingerprint=job_fingerprint,
            scope_fingerprint=scope_fingerprint,
            config_fingerprint=config_fingerprint,
            categories=categories,
        )

    @model_validator(mode="after")
    def validate_contract_fingerprints_and_memberships(self) -> CrawlCheckpointV2:
        expected_scope = self.job_scope.fingerprint()
        if self.scope_fingerprint != expected_scope:
            raise ValueError("checkpoint scope fingerprint does not match job_scope")
        expected_job = self.calculate_job_fingerprint(
            job_id=self.job_id,
            contract_version=self.contract_version,
            scope_fingerprint=self.scope_fingerprint,
            config_fingerprint=self.config_fingerprint,
        )
        if self.job_fingerprint != expected_job:
            raise ValueError("checkpoint job fingerprint does not match its contract")

        scope_categories = {
            category.key: category.source_category_id
            for category in self.job_scope.categories
        }
        if self.categories.keys() != scope_categories.keys():
            raise ValueError("checkpoint categories must exactly match job_scope categories")
        for category_key, category_state in self.categories.items():
            if category_state.source_category_id != scope_categories[category_key]:
                raise ValueError("checkpoint category ID does not match job_scope")

        if len(self.product_order) != len(set(self.product_order)):
            raise ValueError("checkpoint product_order must contain unique product IDs")
        missing_states = [
            product_id for product_id in self.product_order if product_id not in self.products
        ]
        if missing_states:
            raise ValueError("checkpoint product_order references missing product states")
        if self.ingredient_scope is not None:
            derived = self.ingredient_scope
            if derived.target_limit != len(self.product_order):
                raise ValueError("derived ingredient scope must cover the full product order")
            if derived.product_order_sha256 != stable_json_hash(self.product_order):
                raise ValueError("derived ingredient scope product order hash is stale")
            if not set(derived.exclusions).issubset(self.products):
                raise ValueError("derived ingredient scope references an unknown product")
        if self.ingredient_detail_browser_recovery is not None:
            recovery = self.ingredient_detail_browser_recovery
            if recovery.product_id not in self.products:
                raise ValueError("H-016 recovery references an unknown product")
            if recovery.target_limit > len(self.product_order):
                raise ValueError("H-016 recovery target exceeds the product order")
            if self.product_order[recovery.catalog_position - 1] != recovery.product_id:
                raise ValueError("H-016 recovery product order is inconsistent")
            detail = self.products[recovery.product_id].detail
            if recovery.failure_raw_ref not in detail.raw_paths:
                raise ValueError("H-016 recovery raw evidence is absent from detail state")
        if self.ingredient_article_browser_recovery is not None:
            recovery = self.ingredient_article_browser_recovery
            if recovery.product_id not in self.products:
                raise ValueError("H-017 recovery references an unknown product")
            if recovery.target_limit > len(self.product_order):
                raise ValueError("H-017 recovery target exceeds the product order")
            if self.product_order[recovery.catalog_position - 1] != recovery.product_id:
                raise ValueError("H-017 recovery product order is inconsistent")
            product = self.products[recovery.product_id]
            if recovery.detail_raw_ref not in product.detail.raw_paths:
                raise ValueError("H-017 detail evidence is absent from detail state")
            if recovery.failure_raw_ref not in product.article.raw_paths:
                raise ValueError("H-017 failure evidence is absent from article state")
        if self.ingredient_article_no_browser_recovery is not None:
            recovery = self.ingredient_article_no_browser_recovery
            h017 = self.ingredient_article_browser_recovery
            if h017 is None or h017.phase != "bootstrap_consumed":
                raise ValueError("H-018 requires a consumed H-017 recovery")
            if recovery.product_id not in self.products:
                raise ValueError("H-018 recovery references an unknown product")
            if recovery.target_limit > len(self.product_order):
                raise ValueError("H-018 recovery target exceeds the product order")
            if self.product_order[recovery.catalog_position - 1] != recovery.product_id:
                raise ValueError("H-018 recovery product order is inconsistent")
            if (
                recovery.product_id != h017.product_id
                or recovery.catalog_position != h017.catalog_position
                or recovery.previous_target_limit != h017.previous_target_limit
                or recovery.target_limit != h017.target_limit
                or recovery.detail_raw_ref != h017.detail_raw_ref
                or recovery.detail_payload_sha256 != h017.detail_payload_sha256
                or recovery.detail_request_fingerprint
                != h017.detail_request_fingerprint
                or recovery.failure_raw_ref != h017.failure_raw_ref
                or recovery.failure_payload_sha256 != h017.failure_payload_sha256
                or recovery.failure_request_fingerprint
                != h017.failure_request_fingerprint
                or recovery.article_request_sha256 != h017.article_request_sha256
                or recovery.h017_recovery_sha256
                != stable_json_hash(h017.model_dump(mode="json"))
            ):
                raise ValueError("H-018 recovery is not bound to its consumed H-017")
            product = self.products[recovery.product_id]
            if recovery.detail_raw_ref not in product.detail.raw_paths:
                raise ValueError("H-018 detail evidence is absent from detail state")
            if recovery.failure_raw_ref not in product.article.raw_paths:
                raise ValueError("H-018 failure evidence is absent from article state")
            tail = self.product_order[
                recovery.previous_target_limit : recovery.target_limit
            ]
            if (
                len(tail) != recovery.tail_product_count
                or stable_json_hash(tail) != recovery.tail_order_sha256
            ):
                raise ValueError("H-018 positional tail evidence is inconsistent")
        if self.ingredient_tail_skip_continuation is not None:
            continuation = self.ingredient_tail_skip_continuation
            h017 = self.ingredient_article_browser_recovery
            h018 = self.ingredient_article_no_browser_recovery
            if h017 is None or h017.phase != "bootstrap_consumed":
                raise ValueError("H-019 requires a consumed H-017 recovery")
            if h018 is None or h018.phase != "probe_consumed":
                raise ValueError("H-019 requires a failed consumed H-018 probe")
            if continuation.product_id not in self.products:
                raise ValueError("H-019 skip references an unknown product")
            if continuation.target_limit > len(self.product_order):
                raise ValueError("H-019 target exceeds the product order")
            if (
                self.product_order[continuation.catalog_position - 1]
                != continuation.product_id
            ):
                raise ValueError("H-019 skip product order is inconsistent")
            if (
                continuation.product_id != h018.product_id
                or continuation.catalog_position != h018.catalog_position
                or continuation.previous_target_limit != h018.previous_target_limit
                or continuation.target_limit != h018.target_limit
                or continuation.article_request_sha256 != h018.article_request_sha256
                or continuation.h017_recovery_sha256
                != stable_json_hash(h017.model_dump(mode="json"))
                or continuation.h018_recovery_sha256
                != stable_json_hash(h018.model_dump(mode="json"))
            ):
                raise ValueError("H-019 is not bound to its H-017/H-018 evidence")
            article = self.products[continuation.product_id].article
            product = self.products[continuation.product_id]
            if (
                article.status is not StageStatus.PERMANENT_FAILED
                or article.attempts != continuation.failed_article_attempts
                or len(article.raw_paths) != continuation.failed_article_raw_count
                or len(set(article.raw_paths)) != continuation.failed_article_raw_count
                or article.last_error != "HTTP 403"
                or article.warnings
                or article.raw_paths[-1] != continuation.final_failure_raw_ref
                or stable_json_hash(article.model_dump(mode="json"))
                != continuation.failed_article_state_sha256
            ):
                raise ValueError("H-019 skipped article state is inconsistent")
            if (
                stable_json_hash(product.model_dump(mode="json"))
                != continuation.skipped_product_state_sha256
            ):
                raise ValueError("H-019 skipped product state is inconsistent")
            tail = self.product_order[
                continuation.previous_target_limit : continuation.target_limit
            ]
            if (
                len(tail) != continuation.tail_product_count
                or stable_json_hash(tail) != continuation.tail_order_sha256
            ):
                raise ValueError("H-019 positional tail evidence is inconsistent")
            scope = self.ingredient_scope
            if (
                scope is None
                or continuation.product_id in scope.exclusions
                or any(
                    scope.exclusions.get(product_id) != exclusion
                    for product_id, exclusion
                    in continuation.prior_ingredient_exclusions.items()
                )
            ):
                raise ValueError("H-019 must preserve the semantic ingredient scope")
        for product_state in self.products.values():
            for membership in product_state.memberships:
                expected_id = scope_categories.get(membership.category_key)
                if expected_id is None or expected_id != membership.source_category_id:
                    raise ValueError("product membership is outside the checkpoint job_scope")
        return self

    def assert_compatible(
        self,
        *,
        job_fingerprint: str,
        scope_fingerprint: str,
        config_fingerprint: str,
    ) -> None:
        """Reject resume on any contract change without mutating checkpoint state."""

        expected = (
            self.job_fingerprint,
            self.scope_fingerprint,
            self.config_fingerprint,
        )
        actual = (job_fingerprint, scope_fingerprint, config_fingerprint)
        if actual != expected:
            raise ValueError("checkpoint fingerprint mismatch; start or migrate an explicit job")


class CrawlSummary(BaseModel):
    """Machine-readable result printed by the CLI."""

    model_config = ConfigDict(extra="forbid")

    source: str = "oliveyoung"
    category: str
    products_discovered: int = 0
    product_details_written: int = 0
    product_details_missing_ingredients: int = 0
    product_articles_written: int = 0
    product_articles_missing_ingredients: int = 0
    review_stats_written: int = 0
    reviews_written: int = 0
    reviews_skipped: int = 0
    images_written: int = 0
    images_skipped: int = 0
    failures: int = 0
    parser_warnings: int = 0
    network_requests: int = 0
    elapsed_seconds: float = 0.0


def stable_json_hash(value: Any) -> str:
    """Return SHA-256 of canonical UTF-8 JSON."""

    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def response_payload_hash(response: CapturedResponse) -> str:
    return hashlib.sha256(response.content).hexdigest()


def archive_response(
    response: CapturedResponse,
    *,
    kind: RawKind,
    id: str,
    page: int,
    root: Path,
    request_context: dict[str, Any] | None = None,
) -> RawWriteResult:
    """Wrap a response in the immutable raw contract without parsing its body."""

    params: dict[str, Any] = {"query": response.request_params}
    if response.request_json is not None:
        params["json"] = response.request_json
    if request_context:
        params["context"] = request_context
    content_type = response.headers.get("content-type") or response.headers.get("Content-Type")
    meta = {
        "url": response.final_url,
        "method": response.method,
        "params": params,
        "status": response.status,
        "fetched_at": response.fetched_at.isoformat(),
        "collector": "script",
        "page": page,
        "content_type": content_type,
        "payload_sha256": response_payload_hash(response),
        "request_fingerprint": stable_json_hash(
            {
                "method": response.method,
                "url": response.request_url,
                "params": response.request_params,
                "json": response.request_json,
                "context": request_context,
            }
        ),
        "response_headers": response.headers,
    }
    payload_digest = response_payload_hash(response)
    result = write_raw("oliveyoung", kind, id, meta, response.text, root=root)
    if result.written:
        return result

    # A crash can leave raw committed before its checkpoint/interim row.  If a
    # later retry receives a changed body, returning the old path would make the
    # new parsed row point at unrelated provenance.  Preserve the changed body
    # under an explicit content-addressed variant instead.
    try:
        existing = json.loads(result.path.read_text(encoding="utf-8"))
        existing_digest = str(existing.get("_meta", {}).get("payload_sha256") or "")
    except (OSError, json.JSONDecodeError, AttributeError):
        existing_digest = ""
    if existing_digest == payload_digest:
        return result

    variant_id = f"{id}_snapshot_{payload_digest[:12]}"
    variant = write_raw("oliveyoung", kind, variant_id, meta, response.text, root=root)
    if not variant.written:
        try:
            existing_variant = json.loads(variant.path.read_text(encoding="utf-8"))
            variant_digest = str(
                existing_variant.get("_meta", {}).get("payload_sha256") or ""
            )
        except (OSError, json.JSONDecodeError, AttributeError):
            variant_digest = ""
        if variant_digest != payload_digest:
            raise RuntimeError(
                f"raw snapshot hash collision or corrupt envelope: {variant.path}"
            )
    return variant
