"""Build the deterministic G2 product handoff from immutable local inputs.

This module is deliberately offline.  It selects one pinned H-020 scope run,
applies mutually exclusive eligibility reasons, re-parses only the selected
main-product ingredient block, reselects one representative inside each
eligible group, and emits the 27-column Parquet / 32-field manifest contract.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import unicodedata
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cosmetic.crawlers.base import CrawlCheckpointV2
from cosmetic.crawlers.base import StageStatus
from cosmetic.preprocess.ingredient_knowledge import (
    IngredientVocabulary,
    build_vocabulary,
    normalize_identity,
    tokenize_ingredients_detailed,
)
from cosmetic.preprocess.product_scope import (
    BundleType,
    ComponentSplitStatus,
    ProductScopePolicy,
    ProductScopeRow,
    ProductScopeRun,
)


SCHEMA_VERSION = "products-handoff-1.1.0"
ROW_GRAIN = "product_group_eligible_representative"
EXPECTED_MANIFEST_FIELDS = 32
EXPECTED_PARQUET_COLUMNS = 27
EXCLUSION_PRIORITY = (
    "late_unavailable",
    "legal_non_cosmetic_medical_device",
    "legal_non_cosmetic_quasi_drug",
    "user_approved_collection_blocked",
    "user_approved_multi_option_listing",
    "bundle_option_variant",
    "component_split_unusable",
    "cross_product_component_not_split",
    "ingredient_parse_incomplete",
)
INPUT_SHA256_KEYS = (
    "checkpoint",
    "product_details",
    "product_articles",
    "ranking_occurrences",
    "product_scope_rows_ledger",
    "product_scope_runs_ledger",
    "product_scope_policy",
    "products_handoff_policy",
    "recommendation_exclusions_csv",
    "ingredient_config",
    "ingredient_knowledge",
    "mfds_dictionary",
    "ingredient_guard_policy",
    "ingredient_tokenizer_source",
    "detail_raw_envelopes",
)


def _list_of(value_type: pa.DataType) -> pa.ListType:
    return pa.list_(pa.field("element", value_type, nullable=False))


COMPONENT_STRUCT = pa.struct(
    [
        pa.field("label", pa.string(), nullable=True),
        pa.field("ingredients_raw", pa.string(), nullable=False),
    ]
)
TOKEN_STRUCT = pa.struct(
    [
        pa.field("position", pa.int32(), nullable=False),
        pa.field("token", pa.string(), nullable=False),
        pa.field("normalized_key", pa.string(), nullable=False),
    ]
)
PARQUET_SCHEMA = pa.schema(
    [
        pa.field("product_id", pa.string(), nullable=False),
        pa.field("product_group_id", pa.string(), nullable=False),
        pa.field("bundle_type", pa.string(), nullable=False),
        pa.field("name", pa.string(), nullable=False),
        pa.field("brand", pa.string(), nullable=False),
        pa.field("category", pa.string(), nullable=False),
        pa.field("category_key", pa.string(), nullable=False),
        pa.field("category_keys", _list_of(pa.string()), nullable=False),
        pa.field("price_sale", pa.int32(), nullable=True),
        pa.field("price_original", pa.int32(), nullable=True),
        pa.field(
            "price_observed_at",
            pa.timestamp("us", tz="UTC"),
            nullable=False,
        ),
        pa.field("volume_raw", pa.string(), nullable=True),
        pa.field("url", pa.string(), nullable=False),
        pa.field("image_url", pa.string(), nullable=True),
        pa.field("ingredients_raw", pa.string(), nullable=False),
        pa.field("main_ingredients_raw", pa.string(), nullable=False),
        pa.field(
            "component_ingredients", _list_of(COMPONENT_STRUCT), nullable=False
        ),
        pa.field("component_split_status", pa.string(), nullable=False),
        pa.field("component_warnings", _list_of(pa.string()), nullable=False),
        pa.field("usage_raw", pa.string(), nullable=True),
        pa.field("precautions_raw", pa.string(), nullable=True),
        pa.field("functional_claims_raw", pa.string(), nullable=True),
        pa.field("detail_parser_version", pa.string(), nullable=False),
        pa.field("article_parser_version", pa.string(), nullable=False),
        pa.field("ingredient_parse_complete", pa.bool_(), nullable=False),
        pa.field("main_ingredient_tokens", _list_of(TOKEN_STRUCT), nullable=False),
        pa.field(
            "ingredient_parse_warnings", _list_of(pa.string()), nullable=False
        ),
    ]
)


class ScopePin(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    policy_version: str
    row_set_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    implementation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    policy_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision_csv_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_products: int = Field(gt=0)
    final_groups: int = Field(gt=0)
    multi_product_groups: int = Field(ge=0)
    grouped_products: int = Field(ge=0)
    reduction: int = Field(ge=0)
    category_groups: dict[str, int]


class ArticlePartition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    article_missing: int = Field(ge=0)
    article_parse_complete: int = Field(ge=0)
    article_parse_incomplete: int = Field(ge=0)


class RecommendationExclusionPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rows: int = Field(gt=0)
    supported_reasons: tuple[str, ...]
    decision_reference: str
    fully_excluded_groups: int = Field(ge=0)
    partially_filtered_groups: int = Field(ge=0)


class HandoffInputPaths(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    checkpoint: str
    ranking_occurrences: str
    product_details: str
    product_articles: str
    product_scope_rows_ledger: str
    product_scope_runs_ledger: str
    product_scope_policy: str
    decision_csv: str
    recommendation_exclusions_csv: str
    ingredient_config: str
    ingredient_knowledge: str
    mfds_dictionary: str
    survey_config: str
    ingredient_tokenizer_source: str


class HandoffOutputPaths(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    parquet: str
    manifest: str


class ParquetWriterPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pyarrow_version: str
    row_group_size: int = Field(gt=0)
    compression: Literal["zstd"] = "zstd"
    compression_level: int = Field(ge=1)
    version: Literal["2.6"] = "2.6"
    data_page_version: Literal["2.0"] = "2.0"
    use_dictionary: Literal[False] = False
    use_compliant_nested_type: Literal[True] = True


class BuildEnvironmentPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    python_version: str
    unicode_version: str


class ProductsHandoffPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[SCHEMA_VERSION]
    row_grain: Literal[ROW_GRAIN]
    scope: ScopePin
    expected_article_partition: ArticlePartition
    recommendation_exclusions: RecommendationExclusionPolicy
    exclusion_priority: tuple[str, ...]
    inputs: HandoffInputPaths
    outputs: HandoffOutputPaths
    build_environment: BuildEnvironmentPolicy
    parquet: ParquetWriterPolicy
    reproduction_command: str

    @model_validator(mode="after")
    def validate_policy(self) -> "ProductsHandoffPolicy":
        if len(self.exclusion_priority) != len(set(self.exclusion_priority)):
            raise ValueError("exclusion_priority contains duplicates")
        if self.exclusion_priority != EXCLUSION_PRIORITY:
            raise ValueError("exclusion_priority order does not match the G2 contract")
        return self


class ProductsManifest(BaseModel):
    """The ordered 32-field handoff manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[SCHEMA_VERSION]
    created_at: str
    producer_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    producer_dirty: bool
    input_sha256: dict[str, str]
    row_grain: Literal[ROW_GRAIN]
    parquet_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision_csv_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    scope_run_id: str
    scope_row_set_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    scope_input_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    scope_policy_version: str
    scope_implementation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision_mode: Literal["candidate_review"]
    decisions_complete: Literal[True]
    expected_counts_match: Literal[True]
    ready_for_collection: Literal[True]
    source_products: int = Field(ge=0)
    eligible_products: int = Field(ge=0)
    scope_final_groups: int = Field(ge=0)
    parquet_rows: int = Field(ge=0)
    partially_filtered_groups: int = Field(ge=0)
    category_counts: dict[str, int]
    excluded_product_counts_by_reason: dict[str, int]
    fully_excluded_group_counts_by_reason: dict[str, int]
    diagnostic_counts: dict[str, int]
    column_dtypes: dict[str, str]
    column_null_counts: dict[str, int]
    column_null_rates: dict[str, float]
    reviews_included: Literal[False]
    local_images_included: Literal[False]
    reproduction_command: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_manifest(self) -> "ProductsManifest":
        if self.producer_dirty:
            raise ValueError("final manifest requires producer_dirty=false")
        _parse_utc(self.created_at, label="created_at")
        if set(self.input_sha256) != set(INPUT_SHA256_KEYS) or any(
            not __import__("re").fullmatch(r"[0-9a-f]{64}", value)
            for value in self.input_sha256.values()
        ):
            raise ValueError("input_sha256 must contain the exact 15-key contract")
        expected_columns = tuple(PARQUET_SCHEMA.names)
        if (
            set(self.column_dtypes) != set(expected_columns)
            or set(self.column_null_counts) != set(expected_columns)
            or set(self.column_null_rates) != set(expected_columns)
        ):
            raise ValueError("column metadata must contain the exact 27-column contract")
        if any(value < 0 for value in self.category_counts.values()):
            raise ValueError("category counts cannot be negative")
        if any(value < 0 for value in self.excluded_product_counts_by_reason.values()):
            raise ValueError("excluded product counts cannot be negative")
        if any(
            value < 0 for value in self.fully_excluded_group_counts_by_reason.values()
        ):
            raise ValueError("fully excluded group counts cannot be negative")
        if any(value < 0 for value in self.diagnostic_counts.values()):
            raise ValueError("diagnostic counts cannot be negative")
        if any(value < 0 for value in self.column_null_counts.values()):
            raise ValueError("column null counts cannot be negative")
        if any(not 0.0 <= value <= 1.0 for value in self.column_null_rates.values()):
            raise ValueError("column null rates must be in [0, 1]")
        if _contains_absolute_command_path(self.reproduction_command):
            raise ValueError("reproduction_command must not contain a personal absolute path")
        if self.source_products != self.eligible_products + sum(
            self.excluded_product_counts_by_reason.values()
        ):
            raise ValueError("product exclusion invariant failed")
        if self.scope_final_groups != self.parquet_rows + sum(
            self.fully_excluded_group_counts_by_reason.values()
        ):
            raise ValueError("group exclusion invariant failed")
        if sum(self.category_counts.values()) != self.parquet_rows:
            raise ValueError("category count invariant failed")
        return self


@dataclass(frozen=True, slots=True)
class HandoffBuild:
    rows: tuple[dict[str, Any], ...]
    parquet_bytes: bytes
    manifest: ProductsManifest
    manifest_bytes: bytes


def _stable_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _safe_path(root: Path, value: str, *, label: str) -> Path:
    candidate = Path(value)
    if not value or candidate.is_absolute():
        raise ValueError(f"{label} must be a project-relative path")
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{label} escapes project root")
    return resolved


def _reject_symlink_path(root: Path, value: str, *, label: str) -> None:
    current = root.resolve()
    for part in Path(value).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"{label} must not traverse a symlink")


def load_products_handoff_policy(path: Path) -> ProductsHandoffPolicy:
    loaded = yaml.safe_load(path.read_bytes().decode("utf-8"))
    return ProductsHandoffPolicy.model_validate(loaded)


def _load_products_handoff_policy_bytes(payload: bytes) -> ProductsHandoffPolicy:
    loaded = yaml.safe_load(payload.decode("utf-8"))
    return ProductsHandoffPolicy.model_validate(loaded)


def _contains_absolute_command_path(command: str) -> bool:
    """Reject Windows, UNC, and POSIX absolute paths embedded in a command."""

    return bool(
        re.search(
            r"(?:^|[\s=\"'])(?:[A-Za-z]:[\\/]|\\\\[^\\]|//[^/]|/(?!/)[^\s\"']+)",
            command,
        )
    )


def _serialize_manifest(manifest: ProductsManifest) -> bytes:
    return (
        json.dumps(
            manifest.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _read_jsonl_strict(path: Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row is not an object at {path}:{line_number}")
            result.append(value)
    return result


def _parse_utc(value: Any, *, label: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{label} is not a valid ISO8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{label} must be timezone-aware")
    return parsed.astimezone(timezone.utc)


def _canonical_scope_row_hash(rows: Sequence[ProductScopeRow]) -> str:
    return _sha256_bytes(
        _stable_json_bytes([row.model_dump(mode="json") for row in rows])
    )


def _load_pinned_scope(
    root: Path,
    policy: ProductsHandoffPolicy,
    input_paths: Mapping[str, Path],
) -> tuple[ProductScopeRun, list[ProductScopeRow]]:
    runs = [
        ProductScopeRun.model_validate(row)
        for row in _read_jsonl_strict(input_paths["product_scope_runs_ledger"])
        if row.get("run_id") == policy.scope.run_id
    ]
    if len(runs) != 1:
        raise ValueError("pinned scope run must occur exactly once")
    run = runs[0]
    pin = policy.scope
    comparisons = {
        "policy_version": (run.policy_version, pin.policy_version),
        "row_set_sha256": (run.row_set_sha256, pin.row_set_sha256),
        "input_fingerprint": (run.input_fingerprint, pin.input_fingerprint),
        "implementation_sha256": (
            run.implementation_sha256,
            pin.implementation_sha256,
        ),
        "source_products": (run.source_products, pin.source_products),
        "final_groups": (run.final_groups, pin.final_groups),
        "multi_product_groups": (
            run.multi_product_groups,
            pin.multi_product_groups,
        ),
        "grouped_products": (run.grouped_products, pin.grouped_products),
        "reduction": (run.reduction, pin.reduction),
        "category_groups": (run.category_groups, pin.category_groups),
    }
    for label, (actual, expected) in comparisons.items():
        if actual != expected:
            raise ValueError(f"pinned scope {label} mismatch")
    if (
        run.decision_mode != "candidate_review"
        or not run.decisions_complete
        or not run.expected_counts_match
        or not run.candidate_ready
        or not run.ready_for_collection
        or run.blockers
    ):
        raise ValueError("pinned scope readiness contract failed")

    scope_policy = ProductScopePolicy.model_validate(
        yaml.safe_load(input_paths["product_scope_policy"].read_text(encoding="utf-8"))
    )
    if _sha256_file(input_paths["product_scope_policy"]) != pin.policy_sha256:
        raise ValueError("product scope policy SHA no longer matches the pinned run")
    expected = scope_policy.expected
    if (
        scope_policy.policy_version != pin.policy_version
        or expected.source_products != pin.source_products
        or expected.final_groups != pin.final_groups
        or expected.multi_product_groups != pin.multi_product_groups
        or expected.grouped_products != pin.grouped_products
        or expected.reduction != pin.reduction
        or expected.category_groups != pin.category_groups
    ):
        raise ValueError("product scope policy no longer matches the pinned run")

    rows = sorted(
        (
            ProductScopeRow.model_validate(row)
            for row in _read_jsonl_strict(input_paths["product_scope_rows_ledger"])
            if row.get("run_id") == pin.run_id
        ),
        key=lambda row: row.position,
    )
    if len(rows) != pin.source_products:
        raise ValueError("pinned scope row count mismatch")
    ids = [row.source_product_id for row in rows]
    if len(ids) != len(set(ids)) or [row.position for row in rows] != list(
        range(1, len(rows) + 1)
    ):
        raise ValueError("pinned scope IDs/positions are not unique and contiguous")
    if any(row.run_id != pin.run_id for row in rows):
        raise ValueError("scope rows contain a foreign run")
    if _canonical_scope_row_hash(rows) != pin.row_set_sha256:
        raise ValueError("scope row-set SHA mismatch")
    if len({row.product_group_id for row in rows}) != pin.final_groups:
        raise ValueError("scope final group count mismatch")
    return run, rows


def _validate_knowledge_inputs(knowledge: Path, mfds: Path) -> None:
    rows = _read_jsonl_strict(knowledge)
    if not rows:
        raise ValueError("ingredient knowledge is empty")
    for index, row in enumerate(rows, start=1):
        if not isinstance(row.get("korean_name"), str) or not row["korean_name"].strip():
            raise ValueError(f"knowledge korean_name is missing at row {index}")
        aliases = row.get("aliases") or []
        if not isinstance(aliases, list) or not all(
            isinstance(alias, str) for alias in aliases
        ):
            raise ValueError(f"knowledge aliases are malformed at row {index}")
    with mfds.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"INGR_KOR_NAME", "INGR_SYNONYM"}
        if not required.issubset(set(reader.fieldnames or ())):
            raise ValueError("MFDS dictionary headers are incomplete")
        if not any((row.get("INGR_KOR_NAME") or "").strip() for row in reader):
            raise ValueError("MFDS dictionary contains no standard name")


def _guard_policy_hash(survey_path: Path) -> str:
    survey = yaml.safe_load(survey_path.read_text(encoding="utf-8")) or {}
    payload: dict[str, list[dict[str, Any]]] = {}
    for section in ("avoid_groups", "safety_exclusions"):
        source = survey.get(section)
        if not isinstance(source, dict) or not source:
            raise ValueError(f"survey {section} must be a non-empty mapping")
        groups: list[dict[str, Any]] = []
        for key in sorted(source):
            entry = source[key]
            ingredients = entry.get("ingredients") if isinstance(entry, dict) else None
            if not isinstance(ingredients, list) or not all(
                isinstance(item, str) and item.strip() for item in ingredients
            ):
                raise ValueError(f"survey guard ingredients are malformed: {section}.{key}")
            groups.append(
                {
                    "key": key,
                    "ingredients": sorted({normalize_identity(item) for item in ingredients}),
                }
            )
        payload[section] = groups
    return _sha256_bytes(_stable_json_bytes(payload))


def _validate_raw_envelope(
    root: Path,
    *,
    raw_ref: str,
    expected_body_sha256: str,
    label: str,
) -> tuple[dict[str, Any], str]:
    path = _safe_path(root, raw_ref, label=label)
    _reject_symlink_path(root, raw_ref, label=label)
    raw_root = (root / "data/raw").resolve()
    if not path.is_relative_to(raw_root):
        raise ValueError(f"{label} is outside the immutable raw root")
    payload = path.read_bytes()
    value = json.loads(payload.decode("utf-8"))
    if not isinstance(value, dict) or set(value) != {"_meta", "_body"}:
        raise ValueError(f"{label} has an invalid raw envelope")
    meta, body = value["_meta"], value["_body"]
    if not isinstance(meta, dict) or not isinstance(body, str):
        raise ValueError(f"{label} has invalid raw meta/body")
    body_sha = _sha256_bytes(body.encode("utf-8"))
    if (
        meta.get("status") != 200
        or meta.get("payload_sha256") != body_sha
        or body_sha != expected_body_sha256
    ):
        raise ValueError(f"{label} raw/body lineage mismatch")
    _parse_utc(meta.get("fetched_at"), label=f"{label}.fetched_at")
    return value, _sha256_bytes(payload)


def _exact_active_row(
    rows_by_id: Mapping[str, list[dict[str, Any]]],
    checkpoint: CrawlCheckpointV2,
    scope_row: ProductScopeRow,
    *,
    stage: Literal["detail", "article"],
) -> dict[str, Any] | None:
    raw_ref = getattr(scope_row, f"{stage}_raw_ref")
    digest = getattr(scope_row, f"{stage}_payload_sha256")
    candidates = rows_by_id.get(scope_row.source_product_id, [])
    matches = [
        row
        for row in candidates
        if row.get("raw_ref") == raw_ref and row.get("payload_sha256") == digest
    ]
    state = getattr(checkpoint.products[scope_row.source_product_id], stage)
    if raw_ref is None:
        if digest is not None or matches:
            raise ValueError(f"missing {stage} lineage is inconsistent")
        return None
    if len(matches) != 1 or raw_ref not in state.raw_paths:
        raise ValueError(
            f"scope/{stage}/checkpoint exact lineage mismatch: {scope_row.source_product_id}"
        )
    row = matches[0]
    if row.get("source_product_id") != scope_row.source_product_id:
        raise ValueError(f"{stage} source_product_id mismatch")
    return row


def _active_ranking_memberships(
    checkpoint: CrawlCheckpointV2,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, set[str]]:
    memberships: dict[str, set[str]] = defaultdict(set)
    for scope in checkpoint.job_scope.categories:
        category = checkpoint.categories.get(scope.key)
        if category is None or not category.complete:
            raise ValueError(f"ranking category is incomplete: {scope.key}")
        for page_number in sorted(category.pages):
            page = category.pages[page_number]
            if (
                page.status is not StageStatus.SUCCESS
                or not page.raw_paths
                or page.payload_sha256 is None
            ):
                raise ValueError(f"ranking page is incomplete: {scope.key}/{page_number}")
            matches = [
                row
                for row in rows
                if row.get("category_key") == scope.key
                and row.get("page") == page_number
                and row.get("raw_ref") in set(page.raw_paths)
                and row.get("payload_sha256") == page.payload_sha256
                and row.get("job_fingerprint") == checkpoint.job_fingerprint
            ]
            by_rank: dict[int, Mapping[str, Any]] = {}
            for row in matches:
                rank = int(row.get("page_rank", 0))
                if rank in by_rank:
                    raise ValueError(
                        f"duplicate active ranking rank: {scope.key}/{page_number}/{rank}"
                    )
                by_rank[rank] = row
            ordered = [by_rank[key] for key in sorted(by_rank)]
            if (
                len(ordered) != page.item_count
                or [row.get("source_product_id") for row in ordered]
                != page.product_ids
            ):
                raise ValueError(
                    f"active ranking rows mismatch checkpoint: {scope.key}/{page_number}"
                )
            for row in ordered:
                memberships[str(row["source_product_id"])].add(scope.key)
    return memberships


def _load_recommendation_exclusions(
    path: Path,
    policy: ProductsHandoffPolicy,
    scope_rows: Sequence[ProductScopeRow],
) -> dict[str, str]:
    if _sha256_file(path) != policy.recommendation_exclusions.sha256:
        raise ValueError("recommendation exclusions SHA mismatch")
    expected_headers = [
        "source_product_id",
        "candidate_group_id",
        "reason",
        "decision_reference",
        "note",
    ]
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != expected_headers:
            raise ValueError("recommendation exclusions schema mismatch")
        records = list(reader)
    if len(records) != policy.recommendation_exclusions.rows:
        raise ValueError("recommendation exclusions row count mismatch")
    by_id = {row.source_product_id: row for row in scope_rows}
    result: dict[str, str] = {}
    for record in records:
        required = (
            record.get("source_product_id"),
            record.get("candidate_group_id"),
            record.get("reason"),
            record.get("decision_reference"),
        )
        if not all(isinstance(value, str) and value.strip() for value in required):
            raise ValueError("recommendation exclusion has a blank required field")
        product_id, candidate_id, reason, reference = required
        if product_id in result or product_id not in by_id:
            raise ValueError("recommendation exclusion ID is duplicate or unknown")
        if (
            reason not in policy.recommendation_exclusions.supported_reasons
            or reference != policy.recommendation_exclusions.decision_reference
            or by_id[product_id].review_candidate_group_id != candidate_id
        ):
            raise ValueError("recommendation exclusion approval contract mismatch")
        result[product_id] = reason
    groups = {by_id[product_id].product_group_id for product_id in result}
    candidates = {by_id[product_id].review_candidate_group_id for product_id in result}
    if len(groups) != 1 or len(candidates) != 1:
        raise ValueError("approved recommendation exclusion must resolve to one group")
    group_id = next(iter(groups))
    if {
        row.source_product_id for row in scope_rows if row.product_group_id == group_id
    } != set(result):
        raise ValueError("approved recommendation exclusion is not the exact group member set")
    return result


def _price(row: ProductScopeRow, detail: Mapping[str, Any]) -> int | None:
    value = detail.get("price_sale")
    if value is None:
        value = detail.get("price_original")
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"price is not a strict integer: {row.source_product_id}")
    parsed = value
    if parsed < 0 or parsed > 2_147_483_647:
        raise ValueError(f"price is outside int32: {row.source_product_id}")
    return parsed


def _choose_representative(
    members: Sequence[ProductScopeRow],
    details: Mapping[str, Mapping[str, Any]],
) -> tuple[ProductScopeRow, str]:
    units = {row.main_volume_unit for row in members}
    unit_price_mode = (
        len(units) == 1
        and None not in units
        and all(row.main_volume_value is not None and row.main_volume_value > 0 for row in members)
        and all(
            not any(warning.startswith("main_volume_conflict") for warning in row.volume_warnings)
            for row in members
        )
    )

    def price_key(row: ProductScopeRow) -> tuple[Any, ...]:
        price = _price(row, details[row.source_product_id])
        comparable = price if price is not None else math.inf
        if unit_price_mode:
            assert row.main_volume_value is not None
            unit_price = price / row.main_volume_value if price is not None else math.inf
            return (unit_price, comparable, row.position, row.source_product_id)
        return (comparable, row.position, row.source_product_id)

    return min(members, key=price_key), "unit_price" if unit_price_mode else "fallback"


def _serialize_parquet(
    rows: Sequence[dict[str, Any]], policy: ParquetWriterPolicy
) -> tuple[bytes, pa.Schema]:
    if pa.__version__ != policy.pyarrow_version:
        raise ValueError(
            f"pyarrow version mismatch: {pa.__version__} != {policy.pyarrow_version}"
        )
    table = pa.Table.from_pylist(list(rows), schema=PARQUET_SCHEMA)
    sink = pa.BufferOutputStream()
    pq.write_table(
        table,
        sink,
        row_group_size=policy.row_group_size,
        compression=policy.compression,
        compression_level=policy.compression_level,
        version=policy.version,
        data_page_version=policy.data_page_version,
        use_dictionary=policy.use_dictionary,
        use_compliant_nested_type=policy.use_compliant_nested_type,
        write_statistics=True,
        store_schema=True,
        write_page_index=False,
    )
    payload = sink.getvalue().to_pybytes()
    return payload, pq.read_schema(pa.BufferReader(payload))


def _null_stats(table: pa.Table) -> tuple[dict[str, int], dict[str, float]]:
    counts = {name: table[name].null_count for name in table.column_names}
    rates = {
        name: (counts[name] / table.num_rows if table.num_rows else 0.0)
        for name in table.column_names
    }
    return counts, rates


def _git_metadata(root: Path, ignored_outputs: Iterable[Path]) -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not __import__("re").fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("git HEAD is not a full commit SHA")
    output_rel = {
        str(path.resolve().relative_to(root)).replace("\\", "/")
        for path in ignored_outputs
    }
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    dirty: list[str] = []
    for line in status:
        path = line[3:].strip().replace("\\", "/")
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if path not in output_rel:
            dirty.append(line)
    return commit, bool(dirty)


def build_products_handoff(
    root: Path,
    *,
    config_path: Path | None = None,
) -> HandoffBuild:
    """Build the G2 artifacts in memory after validating every pinned input."""

    root = root.resolve()
    chosen_config = (config_path or root / "config/products_handoff.yaml").resolve()
    if not chosen_config.is_relative_to(root):
        raise ValueError("products handoff config must stay inside project root")
    if not chosen_config.is_file():
        raise ValueError("products handoff config is missing")
    starting_policy_bytes = chosen_config.read_bytes()
    starting_policy_sha = _sha256_bytes(starting_policy_bytes)
    policy = _load_products_handoff_policy_bytes(starting_policy_bytes)
    if platform.python_version() != policy.build_environment.python_version:
        raise ValueError(
            "Python version mismatch: "
            f"{platform.python_version()} != {policy.build_environment.python_version}"
        )
    if unicodedata.unidata_version != policy.build_environment.unicode_version:
        raise ValueError(
            "Unicode database version mismatch: "
            f"{unicodedata.unidata_version} != {policy.build_environment.unicode_version}"
        )
    input_paths = {
        key: _safe_path(root, value, label=f"inputs.{key}")
        for key, value in policy.inputs.model_dump().items()
    }
    output_paths = {
        key: _safe_path(root, value, label=f"outputs.{key}")
        for key, value in policy.outputs.model_dump().items()
    }
    for key, path in input_paths.items():
        if not path.is_file():
            raise ValueError(f"required G2 input is missing: {key}")
    starting_input_sha = {
        key: _sha256_file(path)
        for key, path in input_paths.items()
        if key != "survey_config"
    }
    starting_guard_sha = _guard_policy_hash(input_paths["survey_config"])
    if not all(
        path.is_relative_to((root / "data/processed").resolve())
        for path in output_paths.values()
    ):
        raise ValueError("G2 outputs must stay below data/processed")
    if (
        output_paths["parquet"] == output_paths["manifest"]
        or output_paths["parquet"].suffix != ".parquet"
        or output_paths["manifest"].suffix != ".json"
    ):
        raise ValueError("G2 outputs must be distinct .parquet and .json files")

    producer_commit, producer_dirty = _git_metadata(root, output_paths.values())
    if producer_dirty:
        raise ValueError("final G2 artifacts require a clean producer source tree")

    run, scope_rows = _load_pinned_scope(root, policy, input_paths)
    if _sha256_file(input_paths["decision_csv"]) != policy.scope.decision_csv_sha256:
        raise ValueError("group decision CSV SHA mismatch")

    checkpoint = CrawlCheckpointV2.model_validate_json(
        input_paths["checkpoint"].read_text(encoding="utf-8")
    )
    if checkpoint.product_order != [row.source_product_id for row in scope_rows]:
        raise ValueError("checkpoint order does not match pinned scope positions")
    recommendation_exclusions = _load_recommendation_exclusions(
        input_paths["recommendation_exclusions_csv"], policy, scope_rows
    )

    details_raw = _read_jsonl_strict(input_paths["product_details"])
    articles_raw = _read_jsonl_strict(input_paths["product_articles"])
    details_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    articles_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in details_raw:
        details_by_id[str(row.get("source_product_id"))].append(row)
    for row in articles_raw:
        articles_by_id[str(row.get("source_product_id"))].append(row)

    details: dict[str, dict[str, Any]] = {}
    articles: dict[str, dict[str, Any] | None] = {}
    detail_observations: dict[str, datetime] = {}
    detail_envelope_rows: list[list[str]] = []
    article_missing = 0
    for scope_row in scope_rows:
        product_id = scope_row.source_product_id
        detail = _exact_active_row(
            details_by_id, checkpoint, scope_row, stage="detail"
        )
        assert detail is not None
        detail_envelope, detail_file_sha = _validate_raw_envelope(
            root,
            raw_ref=scope_row.detail_raw_ref,
            expected_body_sha256=scope_row.detail_payload_sha256,
            label=f"detail[{product_id}]",
        )
        detail_observations[product_id] = _parse_utc(
            detail_envelope["_meta"]["fetched_at"],
            label=f"detail[{product_id}].fetched_at",
        )
        detail_envelope_rows.append(
            [product_id, scope_row.detail_raw_ref.replace("\\", "/"), detail_file_sha]
        )
        article = _exact_active_row(
            articles_by_id, checkpoint, scope_row, stage="article"
        )
        state = checkpoint.products[product_id]
        checkpoint_reason = (
            checkpoint.ingredient_scope.exclusions.get(product_id).reason.value
            if checkpoint.ingredient_scope
            and product_id in checkpoint.ingredient_scope.exclusions
            else None
        )
        tail_product = (
            checkpoint.ingredient_tail_skip_continuation.product_id
            if checkpoint.ingredient_tail_skip_continuation is not None
            else None
        )
        if (
            state.detail.status not in {StageStatus.SUCCESS, StageStatus.WARNING}
            or state.detail.last_error is not None
        ):
            raise ValueError(f"detail stage is not complete: {product_id}")
        if checkpoint_reason is None and product_id != tail_product:
            if state.article.status is not StageStatus.SUCCESS or state.article.last_error:
                raise ValueError(f"eligible article stage is not complete: {product_id}")
        elif checkpoint_reason is not None:
            allowed = {
                StageStatus.WARNING,
                StageStatus.PERMANENT_FAILED,
                StageStatus.SUCCESS,
            }
            if state.article.status not in allowed:
                raise ValueError(f"excluded article state is inconsistent: {product_id}")
        elif product_id == tail_product and state.article.status is not StageStatus.PERMANENT_FAILED:
            raise ValueError(f"authorized tail article state is inconsistent: {product_id}")
        if article is None:
            article_missing += 1
        else:
            assert scope_row.article_raw_ref is not None
            assert scope_row.article_payload_sha256 is not None
            _validate_raw_envelope(
                root,
                raw_ref=scope_row.article_raw_ref,
                expected_body_sha256=scope_row.article_payload_sha256,
                label=f"article[{product_id}]",
            )
        details[product_id] = detail
        articles[product_id] = article

    # Ranking rows remain a separately hashed input and independently prove
    # that checkpoint memberships were not silently lost by a product-ID dict.
    ranking_memberships = _active_ranking_memberships(
        checkpoint, _read_jsonl_strict(input_paths["ranking_occurrences"])
    )
    for product_id in checkpoint.product_order:
        saved = {item.category_key for item in checkpoint.products[product_id].memberships}
        if saved != ranking_memberships.get(product_id, set()):
            raise ValueError(f"ranking/checkpoint category membership mismatch: {product_id}")

    ingredient_config = yaml.safe_load(
        input_paths["ingredient_config"].read_text(encoding="utf-8")
    ) or {}
    normalization = ingredient_config.get("normalization")
    if not isinstance(normalization, dict):
        raise ValueError("ingredient normalization config is missing")
    _validate_knowledge_inputs(
        input_paths["ingredient_knowledge"], input_paths["mfds_dictionary"]
    )
    vocabulary: IngredientVocabulary = build_vocabulary(
        knowledge_base=input_paths["ingredient_knowledge"],
        survey_config=input_paths["survey_config"],
        mfds_dictionary=input_paths["mfds_dictionary"],
        max_words=int(normalization.get("max_words_per_name", 4)),
    )
    if not vocabulary or not vocabulary.guarded_keys:
        raise ValueError("authoritative ingredient vocabulary/guards are empty")

    article_complete = 0
    article_incomplete = 0
    main_parsed: dict[str, Any] = {}
    main_complete = 0
    main_incomplete = 0
    for scope_row in scope_rows:
        product_id = scope_row.source_product_id
        article = articles[product_id]
        if article is not None:
            parsed_article = tokenize_ingredients_detailed(
                article.get("ingredients_raw") or "", normalization, vocabulary
            )
            if parsed_article.parse_complete:
                article_complete += 1
            else:
                article_incomplete += 1
        parsed_main = tokenize_ingredients_detailed(
            scope_row.main_ingredients_raw or "", normalization, vocabulary
        )
        main_parsed[product_id] = parsed_main
        if parsed_main.parse_complete:
            main_complete += 1
        else:
            main_incomplete += 1

    expected_article = policy.expected_article_partition
    if (
        article_missing != expected_article.article_missing
        or article_complete != expected_article.article_parse_complete
        or article_incomplete != expected_article.article_parse_incomplete
        or article_missing + article_complete + article_incomplete
        != policy.scope.source_products
    ):
        raise ValueError("article diagnostic partition mismatch")
    if main_complete + main_incomplete != policy.scope.source_products:
        raise ValueError("post-main diagnostic partition mismatch")

    checkpoint_reasons = {
        product_id: exclusion.reason.value
        for product_id, exclusion in (checkpoint.ingredient_scope.exclusions if checkpoint.ingredient_scope else {}).items()
    }
    tail = checkpoint.ingredient_tail_skip_continuation
    tail_reasons = {tail.product_id: tail.exclusion_reason} if tail is not None else {}
    primary_reason: dict[str, str] = {}
    for scope_row in scope_rows:
        product_id = scope_row.source_product_id
        reason = checkpoint_reasons.get(product_id)
        if reason is None:
            reason = tail_reasons.get(product_id)
        if reason is None:
            reason = recommendation_exclusions.get(product_id)
        if reason is None and scope_row.bundle_type is BundleType.OPTION_VARIANT:
            reason = "bundle_option_variant"
        if reason is None and scope_row.component_split_status in {
            ComponentSplitStatus.AMBIGUOUS,
            ComponentSplitStatus.MISSING,
        }:
            reason = "component_split_unusable"
        if (
            reason is None
            and scope_row.bundle_type is BundleType.CROSS_PRODUCT_SET
            and scope_row.component_split_status is not ComponentSplitStatus.SPLIT
        ):
            reason = "cross_product_component_not_split"
        if reason is None:
            if not scope_row.main_ingredients_raw or not scope_row.main_ingredients_raw.strip():
                raise ValueError(f"unexplained main_ingredients_raw missing: {product_id}")
            if not main_parsed[product_id].parse_complete:
                reason = "ingredient_parse_incomplete"
        if reason is not None:
            if reason not in policy.exclusion_priority:
                raise ValueError(f"unsupported primary exclusion reason: {reason}")
            primary_reason[product_id] = reason

    eligible_ids = {
        row.source_product_id
        for row in scope_rows
        if row.source_product_id not in primary_reason
    }
    groups: dict[str, list[ProductScopeRow]] = defaultdict(list)
    for row in scope_rows:
        groups[row.product_group_id].append(row)

    selected: list[tuple[int, str, ProductScopeRow, str]] = []
    fully_excluded = Counter()
    partially_filtered = 0
    approved_partially_filtered = 0
    representative_modes = Counter()
    representative_changed = 0
    for group_id, members in groups.items():
        eligible_members = [
            member for member in members if member.source_product_id in eligible_ids
        ]
        if not eligible_members:
            reasons = {primary_reason[member.source_product_id] for member in members}
            group_reason = next(iter(reasons)) if len(reasons) == 1 else "multiple_product_reasons"
            fully_excluded[group_reason] += 1
            continue
        if len(eligible_members) != len(members):
            partially_filtered += 1
            if any(
                primary_reason.get(member.source_product_id)
                == "user_approved_multi_option_listing"
                for member in members
            ):
                approved_partially_filtered += 1
        representative, mode = _choose_representative(eligible_members, details)
        representative_modes[mode] += 1
        if representative.source_product_id != members[0].representative_product_id:
            representative_changed += 1
        selected.append(
            (
                min(member.position for member in eligible_members),
                group_id,
                representative,
                mode,
            )
        )
    selected.sort(key=lambda item: (item[0], item[1]))

    rows: list[dict[str, Any]] = []
    category_counts = Counter()
    for _, group_id, scope_row, _ in selected:
        product_id = scope_row.source_product_id
        detail = details[product_id]
        article = articles[product_id]
        if article is None:
            raise ValueError(f"eligible product lacks official article: {product_id}")
        parsed = main_parsed[product_id]
        if not parsed.parse_complete or parsed.unresolved_fragments or not parsed.tokens:
            raise ValueError(f"eligible representative has incomplete ingredients: {product_id}")
        primary = scope_row.category_key
        memberships = {item.category_key for item in checkpoint.products[product_id].memberships}
        if primary not in memberships:
            raise ValueError(f"primary category missing from memberships: {product_id}")
        category_keys = [primary, *sorted(memberships - {primary})]
        category_counts[primary] += 1
        price_sale = detail.get("price_sale")
        price_original = detail.get("price_original")
        for value in (price_sale, price_original):
            if value is not None and (
                not isinstance(value, int)
                or isinstance(value, bool)
                or not (0 <= value <= 2_147_483_647)
            ):
                raise ValueError(f"price outside int32: {product_id}")
        name = detail.get("name") or detail.get("ranking_name")
        brand = detail.get("brand") or detail.get("ranking_brand") or ""
        url = detail.get("url")
        if not all(isinstance(value, str) and value.strip() for value in (name, brand, url)):
            raise ValueError(f"eligible detail identity is missing: {product_id}")
        ingredients_raw = article.get("ingredients_raw")
        if not isinstance(ingredients_raw, str) or not ingredients_raw.strip():
            raise ValueError(f"eligible official ingredients are missing: {product_id}")
        detail_version = detail.get("parser_version")
        article_version = article.get("parser_version")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (detail_version, article_version)
        ):
            raise ValueError(f"parser version missing: {product_id}")
        rows.append(
            {
                "product_id": product_id,
                "product_group_id": group_id,
                "bundle_type": scope_row.bundle_type.value,
                "name": name,
                "brand": brand,
                "category": scope_row.category_name,
                "category_key": primary,
                "category_keys": category_keys,
                "price_sale": price_sale,
                "price_original": price_original,
                "price_observed_at": detail_observations[product_id],
                "volume_raw": scope_row.volume_raw,
                "url": url,
                "image_url": detail.get("image_url"),
                "ingredients_raw": ingredients_raw,
                "main_ingredients_raw": scope_row.main_ingredients_raw,
                "component_ingredients": [
                    component.model_dump(mode="json")
                    for component in scope_row.component_ingredients
                ],
                "component_split_status": scope_row.component_split_status.value,
                "component_warnings": list(scope_row.component_warnings),
                "usage_raw": article.get("usage_raw") or detail.get("usage_raw"),
                "precautions_raw": article.get("precautions_raw")
                or detail.get("precautions_raw"),
                "functional_claims_raw": article.get("functional_claims_raw")
                or detail.get("functional_claims_raw"),
                "detail_parser_version": detail_version,
                "article_parser_version": article_version,
                "ingredient_parse_complete": True,
                "main_ingredient_tokens": [
                    {
                        "position": position,
                        "token": token,
                        "normalized_key": normalize_identity(token),
                    }
                    for position, token in enumerate(parsed.tokens, start=1)
                ],
                "ingredient_parse_warnings": list(parsed.warnings),
            }
        )

    if len(rows) != len({row["product_id"] for row in rows}) or len(rows) != len(
        {row["product_group_id"] for row in rows}
    ):
        raise ValueError("Parquet product/group IDs must be unique")
    if len(rows) + sum(fully_excluded.values()) != policy.scope.final_groups:
        raise ValueError("group exclusion invariant failed before serialization")
    product_counts = Counter(primary_reason.values())
    if len(eligible_ids) + sum(product_counts.values()) != policy.scope.source_products:
        raise ValueError("product exclusion invariant failed before serialization")
    if (
        product_counts["user_approved_multi_option_listing"]
        != policy.recommendation_exclusions.rows
        or fully_excluded["user_approved_multi_option_listing"]
        != policy.recommendation_exclusions.fully_excluded_groups
        or approved_partially_filtered
        != policy.recommendation_exclusions.partially_filtered_groups
    ):
        raise ValueError("approved recommendation exclusion delta mismatch")

    parquet_bytes, roundtrip_schema = _serialize_parquet(rows, policy.parquet)
    table = pq.read_table(pa.BufferReader(parquet_bytes))
    if len(table.column_names) != EXPECTED_PARQUET_COLUMNS or table.schema != roundtrip_schema:
        raise ValueError("Parquet round-trip schema mismatch")
    if table.column_names != PARQUET_SCHEMA.names:
        raise ValueError("Parquet column order mismatch")
    null_counts, null_rates = _null_stats(table)
    for field in PARQUET_SCHEMA:
        if not field.nullable and null_counts[field.name]:
            raise ValueError(f"non-null Parquet column contains null: {field.name}")

    input_sha256 = {
        "checkpoint": _sha256_file(input_paths["checkpoint"]),
        "product_details": _sha256_file(input_paths["product_details"]),
        "product_articles": _sha256_file(input_paths["product_articles"]),
        "ranking_occurrences": _sha256_file(input_paths["ranking_occurrences"]),
        "product_scope_rows_ledger": _sha256_file(input_paths["product_scope_rows_ledger"]),
        "product_scope_runs_ledger": _sha256_file(input_paths["product_scope_runs_ledger"]),
        "product_scope_policy": _sha256_file(input_paths["product_scope_policy"]),
        "products_handoff_policy": starting_policy_sha,
        "recommendation_exclusions_csv": _sha256_file(
            input_paths["recommendation_exclusions_csv"]
        ),
        "ingredient_config": _sha256_file(input_paths["ingredient_config"]),
        "ingredient_knowledge": _sha256_file(input_paths["ingredient_knowledge"]),
        "mfds_dictionary": _sha256_file(input_paths["mfds_dictionary"]),
        "ingredient_guard_policy": _guard_policy_hash(input_paths["survey_config"]),
        "ingredient_tokenizer_source": _sha256_file(
            input_paths["ingredient_tokenizer_source"]
        ),
        "detail_raw_envelopes": _sha256_bytes(
            _stable_json_bytes(sorted(detail_envelope_rows, key=lambda item: item[0]))
        ),
    }
    if len(input_sha256) != 15:
        raise AssertionError("G2 input hash contract must contain 15 keys")
    for key, path in input_paths.items():
        if key == "survey_config":
            continue
        if _sha256_file(path) != starting_input_sha[key]:
            raise ValueError(f"G2 input changed during build: {key}")
    if _guard_policy_hash(input_paths["survey_config"]) != starting_guard_sha:
        raise ValueError("ingredient guard policy changed during build")
    if _sha256_file(chosen_config) != starting_policy_sha:
        raise ValueError("products handoff policy changed during build")

    diagnostics = {
        "article_missing": article_missing,
        "article_parse_complete": article_complete,
        "article_parse_incomplete": article_incomplete,
        "post_main_parse_complete": main_complete,
        "post_main_parse_incomplete": main_incomplete,
        "eligible_parse_complete": len(eligible_ids),
        "eligible_parse_incomplete_excluded": product_counts[
            "ingredient_parse_incomplete"
        ],
        "representative_unit_price_groups": representative_modes["unit_price"],
        "representative_fallback_groups": representative_modes["fallback"],
        "representative_changed_groups": representative_changed,
        "vocabulary_keys": len(vocabulary.keys),
    }
    if diagnostics["article_missing"] + diagnostics["article_parse_complete"] + diagnostics[
        "article_parse_incomplete"
    ] != policy.scope.source_products:
        raise ValueError("article diagnostic invariant failed")
    if diagnostics["post_main_parse_complete"] + diagnostics[
        "post_main_parse_incomplete"
    ] != policy.scope.source_products:
        raise ValueError("post-main diagnostic invariant failed")

    manifest = ProductsManifest(
        schema_version=SCHEMA_VERSION,
        created_at=max(detail_observations.values()).isoformat().replace("+00:00", "Z"),
        producer_commit=producer_commit,
        producer_dirty=False,
        input_sha256=input_sha256,
        row_grain=ROW_GRAIN,
        parquet_sha256=_sha256_bytes(parquet_bytes),
        decision_csv_sha256=policy.scope.decision_csv_sha256,
        scope_run_id=run.run_id,
        scope_row_set_sha256=run.row_set_sha256,
        scope_input_fingerprint=run.input_fingerprint,
        scope_policy_version=run.policy_version,
        scope_implementation_sha256=run.implementation_sha256,
        decision_mode="candidate_review",
        decisions_complete=True,
        expected_counts_match=True,
        ready_for_collection=True,
        source_products=policy.scope.source_products,
        eligible_products=len(eligible_ids),
        scope_final_groups=policy.scope.final_groups,
        parquet_rows=len(rows),
        partially_filtered_groups=partially_filtered,
        category_counts=dict(sorted(category_counts.items())),
        excluded_product_counts_by_reason={
            reason: product_counts[reason]
            for reason in policy.exclusion_priority
            if product_counts[reason]
        },
        fully_excluded_group_counts_by_reason={
            reason: fully_excluded[reason]
            for reason in (*policy.exclusion_priority, "multiple_product_reasons")
            if fully_excluded[reason]
        },
        diagnostic_counts=diagnostics,
        column_dtypes={field.name: str(field.type) for field in roundtrip_schema},
        column_null_counts=null_counts,
        column_null_rates=null_rates,
        reviews_included=False,
        local_images_included=False,
        reproduction_command=policy.reproduction_command,
    )
    if len(ProductsManifest.model_fields) != EXPECTED_MANIFEST_FIELDS:
        raise AssertionError("manifest field count is not 32")
    manifest_bytes = _serialize_manifest(manifest)
    return HandoffBuild(
        rows=tuple(rows),
        parquet_bytes=parquet_bytes,
        manifest=manifest,
        manifest_bytes=manifest_bytes,
    )


def _write_temp(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return temporary


def write_products_handoff(
    root: Path,
    build: HandoffBuild,
    *,
    config_path: Path | None = None,
) -> tuple[Path, Path]:
    """Atomically replace each complete output; manifest is committed last."""

    root = root.resolve()
    chosen = (config_path or root / "config/products_handoff.yaml").resolve()
    policy = load_products_handoff_policy(chosen)
    parquet_path = _safe_path(root, policy.outputs.parquet, label="outputs.parquet")
    manifest_path = _safe_path(root, policy.outputs.manifest, label="outputs.manifest")
    processed_root = (root / "data/processed").resolve()
    if (
        not parquet_path.is_relative_to(processed_root)
        or not manifest_path.is_relative_to(processed_root)
        or parquet_path == manifest_path
        or parquet_path.suffix != ".parquet"
        or manifest_path.suffix != ".json"
    ):
        raise ValueError("G2 writer targets must be distinct .parquet/.json below data/processed")
    if (
        build.manifest.input_sha256["products_handoff_policy"]
        != _sha256_file(chosen)
    ):
        raise ValueError("products handoff policy changed after the in-memory build")
    if _sha256_bytes(build.parquet_bytes) != build.manifest.parquet_sha256:
        raise ValueError("Parquet bytes do not match the in-memory manifest")
    if build.manifest_bytes != _serialize_manifest(build.manifest):
        raise ValueError("manifest bytes do not match the validated manifest")
    parsed_manifest = ProductsManifest.model_validate_json(build.manifest_bytes)
    if parsed_manifest != build.manifest:
        raise ValueError("manifest bytes do not round-trip to the in-memory manifest")
    current_commit, current_dirty = _git_metadata(root, (parquet_path, manifest_path))
    if current_dirty or current_commit != build.manifest.producer_commit:
        raise ValueError("producer source changed after the in-memory build")
    current_inputs = policy.inputs.model_dump()
    byte_input_mapping = {
        "checkpoint": "checkpoint",
        "product_details": "product_details",
        "product_articles": "product_articles",
        "ranking_occurrences": "ranking_occurrences",
        "product_scope_rows_ledger": "product_scope_rows_ledger",
        "product_scope_runs_ledger": "product_scope_runs_ledger",
        "product_scope_policy": "product_scope_policy",
        "recommendation_exclusions_csv": "recommendation_exclusions_csv",
        "ingredient_config": "ingredient_config",
        "ingredient_knowledge": "ingredient_knowledge",
        "mfds_dictionary": "mfds_dictionary",
        "ingredient_tokenizer_source": "ingredient_tokenizer_source",
    }
    for manifest_key, config_key in byte_input_mapping.items():
        current_path = _safe_path(
            root, current_inputs[config_key], label=f"inputs.{config_key}"
        )
        if _sha256_file(current_path) != build.manifest.input_sha256[manifest_key]:
            raise ValueError(f"G2 input changed after build: {manifest_key}")
    decision_path = _safe_path(
        root, current_inputs["decision_csv"], label="inputs.decision_csv"
    )
    if _sha256_file(decision_path) != build.manifest.decision_csv_sha256:
        raise ValueError("group decision CSV changed after build")
    survey_path = _safe_path(
        root, current_inputs["survey_config"], label="inputs.survey_config"
    )
    if _guard_policy_hash(survey_path) != build.manifest.input_sha256[
        "ingredient_guard_policy"
    ]:
        raise ValueError("ingredient guard policy changed after build")
    scope_rows = [
        ProductScopeRow.model_validate(row)
        for row in _read_jsonl_strict(
            _safe_path(
                root,
                current_inputs["product_scope_rows_ledger"],
                label="inputs.product_scope_rows_ledger",
            )
        )
        if row.get("run_id") == policy.scope.run_id
    ]
    current_detail_envelopes: list[list[str]] = []
    for row in scope_rows:
        raw_path = _safe_path(root, row.detail_raw_ref, label="detail_raw_ref")
        _reject_symlink_path(root, row.detail_raw_ref, label="detail_raw_ref")
        current_detail_envelopes.append(
            [
                row.source_product_id,
                row.detail_raw_ref.replace("\\", "/"),
                _sha256_file(raw_path),
            ]
        )
    aggregate = _sha256_bytes(
        _stable_json_bytes(
            sorted(current_detail_envelopes, key=lambda item: item[0])
        )
    )
    if aggregate != build.manifest.input_sha256["detail_raw_envelopes"]:
        raise ValueError("detail raw envelopes changed after build")
    parquet_temp = _write_temp(parquet_path, build.parquet_bytes)
    manifest_temp = _write_temp(manifest_path, build.manifest_bytes)
    try:
        os.replace(parquet_temp, parquet_path)
        os.replace(manifest_temp, manifest_path)
    finally:
        parquet_temp.unlink(missing_ok=True)
        manifest_temp.unlink(missing_ok=True)
    return parquet_path, manifest_path
