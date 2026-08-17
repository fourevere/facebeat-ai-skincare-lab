"""Deterministic, offline product grouping and bundle/component candidates.

This module intentionally has no transport dependency.  It turns already
validated catalog rows into versioned, reviewable derived rows; it never
changes crawl checkpoints, raw snapshots, or source JSONL rows.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import unicodedata
import uuid
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from cosmetic.common.compat import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cosmetic.common.io import append_jsonl_idempotent, load_jsonl_keys


IMPLEMENTATION_VERSION = "oliveyoung-product-scope-0.2.0"


DEFAULT_QUANTITY_PATTERN = (
    r"\d+(?:[.,]\d+)?\s*(?:ml|g|매|ea|개|장|매입|개입|p|입|병)"
)
DEFAULT_PROMOTION_PATTERN = (
    r"(?:기획|증정|한정|단독|올영단독|온라인단독|신상|특가|세일|대용량|"
    r"본품|정품|리필|더블|듀오|트윈|세트|구성|패키지|企画)"
)
DEFAULT_DEAL_PATTERN = r"\b(?:1\s*\+\s*1|2\s*\+\s*1|원플러스원)\b"
DEFAULT_LEADING_LABEL_PATTERN = r"^\s*(?:\[[^\]]+\]\s*)+"
DEFAULT_NON_WORD_PATTERN = r"[^0-9a-z가-힣]+"


class BundleType(StrEnum):
    SINGLE = "single"
    SAME_PRODUCT_BONUS = "same_product_bonus"
    CROSS_PRODUCT_SET = "cross_product_set"
    NON_COSMETIC_GIFT = "non_cosmetic_gift"
    OPTION_VARIANT = "option_variant"


class ComponentSplitStatus(StrEnum):
    SINGLE_BLOCK = "single_block"
    SPLIT = "split"
    AMBIGUOUS = "ambiguous"
    MISSING = "missing"


class ScopeInputPaths(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    checkpoint: str
    details: str
    articles: str
    decisions: str


class ScopeOutputPaths(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rows: str
    runs: str
    review_csv: str


class ScopeCategory(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str


class ScopeExpected(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_products: int = Field(gt=0)
    final_groups: int = Field(gt=0)
    multi_product_groups: int = Field(ge=0)
    grouped_products: int = Field(ge=0)
    reduction: int = Field(ge=0)
    category_groups: dict[str, int]

    @model_validator(mode="after")
    def _validate_arithmetic(self) -> "ScopeExpected":
        if self.source_products - self.final_groups != self.reduction:
            raise ValueError("expected source_products - final_groups must equal reduction")
        return self


class GroupingPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    quantity_pattern: str = DEFAULT_QUANTITY_PATTERN
    promotion_pattern: str = DEFAULT_PROMOTION_PATTERN
    deal_pattern: str = DEFAULT_DEAL_PATTERN
    leading_square_labels_pattern: str = DEFAULT_LEADING_LABEL_PATTERN
    removable_parenthetical_pattern: str = (
        r"\([^)]*(?:{quantity}|기획|증정|리필|본품|화장솜|파우치|펌프)[^)]*\)"
    )
    non_word_pattern: str = DEFAULT_NON_WORD_PATTERN


class BundlePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    priority: tuple[BundleType, ...] = (
        BundleType.CROSS_PRODUCT_SET,
        BundleType.OPTION_VARIANT,
        BundleType.NON_COSMETIC_GIFT,
        BundleType.SAME_PRODUCT_BONUS,
        BundleType.SINGLE,
    )
    option_pattern: str = (
        r"(?:택\s*1|옵션\s*(?:택|선택)?|선택형|단품\s*/\s*기획)"
    )
    same_product_pattern: str = (
        r"(?:리필|1\s*\+\s*1|2\s*\+\s*1|더블|듀오|트윈|트리플|"
        r"\d+\s*(?:개입|매입)|\*\s*\d+|기획|증정|세트|한정|단독)"
    )
    non_cosmetic_terms: tuple[str, ...] = (
        "화장솜", "펌프", "파우치", "쇼핑백", "괄사", "브러시",
        "키링", "거울", "케이스", "굿즈", "스파츌라", "장바구니", "스티커",
    )
    formulation_patterns: dict[str, str] = Field(
        default_factory=lambda: {
            "크림": r"아이\s*크림|크림",
            "앰플": r"앰플",
            "세럼": r"세럼",
            "마스크": r"마스크|시트\s*팩|수면\s*팩|패치",
            "토너": r"토너",
            "스킨": r"스킨",
            "에센스": r"에센스",
            "로션": r"로션|에멀전",
            "미스트": r"미스트",
            "패드": r"패드",
            "젤": r"젤(?!리)",
            "밤": r"\b밤\b",
            "오일": r"오일",
            "클렌저": r"클렌징|클렌저|워시|\b폼\b",
            "선": r"선크림|선세럼|선스틱",
        }
    )
    allowed_formulations: dict[str, tuple[str, ...]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_priority(self) -> "BundlePolicy":
        if tuple(dict.fromkeys(self.priority)) != self.priority:
            raise ValueError("bundle priority contains duplicates")
        if set(self.priority) != set(BundleType):
            raise ValueError("bundle priority must contain every bundle type exactly once")
        return self


class ComponentPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    marker_pattern: str
    water_token: str = "정제수"
    statuses: tuple[ComponentSplitStatus, ...] = tuple(ComponentSplitStatus)


class ScopeOverrides(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    merge_groups: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    split_products: tuple[str, ...] = ()


class ProductScopePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int = Field(ge=1)
    policy_version: str = Field(min_length=1)
    inputs: ScopeInputPaths
    outputs: ScopeOutputPaths
    expected: ScopeExpected
    categories: dict[str, ScopeCategory]
    grouping: GroupingPolicy = Field(default_factory=GroupingPolicy)
    bundle: BundlePolicy = Field(default_factory=BundlePolicy)
    components: ComponentPolicy
    overrides: ScopeOverrides = Field(default_factory=ScopeOverrides)


class ProductScopeInput(BaseModel):
    """One active catalog product assembled from checkpoint-bound rows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    position: int = Field(ge=1)
    source_product_id: str = Field(min_length=1)
    brand: str = ""
    name: str = Field(min_length=1)
    category_key: str = Field(min_length=1)
    category_name: str = Field(min_length=1)
    price_sale: int | None = Field(default=None, ge=0)
    price_original: int | None = Field(default=None, ge=0)
    volume_raw: str | None = None
    ingredients_raw: str | None = None
    detail_raw_ref: str = Field(min_length=1)
    detail_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    article_raw_ref: str | None = None
    article_payload_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )


class ComponentIngredient(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str | None = None
    ingredients_raw: str = Field(min_length=1)


class ComponentSplit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: ComponentSplitStatus
    main_label: str | None = None
    main_ingredients_raw: str | None = None
    component_ingredients: tuple[ComponentIngredient, ...] = ()
    warnings: tuple[str, ...] = ()


class BundleClassification(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    bundle_type: BundleType
    evidence: tuple[str, ...] = ()


class MainVolume(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value: float | None = Field(default=None, gt=0)
    unit: str | None = None
    source: str | None = None
    warnings: tuple[str, ...] = ()


class ProductGroupReviewRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_group_id: str = Field(pattern=r"^candidate_[0-9a-f]{16}$")
    source_product_id: str
    position: int = Field(ge=1)
    brand: str
    category_key: str
    category_name: str
    name: str
    broad_name_key: str
    conservative_name_key: str
    automatic_product_group_id: str = Field(pattern=r"^pg_[0-9a-f]{24}$")
    ingredients_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    decision_group: str = ""
    note: str = ""


class ProductScopeRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(pattern=r"^scope_[0-9a-f]{24}$")
    policy_version: str
    implementation_version: str
    implementation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    position: int = Field(ge=1)
    source_product_id: str
    category_key: str
    category_name: str
    brand: str
    name: str
    canonical_name: str
    product_group_id: str = Field(pattern=r"^pg_[0-9a-f]{24}$")
    group_size: int = Field(ge=1)
    representative_product_id: str
    is_representative: bool
    bundle_type: BundleType
    bundle_evidence: tuple[str, ...] = ()
    volume_raw: str | None = None
    main_volume_value: float | None = Field(default=None, gt=0)
    main_volume_unit: str | None = None
    main_volume_source: str | None = None
    volume_warnings: tuple[str, ...] = ()
    ingredients_raw: str | None = None
    main_ingredients_raw: str | None = None
    component_ingredients: tuple[ComponentIngredient, ...] = ()
    component_split_status: ComponentSplitStatus
    component_warnings: tuple[str, ...] = ()
    detail_raw_ref: str
    detail_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    article_raw_ref: str | None = None
    article_payload_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    review_candidate_group_id: str | None = None


class ProductScopeRun(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(pattern=r"^scope_[0-9a-f]{24}$")
    policy_version: str
    implementation_version: str
    implementation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    row_set_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_products: int = Field(ge=0)
    final_groups: int = Field(ge=0)
    multi_product_groups: int = Field(ge=0)
    grouped_products: int = Field(ge=0)
    reduction: int = Field(ge=0)
    category_groups: dict[str, int]
    bundle_distribution: dict[str, int]
    component_split_distribution: dict[str, int]
    review_candidate_groups: int = Field(ge=0)
    review_candidate_products: int = Field(ge=0)
    review_max_additional_reduction: int = Field(ge=0)
    review_best_case_groups: int = Field(ge=0)
    review_best_case_category_groups: dict[str, int]
    review_queue_can_reach_expected_counts: bool
    decision_mode: str = Field(pattern=r"^(none|candidate_review|authoritative_map)$")
    decisions_complete: bool
    expected_counts_match: bool
    candidate_ready: bool
    ready_for_collection: bool
    volume_warning_products: int = Field(ge=0)
    volume_conflict_products: int = Field(ge=0)
    blockers: tuple[str, ...] = ()


class ProductScopeBuild(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rows: tuple[ProductScopeRow, ...]
    run: ProductScopeRun
    review_rows: tuple[ProductGroupReviewRow, ...]


class ProductScopeAppendSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rows_written: int = Field(ge=0)
    rows_skipped: int = Field(ge=0)
    runs_written: int = Field(ge=0)
    runs_skipped: int = Field(ge=0)


def _stable_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _implementation_sha256() -> str:
    """Bind run identity to the exact grouping implementation bytes."""

    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _nfkc_casefold(value: str | None) -> str:
    return unicodedata.normalize("NFKC", value or "").casefold()


def _strip_brand_prefix(value: str, brand: str) -> str:
    stripped = value.lstrip()
    normalized_brand = _nfkc_casefold(brand).strip()
    if normalized_brand and stripped.startswith(normalized_brand):
        return stripped[len(normalized_brand):]
    return stripped


def _conservative_name(
    name: str,
    brand: str,
    policy: GroupingPolicy,
    *,
    strip_deal: bool,
) -> str:
    value = _nfkc_casefold(name)
    value = re.sub(policy.leading_square_labels_pattern, "", value)
    value = _strip_brand_prefix(value, brand)
    parenthetical = policy.removable_parenthetical_pattern.replace(
        "{quantity}", policy.quantity_pattern
    )
    value = re.sub(parenthetical, " ", value, flags=re.IGNORECASE)
    value = re.sub(policy.quantity_pattern, " ", value, flags=re.IGNORECASE)
    value = re.sub(policy.promotion_pattern, " ", value, flags=re.IGNORECASE)
    if strip_deal:
        value = re.sub(policy.deal_pattern, " ", value, flags=re.IGNORECASE)
    return re.sub(policy.non_word_pattern, "", value)


def conservative_name(
    name: str,
    brand: str = "",
    policy: GroupingPolicy | None = None,
) -> str:
    """Return the fail-closed automatic grouping name (DEAL retained)."""

    return _conservative_name(
        name, brand, policy or GroupingPolicy(), strip_deal=False
    )


def broad_compare_name(
    name: str,
    brand: str = "",
    policy: GroupingPolicy | None = None,
) -> str:
    """Return an aggressive comparison-only key; never auto-approve it."""

    current = policy or GroupingPolicy()
    value = _nfkc_casefold(name)
    value = re.sub(r"\[[^\]]+\]|\([^)]*\)", " ", value)
    value = _strip_brand_prefix(value, brand)
    value = re.sub(current.quantity_pattern, " ", value, flags=re.IGNORECASE)
    value = re.sub(current.promotion_pattern, " ", value, flags=re.IGNORECASE)
    value = re.sub(current.deal_pattern, " ", value, flags=re.IGNORECASE)
    return re.sub(current.non_word_pattern, "", value)


def _bonus_text(name: str, volume_raw: str | None) -> str:
    text = f"{name} | {volume_raw or ''}"
    parts: list[str] = []
    parts.extend(
        match.group(0)
        for match in re.finditer(r"\([^)]*(?:\+|증정|리필|본품)[^)]*\)", text)
    )
    parts.extend(
        match.group(1)
        for match in re.finditer(
            r"(?:\[증정품?\]|증정품?|사은품)\s*([^|/]+)", text
        )
    )
    parts.extend(
        match.group(1)
        for match in re.finditer(r"\+\s*([^+|/()]+)", text)
    )
    return " ".join(parts).replace("리필팩", "리필")


def _same_unit_slash_option(text: str) -> bool:
    return bool(
        re.search(
            r"\d+(?:[.,]\d+)?\s*(ml|g|매|ea|개|장)\s*/\s*"
            r"\d+(?:[.,]\d+)?\s*\1\b",
            text,
            flags=re.IGNORECASE,
        )
    )


def classify_bundle(
    name: str,
    volume_raw: str | None,
    category_key: str,
    policy: BundlePolicy | None = None,
) -> BundleClassification:
    """Classify bundle signals using explicit precedence and evidence codes."""

    current = policy or BundlePolicy()
    text = f"{name} | {volume_raw or ''}"
    bonus = _bonus_text(name, volume_raw)
    allowed = set(current.allowed_formulations.get(category_key, ()))
    foreign_terms = sorted(
        label
        for label, pattern in current.formulation_patterns.items()
        if re.search(pattern, bonus) and label not in allowed
    )
    signals: dict[BundleType, tuple[str, ...]] = {
        BundleType.CROSS_PRODUCT_SET: tuple(f"foreign_form:{term}" for term in foreign_terms),
        BundleType.OPTION_VARIANT: tuple(
            evidence
            for evidence, matched in (
                ("option_keyword", bool(re.search(current.option_pattern, text))),
                ("same_unit_slash", _same_unit_slash_option(text)),
            )
            if matched
        ),
        BundleType.NON_COSMETIC_GIFT: tuple(
            f"non_cosmetic:{term}"
            for term in current.non_cosmetic_terms
            if term in bonus
        ),
        BundleType.SAME_PRODUCT_BONUS: (
            ("same_product_signal",)
            if re.search(current.same_product_pattern, text, flags=re.IGNORECASE)
            else ()
        ),
        BundleType.SINGLE: ("no_bundle_signal",),
    }
    for bundle_type in current.priority:
        if signals[bundle_type]:
            return BundleClassification(
                bundle_type=bundle_type, evidence=signals[bundle_type]
            )
    raise AssertionError("bundle priority did not include single")


_SQUARE_MARKER = re.compile(r"^\s*\[([^\]]{1,20})\]\s*(.*)$")
_SYMBOL_MARKER = re.compile(
    r"^\s*[\*●■□▶]\s*([^:：\n]{1,40}?)(?:\s*[:：]\s*(.*))?\s*$"
)
_COLON_MARKER = re.compile(
    r"^\s*([가-힣A-Za-z][가-힣A-Za-z0-9 ]{1,14})\s*[:：]\s*(.*)$"
)


def _marker_line(line: str) -> tuple[str, str] | None:
    for pattern in (_SQUARE_MARKER, _SYMBOL_MARKER, _COLON_MARKER):
        match = pattern.match(line)
        if match:
            label = match.group(1).strip()
            remainder = (match.group(2) or "").strip()
            return label, remainder
    return None


def split_component_ingredients(
    ingredients_raw: str | None,
    policy: ComponentPolicy | None = None,
) -> ComponentSplit:
    """Split labelled ingredient blocks without ever overwriting source text.

    A single leading label is treated as the main product label.  Multiple
    labelled blocks are split with the first block as the main product.  A
    lone marker after an unlabeled prefix remains ambiguous rather than being
    silently interpreted as a component boundary.
    """

    current = policy or ComponentPolicy(
        marker_pattern=(
            r"(?m)^\s*(?:[\*●■□▶]\s*\S|\[[^\]]{1,20}\]|"
            r"[가-힣A-Za-z][가-힣A-Za-z0-9 ]{1,14}\s*[:：])"
        )
    )
    if not isinstance(ingredients_raw, str) or not ingredients_raw.strip():
        return ComponentSplit(status=ComponentSplitStatus.MISSING)
    raw = ingredients_raw.strip()
    lines = raw.splitlines()
    prefix: list[str] = []
    labelled: list[tuple[str, list[str]]] = []
    active: tuple[str, list[str]] | None = None
    for line in lines:
        marker = _marker_line(line)
        if marker is not None and re.search(current.marker_pattern, line):
            label, remainder = marker
            active = (label, [])
            labelled.append(active)
            if remainder:
                active[1].append(remainder)
            continue
        if active is None:
            prefix.append(line)
        else:
            active[1].append(line)
    prefix_text = "\n".join(prefix).strip()
    blocks = [
        (label, "\n".join(block_lines).strip())
        for label, block_lines in labelled
    ]
    warnings: list[str] = []
    if not blocks:
        if raw.count(current.water_token) >= 2:
            warnings.append("multiple_water_tokens_without_component_marker")
            return ComponentSplit(
                status=ComponentSplitStatus.AMBIGUOUS,
                main_ingredients_raw=raw,
                warnings=tuple(warnings),
            )
        return ComponentSplit(
            status=ComponentSplitStatus.SINGLE_BLOCK,
            main_ingredients_raw=raw,
        )
    if len(blocks) == 1 and prefix_text:
        return ComponentSplit(
            status=ComponentSplitStatus.AMBIGUOUS,
            main_ingredients_raw=raw,
            warnings=("single_component_marker_after_unlabelled_prefix",),
        )
    if prefix_text:
        main_label = None
        main_text = prefix_text
        component_blocks = blocks
    else:
        main_label, main_text = blocks[0]
        component_blocks = blocks[1:]
    if not main_text:
        return ComponentSplit(
            status=ComponentSplitStatus.AMBIGUOUS,
            main_ingredients_raw=raw,
            warnings=("empty_main_component_block",),
        )
    if not component_blocks:
        if main_text.count(current.water_token) >= 2:
            warnings.append("multiple_water_tokens_in_single_labelled_block")
            status = ComponentSplitStatus.AMBIGUOUS
        else:
            status = ComponentSplitStatus.SINGLE_BLOCK
        return ComponentSplit(
            status=status,
            main_label=main_label,
            main_ingredients_raw=main_text,
            warnings=tuple(warnings),
        )
    components: list[ComponentIngredient] = []
    for label, text in component_blocks:
        if not text:
            warnings.append(f"empty_component_block:{label}")
            continue
        components.append(ComponentIngredient(label=label, ingredients_raw=text))
    if not components:
        return ComponentSplit(
            status=ComponentSplitStatus.AMBIGUOUS,
            main_label=main_label,
            main_ingredients_raw=raw,
            warnings=tuple(dict.fromkeys(warnings or ["empty_component_blocks"])),
        )
    if main_text.count(current.water_token) >= 2:
        warnings.append("multiple_water_tokens_in_main_block")
    return ComponentSplit(
        status=ComponentSplitStatus.SPLIT,
        main_label=main_label,
        main_ingredients_raw=main_text,
        component_ingredients=tuple(components),
        warnings=tuple(dict.fromkeys(warnings)),
    )


_VOLUME_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(ml|g)\b", re.IGNORECASE)
_FL_OZ_RE = re.compile(r"\d+(?:[.,]\d+)?\s*(?:fl\.?\s*)?oz\.?", re.IGNORECASE)
_LEADING_SQUARE_LABELS_RE = re.compile(r"^\s*(?:\[[^\]]+\]\s*)+")
_BONUS_PAREN_RE = re.compile(r"\([^)]*(?:\+|증정|리필|사은품)[^)]*\)")
_LABELLED_MAIN_VOLUME_RE = re.compile(
    r"(?:\[\s*본품\s*\]|\b본품\b)[^+|/\n]*?"
    r"(\d+(?:[.,]\d+)?)\s*(ml|g)\b",
    re.IGNORECASE,
)


def _volume_value(match: re.Match[str] | None) -> tuple[float, str] | None:
    if match is None:
        return None
    value = float(match.group(1).replace(",", "."))
    if value <= 0:
        return None
    return value, match.group(2).casefold()


def extract_main_volume(name: str, volume_raw: str | None) -> MainVolume:
    """Apply the documented name > labelled-main > single-volume contract."""

    cleaned_name = _LEADING_SQUARE_LABELS_RE.sub("", _FL_OZ_RE.sub("", name))
    cleaned_name = _BONUS_PAREN_RE.sub(" ", cleaned_name)
    name_value = _volume_value(_VOLUME_RE.search(cleaned_name))
    cleaned_volume = _FL_OZ_RE.sub("", volume_raw or "")
    labelled_value = _volume_value(_LABELLED_MAIN_VOLUME_RE.search(cleaned_volume))
    volume_matches = [_volume_value(match) for match in _VOLUME_RE.finditer(cleaned_volume)]
    volume_values = [value for value in volume_matches if value is not None]
    single_value = volume_values[0] if len(volume_values) == 1 else None
    signals = [
        ("name", name_value),
        ("labelled_main", labelled_value),
        ("single_volume", single_value),
    ]
    present = [(source, value) for source, value in signals if value is not None]
    distinct = {value for _, value in present}
    if len(distinct) > 1:
        evidence = ",".join(f"{source}:{value[0]:g}{value[1]}" for source, value in present)
        return MainVolume(
            warnings=(f"main_volume_conflict:{evidence}",),
        )
    for source, value in signals:
        if value is not None:
            return MainVolume(value=value[0], unit=value[1], source=source)
    return MainVolume(warnings=("main_volume_missing",))


def _representative_key(item: ProductScopeInput) -> tuple[Any, ...]:
    volume = extract_main_volume(item.name, item.volume_raw)
    price = item.price_sale if item.price_sale is not None else item.price_original
    unit_price = (
        (price / volume.value)
        if price is not None and volume.value is not None
        else None
    )
    return (
        unit_price is None,
        volume.unit or "~",
        unit_price if unit_price is not None else float("inf"),
        price if price is not None else 2**63 - 1,
        item.position,
        item.source_product_id,
    )


def _automatic_group_key(item: ProductScopeInput, policy: ProductScopePolicy) -> str:
    canonical = conservative_name(item.name, item.brand, policy.grouping)
    return _stable_hash(
        {
            "policy_version": policy.policy_version,
            "brand": _nfkc_casefold(item.brand).strip(),
            "category_key": item.category_key,
            "canonical_name": canonical,
        }
    )


def _product_group_id(policy: ProductScopePolicy, raw_key: str) -> str:
    return f"pg_{_stable_hash({'policy': policy.policy_version, 'key': raw_key})[:24]}"


def _override_map(policy: ProductScopePolicy) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for approved_key, product_ids in policy.overrides.merge_groups.items():
        for product_id in product_ids:
            if product_id in mapping:
                raise ValueError(f"product appears in multiple merge overrides: {product_id}")
            mapping[product_id] = f"merge:{approved_key}"
    for product_id in policy.overrides.split_products:
        if product_id in mapping:
            raise ValueError(f"product has both merge and split override: {product_id}")
        mapping[product_id] = f"split:{product_id}"
    return mapping


def build_product_scope(
    *,
    product_order: Sequence[str],
    products: Sequence[ProductScopeInput],
    policy: ProductScopePolicy,
    decisions: Mapping[str, str] | None = None,
) -> ProductScopeBuild:
    """Build one deterministic candidate run from active, offline rows."""

    if len(product_order) != policy.expected.source_products:
        raise ValueError(
            f"product_order count {len(product_order)} != expected "
            f"{policy.expected.source_products}"
        )
    if len(set(product_order)) != len(product_order):
        raise ValueError("product_order contains duplicates")
    by_id = {item.source_product_id: item for item in products}
    if len(by_id) != len(products):
        raise ValueError("products contain duplicate source_product_id")
    if set(by_id) != set(product_order):
        missing = sorted(set(product_order) - set(by_id))[:3]
        extra = sorted(set(by_id) - set(product_order))[:3]
        raise ValueError(f"product/order mismatch; missing={missing}, extra={extra}")
    for position, product_id in enumerate(product_order, start=1):
        if by_id[product_id].position != position:
            raise ValueError(f"position mismatch for {product_id}")
        if by_id[product_id].category_key not in policy.categories:
            raise ValueError(f"unknown category for {product_id}")

    ordered = [by_id[product_id] for product_id in product_order]
    automatic_keys = {
        item.source_product_id: _automatic_group_key(item, policy) for item in ordered
    }
    broad_groups: dict[tuple[str, str, str], list[ProductScopeInput]] = defaultdict(list)
    conservative_review_keys: dict[str, str] = {}
    for item in ordered:
        conservative_review_keys[item.source_product_id] = _conservative_name(
            item.name, item.brand, policy.grouping, strip_deal=True
        )
        broad_groups[
            (
                _nfkc_casefold(item.brand).strip(),
                item.category_key,
                broad_compare_name(item.name, item.brand, policy.grouping),
            )
        ].append(item)

    review_group_for_product: dict[str, str] = {}
    review_rows: list[ProductGroupReviewRow] = []
    for broad_key, members in sorted(broad_groups.items()):
        automatic_values = {
            automatic_keys[item.source_product_id] for item in members
        }
        if len(members) < 2 or len(automatic_values) < 2:
            continue
        candidate_id = f"candidate_{_stable_hash(broad_key)[:16]}"
        for item in sorted(members, key=lambda row: row.position):
            review_group_for_product[item.source_product_id] = candidate_id
            ingredient_digest = (
                hashlib.sha256(item.ingredients_raw.encode("utf-8")).hexdigest()
                if item.ingredients_raw
                else None
            )
            review_rows.append(
                ProductGroupReviewRow(
                    candidate_group_id=candidate_id,
                    source_product_id=item.source_product_id,
                    position=item.position,
                    brand=item.brand,
                    category_key=item.category_key,
                    category_name=item.category_name,
                    name=item.name,
                    broad_name_key=broad_key[2],
                    conservative_name_key=conservative_review_keys[
                        item.source_product_id
                    ],
                    automatic_product_group_id=_product_group_id(
                        policy, f"auto:{automatic_keys[item.source_product_id]}"
                    ),
                    ingredients_sha256=ingredient_digest,
                    decision_group=(decisions or {}).get(item.source_product_id, ""),
                )
            )

    candidate_products = set(review_group_for_product)
    decisions_mapping = dict(decisions or {})
    order_set = set(product_order)
    unknown_products = set(decisions_mapping) - order_set
    if unknown_products:
        raise ValueError(
            f"decisions contain products outside product_order: {sorted(unknown_products)[:3]}"
        )
    authoritative_map = set(decisions_mapping) == order_set and all(
        bool(value.strip()) for value in decisions_mapping.values()
    )
    outside_review_queue = set(decisions_mapping) - candidate_products
    if outside_review_queue and not authoritative_map:
        raise ValueError(
            "partial decisions may contain only review-queue products; "
            "otherwise provide a complete authoritative member map"
        )
    candidate_review_complete = bool(candidate_products) and all(
        bool(decisions_mapping.get(product_id, "").strip())
        for product_id in candidate_products
    )
    if authoritative_map:
        categories_by_decision: dict[str, set[str]] = defaultdict(set)
        for item in ordered:
            categories_by_decision[
                decisions_mapping[item.source_product_id].strip()
            ].add(item.category_key)
        cross_category = sorted(
            key for key, categories in categories_by_decision.items() if len(categories) > 1
        )
        if cross_category:
            raise ValueError(
                f"authoritative groups cross primary categories: {cross_category[:3]}"
            )
    decisions_complete = (
        authoritative_map or not candidate_products or candidate_review_complete
    )
    if authoritative_map:
        decision_mode = "authoritative_map"
    elif candidate_review_complete:
        decision_mode = "candidate_review"
    else:
        decision_mode = "none"
    configured_overrides = _override_map(policy)
    raw_group_keys: dict[str, str] = {}
    for item in ordered:
        product_id = item.source_product_id
        if authoritative_map:
            raw_group_keys[product_id] = (
                f"authority:{decisions_mapping[product_id].strip()}"
            )
        elif product_id in candidate_products and candidate_review_complete:
            raw_group_keys[product_id] = (
                f"decision:{review_group_for_product[product_id]}:"
                f"{decisions_mapping[product_id].strip()}"
            )
        elif product_id in configured_overrides:
            raw_group_keys[product_id] = configured_overrides[product_id]
        else:
            raw_group_keys[product_id] = f"auto:{automatic_keys[product_id]}"

    groups: dict[str, list[ProductScopeInput]] = defaultdict(list)
    for item in ordered:
        groups[raw_group_keys[item.source_product_id]].append(item)
    group_id_by_raw = {
        raw_key: _product_group_id(policy, raw_key) for raw_key in groups
    }
    representatives = {
        raw_key: min(members, key=_representative_key).source_product_id
        for raw_key, members in groups.items()
    }
    implementation_sha256 = _implementation_sha256()
    input_fingerprint = _stable_hash(
        {
            "implementation_version": IMPLEMENTATION_VERSION,
            "implementation_sha256": implementation_sha256,
            "policy": policy.model_dump(mode="json"),
            "product_order": list(product_order),
            "products": [item.model_dump(mode="json") for item in ordered],
            "decisions": dict(sorted(decisions_mapping.items())),
        }
    )
    run_id = f"scope_{input_fingerprint[:24]}"
    rows: list[ProductScopeRow] = []
    for item in ordered:
        raw_key = raw_group_keys[item.source_product_id]
        split = split_component_ingredients(item.ingredients_raw, policy.components)
        bundle = classify_bundle(
            item.name, item.volume_raw, item.category_key, policy.bundle
        )
        volume = extract_main_volume(item.name, item.volume_raw)
        rows.append(
            ProductScopeRow(
                run_id=run_id,
                policy_version=policy.policy_version,
                implementation_version=IMPLEMENTATION_VERSION,
                implementation_sha256=implementation_sha256,
                position=item.position,
                source_product_id=item.source_product_id,
                category_key=item.category_key,
                category_name=item.category_name,
                brand=item.brand,
                name=item.name,
                canonical_name=conservative_name(
                    item.name, item.brand, policy.grouping
                ),
                product_group_id=group_id_by_raw[raw_key],
                group_size=len(groups[raw_key]),
                representative_product_id=representatives[raw_key],
                is_representative=(
                    item.source_product_id == representatives[raw_key]
                ),
                bundle_type=bundle.bundle_type,
                bundle_evidence=bundle.evidence,
                volume_raw=item.volume_raw,
                main_volume_value=volume.value,
                main_volume_unit=volume.unit,
                main_volume_source=volume.source,
                volume_warnings=volume.warnings,
                ingredients_raw=item.ingredients_raw,
                main_ingredients_raw=split.main_ingredients_raw,
                component_ingredients=split.component_ingredients,
                component_split_status=split.status,
                component_warnings=split.warnings,
                detail_raw_ref=item.detail_raw_ref,
                detail_payload_sha256=item.detail_payload_sha256,
                article_raw_ref=item.article_raw_ref,
                article_payload_sha256=item.article_payload_sha256,
                review_candidate_group_id=review_group_for_product.get(
                    item.source_product_id
                ),
            )
        )

    group_members = Counter(row.product_group_id for row in rows)
    final_groups = len(group_members)
    multi_groups = sum(size > 1 for size in group_members.values())
    grouped_products = sum(size for size in group_members.values() if size > 1)
    category_group_sets: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        category_group_sets[row.category_key].add(row.product_group_id)
    category_groups = {
        key: len(category_group_sets.get(key, set())) for key in policy.categories
    }
    reduction = len(rows) - final_groups
    expected_counts_match = (
        final_groups == policy.expected.final_groups
        and multi_groups == policy.expected.multi_product_groups
        and grouped_products == policy.expected.grouped_products
        and reduction == policy.expected.reduction
        and category_groups == policy.expected.category_groups
    )
    blockers: list[str] = []
    automatic_final_groups = len(set(automatic_keys.values()))
    automatic_category_groups: dict[str, set[str]] = defaultdict(set)
    for item in ordered:
        automatic_category_groups[item.category_key].add(
            automatic_keys[item.source_product_id]
        )
    automatic_groups_by_candidate: dict[str, set[str]] = defaultdict(set)
    category_by_candidate: dict[str, str] = {}
    for product_id, candidate_id in review_group_for_product.items():
        automatic_groups_by_candidate[candidate_id].add(automatic_keys[product_id])
        category_by_candidate[candidate_id] = by_id[product_id].category_key
    review_max_additional_reduction = sum(
        len(keys) - 1 for keys in automatic_groups_by_candidate.values()
    )
    review_best_case_groups = automatic_final_groups - review_max_additional_reduction
    candidate_reduction_by_category: Counter[str] = Counter()
    for candidate_id, keys in automatic_groups_by_candidate.items():
        candidate_reduction_by_category[category_by_candidate[candidate_id]] += len(keys) - 1
    review_best_case_category_groups = {
        key: len(automatic_category_groups.get(key, set()))
        - candidate_reduction_by_category[key]
        for key in policy.categories
    }
    review_queue_can_reach_expected_counts = (
        review_best_case_groups <= policy.expected.final_groups
        and all(
            review_best_case_category_groups[key]
            <= policy.expected.category_groups[key]
            for key in policy.categories
        )
    )
    if (
        not authoritative_map
        and not review_queue_can_reach_expected_counts
    ):
        blockers.append("expected_counts_unreachable_from_review_queue")
    if review_rows and not decisions_complete:
        blockers.append("human_group_review_incomplete")
    if not expected_counts_match:
        blockers.append("expected_group_counts_mismatch")
    candidate_ready = len(rows) == policy.expected.source_products
    ready_for_collection = candidate_ready and decisions_complete and expected_counts_match
    run = ProductScopeRun(
        run_id=run_id,
        policy_version=policy.policy_version,
        implementation_version=IMPLEMENTATION_VERSION,
        implementation_sha256=implementation_sha256,
        input_fingerprint=input_fingerprint,
        row_set_sha256=_stable_hash(
            [row.model_dump(mode="json") for row in rows]
        ),
        source_products=len(rows),
        final_groups=final_groups,
        multi_product_groups=multi_groups,
        grouped_products=grouped_products,
        reduction=reduction,
        category_groups=category_groups,
        bundle_distribution=dict(sorted(Counter(row.bundle_type.value for row in rows).items())),
        component_split_distribution=dict(
            sorted(Counter(row.component_split_status.value for row in rows).items())
        ),
        review_candidate_groups=len({row.candidate_group_id for row in review_rows}),
        review_candidate_products=len(review_rows),
        review_max_additional_reduction=review_max_additional_reduction,
        review_best_case_groups=review_best_case_groups,
        review_best_case_category_groups=review_best_case_category_groups,
        review_queue_can_reach_expected_counts=review_queue_can_reach_expected_counts,
        decision_mode=decision_mode,
        decisions_complete=decisions_complete,
        expected_counts_match=expected_counts_match,
        candidate_ready=candidate_ready,
        ready_for_collection=ready_for_collection,
        volume_warning_products=sum(bool(row.volume_warnings) for row in rows),
        volume_conflict_products=sum(
            any(warning.startswith("main_volume_conflict:") for warning in row.volume_warnings)
            for row in rows
        ),
        blockers=tuple(blockers),
    )
    return ProductScopeBuild(rows=tuple(rows), run=run, review_rows=tuple(review_rows))


def append_product_scope_build(
    build: ProductScopeBuild,
    *,
    rows_path: Path,
    runs_path: Path,
) -> ProductScopeAppendSummary:
    """Append a complete candidate run idempotently, rows before manifest."""

    expected_rows = {
        (row.run_id, row.source_product_id): row.model_dump(mode="json")
        for row in build.rows
    }
    _assert_existing_payloads(
        rows_path,
        expected=expected_rows,
        key_fields=("run_id", "source_product_id"),
    )
    expected_run = {(build.run.run_id,): build.run.model_dump(mode="json")}
    _assert_existing_payloads(
        runs_path,
        expected=expected_run,
        key_fields=("run_id",),
    )
    row_summary = append_jsonl_idempotent(
        rows_path,
        (row.model_dump(mode="json") for row in build.rows),
        key_fields=("run_id", "source_product_id"),
    )
    committed = _rows_for_run(rows_path, build.run.run_id)
    if len(committed) != len(build.rows):
        raise ValueError("committed product-scope run has an incomplete row set")
    committed_by_product = {
        row.get("source_product_id"): row for row in committed
    }
    if set(committed_by_product) != {
        row.source_product_id for row in build.rows
    }:
        raise ValueError("committed product-scope run product IDs do not match")
    if any(
        committed_by_product[row.source_product_id] != row.model_dump(mode="json")
        for row in build.rows
    ):
        raise ValueError("committed product-scope row payload mismatch")
    committed_ordered = [
        committed_by_product[row.source_product_id] for row in build.rows
    ]
    if _stable_hash(committed_ordered) != build.run.row_set_sha256:
        raise ValueError("committed product-scope row-set digest mismatch")
    run_summary = append_jsonl_idempotent(
        runs_path,
        (build.run.model_dump(mode="json"),),
        key_fields=("run_id",),
    )
    return ProductScopeAppendSummary(
        rows_written=row_summary.written,
        rows_skipped=row_summary.skipped,
        runs_written=run_summary.written,
        runs_skipped=run_summary.skipped,
    )


def _row_key(row: Mapping[str, Any], key_fields: Sequence[str]) -> tuple[str, ...]:
    try:
        return tuple(str(row[field]) for field in key_fields)
    except KeyError as exc:
        raise ValueError(f"derived JSONL row lacks key field: {exc.args[0]}") from exc


def _assert_existing_payloads(
    path: Path,
    *,
    expected: Mapping[tuple[str, ...], Mapping[str, Any]],
    key_fields: Sequence[str],
) -> None:
    # This also repairs only the common unterminated-tail crash case before the
    # strict payload comparison, matching the repository JSONL contract.
    load_jsonl_keys(path, key_fields)
    if not path.exists():
        return
    seen: set[tuple[str, ...]] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"derived JSONL row must be an object: {path}:{line_number}")
            key = _row_key(row, key_fields)
            if key in seen:
                raise ValueError(f"duplicate derived JSONL key: {path}:{key}")
            seen.add(key)
            expected_row = expected.get(key)
            if expected_row is not None and row != dict(expected_row):
                raise ValueError(f"same-key derived JSONL payload collision: {path}:{key}")


def _rows_for_run(path: Path, run_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"derived JSONL row must be an object: {path}:{line_number}")
            if row.get("run_id") == run_id:
                rows.append(row)
    return rows


REVIEW_HEADERS = (
    "candidate_group_id",
    "source_product_id",
    "position",
    "brand",
    "category_key",
    "category_name",
    "name",
    "broad_name_key",
    "conservative_name_key",
    "automatic_product_group_id",
    "ingredients_sha256",
    "decision_group",
    "note",
)


def _spreadsheet_safe(value: object) -> object:
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def write_product_group_review_csv(
    rows: Sequence[ProductGroupReviewRow],
    path: Path,
) -> bool:
    """Atomically write the deterministic, formula-safe human review queue."""

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=REVIEW_HEADERS, lineterminator="\n")
    writer.writeheader()
    for row in sorted(rows, key=lambda item: (item.candidate_group_id, item.position)):
        payload = row.model_dump(mode="json")
        writer.writerow({key: _spreadsheet_safe(payload.get(key, "")) for key in REVIEW_HEADERS})
    encoded = b"\xef\xbb\xbf" + buffer.getvalue().encode("utf-8")
    if path.exists() and path.read_bytes() == encoded:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return True
