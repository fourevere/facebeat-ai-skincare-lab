"""Deterministic offline audit for Olive Young ingredient tokenization."""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_knowledge import (
    build_vocabulary,
    load_config,
    normalize_identity,
    normalize_name,
    tokenize_ingredients_detailed,
)
from cosmetic.preprocess.ingredient_labels import load_labels

AUDIT_CONTRACT_VERSION = "ingredient-token-audit-v1"
AUDIT_DATE = "2026-08-12"


class GuardMiss(BaseModel):
    """A configured filter ingredient visible in raw text but absent after parsing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    product_id: str
    ingredient_key: str


class ProductParseIssue(BaseModel):
    """One product whose list is missing or not completely understood."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    product_id: str
    category: str
    detected_format: str
    raw_missing: bool
    token_count: int = Field(ge=0)
    labeled_ratio: float = Field(ge=0.0, le=1.0)
    warnings: tuple[str, ...] = ()
    unresolved_fragments: tuple[str, ...] = ()


class IngredientTokenAudit(BaseModel):
    """Machine-verifiable snapshot of parser coverage and filter safety."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_version: Literal["ingredient-token-audit-v1"] = AUDIT_CONTRACT_VERSION
    audit_date: Literal["2026-08-12"] = AUDIT_DATE
    input_sha256: dict[str, str]
    total_articles: int
    vocabulary_keys: int
    raw_missing_products: int
    nonempty_zero_token_products: int
    parse_complete_products: int
    parse_incomplete_products: int
    unresolved_fragment_count: int
    detected_format_counts: dict[str, int]
    warning_counts: dict[str, int]
    label_zero_products: int
    labeled_ratio_mean: float
    labeled_ratio_median: float
    labeled_ratio_below_030: int
    labeled_ratio_below_050: int
    labeled_ratio_below_060: int
    incomplete_category_counts: dict[str, int]
    preference_guard_misses: tuple[GuardMiss, ...] = ()
    safety_guard_misses: tuple[GuardMiss, ...] = ()
    issues: tuple[ProductParseIssue, ...] = ()

    @property
    def hard_filter_integrity_passed(self) -> bool:
        return not self.preference_guard_misses and not self.safety_guard_misses


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def independently_visible_keys(raw: str) -> set[str]:
    """Conservative exact-key oracle independent of the production tokenizer.

    It splits only explicit list delimiters, protects commas inside parentheses,
    and compares either a whole field or one whitespace word.  It intentionally
    performs no vocabulary-driven segmentation.
    """

    protected: list[str] = []
    depth = 0
    for char in raw:
        if char in "(（":
            depth += 1
        elif char in ")）" and depth:
            depth -= 1
        protected.append("\x00" if char == "," and depth else char)
    fields = re.split(r"(?<!\d),|,(?!\d)|[·@]|\[\]", "".join(protected))
    visible: set[str] = set()
    for field in fields:
        field = field.replace("\x00", ",").strip(" \t\r\n\"'“”*+#†‡※")
        if not field:
            continue
        candidates = [field, *re.split(r"\s+", field)]
        for candidate in candidates:
            candidate = candidate.strip("\"'“”*+#†‡※")
            candidate = re.sub(
                r"\s*[*+#†‡※]*\s*[\d,.]+\s*(?:%|ppm|ppb|iu(?:/g)?|mg|mcg|[μµ]g|ug|g|ml)\s*$",
                "",
                candidate,
                flags=re.IGNORECASE,
            ).strip()
            candidate = re.split(r"[\[(（]", candidate, maxsplit=1)[0]
            candidate = candidate.strip("\"'“”*+#†‡※")
            key = normalize_name(candidate)
            if key:
                visible.add(key)
    return visible


def audit_ingredient_tokenization(
    project_root: Path | None = None,
) -> IngredientTokenAudit:
    """Audit all saved articles without modifying source or canonical labels."""

    root = (project_root or PROJECT_ROOT).resolve()
    config_path = root / "config" / "ingredient_knowledge.yaml"
    survey_path = root / "config" / "survey.yaml"
    articles_path = root / "data" / "interim" / "oliveyoung_catalog" / "product_articles.jsonl"
    ranking_path = root / "data" / "interim" / "oliveyoung_catalog" / "ranking_occurrences.jsonl"
    labels_path = root / "data" / "interim" / "ingredient_knowledge" / "axis_labels.jsonl"
    knowledge_path = root / "data" / "interim" / "ingredient_knowledge" / "knowledge_base.jsonl"
    mfds_path = root / "공공데이터" / "ingredient_components_original.csv"

    settings = load_config(config_path)
    normalization = settings.get("normalization", {})
    vocabulary = build_vocabulary(
        knowledge_base=knowledge_path,
        survey_config=survey_path,
        mfds_dictionary=mfds_path,
        max_words=int(normalization.get("max_words_per_name", 4)),
    )
    labels = load_labels(labels_path)
    survey = yaml.safe_load(survey_path.read_text(encoding="utf-8")) or {}
    guarded = {
        group: {
            normalize_name(name)
            for entry in (survey.get(group) or {}).values()
            for name in entry.get("ingredients", ())
        }
        for group in ("avoid_groups", "safety_exclusions")
    }
    categories: dict[str, str] = {}
    for row in _read_jsonl(ranking_path):
        categories.setdefault(row["source_product_id"], row.get("source_category_name") or "")

    formats: Counter[str] = Counter()
    warnings: Counter[str] = Counter()
    incomplete_categories: Counter[str] = Counter()
    issues: list[ProductParseIssue] = []
    preference_misses: list[GuardMiss] = []
    safety_misses: list[GuardMiss] = []
    ratios: list[float] = []
    raw_missing = 0
    zero_nonempty = 0
    parse_complete = 0
    unresolved_count = 0
    label_zero = 0

    articles = _read_jsonl(articles_path)
    for row in articles:
        product_id = row["source_product_id"]
        raw = row.get("ingredients_raw") or ""
        parsed = tokenize_ingredients_detailed(raw, normalization, vocabulary)
        formats[parsed.detected_format] += 1
        warnings.update(parsed.warnings)
        missing = not raw.strip()
        raw_missing += int(missing)
        zero_nonempty += int(not missing and not parsed.tokens)
        parse_complete += int(parsed.parse_complete)
        unresolved_count += len(parsed.unresolved_fragments)
        # Labels are applied only to the exact preserved identity.  A legacy
        # truncated key must not score several distinct parenthesised names.
        labeled = sum(normalize_identity(token) in labels for token in parsed.tokens)
        ratio = labeled / len(parsed.tokens) if parsed.tokens else 0.0
        ratios.append(ratio)
        label_zero += int(ratio == 0.0)

        visible = independently_visible_keys(raw)
        parsed_keys = {normalize_identity(token) for token in parsed.tokens}
        for key in sorted((visible & guarded["avoid_groups"]) - parsed_keys):
            preference_misses.append(GuardMiss(product_id=product_id, ingredient_key=key))
        for key in sorted((visible & guarded["safety_exclusions"]) - parsed_keys):
            safety_misses.append(GuardMiss(product_id=product_id, ingredient_key=key))

        if not parsed.parse_complete:
            category = categories.get(product_id, "")
            incomplete_categories[category] += 1
            issues.append(
                ProductParseIssue(
                    product_id=product_id,
                    category=category,
                    detected_format=parsed.detected_format,
                    raw_missing=missing,
                    token_count=len(parsed.tokens),
                    labeled_ratio=round(ratio, 6),
                    warnings=parsed.warnings,
                    unresolved_fragments=parsed.unresolved_fragments,
                )
            )

    source_path = Path(__file__).with_name("ingredient_knowledge.py")
    input_paths = {
        "articles": articles_path,
        "ranking": ranking_path,
        "labels": labels_path,
        "knowledge": knowledge_path,
        "mfds_dictionary": mfds_path,
        "ingredient_config": config_path,
        "survey_config": survey_path,
        "tokenizer_source": source_path,
    }
    return IngredientTokenAudit(
        input_sha256={name: _sha256(path) for name, path in input_paths.items()},
        total_articles=len(articles),
        vocabulary_keys=len(vocabulary.keys),
        raw_missing_products=raw_missing,
        nonempty_zero_token_products=zero_nonempty,
        parse_complete_products=parse_complete,
        parse_incomplete_products=len(articles) - parse_complete,
        unresolved_fragment_count=unresolved_count,
        detected_format_counts=dict(sorted(formats.items())),
        warning_counts=dict(sorted(warnings.items())),
        label_zero_products=label_zero,
        labeled_ratio_mean=round(statistics.mean(ratios), 6),
        labeled_ratio_median=round(statistics.median(ratios), 6),
        labeled_ratio_below_030=sum(ratio < 0.3 for ratio in ratios),
        labeled_ratio_below_050=sum(ratio < 0.5 for ratio in ratios),
        labeled_ratio_below_060=sum(ratio < 0.6 for ratio in ratios),
        incomplete_category_counts=dict(sorted(incomplete_categories.items())),
        preference_guard_misses=tuple(preference_misses),
        safety_guard_misses=tuple(safety_misses),
        issues=tuple(sorted(issues, key=lambda issue: issue.product_id)),
    )
