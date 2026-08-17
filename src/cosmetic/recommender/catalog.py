"""Product catalog with pre-computed ingredient axis scores.

Turning ingredient text into axis scores is the expensive half of scoring, and
it does not depend on the user, so it happens once here.  At request time the
engine only multiplies the resulting matrix by a weight vector.

Nothing in this module reaches the network.  It reads the interim JSONL files
produced by the crawler and the label store, and never mutates them.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from cosmetic.common.paths import CONFIG_DIR, PROJECT_ROOT
from cosmetic.preprocess.ingredient_knowledge import (
    IngredientVocabulary,
    build_vocabulary,
    load_config as load_ingredient_config,
    normalize_identity,
    tokenize_ingredients_detailed,
)
from cosmetic.preprocess.ingredient_labels import AXIS_KEYS, load_labels

RECOMMENDER_CONFIG_FILE = CONFIG_DIR / "recommender.yaml"


@lru_cache(maxsize=1)
def load_recommender_config(path: Path | None = None) -> dict[str, Any]:
    """Read and cache the rule-engine parameters."""

    target = path or RECOMMENDER_CONFIG_FILE
    return yaml.safe_load(target.read_text(encoding="utf-8"))


def position_weight(index: int, bands: Sequence[Mapping[str, Any]]) -> float:
    """Weight for an ingredient at 1-based position ``index``."""

    for band in bands:
        limit = band.get("max_index")
        if limit is None or index <= int(limit):
            return float(band["weight"])
    return 0.0


@dataclass(frozen=True, slots=True)
class Product:
    """One catalog entry with its axis scores already summed."""

    product_id: str
    name: str
    brand: str
    category: str
    price: int | None
    url: str
    axes: tuple[float, ...]
    ingredient_keys: frozenset[str]
    labeled_ratio: float
    #: Position-weighted axis vector of each notable ingredient, kept so the
    #: engine can attribute a score back to specific ingredients per user.
    notable: tuple[tuple[str, int, tuple[float, ...]], ...]
    #: Parsing is an eligibility fact.  An unresolved fragment can hide a
    #: user-declared avoid/safety ingredient, so the rule engine fails closed.
    ingredient_parse_complete: bool = True
    ingredient_parse_warnings: tuple[str, ...] = ()
    unresolved_ingredient_fragments: tuple[str, ...] = ()

    def score(self, weights: Mapping[str, float]) -> float:
        """Dot product of this product's axes with per-axis weights."""

        return sum(value * weights.get(axis, 0.0) for axis, value in zip(AXIS_KEYS, self.axes))

    def top_reasons(
        self, weights: Mapping[str, float], limit: int = 4
    ) -> tuple[tuple[str, int, str, float], ...]:
        """Ingredients that moved *this* user's score the most.

        Attribution depends on the weights, so it is computed per request rather
        than baked in: 변성알코올 helps an oily reading and hurts a sensitive one,
        and the explanation must say whichever is true for the person asking.
        """

        scored: list[tuple[str, int, str, float]] = []
        for token, index, vector in self.notable:
            best_axis, best_value = "", 0.0
            total = 0.0
            for axis, value in zip(AXIS_KEYS, vector):
                weighted = value * weights.get(axis, 0.0)
                total += weighted
                if abs(weighted) > abs(best_value):
                    best_axis, best_value = axis, weighted
            if best_axis:
                scored.append((token, index, best_axis, round(total, 4)))
        scored.sort(key=lambda row: -abs(row[3]))
        return tuple(scored[:limit])


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a concurrent append may leave a partial trailing line
    return rows


def _canonical_price(detail: Mapping[str, Any]) -> int | None:
    for key in ("price_sale", "price_original"):
        value = detail.get(key)
        if value in (None, ""):
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def default_vocabulary(
    root: Path | None = None, settings: Mapping[str, Any] | None = None
) -> IngredientVocabulary:
    """Ingredient names for segmenting space-separated lists, read from ``root``.

    Built from this root's own files so two project roots cannot contribute to
    one vocabulary.  The MFDS dictionary is authoritative and included when
    present; it is gitignored, so feature worktrees fall back to the knowledge
    base's aliases, which came from the same source.

    ``catalog_frequency.jsonl`` and ``axis_labels.jsonl`` are deliberately
    **not** sources.  The former records whatever the tokenizer emitted; the
    latter is a downstream scoring artifact.  Either one could otherwise feed
    an older parse or a mistaken label key back in as a known ingredient.
    """

    base = root or PROJECT_ROOT
    interim = base / "data" / "interim" / "ingredient_knowledge"
    ingredient_config_path = base / "config" / "ingredient_knowledge.yaml"
    ingredient_config = (
        load_ingredient_config(ingredient_config_path)
        if ingredient_config_path.is_file()
        else {}
    )
    normalization = settings if settings is not None else (
        ingredient_config.get("normalization", {})
    )
    mfds_spec = (ingredient_config.get("sources") or {}).get("mfds_dictionary") or {}
    mfds_path = base / mfds_spec["path"] if mfds_spec.get("path") else None
    return build_vocabulary(
        knowledge_base=interim / "knowledge_base.jsonl",
        survey_config=base / "config" / "survey.yaml",
        mfds_dictionary=mfds_path,
        max_words=int(normalization.get("max_words_per_name", 4)),
    )


def build_catalog(
    root: Path | None = None,
    config: Mapping[str, Any] | None = None,
    *,
    token_settings: Mapping[str, Any] | None = None,
    vocabulary: IngredientVocabulary | None = None,
    labels_path: Path | None = None,
) -> list[Product]:
    """Join articles, details and labels into scored products.

    A product with no labelled ingredients still appears, with all-zero axes and
    ``labeled_ratio == 0``; dropping it silently would hide a coverage problem
    behind an empty result.

    ``token_settings``, ``vocabulary`` and ``labels_path`` are injectable so an
    audit can compare two immutable label snapshots without replacing the
    canonical append-only store.  Defaults remain scoped to ``root``.
    """

    base = root or PROJECT_ROOT
    settings = dict(config or load_recommender_config())
    bands = settings["position_weights"]
    normalization = settings.get("score_normalization", "sqrt")

    interim = base / "data" / "interim" / "oliveyoung_catalog"
    articles = {r["source_product_id"]: r for r in _read_jsonl(interim / "product_articles.jsonl")}
    details = {r["source_product_id"]: r for r in _read_jsonl(interim / "product_details.jsonl")}

    categories: dict[str, str] = {}
    for row in _read_jsonl(interim / "ranking_occurrences.jsonl"):
        categories.setdefault(row["source_product_id"], row.get("source_category_name", ""))

    labels = load_labels(
        labels_path
        or base
        / "data"
        / "interim"
        / "ingredient_knowledge"
        / "axis_labels.jsonl"
    )
    if token_settings is None:
        token_settings = load_ingredient_config(
            base / "config" / "ingredient_knowledge.yaml"
        ).get("normalization", {})
    if vocabulary is None:
        vocabulary = default_vocabulary(base, token_settings)

    products: list[Product] = []
    for product_id, article in articles.items():
        detail = details.get(product_id, {})
        parsed = tokenize_ingredients_detailed(
            article.get("ingredients_raw") or "", token_settings, vocabulary
        )
        tokens = list(parsed.tokens)
        totals = dict.fromkeys(AXIS_KEYS, 0.0)
        keys: set[str] = set()
        notable: list[tuple[str, int, tuple[float, ...]]] = []
        labeled = 0
        seen_tokens: set[str] = set()

        for index, token in enumerate(tokens, start=1):
            # Keep meaningful MFDS parentheses in the scoring/filter identity.
            # Annotation parentheses were already removed conservatively by the
            # tokenizer, so falling back to the legacy parenthesis-stripped key
            # here would conflate distinct standard ingredients.
            key = normalize_identity(token)
            keys.add(key)
            label = labels.get(key)
            if label is None:
                continue
            labeled += 1
            weight = position_weight(index, bands)
            vector = tuple(getattr(label.axes, axis) * weight for axis in AXIS_KEYS)
            for axis, value in zip(AXIS_KEYS, vector):
                totals[axis] += value
            # Duplicated ingredient names occur in bundled sets; keep the first
            # (highest-weighted) occurrence so reasons are not repeated.
            if key not in seen_tokens and any(abs(v) >= 0.15 for v in vector):
                seen_tokens.add(key)
                notable.append((token, index, vector))

        divisor = 1.0
        if labeled:
            if normalization == "sqrt":
                divisor = labeled**0.5
            elif normalization == "count":
                divisor = float(labeled)

        products.append(
            Product(
                product_id=product_id,
                name=detail.get("name") or "",
                brand=(detail.get("brand") or "").strip(),
                category=categories.get(product_id, ""),
                price=_canonical_price(detail),
                url=f"https://www.oliveyoung.co.kr/store/goods/getGoodsDetail.do?goodsNo={product_id}",
                axes=tuple(totals[axis] / divisor for axis in AXIS_KEYS),
                ingredient_keys=frozenset(keys),
                labeled_ratio=(labeled / len(tokens)) if tokens else 0.0,
                notable=tuple(notable),
                ingredient_parse_complete=parsed.parse_complete,
                ingredient_parse_warnings=parsed.warnings,
                unresolved_ingredient_fragments=parsed.unresolved_fragments,
            )
        )

    logger.info(
        "catalog built: {} products, {} with any label, {} incomplete parses",
        len(products),
        sum(1 for p in products if p.labeled_ratio > 0),
        sum(1 for p in products if not p.ingredient_parse_complete),
    )
    return products


def category_group(category: str, config: Mapping[str, Any] | None = None) -> str | None:
    """Map a source category onto its routine step, e.g. 크림 -> moisturizer."""

    settings = config or load_recommender_config()
    for group, members in settings["output"]["category_groups"].items():
        if category in members:
            return group
    return None


def price_tiers(
    products: Iterable[Product], config: Mapping[str, Any] | None = None
) -> tuple[int, int] | None:
    """Quantile cut points splitting a candidate set into low/mid/high price."""

    settings = config or load_recommender_config()
    prices = sorted(p.price for p in products if p.price is not None)
    if len(prices) < 3:
        return None
    low_q, high_q = settings["output"]["price_tier_quantiles"]
    return prices[int(len(prices) * low_q)], prices[int(len(prices) * high_q)]
