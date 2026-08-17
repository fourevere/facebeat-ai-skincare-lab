"""Six-axis ingredient labels and their append-only store.

Labels are produced offline by an LLM reading the evidence text collected in
``ingredient_knowledge.jsonl``, then frozen into a static table.  The Jetson
runtime only ever reads this table; it never calls an LLM to score ingredients.

The store is append-only and resumable: re-running a labelling pass skips keys
that already carry a label, so a long pass can be interrupted safely.  A later
revision of the same key is appended as a new row and the last row wins, which
keeps the audit trail intact (see ``docs/09_raw_contract.md``).

Design rationale: ``docs/04_recommendation_design.md`` section 3.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cosmetic.common.paths import PROJECT_ROOT

LABEL_CONTRACT_VERSION = "ingredient-label-v1"
RESEARCH_LABEL_CONTRACT_VERSION = "ingredient-label-v2"

AXIS_KEYS: tuple[str, ...] = (
    "oiliness",
    "redness",
    "acne",
    "sensitivity",
    "pore",
    "pigment",
    "aging",
)

IngredientRole = Literal[
    "active",
    "base",
    "preservative",
    "thickener",
    "fragrance",
    "colorant",
    "unknown",
]

EvidenceSource = Literal[
    "aihub_text",
    "domain_prior",
    "mixed",
    "external_primary",
]

EvidenceLevel = Literal[
    "none",
    "mechanistic",
    "clinical_formulation",
    "clinical_ingredient",
    "regulatory",
]

ReviewStatus = Literal["draft", "source_checked", "approved"]


class AxisScores(BaseModel):
    """Signed suitability per skin axis.

    ``oiliness`` is bidirectional: ``-1`` suits dry skin, ``+1`` suits oily skin.
    Every other axis is ``-1`` aggravates, ``+1`` relieves.

    ``aging`` covers wrinkle/elasticity benefit.  It is driven by an age prior
    rather than by a measured skin axis, so the rule engine weights it from
    estimated age instead of from ``skin_profile``.  Defaulting to ``0.0`` keeps
    rows written before this axis existed loadable without migration.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    oiliness: float = Field(ge=-1.0, le=1.0, default=0.0)
    redness: float = Field(ge=-1.0, le=1.0, default=0.0)
    acne: float = Field(ge=-1.0, le=1.0, default=0.0)
    sensitivity: float = Field(ge=-1.0, le=1.0, default=0.0)
    pore: float = Field(ge=-1.0, le=1.0, default=0.0)
    pigment: float = Field(ge=-1.0, le=1.0, default=0.0)
    aging: float = Field(ge=-1.0, le=1.0, default=0.0)


class IngredientLabel(BaseModel):
    """One labelled ingredient row."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_version: Literal[
        "ingredient-label-v1", "ingredient-label-v2"
    ] = LABEL_CONTRACT_VERSION
    ingredient_key: str = Field(min_length=1)
    korean_name: str = Field(min_length=1)
    role: IngredientRole
    axes: AxisScores
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_source: EvidenceSource
    evidence_quote: str = ""
    evidence_level: EvidenceLevel = "none"
    evidence_urls: tuple[str, ...] = ()
    evidence_summary: str = ""
    review_status: ReviewStatus = "draft"
    revision_id: str = ""
    note: str = ""
    labeler: str = ""
    labeled_at: str = ""

    def model_post_init(self, _context: Any) -> None:  # noqa: D102
        object.__setattr__(
            self,
            "labeled_at",
            self.labeled_at or datetime.now(timezone.utc).isoformat(),
        )

    @field_validator("evidence_urls")
    @classmethod
    def validate_evidence_urls(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Keep externally researched evidence auditable and transportable."""

        if len(value) != len(set(value)):
            raise ValueError("evidence_urls must not contain duplicates")
        if any(not url.startswith("https://") for url in value):
            raise ValueError("evidence_urls must use https")
        return value

    @model_validator(mode="after")
    def validate_research_provenance(self) -> "IngredientLabel":
        """Require reproducible evidence for literature-backed v2 revisions.

        Version-1 rows remain loadable unchanged.  A v2 row deliberately cannot
        masquerade as independently verified when it only carries an undocumented
        domain prior.
        """

        if self.contract_version == RESEARCH_LABEL_CONTRACT_VERSION:
            if not self.revision_id.strip():
                raise ValueError("v2 labels require revision_id")
            if self.evidence_source == "external_primary":
                if self.evidence_level == "none":
                    raise ValueError("external_primary requires evidence_level")
                if not self.evidence_urls:
                    raise ValueError("external_primary requires evidence_urls")
                if not self.evidence_summary.strip():
                    raise ValueError("external_primary requires evidence_summary")
                if self.review_status == "draft":
                    raise ValueError(
                        "external_primary must be source_checked or approved"
                    )
        return self


def default_label_path(root: Path | None = None) -> Path:
    """Canonical location of the append-only label store."""

    base = root or PROJECT_ROOT
    return base / "data" / "interim" / "ingredient_knowledge" / "axis_labels.jsonl"


def load_labels(
    path: Path | None = None, *, strict: bool = True
) -> dict[str, IngredientLabel]:
    """Read the store, keeping the last revision of each ingredient key.

    Runtime scoring is fail-closed by default: silently dropping a malformed
    row would remove an ingredient contribution and change rankings.  The
    non-strict mode is reserved for diagnostics that explicitly need to inspect
    the remaining valid rows of a damaged store.
    """

    target = path or default_label_path()
    if not target.exists():
        return {}
    labels: dict[str, IngredientLabel] = {}
    for line_number, line in enumerate(
        target.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = line.strip()
        if not line:
            continue
        try:
            label = IngredientLabel.model_validate_json(line)
        except ValueError as exc:
            if strict:
                raise ValueError(
                    f"invalid label row {target}:{line_number}: {exc}"
                ) from exc
            logger.warning("skipping malformed label row {}:{}", target, line_number)
            continue
        labels[label.ingredient_key] = label
    return labels


def append_labels(
    labels: Iterable[IngredientLabel], path: Path | None = None
) -> int:
    """Append labels to the store and return how many rows were written."""

    target = path or default_label_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with target.open("a", encoding="utf-8") as handle:
        for label in labels:
            handle.write(label.model_dump_json() + "\n")
            written += 1
    logger.info("appended {} ingredient labels -> {}", written, target)
    return written


def load_knowledge(root: Path | None = None) -> list[dict[str, Any]]:
    """Read the merged knowledge base produced by ``ingredient_knowledge.build``."""

    base = root or PROJECT_ROOT
    path = base / "data" / "interim" / "ingredient_knowledge" / "knowledge_base.jsonl"
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def load_gap_tokens(root: Path | None = None) -> list[dict[str, Any]]:
    """Read catalog tokens that have no knowledge-base entry (no efficacy text)."""

    base = root or PROJECT_ROOT
    path = base / "data" / "interim" / "ingredient_knowledge" / "catalog_frequency.jsonl"
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def pending_batch(
    limit: int = 50,
    *,
    root: Path | None = None,
    path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return the most frequent still-unlabelled ingredients.

    Knowledge-base entries and gap tokens are merged and ranked by how many
    catalog products contain them, so labelling effort tracks real usage.
    """

    done = set(load_labels(path))
    merged: list[dict[str, Any]] = []
    for row in load_knowledge(root):
        if row["catalog_product_count"] > 0:
            merged.append(
                {
                    "ingredient_key": row["ingredient_key"],
                    "korean_name": row["korean_name"],
                    "count": row["catalog_product_count"],
                    "efficacy_raw": row["efficacy_raw"],
                    "product_props_raw": row["product_props_raw"],
                    "has_efficacy": row["has_efficacy_text"],
                }
            )
    for row in load_gap_tokens(root):
        merged.append(
            {
                "ingredient_key": row["token"],
                "korean_name": row["token"],
                "count": row["product_count"],
                "efficacy_raw": "",
                "product_props_raw": "",
                "has_efficacy": False,
            }
        )
    merged.sort(key=lambda r: (-r["count"], r["ingredient_key"]))
    return [row for row in merged if row["ingredient_key"] not in done][:limit]


def coverage_summary(root: Path | None = None, path: Path | None = None) -> dict[str, Any]:
    """Report how much catalog ingredient occurrence is covered by labels."""

    done = set(load_labels(path))
    total = 0
    covered = 0
    for row in load_knowledge(root):
        count = row["catalog_product_count"]
        if count:
            total += count
            if row["ingredient_key"] in done:
                covered += count
    for row in load_gap_tokens(root):
        total += row["product_count"]
        if row["token"] in done:
            covered += row["product_count"]
    return {
        "labeled_ingredients": len(done),
        "catalog_occurrences_total": total,
        "catalog_occurrences_covered": covered,
        "occurrence_coverage_pct": round(covered / total * 100, 2) if total else 0.0,
    }
