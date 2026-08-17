"""Fail-closed application of independently sourced label revisions."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from cosmetic.preprocess.ingredient_labels import (
    RESEARCH_LABEL_CONTRACT_VERSION,
    IngredientLabel,
    append_labels,
)


class LabelBatchResult(BaseModel):
    """Deterministic summary of one research-batch application."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    batch_sha256: str
    batch_rows: int
    appended_rows: int
    skipped_existing_rows: int
    revised_existing_keys: int
    new_keys: int


def file_sha256(path: Path) -> str:
    """Return a lowercase SHA-256 digest without loading a large file at once."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_label_rows_strict(path: Path) -> list[IngredientLabel]:
    """Parse every non-empty JSONL row, raising instead of skipping bad data."""

    rows: list[IngredientLabel] = []
    for line_number, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw.strip():
            continue
        try:
            rows.append(IngredientLabel.model_validate_json(raw))
        except ValueError as exc:
            raise ValueError(f"invalid label row {path}:{line_number}: {exc}") from exc
    return rows


def _unique_revisions(
    labels: Iterable[IngredientLabel], *, source: str
) -> dict[str, IngredientLabel]:
    revisions: dict[str, IngredientLabel] = {}
    keys: set[str] = set()
    for label in labels:
        if label.contract_version != RESEARCH_LABEL_CONTRACT_VERSION:
            raise ValueError(f"{source} contains non-v2 label: {label.ingredient_key}")
        if label.revision_id in revisions:
            raise ValueError(f"duplicate revision_id in {source}: {label.revision_id}")
        if label.ingredient_key in keys:
            raise ValueError(
                f"duplicate ingredient_key in one research batch: {label.ingredient_key}"
            )
        revisions[label.revision_id] = label
        keys.add(label.ingredient_key)
    return revisions


def apply_research_batch(
    batch_path: Path,
    labels_path: Path,
    *,
    dry_run: bool = False,
) -> LabelBatchResult:
    """Append a v2 batch once; repeat runs are byte-semantically idempotent.

    A reused revision ID with different content is a hard error.  This protects
    the append-only audit trail from a changed batch silently impersonating an
    already applied revision.
    """

    batch_rows = read_label_rows_strict(batch_path)
    batch_revisions = _unique_revisions(batch_rows, source=str(batch_path))
    existing_rows = read_label_rows_strict(labels_path) if labels_path.exists() else []
    existing_keys = {row.ingredient_key for row in existing_rows}
    existing_revisions: dict[str, IngredientLabel] = {}
    for row in existing_rows:
        if not row.revision_id:
            continue
        if row.revision_id in existing_revisions:
            raise ValueError(
                f"duplicate revision_id in existing label store: {row.revision_id}"
            )
        existing_revisions[row.revision_id] = row

    pending: list[IngredientLabel] = []
    skipped = 0
    for revision_id, label in batch_revisions.items():
        previous = existing_revisions.get(revision_id)
        if previous is None:
            pending.append(label)
            continue
        if previous.model_dump(mode="json") != label.model_dump(mode="json"):
            raise ValueError(f"revision_id content conflict: {revision_id}")
        skipped += 1

    revised = sum(label.ingredient_key in existing_keys for label in pending)
    if pending and not dry_run:
        append_labels(pending, labels_path)

    return LabelBatchResult(
        batch_sha256=file_sha256(batch_path),
        batch_rows=len(batch_rows),
        appended_rows=len(pending),
        skipped_existing_rows=skipped,
        revised_existing_keys=revised,
        new_keys=len(pending) - revised,
    )
