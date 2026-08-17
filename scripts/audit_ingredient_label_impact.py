"""Compare two immutable ingredient-label snapshots against the same catalog."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import Annotated, Any

import typer

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_labels import AXIS_KEYS, load_labels
from cosmetic.recommender.catalog import build_catalog
from cosmetic.recommender.fixtures import build_matrix, optional_axis_cases
from cosmetic.recommender.rules import recommend
from cosmetic.recommender.schema import SkinProfile, UserPreferences

app = typer.Typer(add_completion=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _snapshot(root: Path, labels_path: Path) -> dict[str, Any]:
    labels = load_labels(labels_path)
    products = build_catalog(root, labels_path=labels_path)
    complete = [product for product in products if product.ingredient_parse_complete]
    cases = [*build_matrix(), *optional_axis_cases()]
    outputs: dict[str, list[str]] = {}
    for case in cases:
        result = recommend(
            SkinProfile(**case["input"]), UserPreferences(), products
        )
        outputs[case["case_id"]] = [item.product_id for item in result.items]

    nonzero_domain = sum(
        label.evidence_source == "domain_prior"
        and any(abs(getattr(label.axes, axis)) > 0 for axis in AXIS_KEYS)
        for label in labels.values()
    )
    return {
        "labels_sha256": _sha256(labels_path),
        "effective_labels": len(labels),
        "evidence_sources": dict(
            sorted(Counter(label.evidence_source for label in labels.values()).items())
        ),
        "evidence_levels": dict(
            sorted(Counter(label.evidence_level for label in labels.values()).items())
        ),
        "review_statuses": dict(
            sorted(Counter(label.review_status for label in labels.values()).items())
        ),
        "nonzero_domain_prior": nonzero_domain,
        "catalog_products": len(products),
        "complete_products": len(complete),
        "complete_product_mean_labeled_ratio": round(
            fmean(product.labeled_ratio for product in complete), 6
        ),
        "complete_products_below_0_6": sum(
            product.labeled_ratio < 0.6 for product in complete
        ),
        "recommendation_cases": len(outputs),
        "recommendation_items": sum(len(ids) for ids in outputs.values()),
        "outputs": outputs,
    }


def _atomic_write(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _materialize_prefix_snapshot(
    source: Path, *, rows: int, expected_sha256: str
) -> Path:
    """Recreate an earlier append-only label snapshot and verify its identity."""

    # Preserve CRLF/LF bytes exactly; the historical snapshot hash is a byte
    # contract and text-mode newline translation would produce a different file.
    lines = source.read_bytes().splitlines(keepends=True)
    if rows <= 0 or len(lines) < rows:
        raise ValueError(
            f"cannot extract {rows} rows from {source} containing {len(lines)} rows"
        )
    descriptor, temporary = tempfile.mkstemp(prefix="axis-label-prefix-", suffix=".jsonl")
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(b"".join(lines[:rows]))
    snapshot = Path(temporary)
    actual = _sha256(snapshot)
    if actual.lower() != expected_sha256.lower():
        snapshot.unlink(missing_ok=True)
        raise ValueError(
            f"prefix snapshot SHA mismatch: expected {expected_sha256}, got {actual}"
        )
    return snapshot


@app.command()
def audit(
    before_labels: Annotated[
        Path | None, typer.Option("--before-labels", exists=True, dir_okay=False)
    ] = None,
    before_prefix_rows: Annotated[
        int | None, typer.Option("--before-prefix-rows", min=1)
    ] = None,
    before_sha256: Annotated[
        str | None, typer.Option("--before-sha256")
    ] = None,
    after_labels: Annotated[
        Path, typer.Option("--after-labels", exists=True, dir_okay=False)
    ] = PROJECT_ROOT
    / "data"
    / "interim"
    / "ingredient_knowledge"
    / "axis_labels.jsonl",
    project_root: Annotated[
        Path, typer.Option("--project-root", file_okay=False, resolve_path=True)
    ] = PROJECT_ROOT,
    output_json: Annotated[
        Path | None, typer.Option("--output-json", dir_okay=False)
    ] = None,
) -> None:
    """Print catalog coverage and 34-case ranking drift between snapshots."""

    if before_labels is not None and (
        before_prefix_rows is not None or before_sha256 is not None
    ):
        raise typer.BadParameter(
            "use either --before-labels or the prefix row/SHA pair, not both"
        )
    temporary_before: Path | None = None
    if before_labels is None:
        if before_prefix_rows is None or before_sha256 is None:
            raise typer.BadParameter(
                "provide --before-labels or both --before-prefix-rows and --before-sha256"
            )
        temporary_before = _materialize_prefix_snapshot(
            after_labels.resolve(),
            rows=before_prefix_rows,
            expected_sha256=before_sha256,
        )
        before_path = temporary_before
    else:
        before_path = before_labels.resolve()
    try:
        before = _snapshot(project_root, before_path)
    finally:
        if temporary_before is not None:
            temporary_before.unlink(missing_ok=True)
    after = _snapshot(project_root, after_labels.resolve())
    before_outputs = before.pop("outputs")
    after_outputs = after.pop("outputs")
    case_ids = sorted(set(before_outputs) | set(after_outputs))
    changed_cases = [
        case_id
        for case_id in case_ids
        if before_outputs.get(case_id) != after_outputs.get(case_id)
    ]
    slot_changes = sum(
        left != right
        for case_id in case_ids
        for left, right in zip(
            before_outputs.get(case_id, []), after_outputs.get(case_id, [])
        )
    )
    report = {
        "contract_version": "ingredient-label-impact-v1",
        "before": before,
        "after": after,
        "comparison": {
            "changed_case_count": len(changed_cases),
            "changed_case_ids": changed_cases,
            "changed_output_slots": slot_changes,
        },
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if output_json is not None:
        target = output_json if output_json.is_absolute() else project_root / output_json
        _atomic_write(target, payload)
    typer.echo(payload, nl=False)


if __name__ == "__main__":
    app()
