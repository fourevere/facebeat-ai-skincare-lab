"""CLI for the post-Parquet G2.5 machine audit and human review template."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Annotated, Any

import typer

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_parquet_catalog import ImpactCounts
from cosmetic.preprocess.ingredient_review_queue import (
    IngredientReviewBuild,
    IngredientReviewRow,
    build_ingredient_review_queue,
)


app = typer.Typer(
    add_completion=False,
    help="Build the G2.5 ingredient identity and evidence-review queue.",
)


DISPOSITION_FIELDS = (
    "ingredient_key",
    "review_phase",
    "machine_row_sha256",
    "disposition",
    "canonical_key",
    "role",
    "oiliness",
    "redness",
    "acne",
    "sensitivity",
    "pore",
    "pigment",
    "aging",
    "evidence_level",
    "evidence_urls",
    "evidence_summary",
    "reviewer",
    "reviewed_at",
    "revision_id",
    "note",
)


def _target(root: Path, relative: str) -> Path:
    if Path(relative).is_absolute():
        raise ValueError(f"output path must be project-relative: {relative}")
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"output path leaves project root: {relative}") from exc
    return path


def _atomic_write_text(path: Path, payload: str) -> None:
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


def _csv_payload(fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _impact_fields(prefix: str, impact: ImpactCounts) -> dict[str, int]:
    return {
        f"{prefix}_{name}": value
        for name, value in impact.model_dump().items()
    }


def _queue_rows(rows: tuple[IngredientReviewRow, ...]) -> tuple[tuple[str, ...], list[dict[str, Any]]]:
    impact_names = tuple(ImpactCounts.model_fields)
    fieldnames = (
        "queue_rank",
        "review_phase",
        "ingredient_key",
        "present_in_parquet",
        "observed_keys",
        "identity_statuses",
        "product_count",
        "occurrence_count",
        "top5_product_count",
        "top10_product_count",
        "top20_product_count",
        "position_weighted_exposure",
        "mean_position",
        "current_role",
        "current_evidence_source",
        "current_review_status",
        "oiliness",
        "redness",
        "acne",
        "sensitivity",
        "pore",
        "pigment",
        "aging",
        "guard_groups",
        "recommendation_reason_count",
        "positive_reason_count",
        "negative_reason_count",
        *(f"score_zero_{name}" for name in impact_names),
        *(f"label_remove_{name}" for name in impact_names),
    )
    payloads: list[dict[str, Any]] = []
    for row in rows:
        payload = row.model_dump(exclude={"current_axes", "score_zero_impact", "label_remove_impact"})
        payload["observed_keys"] = json.dumps(row.observed_keys, ensure_ascii=False)
        payload["identity_statuses"] = json.dumps(
            row.identity_statuses, ensure_ascii=False
        )
        payload["guard_groups"] = json.dumps(row.guard_groups, ensure_ascii=False)
        for axis in ("oiliness", "redness", "acne", "sensitivity", "pore", "pigment", "aging"):
            payload[axis] = getattr(row.current_axes, axis) if row.current_axes else ""
        payload.update(_impact_fields("score_zero", row.score_zero_impact))
        payload.update(_impact_fields("label_remove", row.label_remove_impact))
        payloads.append(payload)
    return fieldnames, payloads


def _identity_rows(build: IngredientReviewBuild) -> list[dict[str, Any]]:
    source_sha = build.audit.input_sha256["mfds_dictionary"]
    return [
        {
            "observed_key": row.observed_key,
            "canonical_key": row.canonical_key or "",
            "status": row.status,
            "source": row.source,
            "present_in_parquet": row.present_in_parquet,
            "candidates": json.dumps(row.candidates, ensure_ascii=False),
            "source_sha256": source_sha,
            "note": "",
        }
        for row in build.identities
    ]


def _disposition_rows(rows: tuple[IngredientReviewRow, ...]) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for row in rows:
        axes = row.current_axes
        payloads.append(
            {
                "ingredient_key": row.ingredient_key,
                "review_phase": row.review_phase,
                "machine_row_sha256": _machine_row_sha256(row),
                "disposition": "",
                "canonical_key": row.ingredient_key,
                "role": row.current_role or "",
                "oiliness": axes.oiliness if axes else "",
                "redness": axes.redness if axes else "",
                "acne": axes.acne if axes else "",
                "sensitivity": axes.sensitivity if axes else "",
                "pore": axes.pore if axes else "",
                "pigment": axes.pigment if axes else "",
                "aging": axes.aging if axes else "",
                "evidence_level": "",
                "evidence_urls": "[]",
                "evidence_summary": "",
                "reviewer": "",
                "reviewed_at": "",
                "revision_id": "",
                "note": "",
            }
        )
    return payloads


def _machine_row_sha256(row: IngredientReviewRow) -> str:
    """Bind one human decision row to the exact machine-generated facts."""

    payload = json.dumps(
        row.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_existing_dispositions(
    path: Path, expected_rows: tuple[IngredientReviewRow, ...]
) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != DISPOSITION_FIELDS:
            raise ValueError("existing disposition CSV schema does not match G2.5")
        actual = [
            (
                row["ingredient_key"],
                row["review_phase"],
                row["machine_row_sha256"],
            )
            for row in reader
        ]
    expected = [
        (
            row.ingredient_key,
            row.review_phase,
            _machine_row_sha256(row),
        )
        for row in expected_rows
    ]
    if actual != expected:
        raise ValueError("existing disposition CSV does not match the current queue")


def write_review_outputs(build: IngredientReviewBuild, root: Path) -> dict[str, Path]:
    """Write derived files and create, but never overwrite, human decisions."""

    if build.audit.producer_dirty:
        raise ValueError("G2.5 authority outputs require a clean producer commit")
    outputs = build.policy.outputs
    paths = {
        name: _target(root, value)
        for name, value in outputs.model_dump().items()
    }
    if len(set(paths.values())) != len(paths):
        raise ValueError("G2.5 output paths must be distinct")
    processed = (root / "data" / "processed").resolve()
    external = (root / "data" / "external").resolve()
    for name in ("audit_json", "queue_csv", "identity_csv", "machine_manifest"):
        try:
            paths[name].relative_to(processed)
        except ValueError as exc:
            raise ValueError(f"{name} must stay under data/processed") from exc
    try:
        paths["disposition_csv"].relative_to(external)
    except ValueError as exc:
        raise ValueError("disposition_csv must stay under data/external") from exc
    input_paths = {
        _target(root, value) for value in build.policy.inputs.model_dump().values()
    }
    if set(paths.values()) & input_paths:
        raise ValueError("G2.5 output path must not overwrite an input")
    audit_json = json.dumps(
        build.audit.model_dump(mode="json"), ensure_ascii=False, indent=2
    ) + "\n"
    queue_fields, queue_rows = _queue_rows(build.audit.rows)
    identity_fields = (
        "observed_key",
        "canonical_key",
        "status",
        "source",
        "present_in_parquet",
        "candidates",
        "source_sha256",
        "note",
    )
    blank_disposition_payload = _csv_payload(
        DISPOSITION_FIELDS, _disposition_rows(build.audit.rows)
    )

    disposition_path = paths["disposition_csv"]
    if disposition_path.exists():
        # Check the human-owned file before replacing any derived output.
        _validate_existing_dispositions(disposition_path, build.audit.rows)

    _atomic_write_text(paths["audit_json"], audit_json)
    _atomic_write_text(
        paths["queue_csv"], _csv_payload(queue_fields, queue_rows)
    )
    _atomic_write_text(
        paths["identity_csv"], _csv_payload(identity_fields, _identity_rows(build))
    )

    if not disposition_path.exists():
        _atomic_write_text(disposition_path, blank_disposition_payload)
    machine_manifest = {
        "contract_version": "ingredient-g25-machine-manifest-v1",
        "stage": "G2.5",
        "status": "IN_PROGRESS",
        "source_created_at": build.audit.source_created_at,
        "producer_commit": build.audit.producer_commit,
        "producer_dirty": build.audit.producer_dirty,
        "input_sha256": build.audit.input_sha256,
        "output_sha256": {
            "audit_json": _file_sha256(paths["audit_json"]),
            "queue_csv": _file_sha256(paths["queue_csv"]),
            "identity_csv": _file_sha256(paths["identity_csv"]),
        },
        # The disposition CSV belongs to the human reviewer.  Record the
        # deterministic blank template instead of hashing later human edits.
        "blank_disposition_template_sha256": hashlib.sha256(
            blank_disposition_payload.encode("utf-8")
        ).hexdigest(),
        "observed_summary": build.audit.model_dump(
            mode="json", exclude={"rows", "input_sha256"}
        ),
        "human_decisions_complete": False,
        "freeze_complete": False,
        "reproduction_command": (
            ".venv/Scripts/python.exe -B -X utf8 "
            "scripts/build_ingredient_review_queue.py --project-root . --write"
        ),
    }
    _atomic_write_text(
        paths["machine_manifest"],
        json.dumps(machine_manifest, ensure_ascii=False, indent=2) + "\n",
    )
    return paths


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@app.command()
def build(
    project_root: Annotated[
        Path,
        typer.Option("--project-root", file_okay=False, dir_okay=True, resolve_path=True),
    ] = PROJECT_ROOT,
    policy: Annotated[
        Path | None,
        typer.Option("--policy", file_okay=True, dir_okay=False, resolve_path=True),
    ] = None,
    write: Annotated[bool, typer.Option("--write/--dry-run")] = False,
) -> None:
    """Build the queue; ``--write`` persists reports and the blank decision form."""

    result = build_ingredient_review_queue(project_root, policy)
    written: dict[str, str] = {}
    if write:
        written = {
            name: str(path.relative_to(project_root))
            for name, path in write_review_outputs(result, project_root).items()
        }
    summary = result.audit.model_dump(mode="json", exclude={"rows"})
    summary["write_outputs"] = write
    summary["written_paths"] = written
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", nl=False)


if __name__ == "__main__":
    app()
