"""Offline CLI for deterministic ingredient-tokenization auditing."""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Annotated

import typer

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_token_audit import audit_ingredient_tokenization

app = typer.Typer(add_completion=False, help="Audit ingredient parsing and hard-filter integrity.")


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


@app.command()
def audit(
    project_root: Annotated[
        Path,
        typer.Option("--project-root", file_okay=False, dir_okay=True, resolve_path=True),
    ] = PROJECT_ROOT,
    output_json: Annotated[
        Path | None,
        typer.Option("--output-json", help="Optional deterministic JSON report path."),
    ] = None,
    issues_csv: Annotated[
        Path | None,
        typer.Option("--issues-csv", help="Optional CSV review queue for incomplete products."),
    ] = None,
    fail_on_incomplete: Annotated[
        bool,
        typer.Option("--fail-on-incomplete/--allow-incomplete"),
    ] = False,
) -> None:
    """Read saved inputs only; optional outputs are derived, atomic reports."""

    report = audit_ingredient_tokenization(project_root)
    full_payload = json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
    console = report.model_dump(mode="json", exclude={"issues"})
    console["issue_count"] = len(report.issues)
    console["hard_filter_integrity_passed"] = report.hard_filter_integrity_passed
    payload = json.dumps(console, ensure_ascii=False, indent=2) + "\n"
    if output_json is not None:
        target = output_json if output_json.is_absolute() else project_root / output_json
        _atomic_write_text(target, full_payload)
    if issues_csv is not None:
        target = issues_csv if issues_csv.is_absolute() else project_root / issues_csv
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(
            [
                "product_id",
                "category",
                "detected_format",
                "raw_missing",
                "token_count",
                "labeled_ratio",
                "warnings_json",
                "unresolved_fragments_json",
            ]
        )
        for issue in report.issues:
            writer.writerow(
                [
                    issue.product_id,
                    issue.category,
                    issue.detected_format,
                    str(issue.raw_missing).lower(),
                    issue.token_count,
                    issue.labeled_ratio,
                    json.dumps(issue.warnings, ensure_ascii=False),
                    json.dumps(issue.unresolved_fragments, ensure_ascii=False),
                ]
            )
        _atomic_write_text(target, buffer.getvalue())
    typer.echo(payload, nl=False)

    integrity_failed = (
        report.nonempty_zero_token_products > 0
        or not report.hard_filter_integrity_passed
    )
    if integrity_failed or (fail_on_incomplete and report.parse_incomplete_products > 0):
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
