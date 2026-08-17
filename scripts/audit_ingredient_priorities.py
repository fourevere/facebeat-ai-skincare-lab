"""Offline CLI for recommendation-relevant ingredient review priority."""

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
from cosmetic.preprocess.ingredient_priority_audit import (
    IngredientPriorityRow,
    audit_ingredient_priorities,
)

app = typer.Typer(add_completion=False, help="Build an ingredient evidence-review queue.")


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
        Path | None, typer.Option("--output-json", help="Full deterministic JSON report.")
    ] = None,
    queue_csv: Annotated[
        Path | None, typer.Option("--queue-csv", help="D0/D1/D2/U0 review queue.")
    ] = None,
) -> None:
    """Read current artifacts only and optionally write derived reports."""

    report = audit_ingredient_priorities(project_root)
    if output_json is not None:
        target = output_json if output_json.is_absolute() else project_root / output_json
        _atomic_write_text(
            target,
            json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2)
            + "\n",
        )
    if queue_csv is not None:
        target = queue_csv if queue_csv.is_absolute() else project_root / queue_csv
        buffer = io.StringIO(newline="")
        fieldnames = list(IngredientPriorityRow.model_fields)
        writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in report.rows:
            if row.review_phase == "none":
                continue
            payload = row.model_dump(mode="json")
            payload["guard_groups"] = json.dumps(
                payload["guard_groups"], ensure_ascii=False
            )
            writer.writerow(payload)
        _atomic_write_text(target, buffer.getvalue())

    summary = report.model_dump(mode="json", exclude={"rows"})
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", nl=False)


if __name__ == "__main__":
    app()
