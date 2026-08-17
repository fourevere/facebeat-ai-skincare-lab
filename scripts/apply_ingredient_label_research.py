"""Apply a source-checked ingredient-label research batch exactly once."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_label_research import apply_research_batch
from cosmetic.preprocess.ingredient_labels import default_label_path

app = typer.Typer(add_completion=False)


@app.command()
def apply(
    batch: Annotated[
        Path,
        typer.Option("--batch", exists=True, file_okay=True, dir_okay=False),
    ],
    labels: Annotated[
        Path | None,
        typer.Option("--labels", file_okay=True, dir_okay=False),
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run/--write")] = True,
) -> None:
    """Validate and optionally append a fixed JSONL research batch."""

    batch_path = batch if batch.is_absolute() else PROJECT_ROOT / batch
    labels_path = labels or default_label_path(PROJECT_ROOT)
    if not labels_path.is_absolute():
        labels_path = PROJECT_ROOT / labels_path
    result = apply_research_batch(batch_path, labels_path, dry_run=dry_run)
    typer.echo(result.model_dump_json(indent=2))


if __name__ == "__main__":
    app()
