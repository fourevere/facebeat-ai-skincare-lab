"""Offline CLI for the deterministic Olive Young catalog CSV export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.catalog_export import export_oliveyoung_catalog


app = typer.Typer(
    add_completion=False,
    help="Export saved Olive Young catalog data to UTF-8-SIG CSV without network access.",
)


@app.command()
def export(
    limit: Annotated[
        int,
        typer.Option("--limit", min=1, help="First checkpoint products to export."),
    ] = 50,
    project_root: Annotated[
        Path,
        typer.Option(
            "--project-root",
            file_okay=False,
            dir_okay=True,
            resolve_path=True,
            help="Repository root containing config/ and data/.",
        ),
    ] = PROJECT_ROOT,
    products_output: Annotated[
        Path | None,
        typer.Option(
            "--products-output",
            dir_okay=False,
            help="Optional CSV path below project_root/outputs.",
        ),
    ] = None,
    categories_output: Annotated[
        Path | None,
        typer.Option(
            "--categories-output",
            dir_okay=False,
            help="Optional category-summary CSV path below project_root/outputs.",
        ),
    ] = None,
) -> None:
    """Write product and 4-category-plus-total CSVs from saved local files only."""

    try:
        summary = export_oliveyoung_catalog(
            project_root=project_root,
            limit=limit,
            products_output=products_output,
            categories_output=categories_output,
        )
    except Exception as exc:
        typer.echo(f"export failed: {type(exc).__name__}: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        json.dumps(summary.model_dump(mode="json"), ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    app()
