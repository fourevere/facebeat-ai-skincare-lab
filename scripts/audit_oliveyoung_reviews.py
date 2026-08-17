"""Read-only CLI wrapper for the Olive Young review quality audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.crawlers.oliveyoung.review_quality import audit_oliveyoung_reviews


app = typer.Typer(
    add_completion=False,
    help="Audit one saved Olive Young review batch without network or data writes.",
)


@app.command()
def audit(
    product_limit: Annotated[
        int,
        typer.Option("--limit", min=1, help="First checkpoint products to audit."),
    ] = 20,
    reviews_per_product: Annotated[
        int,
        typer.Option(
            "--reviews-per-product",
            min=0,
            help="Expected maximum recent reviews per selected product.",
        ),
    ] = 20,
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
) -> None:
    """Print a privacy-safe JSON report and exit 1 when hard checks fail."""

    report = audit_oliveyoung_reviews(
        product_limit=product_limit,
        review_limit=reviews_per_product,
        project_root=project_root,
    )
    typer.echo(
        json.dumps(
            report.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
    if not report.passed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
