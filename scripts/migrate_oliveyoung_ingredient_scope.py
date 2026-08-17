"""Offline, atomic migration for Olive Young ingredient-scope exclusions."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.crawlers.oliveyoung.catalog import OliveYoungCatalogCrawler


app = typer.Typer(
    add_completion=False,
    help="Derive typed ingredient-scope exclusions from immutable saved raws only.",
)


def _configure_utf8_stdout() -> None:
    if sys.platform != "win32":
        return
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(encoding="utf-8", errors="strict")
        except (OSError, ValueError):
            return


@app.command()
def migrate(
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
    """Update only checkpoint.ingredient_scope; transport is disabled."""

    _configure_utf8_stdout()
    config_path = project_root / "config/oliveyoung.yaml"
    raw_root = project_root / "data/raw"
    try:
        with OliveYoungCatalogCrawler(
            product_batch_limit=1,
            review_limit=0,
            download_images=False,
            allow_network=False,
            allow_browser_fallback=False,
            config_path=config_path,
            project_root=project_root,
            raw_root=raw_root,
        ) as crawler:
            summary = crawler.migrate_ingredient_scope_offline()
    except Exception as exc:
        typer.echo(f"migration failed: {type(exc).__name__}: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        json.dumps(
            {
                "scope_migration_complete": True,
                **summary.model_dump(mode="json"),
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    app()
