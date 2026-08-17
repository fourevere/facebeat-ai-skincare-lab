"""Build the offline G2 products.parquet and 32-field manifest."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.products_handoff import (
    build_products_handoff,
    write_products_handoff,
)


app = typer.Typer(
    add_completion=False,
    help="Build the pinned, deterministic products handoff without network access.",
)


def _configure_utf8_stdout() -> None:
    if sys.platform != "win32":
        return
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="strict")


@app.command()
def build(
    project_root: Annotated[
        Path,
        typer.Option(
            "--project-root",
            file_okay=False,
            dir_okay=True,
            resolve_path=True,
        ),
    ] = PROJECT_ROOT,
    config_path: Annotated[
        Path | None,
        typer.Option(
            "--config",
            file_okay=True,
            dir_okay=False,
            resolve_path=True,
        ),
    ] = None,
    write_outputs: Annotated[
        bool,
        typer.Option("--write/--dry-run", help="Write only after all gates pass."),
    ] = False,
) -> None:
    """Validate immutable inputs, build in memory, then optionally replace outputs."""

    _configure_utf8_stdout()
    root = project_root.resolve()
    try:
        result = build_products_handoff(root, config_path=config_path)
        written: dict[str, str] | None = None
        if write_outputs:
            parquet_path, manifest_path = write_products_handoff(
                root, result, config_path=config_path
            )
            written = {
                "parquet": str(parquet_path.relative_to(root)).replace("\\", "/"),
                "manifest": str(manifest_path.relative_to(root)).replace("\\", "/"),
            }
        summary = {
            "write_outputs": write_outputs,
            "written": written,
            "schema_version": result.manifest.schema_version,
            "producer_commit": result.manifest.producer_commit,
            "source_products": result.manifest.source_products,
            "eligible_products": result.manifest.eligible_products,
            "scope_final_groups": result.manifest.scope_final_groups,
            "parquet_rows": result.manifest.parquet_rows,
            "partially_filtered_groups": result.manifest.partially_filtered_groups,
            "category_counts": result.manifest.category_counts,
            "excluded_product_counts_by_reason": (
                result.manifest.excluded_product_counts_by_reason
            ),
            "fully_excluded_group_counts_by_reason": (
                result.manifest.fully_excluded_group_counts_by_reason
            ),
            "diagnostic_counts": result.manifest.diagnostic_counts,
            "parquet_sha256": result.manifest.parquet_sha256,
        }
        typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))
    except Exception as exc:
        typer.echo(
            f"products handoff build failed: {type(exc).__name__}: {exc}", err=True
        )
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
