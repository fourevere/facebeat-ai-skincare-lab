"""CLI for the deterministic G3 SQLite serving bundle."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Annotated

import typer

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.sqlite_catalog import (
    build_sqlite_catalog,
    build_sqlite_catalog_atomically,
    runtime_manifest,
)


app = typer.Typer(
    add_completion=False,
    help="Compile frozen G2/G2.5 artifacts into a read-only SQLite catalog.",
)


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
    """Build to a temporary file for dry-run, or atomically publish on write."""

    if write:
        result, manifest_path = build_sqlite_catalog_atomically(project_root, policy)
        manifest = runtime_manifest(result)
        manifest["written_paths"] = {
            "database": str(result.database_path.relative_to(project_root)),
            "runtime_manifest": str(manifest_path.relative_to(project_root)),
        }
    else:
        report_dir = project_root / "outputs" / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".catalog-dry-run.", suffix=".sqlite", dir=report_dir
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        temporary.unlink()
        try:
            result = build_sqlite_catalog(project_root, policy, output_path=temporary)
            manifest = runtime_manifest(result)
            manifest["written_paths"] = {}
        finally:
            temporary.unlink(missing_ok=True)
    manifest["write_outputs"] = write
    typer.echo(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", nl=False)


if __name__ == "__main__":
    app()
