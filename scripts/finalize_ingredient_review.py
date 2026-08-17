"""CLI for validating and freezing the complete G2.5 review."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_review_finalize import (
    build_ingredient_review_freeze,
    write_ingredient_review_freeze,
)


app = typer.Typer(
    add_completion=False,
    help="Validate 225 evidence decisions and write the frozen score view.",
)


@app.command()
def finalize(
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
    """Fail closed until every machine row has a valid research decision."""

    result = build_ingredient_review_freeze(project_root, policy)
    written: dict[str, str] = {}
    if write:
        written = {
            name: str(path.relative_to(project_root))
            for name, path in write_ingredient_review_freeze(
                result, project_root
            ).items()
        }
    summary = result.audit.model_dump(mode="json")
    summary["write_outputs"] = write
    summary["written_paths"] = written
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", nl=False)


if __name__ == "__main__":
    app()
