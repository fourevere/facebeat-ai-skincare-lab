"""Read-only CLI for full Olive Young ingredient coverage auditing."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_coverage_audit import (
    audit_oliveyoung_ingredient_coverage,
)


app = typer.Typer(
    add_completion=False,
    help="Audit all saved Olive Young product details and official ingredients offline.",
)


def _configure_utf8_stdout() -> None:
    """Keep Korean JSON intact on Windows consoles using a legacy code page."""

    if sys.platform != "win32":
        return
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if not callable(reconfigure):
        return
    try:
        reconfigure(encoding="utf-8", errors="strict")
    except (OSError, ValueError):
        # Click's in-memory test stream and a detached/closed stdout may not be
        # reconfigurable.  JSON serialization remains Unicode-safe in that case.
        return


@app.command()
def audit(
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
    fail_on_incomplete: Annotated[
        bool,
        typer.Option(
            "--fail-on-incomplete/--allow-incomplete",
            help="Exit 1 unless every target is complete and the integrity audit passes.",
        ),
    ] = False,
) -> None:
    """Print a privacy-safe JSON report; never access the network or write data."""

    _configure_utf8_stdout()
    report = audit_oliveyoung_ingredient_coverage(project_root=project_root)
    typer.echo(
        json.dumps(
            report.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
    if (fail_on_incomplete and not report.ready_for_next_stage) or not report.integrity_passed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
