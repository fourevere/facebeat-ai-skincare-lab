"""Validate physical Jetson G8 result files and optionally write a manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from cosmetic.common.io import atomic_write_json
from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.runtime.g8_acceptance import (
    audit_g8_results,
    build_g8_return_bundle,
    load_g8_acceptance_policy,
)

app = typer.Typer(add_completion=False, help="Validate G8 Jetson measurements.")


def _inside(root: Path, path: Path, label: str) -> Path:
    target = (path if path.is_absolute() else root / path).resolve()
    try:
        target.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} must stay inside the project root") from exc
    return target


@app.command()
def validate(
    project_root: Annotated[
        Path,
        typer.Option("--project-root", file_okay=False, dir_okay=True, resolve_path=True),
    ] = PROJECT_ROOT,
    result_dir: Annotated[
        Path | None,
        typer.Option("--result-dir", file_okay=False, dir_okay=True, resolve_path=False),
    ] = None,
    policy: Annotated[
        Path | None,
        typer.Option("--policy", file_okay=True, dir_okay=False, resolve_path=False),
    ] = None,
    write: Annotated[bool, typer.Option("--write/--dry-run")] = False,
) -> None:
    root = project_root.resolve()
    policy_path = _inside(
        root,
        policy or root / "config" / "g8_acceptance.yaml",
        "G8 policy",
    )
    directory = _inside(root, result_dir or root / "outputs" / "g8", "G8 result directory")
    result = audit_g8_results(root, directory, policy_path)
    if write:
        settings = load_g8_acceptance_policy(policy_path)
        output = _inside(
            root,
            directory / settings.files.validation_manifest,
            "G8 validation manifest",
        )
        if output.parent != directory or output.suffix.lower() != ".json":
            raise ValueError("G8 validation manifest must be a JSON file in result-dir")
        atomic_write_json(output, result)
        if result["acceptance"] == "PASS":
            result["return_bundle"] = build_g8_return_bundle(directory, settings)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2) + "\n", nl=False)
    if result["acceptance"] != "PASS":
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
