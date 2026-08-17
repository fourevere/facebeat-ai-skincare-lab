"""Validate and optionally publish the G6 explanation manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
import yaml

from cosmetic.common.io import atomic_write_json
from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.rag.audit import audit_g6_explanation
from cosmetic.recommender.input_audit import resolve_project_path

app = typer.Typer(add_completion=False, help="Audit grounded G6 Ollama explanations.")


@app.command()
def validate(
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
    result = audit_g6_explanation(project_root, policy)
    if write:
        root = project_root.resolve()
        policy_file = (policy or root / "config" / "g6_audit.yaml").resolve()
        settings = yaml.safe_load(policy_file.read_text(encoding="utf-8"))
        output = resolve_project_path(root, settings["output"])
        try:
            output.relative_to((root / "data" / "processed").resolve())
        except ValueError as exc:
            raise ValueError("G6 audit output must stay in data/processed") from exc
        if output.suffix.lower() != ".json":
            raise ValueError("G6 audit output must be JSON")
        protected = {
            policy_file,
            *(resolve_project_path(root, value) for value in settings["implementation"].values()),
            resolve_project_path(root, settings["g5_manifest"]),
            resolve_project_path(root, settings["g3_runtime_manifest"]),
            resolve_project_path(root, settings["g4_fixture"]),
            resolve_project_path(root, settings["explanation_policy"]),
        }
        if output in protected:
            raise ValueError("G6 audit output must not overwrite an input")
        atomic_write_json(output, result)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2) + "\n", nl=False)


if __name__ == "__main__":
    app()
