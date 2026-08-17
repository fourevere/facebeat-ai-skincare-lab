"""Validate and optionally publish the G4 input-contract evidence manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
import yaml

from cosmetic.common.io import atomic_write_json
from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.recommender.input_audit import (
    audit_g4_input_contract,
    resolve_project_path,
)

app = typer.Typer(add_completion=False, help="Audit strict G4 photo and survey inputs.")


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
    """Run all G4 boundary checks without loading the image models."""

    result = audit_g4_input_contract(project_root, policy)
    if write:
        root = project_root.resolve()
        policy_file = (policy or root / "config" / "g4_input_audit.yaml").resolve()
        settings = yaml.safe_load(policy_file.read_text(encoding="utf-8"))
        output = resolve_project_path(root, settings["output"])
        processed_root = (root / "data" / "processed").resolve()
        try:
            output.relative_to(processed_root)
        except ValueError as exc:
            raise ValueError("G4 audit output must stay in data/processed") from exc
        if output.suffix.lower() != ".json":
            raise ValueError("G4 audit output must be a JSON file")

        protected_values = [
            settings[key]
            for key in (
                "photo_policy",
                "survey_policy",
                "frozen_guard_policy",
                "g3_runtime_manifest",
                "g25_freeze_manifest",
            )
        ]
        for group in ("implementation", "fixtures", "official_artifacts"):
            protected_values.extend(settings[group].values())
        protected = {policy_file, *(resolve_project_path(root, item) for item in protected_values)}
        if output in protected:
            raise ValueError("G4 audit output must not overwrite an input")
        atomic_write_json(output, result)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2) + "\n", nl=False)


if __name__ == "__main__":
    app()
