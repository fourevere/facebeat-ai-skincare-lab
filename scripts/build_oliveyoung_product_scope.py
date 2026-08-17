"""Build Olive Young product-group and bundle candidates entirely offline."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from loguru import logger

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.product_scope import (
    ProductScopeInput,
    ProductScopePolicy,
    append_product_scope_build,
    build_product_scope,
    write_product_group_review_csv,
)


app = typer.Typer(
    add_completion=False,
    help="Build deterministic product-group candidates from saved catalog rows only.",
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


def _safe_relative(root: Path, value: str | None, *, label: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError(f"{label} must be a non-empty project-relative path")
    resolved = (root / value).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{label} escapes project root")
    return resolved


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row must be an object at {path}:{line_number}")
            rows.append(row)
    return rows


def _latest_active_rows(
    rows: list[dict[str, Any]],
    *,
    checkpoint_products: dict[str, Any],
    stage_name: str,
) -> dict[str, dict[str, Any]]:
    active: dict[str, dict[str, Any]] = {}
    for row in rows:
        product_id = row.get("source_product_id")
        raw_ref = row.get("raw_ref")
        if not isinstance(product_id, str) or product_id not in checkpoint_products:
            raise ValueError(f"{stage_name} row has unknown source_product_id")
        stage = checkpoint_products[product_id].get(stage_name)
        raw_paths = stage.get("raw_paths") if isinstance(stage, dict) else None
        if not isinstance(raw_ref, str) or not isinstance(raw_paths, list):
            raise ValueError(f"{stage_name} row/state lineage is malformed: {product_id}")
        if raw_ref in raw_paths:
            active[product_id] = row
    return active


def _verify_active_raw(root: Path, row: dict[str, Any], *, product_id: str) -> None:
    raw_ref = row.get("raw_ref")
    row_digest = row.get("payload_sha256")
    if not isinstance(raw_ref, str) or not isinstance(row_digest, str):
        raise ValueError(f"active row lacks raw lineage: {product_id}")
    raw_path = _safe_relative(root, raw_ref, label=f"raw_ref[{product_id}]")
    raw_root = (root / "data/raw").resolve()
    if not raw_path.is_relative_to(raw_root) or raw_path.is_symlink():
        raise ValueError(f"raw_ref is outside immutable raw root: {product_id}")
    envelope = json.loads(raw_path.read_text(encoding="utf-8"))
    if not isinstance(envelope, dict) or set(envelope) != {"_meta", "_body"}:
        raise ValueError(f"invalid raw envelope: {raw_ref}")
    meta = envelope["_meta"]
    body = envelope["_body"]
    if not isinstance(meta, dict) or not isinstance(body, str):
        raise ValueError(f"invalid raw meta/body: {raw_ref}")
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    if digest != meta.get("payload_sha256") or digest != row_digest:
        raise ValueError(f"raw/body/row digest mismatch: {product_id}")
    if meta.get("status") != 200:
        raise ValueError(f"active parsed row does not point to HTTP 200 raw: {product_id}")


def _load_decisions(path: Path) -> dict[str, str] | None:
    if not path.exists():
        return None
    decisions: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or ())
        group_column = (
            "approved_group_key"
            if "approved_group_key" in headers
            else "decision_group"
            if "decision_group" in headers
            else None
        )
        if "source_product_id" not in headers or group_column is None:
            raise ValueError(
                "decisions CSV requires source_product_id and "
                "approved_group_key (or decision_group)"
            )
        for line_number, row in enumerate(reader, start=2):
            product_id = (row.get("source_product_id") or "").strip()
            group_key = (row.get(group_column) or "").strip()
            if not product_id or not group_key:
                continue
            if product_id in decisions:
                raise ValueError(f"duplicate decision at line {line_number}: {product_id}")
            decisions[product_id] = group_key
    return decisions


def _assemble_inputs(
    *,
    root: Path,
    policy: ProductScopePolicy,
    verify_raw: bool,
) -> tuple[list[str], list[ProductScopeInput]]:
    checkpoint_path = _safe_relative(
        root, policy.inputs.checkpoint, label="inputs.checkpoint"
    )
    details_path = _safe_relative(root, policy.inputs.details, label="inputs.details")
    articles_path = _safe_relative(root, policy.inputs.articles, label="inputs.articles")
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if not isinstance(checkpoint, dict) or checkpoint.get("source") != "oliveyoung":
        raise ValueError("Olive Young checkpoint v2 is required")
    product_order = checkpoint.get("product_order")
    checkpoint_products = checkpoint.get("products")
    if not isinstance(product_order, list) or not all(
        isinstance(item, str) for item in product_order
    ):
        raise ValueError("checkpoint product_order is malformed")
    if not isinstance(checkpoint_products, dict):
        raise ValueError("checkpoint products mapping is malformed")
    details = _latest_active_rows(
        _load_jsonl(details_path),
        checkpoint_products=checkpoint_products,
        stage_name="detail",
    )
    articles = _latest_active_rows(
        _load_jsonl(articles_path),
        checkpoint_products=checkpoint_products,
        stage_name="article",
    )
    if set(details) != set(product_order):
        raise ValueError("every product_order item must have one active detail row")
    category_by_id = {category.id: key for key, category in policy.categories.items()}
    assembled: list[ProductScopeInput] = []
    for position, product_id in enumerate(product_order, start=1):
        detail = details[product_id]
        article = articles.get(product_id)
        if verify_raw:
            _verify_active_raw(root, detail, product_id=product_id)
            if article is not None:
                _verify_active_raw(root, article, product_id=product_id)
        category_id = detail.get("source_category_id")
        category_key = category_by_id.get(category_id)
        if category_key is None:
            raise ValueError(f"unapproved primary category for {product_id}: {category_id}")
        category = policy.categories[category_key]
        name = detail.get("name") or detail.get("ranking_name")
        brand = detail.get("brand") or detail.get("ranking_brand") or ""
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"detail name is missing: {product_id}")
        assembled.append(
            ProductScopeInput(
                position=position,
                source_product_id=product_id,
                brand=str(brand),
                name=name,
                category_key=category_key,
                category_name=category.name,
                price_sale=detail.get("price_sale"),
                price_original=detail.get("price_original"),
                volume_raw=(article or {}).get("volume") or detail.get("volume"),
                ingredients_raw=(article or {}).get("ingredients_raw")
                or detail.get("ingredients_raw"),
                detail_raw_ref=detail["raw_ref"],
                detail_payload_sha256=detail["payload_sha256"],
                article_raw_ref=(article or {}).get("raw_ref"),
                article_payload_sha256=(article or {}).get("payload_sha256"),
            )
        )
    return product_order, assembled


@app.command()
def build(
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
    config_path: Annotated[
        Path | None,
        typer.Option(
            "--config",
            file_okay=True,
            dir_okay=False,
            resolve_path=True,
            help="Offline product-scope policy YAML.",
        ),
    ] = None,
    verify_raw: Annotated[
        bool,
        typer.Option(
            "--verify-raw/--skip-raw-verification",
            help="Recompute every active detail/article raw body hash.",
        ),
    ] = True,
    write_outputs: Annotated[
        bool,
        typer.Option(
            "--write/--dry-run",
            help="Append versioned candidate rows/run and write the review CSV.",
        ),
    ] = True,
    fail_on_review: Annotated[
        bool,
        typer.Option(
            "--fail-on-review/--allow-review-needed",
            help="Exit 2 while authoritative grouping review is incomplete.",
        ),
    ] = True,
) -> None:
    """Build section 3.1 only; this command has no network capability."""

    _configure_utf8_stdout()
    root = project_root.resolve()
    chosen_config = config_path or root / "config/oliveyoung_product_scope.yaml"
    try:
        loaded = yaml.safe_load(chosen_config.read_text(encoding="utf-8"))
        policy = ProductScopePolicy.model_validate(loaded)
        product_order, products = _assemble_inputs(
            root=root, policy=policy, verify_raw=verify_raw
        )
        decisions_path = _safe_relative(
            root, policy.inputs.decisions, label="inputs.decisions"
        )
        decisions = _load_decisions(decisions_path)
        result = build_product_scope(
            product_order=product_order,
            products=products,
            policy=policy,
            decisions=decisions,
        )
        append_summary = None
        review_changed = False
        rows_path = _safe_relative(root, policy.outputs.rows, label="outputs.rows")
        runs_path = _safe_relative(root, policy.outputs.runs, label="outputs.runs")
        review_path = _safe_relative(
            root, policy.outputs.review_csv, label="outputs.review_csv"
        )
        if not rows_path.is_relative_to((root / "data/interim").resolve()):
            raise ValueError("versioned rows must stay below data/interim")
        if not runs_path.is_relative_to((root / "data/interim").resolve()):
            raise ValueError("versioned runs must stay below data/interim")
        if not review_path.is_relative_to((root / "outputs").resolve()):
            raise ValueError("review CSV must stay below outputs")
        if write_outputs:
            append_summary = append_product_scope_build(
                result, rows_path=rows_path, runs_path=runs_path
            )
            review_changed = write_product_group_review_csv(
                result.review_rows, review_path
            )
        summary = {
            **result.run.model_dump(mode="json"),
            "write_outputs": write_outputs,
            "rows_path": str(rows_path.relative_to(root)).replace("\\", "/"),
            "runs_path": str(runs_path.relative_to(root)).replace("\\", "/"),
            "review_csv": str(review_path.relative_to(root)).replace("\\", "/"),
            "review_csv_changed": review_changed,
            "append": (
                append_summary.model_dump(mode="json")
                if append_summary is not None
                else None
            ),
            "network_requests": 0,
        }
        logger.info(
            "offline product-scope candidate run {}: groups={}, ready={}",
            result.run.run_id,
            result.run.final_groups,
            result.run.ready_for_collection,
        )
        typer.echo(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
        )
        if fail_on_review and not result.run.ready_for_collection:
            raise typer.Exit(code=2)
    except typer.Exit:
        raise
    except Exception as exc:
        typer.echo(f"product-scope build failed: {type(exc).__name__}: {exc}", err=True)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
