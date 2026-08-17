"""G3 SQLite read-model integrity and determinism checks."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import pytest

from cosmetic.preprocess.ingredient_identity import file_sha256
from cosmetic.preprocess.ingredient_parquet_catalog import load_handoff_rows
from cosmetic.preprocess.sqlite_catalog import (
    SCHEMA_VERSION,
    TABLE_ORDER,
    _published_output_paths,
    _validate_freeze,
    build_sqlite_catalog,
    load_sqlite_policy,
    load_runtime_manifest,
    runtime_manifest,
)


@pytest.fixture(scope="module")
def sqlite_build(tmp_path_factory):
    root = Path(__file__).parents[1]
    directory = tmp_path_factory.mktemp("sqlite_catalog")
    first = build_sqlite_catalog(root, output_path=directory / "first.sqlite")
    second = build_sqlite_catalog(root, output_path=directory / "second.sqlite")
    return first, second


def test_sqlite_catalog_has_lossless_core_counts(sqlite_build) -> None:
    first, _second = sqlite_build
    counts = first.row_counts
    assert counts["products"] == 1439
    assert counts["product_ingredients"] == 57258
    assert counts["ingredients"] == 2942
    assert counts["ingredient_labels"] > 0
    assert counts["ingredient_rules"] > 0
    assert counts["ingredient_rule_observed_keys"] > 0
    assert tuple(counts) == TABLE_ORDER


def test_g3_rejects_products_not_bound_to_freeze(tmp_path: Path) -> None:
    names = (
        "frozen_labels",
        "identity_csv",
        "recommender",
        "survey",
        "products_parquet",
        "products_manifest",
    )
    paths = {}
    for name in names:
        path = tmp_path / name
        path.write_text(name, encoding="utf-8")
        paths[name] = path
    rule_payload = json.dumps(
        {
            "recommender": file_sha256(paths["recommender"]),
            "survey": file_sha256(paths["survey"]),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    freeze = {
        "contract_version": "ingredient-g25-freeze-manifest-v1",
        "stage": "G2.5",
        "status": "DONE",
        "freeze_complete": True,
        "producer_dirty": False,
        "frozen_contract": {
            "label_sha256": file_sha256(paths["frozen_labels"]),
            "alias_sha256": file_sha256(paths["identity_csv"]),
            "rule_sha256": hashlib.sha256(rule_payload).hexdigest(),
        },
        "input_sha256": {
            name: file_sha256(paths[name])
            for name in (
                "identity_csv",
                "recommender",
                "survey",
                "products_parquet",
                "products_manifest",
            )
        },
    }
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps(freeze), encoding="utf-8")
    paths["g25_freeze_manifest"] = freeze_path
    _validate_freeze(paths)
    paths["products_parquet"].write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="stale against G2.5 freeze"):
        _validate_freeze(paths)


def test_sqlite_policy_rejects_published_output_collision() -> None:
    root = Path(__file__).parents[1]
    policy = load_sqlite_policy(root / "config" / "sqlite_catalog.yaml")
    inputs = {
        name: (root / value).resolve()
        for name, value in policy.inputs.model_dump().items()
    }
    duplicate = policy.model_copy(
        update={
            "outputs": policy.outputs.model_copy(
                update={"runtime_manifest": policy.outputs.database}
            )
        }
    )
    with pytest.raises(ValueError, match="must be distinct"):
        _published_output_paths(root, duplicate, inputs)


def test_sqlite_catalog_has_foreign_keys_and_opens_read_only(sqlite_build) -> None:
    first, _second = sqlite_build
    uri = f"{first.database_path.resolve().as_uri()}?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True)
    try:
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("PRAGMA application_id").fetchone()[0] == (
            first.policy.sqlite.application_id
        )
        metadata = dict(connection.execute("SELECT key, value FROM metadata"))
        assert metadata["schema_version"] == SCHEMA_VERSION
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("DELETE FROM products")
    finally:
        connection.close()


def test_sqlite_round_trips_every_parquet_field(sqlite_build) -> None:
    first, _second = sqlite_build
    root = Path(__file__).parents[1]
    expected_rows = sorted(
        load_handoff_rows(
            root / "data" / "processed" / "products.parquet",
            root / "data" / "processed" / "products.manifest.json",
        ),
        key=lambda row: row["product_id"],
    )
    scalar_columns = (
        "product_id",
        "product_group_id",
        "bundle_type",
        "name",
        "brand",
        "category",
        "category_key",
        "price_sale",
        "price_original",
        "price_observed_at",
        "volume_raw",
        "url",
        "image_url",
        "ingredients_raw",
        "main_ingredients_raw",
        "component_split_status",
        "usage_raw",
        "precautions_raw",
        "functional_claims_raw",
        "detail_parser_version",
        "article_parser_version",
        "ingredient_parse_complete",
    )

    connection = sqlite3.connect(first.database_path)
    try:
        actual_scalars = connection.execute(
            f"SELECT {','.join(scalar_columns)} FROM products ORDER BY product_id"
        ).fetchall()

        def grouped(table: str, value_columns: str):
            values = defaultdict(list)
            for row in connection.execute(
                f"SELECT product_id,{value_columns} FROM {table} "
                "ORDER BY product_id,position"
            ):
                values[row[0]].append(row[1:])
            return values

        categories = grouped("product_category_keys", "position,category_key")
        components = grouped("product_components", "position,label,ingredients_raw")
        component_warnings = grouped(
            "product_component_warnings", "position,warning"
        )
        ingredients = grouped(
            "product_ingredients", "position,token,observed_key"
        )
        ingredient_warnings = grouped(
            "product_ingredient_warnings", "position,warning"
        )
    finally:
        connection.close()

    assert len(actual_scalars) == len(expected_rows)
    for expected, actual in zip(expected_rows, actual_scalars):
        expected_scalars = []
        for column in scalar_columns:
            value = expected[column]
            if column == "price_observed_at":
                value = value.isoformat()
            elif column == "ingredient_parse_complete":
                value = int(value)
            expected_scalars.append(value)
        assert tuple(expected_scalars) == actual
        product_id = expected["product_id"]
        assert categories[product_id] == [
            (position, value)
            for position, value in enumerate(expected["category_keys"], start=1)
        ]
        assert components[product_id] == [
            (position, value["label"], value["ingredients_raw"])
            for position, value in enumerate(
                expected["component_ingredients"], start=1
            )
        ]
        assert component_warnings[product_id] == [
            (position, value)
            for position, value in enumerate(expected["component_warnings"], start=1)
        ]
        assert ingredients[product_id] == [
            (value["position"], value["token"], value["normalized_key"])
            for value in expected["main_ingredient_tokens"]
        ]
        assert ingredient_warnings[product_id] == [
            (position, value)
            for position, value in enumerate(
                expected["ingredient_parse_warnings"], start=1
            )
        ]


def test_sqlite_catalog_is_byte_and_logically_deterministic(sqlite_build) -> None:
    first, second = sqlite_build
    assert first.row_counts == second.row_counts
    assert first.table_hashes == second.table_hashes
    assert first.logical_sha256 == second.logical_sha256
    assert first.byte_sha256 == second.byte_sha256
    assert file_sha256(first.database_path) == file_sha256(second.database_path)


def test_runtime_manifest_records_every_input_and_table(sqlite_build) -> None:
    first, _second = sqlite_build
    manifest = runtime_manifest(first)
    assert manifest["database_sha256"] == file_sha256(first.database_path)
    assert manifest["database_file"] == first.database_path.name
    assert manifest["table_row_counts"] == first.row_counts
    assert manifest["table_sha256"] == first.table_hashes
    assert manifest["foreign_key_violations"] == 0
    assert manifest["read_only_load"] is True
    assert len(manifest["sample_products"]) == 3
    assert set(manifest["input_sha256"]) == {
        "frozen_labels",
        "g25_freeze_manifest",
        "identity_csv",
        "products_manifest",
        "products_parquet",
        "recommender",
        "sqlite_policy",
        "survey",
    }
    assert set(manifest["implementation_sha256"]) == {
        "sqlite_cli",
        "sqlite_source",
    }
    assert len(manifest["producer_commit"]) == 40
    assert isinstance(manifest["producer_dirty"], bool)
    assert manifest["handoff_ready"] is (not first.producer_dirty)
    json.dumps(manifest, ensure_ascii=False, allow_nan=False)


def test_published_manifest_loader_verifies_sha_and_read_only(
    sqlite_build, tmp_path: Path
) -> None:
    first, _second = sqlite_build
    database = tmp_path / "catalog.sqlite"
    database.write_bytes(first.database_path.read_bytes())
    result = first.model_copy(
        update={
            "database_path": database,
            "producer_dirty": False,
        }
    )
    manifest_path = tmp_path / "catalog.runtime.json"
    manifest_path.write_text(
        json.dumps(runtime_manifest(result), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    assert load_runtime_manifest(manifest_path)["read_only_load"] is True


def test_runtime_loader_rejects_dirty_handoff(sqlite_build, tmp_path: Path) -> None:
    first, _second = sqlite_build
    database = tmp_path / "catalog.sqlite"
    database.write_bytes(first.database_path.read_bytes())
    result = first.model_copy(update={"database_path": database, "producer_dirty": True})
    manifest_path = tmp_path / "catalog.runtime.json"
    manifest_path.write_text(
        json.dumps(runtime_manifest(result), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="clean producer"):
        load_runtime_manifest(manifest_path)
    assert load_runtime_manifest(
        manifest_path, require_handoff_ready=False
    )["read_only_load"] is True
