"""Compile the frozen G2/G2.5 artifacts into a deterministic SQLite read model.

SQLite is a serving copy, not a second source of truth.  Every nested Parquet
value is represented by a child table or canonical JSON text, and every input
SHA is recorded in the runtime manifest.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sqlite3
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_identity import file_sha256
from cosmetic.preprocess.ingredient_labels import AXIS_KEYS, IngredientLabel, load_labels
from cosmetic.preprocess.ingredient_parquet_catalog import load_handoff_rows


SQLITE_CONTRACT_VERSION = "sqlite-catalog-policy-v1"
RUNTIME_MANIFEST_VERSION = "catalog-runtime-manifest-v1"
SCHEMA_VERSION = "catalog-sqlite-1.0.0"

TABLE_ORDER = (
    "metadata",
    "products",
    "product_category_keys",
    "product_components",
    "product_component_warnings",
    "product_ingredients",
    "product_ingredient_warnings",
    "ingredients",
    "ingredient_labels",
    "ingredient_rules",
    "ingredient_rule_observed_keys",
    "recommender_config",
)


class SqliteInputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    products_parquet: str
    products_manifest: str
    frozen_labels: str
    identity_csv: str
    survey: str
    recommender: str
    g25_freeze_manifest: str


class SqliteOutputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    database: str
    runtime_manifest: str


class SqliteEnvironment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    python_version: str
    sqlite_version: str


class SqliteSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    application_id: int = Field(ge=0, le=2**31 - 1)
    user_version: int = Field(ge=1)
    page_size: int = Field(ge=512)
    encoding: Literal["UTF-8"]


class SqliteCatalogPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_version: Literal[SQLITE_CONTRACT_VERSION]
    inputs: SqliteInputs
    outputs: SqliteOutputs
    build_environment: SqliteEnvironment
    sqlite: SqliteSettings
    reproduction_command: str = Field(min_length=1)


class SqliteBuildResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    policy: SqliteCatalogPolicy
    database_path: Path
    input_paths: dict[str, Path]
    input_sha256: dict[str, str]
    implementation_sha256: dict[str, str]
    producer_commit: str
    producer_dirty: bool
    row_counts: dict[str, int]
    table_hashes: dict[str, str]
    logical_sha256: str
    byte_sha256: str
    source_created_at: str
    sample_products: tuple[dict[str, Any], ...]
    database_size_bytes: int = Field(ge=1)


def _path(root: Path, value: str) -> Path:
    if Path(value).is_absolute():
        raise ValueError(f"SQLite catalog path must be relative: {value}")
    target = (root / value).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"SQLite catalog path leaves project root: {value}") from exc
    return target


def _git_metadata(root: Path) -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return commit, bool(status.strip())


def load_sqlite_policy(path: Path) -> SqliteCatalogPolicy:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    policy = SqliteCatalogPolicy.model_validate(payload)
    observed_python = platform.python_version()
    observed_sqlite = sqlite3.sqlite_version
    if observed_python != policy.build_environment.python_version:
        raise ValueError(
            f"Python build version mismatch: {observed_python} != "
            f"{policy.build_environment.python_version}"
        )
    if observed_sqlite != policy.build_environment.sqlite_version:
        raise ValueError(
            f"SQLite build version mismatch: {observed_sqlite} != "
            f"{policy.build_environment.sqlite_version}"
        )
    return policy


def _published_output_paths(
    root: Path,
    policy: SqliteCatalogPolicy,
    input_paths: Mapping[str, Path],
) -> dict[str, Path]:
    outputs = {
        name: _path(root, value)
        for name, value in policy.outputs.model_dump().items()
    }
    if len(set(outputs.values())) != len(outputs):
        raise ValueError("SQLite published outputs must be distinct")
    processed = (root / "data" / "processed").resolve()
    for name, path in outputs.items():
        try:
            path.relative_to(processed)
        except ValueError as exc:
            raise ValueError(f"SQLite {name} must stay under data/processed") from exc
    overlap = {path.resolve() for path in input_paths.values()} & set(outputs.values())
    if overlap:
        raise ValueError(f"SQLite output overlaps an input: {sorted(overlap)}")
    return outputs


def _build_target(path: Path, inputs: Mapping[str, Path]) -> Path:
    target = path.resolve()
    if target in {value.resolve() for value in inputs.values()}:
        raise ValueError("SQLite build target overlaps an input")
    if target.exists():
        raise FileExistsError(f"SQLite build target already exists: {target}")
    return target


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _read_identity_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    parsed: list[dict[str, Any]] = []
    for line_number, row in enumerate(rows, start=2):
        try:
            parsed.append(
                {
                    "observed_key": row["observed_key"],
                    "canonical_key": row["canonical_key"] or None,
                    "status": row["status"],
                    "source": row["source"],
                    "present_in_parquet": int(
                        row["present_in_parquet"].lower() == "true"
                    ),
                    "candidates_json": _canonical_json(
                        json.loads(row["candidates"] or "[]")
                    ),
                    "source_sha256": row["source_sha256"],
                    "note": row.get("note", ""),
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid identity row {path}:{line_number}: {exc}") from exc
    if len({row["observed_key"] for row in parsed}) != len(parsed):
        raise ValueError("identity observed_key must be unique")
    return parsed


def _validate_freeze(paths: Mapping[str, Path]) -> dict[str, Any]:
    freeze = json.loads(paths["g25_freeze_manifest"].read_text(encoding="utf-8"))
    if freeze.get("contract_version") != "ingredient-g25-freeze-manifest-v1":
        raise ValueError("unsupported G2.5 freeze manifest")
    if freeze.get("stage") != "G2.5":
        raise ValueError("G3 input is not a G2.5 freeze")
    if freeze.get("status") != "DONE" or not freeze.get("freeze_complete"):
        raise ValueError("G3 requires a completed G2.5 freeze")
    if freeze.get("producer_dirty") is not False:
        raise ValueError("G3 requires a clean G2.5 freeze producer")
    contract = freeze.get("frozen_contract") or {}
    if file_sha256(paths["frozen_labels"]) != contract.get("label_sha256"):
        raise ValueError("frozen label SHA does not match G2.5 manifest")
    if file_sha256(paths["identity_csv"]) != contract.get("alias_sha256"):
        raise ValueError("identity SHA does not match G2.5 manifest")
    rule_payload = _canonical_json(
        {
            "recommender": file_sha256(paths["recommender"]),
            "survey": file_sha256(paths["survey"]),
        }
    ).encode("utf-8")
    if hashlib.sha256(rule_payload).hexdigest() != contract.get("rule_sha256"):
        raise ValueError("rule SHA does not match G2.5 manifest")
    freeze_inputs = freeze.get("input_sha256") or {}
    for name in (
        "products_parquet",
        "products_manifest",
        "identity_csv",
        "survey",
        "recommender",
    ):
        if file_sha256(paths[name]) != freeze_inputs.get(name):
            raise ValueError(f"G3 input is stale against G2.5 freeze: {name}")
    return freeze


def _schema(connection: sqlite3.Connection, settings: SqliteSettings) -> None:
    connection.execute(f"PRAGMA page_size={settings.page_size}")
    connection.execute("PRAGMA encoding='UTF-8'")
    connection.execute(f"PRAGMA application_id={settings.application_id}")
    connection.execute(f"PRAGMA user_version={settings.user_version}")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript(
        """
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        ) WITHOUT ROWID;

        CREATE TABLE products (
            product_id TEXT PRIMARY KEY,
            product_group_id TEXT NOT NULL,
            bundle_type TEXT NOT NULL,
            name TEXT NOT NULL,
            brand TEXT NOT NULL,
            category TEXT NOT NULL,
            category_key TEXT NOT NULL,
            price_sale INTEGER,
            price_original INTEGER,
            price_observed_at TEXT NOT NULL,
            volume_raw TEXT,
            url TEXT NOT NULL,
            image_url TEXT,
            ingredients_raw TEXT NOT NULL,
            main_ingredients_raw TEXT NOT NULL,
            component_split_status TEXT NOT NULL,
            usage_raw TEXT,
            precautions_raw TEXT,
            functional_claims_raw TEXT,
            detail_parser_version TEXT NOT NULL,
            article_parser_version TEXT NOT NULL,
            ingredient_parse_complete INTEGER NOT NULL CHECK(ingredient_parse_complete = 1)
        ) WITHOUT ROWID;

        CREATE TABLE product_category_keys (
            product_id TEXT NOT NULL REFERENCES products(product_id),
            position INTEGER NOT NULL CHECK(position >= 1),
            category_key TEXT NOT NULL,
            PRIMARY KEY(product_id, position)
        ) WITHOUT ROWID;

        CREATE TABLE product_components (
            product_id TEXT NOT NULL REFERENCES products(product_id),
            position INTEGER NOT NULL CHECK(position >= 1),
            label TEXT,
            ingredients_raw TEXT NOT NULL,
            PRIMARY KEY(product_id, position)
        ) WITHOUT ROWID;

        CREATE TABLE product_component_warnings (
            product_id TEXT NOT NULL REFERENCES products(product_id),
            position INTEGER NOT NULL CHECK(position >= 1),
            warning TEXT NOT NULL,
            PRIMARY KEY(product_id, position)
        ) WITHOUT ROWID;

        CREATE TABLE ingredients (
            observed_key TEXT PRIMARY KEY,
            canonical_key TEXT,
            status TEXT NOT NULL,
            source TEXT NOT NULL,
            present_in_parquet INTEGER NOT NULL CHECK(present_in_parquet IN (0, 1)),
            candidates_json TEXT NOT NULL,
            source_sha256 TEXT NOT NULL,
            note TEXT NOT NULL
        ) WITHOUT ROWID;

        CREATE TABLE product_ingredients (
            product_id TEXT NOT NULL REFERENCES products(product_id),
            position INTEGER NOT NULL CHECK(position >= 1),
            token TEXT NOT NULL,
            observed_key TEXT NOT NULL REFERENCES ingredients(observed_key),
            PRIMARY KEY(product_id, position)
        ) WITHOUT ROWID;

        CREATE TABLE product_ingredient_warnings (
            product_id TEXT NOT NULL REFERENCES products(product_id),
            position INTEGER NOT NULL CHECK(position >= 1),
            warning TEXT NOT NULL,
            PRIMARY KEY(product_id, position)
        ) WITHOUT ROWID;

        CREATE TABLE ingredient_labels (
            ingredient_key TEXT PRIMARY KEY,
            contract_version TEXT NOT NULL,
            korean_name TEXT NOT NULL,
            role TEXT NOT NULL,
            oiliness REAL NOT NULL,
            redness REAL NOT NULL,
            acne REAL NOT NULL,
            sensitivity REAL NOT NULL,
            pore REAL NOT NULL,
            pigment REAL NOT NULL,
            aging REAL NOT NULL,
            confidence REAL NOT NULL,
            evidence_source TEXT NOT NULL,
            evidence_level TEXT NOT NULL,
            evidence_urls_json TEXT NOT NULL,
            evidence_quote TEXT NOT NULL,
            evidence_summary TEXT NOT NULL,
            review_status TEXT NOT NULL,
            revision_id TEXT NOT NULL,
            note TEXT NOT NULL,
            labeler TEXT NOT NULL,
            labeled_at TEXT NOT NULL
        ) WITHOUT ROWID;

        CREATE TABLE ingredient_rules (
            rule_kind TEXT NOT NULL,
            group_key TEXT NOT NULL,
            ingredient_key TEXT NOT NULL,
            label TEXT NOT NULL,
            PRIMARY KEY(rule_kind, group_key, ingredient_key)
        ) WITHOUT ROWID;

        CREATE TABLE ingredient_rule_observed_keys (
            rule_kind TEXT NOT NULL,
            group_key TEXT NOT NULL,
            ingredient_key TEXT NOT NULL,
            observed_key TEXT NOT NULL REFERENCES ingredients(observed_key),
            PRIMARY KEY(rule_kind, group_key, ingredient_key, observed_key),
            FOREIGN KEY(rule_kind, group_key, ingredient_key)
                REFERENCES ingredient_rules(rule_kind, group_key, ingredient_key)
        ) WITHOUT ROWID;

        CREATE TABLE recommender_config (
            section_key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL
        ) WITHOUT ROWID;

        CREATE INDEX idx_product_ingredients_observed
            ON product_ingredients(observed_key, product_id);
        CREATE INDEX idx_ingredients_canonical
            ON ingredients(canonical_key) WHERE canonical_key IS NOT NULL;
        CREATE INDEX idx_ingredient_rule_observed
            ON ingredient_rule_observed_keys(observed_key, rule_kind, group_key);
        """
    )


def _insert_products(connection: sqlite3.Connection, rows: Sequence[Mapping[str, Any]]) -> None:
    product_columns = (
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
    placeholders = ",".join("?" for _ in product_columns)
    statement = f"INSERT INTO products({','.join(product_columns)}) VALUES ({placeholders})"
    for row in sorted(rows, key=lambda item: item["product_id"]):
        values = []
        for column in product_columns:
            value = row[column]
            if column == "price_observed_at":
                value = value.isoformat()
            if column == "ingredient_parse_complete":
                value = int(value)
            values.append(value)
        connection.execute(statement, values)
        connection.executemany(
            "INSERT INTO product_category_keys VALUES (?, ?, ?)",
            [
                (row["product_id"], position, value)
                for position, value in enumerate(row["category_keys"], start=1)
            ],
        )
        connection.executemany(
            "INSERT INTO product_components VALUES (?, ?, ?, ?)",
            [
                (
                    row["product_id"],
                    position,
                    component["label"],
                    component["ingredients_raw"],
                )
                for position, component in enumerate(
                    row["component_ingredients"], start=1
                )
            ],
        )
        connection.executemany(
            "INSERT INTO product_component_warnings VALUES (?, ?, ?)",
            [
                (row["product_id"], position, warning)
                for position, warning in enumerate(row["component_warnings"], start=1)
            ],
        )
        connection.executemany(
            "INSERT INTO product_ingredients VALUES (?, ?, ?, ?)",
            [
                (
                    row["product_id"],
                    token["position"],
                    token["token"],
                    token["normalized_key"],
                )
                for token in row["main_ingredient_tokens"]
            ],
        )
        connection.executemany(
            "INSERT INTO product_ingredient_warnings VALUES (?, ?, ?)",
            [
                (row["product_id"], position, warning)
                for position, warning in enumerate(
                    row["ingredient_parse_warnings"], start=1
                )
            ],
        )


def _insert_identities(connection: sqlite3.Connection, rows: Sequence[Mapping[str, Any]]) -> None:
    connection.executemany(
        "INSERT INTO ingredients VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                row["observed_key"],
                row["canonical_key"],
                row["status"],
                row["source"],
                row["present_in_parquet"],
                row["candidates_json"],
                row["source_sha256"],
                row["note"],
            )
            for row in sorted(rows, key=lambda item: item["observed_key"])
        ],
    )


def _insert_labels(connection: sqlite3.Connection, labels: Mapping[str, IngredientLabel]) -> None:
    rows = []
    for key in sorted(labels):
        label = labels[key]
        rows.append(
            (
                label.ingredient_key,
                label.contract_version,
                label.korean_name,
                label.role,
                *(getattr(label.axes, axis) for axis in AXIS_KEYS),
                label.confidence,
                label.evidence_source,
                label.evidence_level,
                _canonical_json(label.evidence_urls),
                label.evidence_quote,
                label.evidence_summary,
                label.review_status,
                label.revision_id,
                label.note,
                label.labeler,
                label.labeled_at,
            )
        )
    connection.executemany(
        "INSERT INTO ingredient_labels VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )


def _insert_rules(
    connection: sqlite3.Connection,
    survey: Mapping[str, Any],
    identities: Sequence[Mapping[str, Any]],
) -> None:
    by_runtime_key: dict[str, list[str]] = {}
    for identity in identities:
        runtime_key = identity["canonical_key"] or identity["observed_key"]
        by_runtime_key.setdefault(runtime_key, []).append(identity["observed_key"])
    rules: list[tuple[str, str, str, str]] = []
    observed_mappings: list[tuple[str, str, str, str]] = []
    for section, kind in (("avoid_groups", "avoid"), ("safety_exclusions", "safety")):
        for group, entry in sorted((survey.get(section) or {}).items()):
            label = str(entry.get("label") or entry.get("reason") or "")
            for ingredient in sorted(set(entry.get("ingredients") or ())):
                rules.append((kind, group, ingredient, label))
                for observed_key in sorted(set(by_runtime_key.get(ingredient, ()))):
                    observed_mappings.append(
                        (kind, group, ingredient, observed_key)
                    )
    connection.executemany(
        "INSERT INTO ingredient_rules VALUES (?, ?, ?, ?)", rules
    )
    connection.executemany(
        "INSERT INTO ingredient_rule_observed_keys VALUES (?, ?, ?, ?)",
        observed_mappings,
    )


def _insert_config(
    connection: sqlite3.Connection,
    recommender: Mapping[str, Any],
    survey: Mapping[str, Any],
) -> None:
    rows = [
        (f"recommender.{key}", _canonical_json(recommender[key]))
        for key in sorted(recommender)
    ]
    rows.extend(
        (f"survey.{key}", _canonical_json(survey[key]))
        for key in sorted(survey)
    )
    connection.executemany(
        "INSERT INTO recommender_config VALUES (?, ?)",
        rows,
    )


def _insert_metadata(
    connection: sqlite3.Connection,
    *,
    source_created_at: str,
    input_sha256: Mapping[str, str],
) -> None:
    values = {
        "schema_version": SCHEMA_VERSION,
        "source_created_at": source_created_at,
        "input_sha256": _canonical_json(input_sha256),
    }
    connection.executemany(
        "INSERT INTO metadata VALUES (?, ?)",
        [(key, values[key]) for key in sorted(values)],
    )


def _table_rows(connection: sqlite3.Connection, table: str) -> Iterable[tuple[Any, ...]]:
    columns = [
        row[1]
        for row in connection.execute(f'PRAGMA table_info("{table}")').fetchall()
    ]
    order = ", ".join(f'"{column}"' for column in columns)
    return connection.execute(f'SELECT * FROM "{table}" ORDER BY {order}')


def _table_hash(connection: sqlite3.Connection, table: str) -> str:
    digest = hashlib.sha256()
    for row in _table_rows(connection, table):
        digest.update(_canonical_json(list(row)).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _database_facts(connection: sqlite3.Connection) -> tuple[dict[str, int], dict[str, str], str]:
    row_counts = {
        table: connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        for table in TABLE_ORDER
    }
    table_hashes = {table: _table_hash(connection, table) for table in TABLE_ORDER}
    logical_sha = hashlib.sha256(
        _canonical_json(
            {"row_counts": row_counts, "table_hashes": table_hashes}
        ).encode("utf-8")
    ).hexdigest()
    return row_counts, table_hashes, logical_sha


def _create_database(
    path: Path,
    policy: SqliteCatalogPolicy,
    products: Sequence[Mapping[str, Any]],
    identities: Sequence[Mapping[str, Any]],
    labels: Mapping[str, IngredientLabel],
    survey: Mapping[str, Any],
    recommender: Mapping[str, Any],
    input_sha256: Mapping[str, str],
    source_created_at: str,
) -> tuple[dict[str, int], dict[str, str], str]:
    connection = sqlite3.connect(path)
    try:
        _schema(connection, policy.sqlite)
        connection.execute("BEGIN IMMEDIATE")
        _insert_identities(connection, identities)
        _insert_products(connection, products)
        _insert_labels(connection, labels)
        _insert_rules(connection, survey, identities)
        _insert_config(connection, recommender, survey)
        _insert_metadata(
            connection,
            source_created_at=source_created_at,
            input_sha256=input_sha256,
        )
        connection.commit()
        violations = connection.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise ValueError(f"SQLite foreign key violations: {violations[:3]}")
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise ValueError(f"SQLite integrity check failed: {integrity}")
        connection.execute("PRAGMA optimize")
        row_counts, table_hashes, logical_sha = _database_facts(connection)
        connection.execute("VACUUM")
        return row_counts, table_hashes, logical_sha
    finally:
        connection.close()


def _validate_read_only(path: Path) -> tuple[dict[str, Any], ...]:
    uri = f"{path.resolve().as_uri()}?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("read-only SQLite integrity check failed")
        rows = connection.execute(
            "SELECT product_id, name, brand, category, price_sale, price_original "
            "FROM products ORDER BY product_id LIMIT 3"
        ).fetchall()
        return tuple(
            {
                "product_id": row[0],
                "name": row[1],
                "brand": row[2],
                "category": row[3],
                "price": row[4] if row[4] is not None else row[5],
            }
            for row in rows
        )
    finally:
        connection.close()


def build_sqlite_catalog(
    project_root: Path | None = None,
    policy_path: Path | None = None,
    *,
    output_path: Path | None = None,
) -> SqliteBuildResult:
    root = (project_root or PROJECT_ROOT).resolve()
    selected_policy = (policy_path or root / "config" / "sqlite_catalog.yaml").resolve()
    policy = load_sqlite_policy(selected_policy)
    paths = {name: _path(root, value) for name, value in policy.inputs.model_dump().items()}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing G3 input {name}: {path}")
    published_outputs = _published_output_paths(root, policy, paths)
    freeze = _validate_freeze(paths)
    products_manifest = json.loads(paths["products_manifest"].read_text(encoding="utf-8"))
    if file_sha256(paths["products_parquet"]) != products_manifest["parquet_sha256"]:
        raise ValueError("products.parquet SHA does not match its manifest")
    products = load_handoff_rows(paths["products_parquet"], paths["products_manifest"])
    identities = _read_identity_rows(paths["identity_csv"])
    labels = load_labels(paths["frozen_labels"])
    if any(label.evidence_source == "domain_prior" for label in labels.values()):
        raise ValueError("G3 cannot compile domain_prior labels")
    observed = {
        token["normalized_key"]
        for product in products
        for token in product["main_ingredient_tokens"]
    }
    identity_keys = {row["observed_key"] for row in identities}
    if not observed <= identity_keys:
        raise ValueError("SQLite identity input does not cover every Parquet token")
    runtime_identity_keys = {
        row["canonical_key"] or row["observed_key"] for row in identities
    }
    if not set(labels) <= runtime_identity_keys:
        raise ValueError("frozen labels contain an orphan identity")
    survey = yaml.safe_load(paths["survey"].read_text(encoding="utf-8")) or {}
    recommender = yaml.safe_load(paths["recommender"].read_text(encoding="utf-8")) or {}
    input_sha256 = {name: file_sha256(path) for name, path in sorted(paths.items())}
    input_sha256["sqlite_policy"] = file_sha256(selected_policy)
    implementation_paths = {
        "sqlite_source": Path(__file__).resolve(),
        "sqlite_cli": root / "scripts" / "build_sqlite_catalog.py",
    }
    implementation_sha256 = {
        name: file_sha256(path) for name, path in sorted(implementation_paths.items())
    }
    producer_commit, producer_dirty = _git_metadata(root)
    target = _build_target(
        output_path or published_outputs["database"],
        paths,
    )
    if target == published_outputs["runtime_manifest"]:
        raise ValueError("SQLite build target overlaps the runtime manifest")
    target.parent.mkdir(parents=True, exist_ok=True)
    row_counts, table_hashes, logical_sha = _create_database(
        target,
        policy,
        products,
        identities,
        labels,
        survey,
        recommender,
        input_sha256,
        products_manifest["created_at"],
    )
    samples = _validate_read_only(target)
    if row_counts["products"] != products_manifest["parquet_rows"]:
        raise ValueError("SQLite product count differs from Parquet")
    if row_counts["product_ingredients"] != sum(
        len(row["main_ingredient_tokens"]) for row in products
    ):
        raise ValueError("SQLite ingredient occurrence count differs from Parquet")
    if row_counts["ingredient_labels"] != len(labels):
        raise ValueError("SQLite label count differs from frozen label view")
    return SqliteBuildResult(
        policy=policy,
        database_path=target,
        input_paths=paths,
        input_sha256=input_sha256,
        implementation_sha256=implementation_sha256,
        producer_commit=producer_commit,
        producer_dirty=producer_dirty,
        row_counts=row_counts,
        table_hashes=table_hashes,
        logical_sha256=logical_sha,
        byte_sha256=file_sha256(target),
        source_created_at=products_manifest["created_at"],
        sample_products=samples,
        database_size_bytes=target.stat().st_size,
    )


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def runtime_manifest(result: SqliteBuildResult) -> dict[str, Any]:
    return {
        "contract_version": RUNTIME_MANIFEST_VERSION,
        "schema_version": SCHEMA_VERSION,
        "stage": "G3",
        "status": "DONE",
        "source_created_at": result.source_created_at,
        "producer_commit": result.producer_commit,
        "producer_dirty": result.producer_dirty,
        "handoff_ready": not result.producer_dirty,
        "build_environment": result.policy.build_environment.model_dump(mode="json"),
        "sqlite_settings": result.policy.sqlite.model_dump(mode="json"),
        "input_sha256": result.input_sha256,
        "implementation_sha256": result.implementation_sha256,
        "database_sha256": result.byte_sha256,
        "database_file": result.database_path.name,
        "database_size_bytes": result.database_size_bytes,
        "logical_sha256": result.logical_sha256,
        "table_row_counts": result.row_counts,
        "table_sha256": result.table_hashes,
        "foreign_key_violations": 0,
        "integrity_check": "ok",
        "read_only_load": True,
        "sample_products": result.sample_products,
        "reproduction_command": result.policy.reproduction_command,
    }


def write_sqlite_runtime_manifest(result: SqliteBuildResult, root: Path) -> Path:
    target = _path(root, result.policy.outputs.runtime_manifest)
    payload = (
        json.dumps(runtime_manifest(result), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    _atomic_write(target, payload)
    return target


def load_runtime_manifest(
    path: Path, *, require_handoff_ready: bool = True
) -> dict[str, Any]:
    """Validate a published manifest and open its database read-only."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("contract_version") != RUNTIME_MANIFEST_VERSION:
        raise ValueError("unsupported runtime manifest")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported SQLite schema")
    if payload.get("status") != "DONE":
        raise ValueError("SQLite runtime is not complete")
    if require_handoff_ready and payload.get("handoff_ready") is not True:
        raise ValueError("SQLite runtime was not built from a clean producer")
    database_file = str(payload.get("database_file") or "")
    if not database_file or Path(database_file).name != database_file:
        raise ValueError("runtime manifest has an unsafe database filename")
    database = path.with_name(database_file)
    if not database.is_file():
        raise FileNotFoundError(f"runtime database is missing: {database}")
    if file_sha256(database) != payload.get("database_sha256"):
        raise ValueError("runtime database SHA mismatch")
    if database.stat().st_size != payload.get("database_size_bytes"):
        raise ValueError("runtime database size mismatch")
    samples = list(_validate_read_only(database))
    if (payload.get("sample_products") or []) != samples:
        raise ValueError("runtime database sample does not match manifest")
    return payload


def build_sqlite_catalog_atomically(
    project_root: Path | None = None,
    policy_path: Path | None = None,
) -> tuple[SqliteBuildResult, Path]:
    root = (project_root or PROJECT_ROOT).resolve()
    selected_policy = policy_path or root / "config" / "sqlite_catalog.yaml"
    policy = load_sqlite_policy(Path(selected_policy))
    input_paths = {
        name: _path(root, value) for name, value in policy.inputs.model_dump().items()
    }
    database = _published_output_paths(root, policy, input_paths)["database"]
    database.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{database.name}.", suffix=".tmp", dir=database.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    temporary.unlink()
    try:
        result = build_sqlite_catalog(
            root, Path(selected_policy), output_path=temporary
        )
        os.replace(temporary, database)
        result = result.model_copy(update={"database_path": database})
        manifest_path = write_sqlite_runtime_manifest(result, root)
        return result, manifest_path
    finally:
        temporary.unlink(missing_ok=True)
