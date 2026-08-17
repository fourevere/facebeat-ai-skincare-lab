"""Restore the frozen G3 SQLite catalog for request-time recommendation.

The loader is deliberately read-only.  It does not parse raw ingredient text,
read Parquet, or reopen mutable YAML policies that G3 already materialised.
"""

from __future__ import annotations

import json
import hashlib
import math
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_labels import AXIS_KEYS
from cosmetic.recommender.catalog import Product, position_weight
from cosmetic.recommender.schema import UserPreferences

RUNTIME_MANIFEST_VERSION = "catalog-runtime-manifest-v1"
RUNTIME_SCHEMA_VERSION = "catalog-sqlite-1.0.0"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_runtime_manifest(path: Path) -> dict[str, Any]:
    """Validate the serving handoff without importing the Parquet compiler."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("contract_version") != RUNTIME_MANIFEST_VERSION:
        raise ValueError("unsupported runtime manifest")
    if payload.get("schema_version") != RUNTIME_SCHEMA_VERSION:
        raise ValueError("unsupported SQLite schema")
    if payload.get("stage") != "G3" or payload.get("status") != "DONE":
        raise ValueError("SQLite runtime is not a completed G3 handoff")
    if payload.get("producer_dirty") is not False or payload.get("handoff_ready") is not True:
        raise ValueError("SQLite runtime was not built from a clean producer")
    database_file = str(payload.get("database_file") or "")
    if not database_file or Path(database_file).name != database_file:
        raise ValueError("runtime manifest has an unsafe database filename")
    database = path.with_name(database_file)
    if not database.is_file():
        raise FileNotFoundError(f"runtime database is missing: {database}")
    if database.stat().st_size != payload.get("database_size_bytes"):
        raise ValueError("runtime database size mismatch")
    if _file_sha256(database) != payload.get("database_sha256"):
        raise ValueError("runtime database SHA mismatch")
    uri = f"{database.resolve().as_uri()}?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("read-only SQLite integrity check failed")
        rows = connection.execute(
            "SELECT product_id,name,brand,category,price_sale,price_original "
            "FROM products ORDER BY product_id LIMIT 3"
        ).fetchall()
        samples = [
            {
                "product_id": row[0],
                "name": row[1],
                "brand": row[2],
                "category": row[3],
                "price": row[4] if row[4] is not None else row[5],
            }
            for row in rows
        ]
        if samples != (payload.get("sample_products") or []):
            raise ValueError("runtime database sample does not match manifest")
    finally:
        connection.close()
    return payload


@dataclass(frozen=True, slots=True)
class RuntimeProductFact:
    product_id: str
    image_url: str | None
    usage_raw: str | None
    precautions_raw: str | None
    price_observed_at: str


@dataclass(frozen=True, slots=True)
class RuntimeIngredientAttribution:
    ingredient_key: str
    display_name: str
    position: int
    axes: tuple[float, ...]
    review_status: str
    revision_id: str
    evidence_summary: str
    evidence_urls: tuple[str, ...]
    note: str


@dataclass(frozen=True, slots=True)
class RuntimeCatalog:
    products: tuple[Product, ...]
    product_facts: dict[str, RuntimeProductFact]
    attributions: dict[str, tuple[RuntimeIngredientAttribution, ...]]
    rule_observed_keys: dict[tuple[str, str], frozenset[str]]
    recommender_config: dict[str, Any]
    manifest: dict[str, Any]

    def exclusions_for(self, preferences: UserPreferences) -> dict[str, frozenset[str]]:
        preference: set[str] = set()
        for group in preferences.avoid_groups:
            preference.update(self.rule_observed_keys.get(("avoid", group), ()))
        safety: set[str] = set()
        for reason in preferences.safety_reasons():
            safety.update(self.rule_observed_keys.get(("safety", reason), ()))
        return {
            "preference": frozenset(preference),
            "safety": frozenset(safety),
        }


def _runtime_config(connection: sqlite3.Connection) -> dict[str, Any]:
    values = {
        key: json.loads(value)
        for key, value in connection.execute(
            "SELECT section_key, value_json FROM recommender_config ORDER BY section_key"
        )
    }
    prefix = "recommender."
    result = {
        key[len(prefix) :]: value
        for key, value in values.items()
        if key.startswith(prefix)
    }
    required = {
        "contract_version",
        "position_weights",
        "score_normalization",
        "default_age_prior",
        "output",
        "relaxation",
        "confidence",
    }
    if set(result) != required:
        raise ValueError("SQLite recommender config sections mismatch")
    return result


def _label_rows(connection: sqlite3.Connection) -> dict[str, sqlite3.Row]:
    columns = ",".join(AXIS_KEYS)
    rows = connection.execute(
        "SELECT ingredient_key,korean_name," + columns + ",review_status,revision_id,"
        "evidence_summary,evidence_urls_json,note FROM ingredient_labels"
    )
    return {str(row["ingredient_key"]): row for row in rows}


def load_sqlite_runtime(
    project_root: Path | None = None,
    manifest_path: Path | None = None,
) -> RuntimeCatalog:
    """Validate the G3 handoff and restore request-time objects from SQLite."""

    root = (project_root or PROJECT_ROOT).resolve()
    manifest_file = (manifest_path or root / "data" / "processed" / "catalog.runtime.json").resolve()
    try:
        manifest_file.relative_to(root)
    except ValueError as exc:
        raise ValueError("runtime manifest must stay inside the project root") from exc
    manifest = _load_runtime_manifest(manifest_file)
    database = manifest_file.with_name(manifest["database_file"])
    uri = f"{database.as_uri()}?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only=ON")
        settings = _runtime_config(connection)
        labels = _label_rows(connection)
        product_rows = list(
            connection.execute(
                "SELECT product_id,name,brand,category,price_sale,price_original,"
                "price_observed_at,url,image_url,usage_raw,precautions_raw,"
                "ingredient_parse_complete FROM products ORDER BY product_id"
            )
        )
        if len(product_rows) != int(manifest["table_row_counts"]["products"]):
            raise ValueError("SQLite product count differs from runtime manifest")

        occurrences: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for row in connection.execute(
            "SELECT pi.product_id,pi.position,pi.token,pi.observed_key,i.canonical_key "
            "FROM product_ingredients pi JOIN ingredients i USING(observed_key) "
            "ORDER BY pi.product_id,pi.position"
        ):
            occurrences[str(row["product_id"])].append(row)

        products: list[Product] = []
        facts: dict[str, RuntimeProductFact] = {}
        attributions: dict[str, tuple[RuntimeIngredientAttribution, ...]] = {}
        bands = settings["position_weights"]
        normalization = settings["score_normalization"]
        for row in product_rows:
            product_id = str(row["product_id"])
            if int(row["ingredient_parse_complete"]) != 1:
                raise ValueError("G3 runtime contains an incomplete ingredient parse")
            entries = occurrences.get(product_id, [])
            totals = [0.0] * len(AXIS_KEYS)
            keys: set[str] = set()
            labeled = 0
            notable: list[tuple[str, int, tuple[float, ...]]] = []
            raw_attributions: list[tuple[sqlite3.Row, sqlite3.Row, tuple[float, ...]]] = []
            seen: set[str] = set()
            for entry in entries:
                observed = str(entry["observed_key"])
                keys.add(observed)
                canonical = entry["canonical_key"]
                if canonical is None:
                    continue
                canonical = str(canonical)
                keys.add(canonical)
                label = labels.get(canonical)
                if label is None:
                    continue
                labeled += 1
                weight = position_weight(int(entry["position"]), bands)
                vector = tuple(float(label[axis]) * weight for axis in AXIS_KEYS)
                totals = [total + value for total, value in zip(totals, vector)]
                if canonical not in seen:
                    seen.add(canonical)
                    if any(abs(value) >= 0.15 for value in vector):
                        notable.append((str(entry["token"]), int(entry["position"]), vector))
                    raw_attributions.append((entry, label, vector))

            divisor = 1.0
            if labeled:
                if normalization == "sqrt":
                    divisor = math.sqrt(labeled)
                elif normalization == "count":
                    divisor = float(labeled)
                elif normalization != "none":
                    raise ValueError("unsupported SQLite score normalization")
            normalized = tuple(value / divisor for value in totals)
            price_value = row["price_sale"] if row["price_sale"] is not None else row["price_original"]
            if price_value is None:
                raise ValueError("G5 requires a recorded product price")
            products.append(
                Product(
                    product_id=product_id,
                    name=str(row["name"]),
                    brand=str(row["brand"]),
                    category=str(row["category"]),
                    price=int(price_value),
                    url=str(row["url"]),
                    axes=normalized,
                    ingredient_keys=frozenset(keys),
                    labeled_ratio=(labeled / len(entries)) if entries else 0.0,
                    notable=tuple(notable),
                    ingredient_parse_complete=True,
                )
            )
            facts[product_id] = RuntimeProductFact(
                product_id=product_id,
                image_url=row["image_url"],
                usage_raw=row["usage_raw"],
                precautions_raw=row["precautions_raw"],
                price_observed_at=str(row["price_observed_at"]),
            )
            attributions[product_id] = tuple(
                RuntimeIngredientAttribution(
                    ingredient_key=str(label["ingredient_key"]),
                    display_name=str(label["korean_name"]),
                    position=int(entry["position"]),
                    axes=tuple(value / divisor for value in vector),
                    review_status=str(label["review_status"]),
                    revision_id=str(label["revision_id"]),
                    evidence_summary=str(label["evidence_summary"]),
                    evidence_urls=tuple(json.loads(str(label["evidence_urls_json"]))),
                    note=str(label["note"]),
                )
                for entry, label, vector in raw_attributions
            )

        rule_keys: dict[tuple[str, str], set[str]] = defaultdict(set)
        for row in connection.execute(
            "SELECT rule_kind,group_key,observed_key "
            "FROM ingredient_rule_observed_keys ORDER BY rule_kind,group_key,observed_key"
        ):
            rule_keys[(str(row["rule_kind"]), str(row["group_key"]))].add(
                str(row["observed_key"])
            )
        return RuntimeCatalog(
            products=tuple(products),
            product_facts=facts,
            attributions=attributions,
            rule_observed_keys={key: frozenset(value) for key, value in rule_keys.items()},
            recommender_config=settings,
            manifest=manifest,
        )
    finally:
        connection.close()
