from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from pydantic import ValidationError

from cosmetic.preprocess.ingredient_knowledge import normalize_identity
from cosmetic.preprocess.products_handoff import (
    EXPECTED_MANIFEST_FIELDS,
    EXPECTED_PARQUET_COLUMNS,
    INPUT_SHA256_KEYS,
    PARQUET_SCHEMA,
    ProductsManifest,
    _price,
    _guard_policy_hash,
    build_products_handoff,
    load_products_handoff_policy,
    write_products_handoff,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_COMMIT = "1" * 40


@pytest.fixture(scope="module")
def builds():
    with patch(
        "cosmetic.preprocess.products_handoff._git_metadata",
        return_value=(TEST_COMMIT, False),
    ):
        first = build_products_handoff(PROJECT_ROOT)
        second = build_products_handoff(PROJECT_ROOT)
    return first, second


def test_contract_has_exact_27_columns_and_32_manifest_fields() -> None:
    policy = load_products_handoff_policy(PROJECT_ROOT / "config/products_handoff.yaml")
    assert policy.schema_version == "products-handoff-1.1.0"
    assert len(PARQUET_SCHEMA) == EXPECTED_PARQUET_COLUMNS == 27
    assert len(ProductsManifest.model_fields) == EXPECTED_MANIFEST_FIELDS == 32
    assert PARQUET_SCHEMA.names == [
        "product_id",
        "product_group_id",
        "bundle_type",
        "name",
        "brand",
        "category",
        "category_key",
        "category_keys",
        "price_sale",
        "price_original",
        "price_observed_at",
        "volume_raw",
        "url",
        "image_url",
        "ingredients_raw",
        "main_ingredients_raw",
        "component_ingredients",
        "component_split_status",
        "component_warnings",
        "usage_raw",
        "precautions_raw",
        "functional_claims_raw",
        "detail_parser_version",
        "article_parser_version",
        "ingredient_parse_complete",
        "main_ingredient_tokens",
        "ingredient_parse_warnings",
    ]
    assert pa.types.is_timestamp(PARQUET_SCHEMA.field("price_observed_at").type)
    assert PARQUET_SCHEMA.field("price_observed_at").type.tz == "UTC"


def test_real_g2_build_matches_independent_eligibility_oracle(builds) -> None:
    first, _ = builds
    manifest = first.manifest
    assert manifest.source_products == 1896
    assert manifest.eligible_products == 1640
    assert manifest.scope_final_groups == 1638
    assert manifest.parquet_rows == 1439
    assert manifest.partially_filtered_groups == 37
    assert manifest.category_counts == {
        "cream": 468,
        "essence_serum_ampoule": 549,
        "lotion": 169,
        "skin_toner": 253,
    }
    assert manifest.excluded_product_counts_by_reason == {
        "late_unavailable": 1,
        "legal_non_cosmetic_medical_device": 2,
        "legal_non_cosmetic_quasi_drug": 7,
        "user_approved_collection_blocked": 1,
        "user_approved_multi_option_listing": 2,
        "bundle_option_variant": 65,
        "component_split_unusable": 70,
        "cross_product_component_not_split": 81,
        "ingredient_parse_incomplete": 27,
    }
    assert manifest.fully_excluded_group_counts_by_reason == {
        "late_unavailable": 1,
        "legal_non_cosmetic_medical_device": 2,
        "legal_non_cosmetic_quasi_drug": 6,
        "user_approved_collection_blocked": 1,
        "user_approved_multi_option_listing": 1,
        "bundle_option_variant": 58,
        "component_split_unusable": 52,
        "cross_product_component_not_split": 53,
        "ingredient_parse_incomplete": 22,
        "multiple_product_reasons": 3,
    }
    assert manifest.diagnostic_counts == {
        "article_missing": 2,
        "article_parse_complete": 1698,
        "article_parse_incomplete": 196,
        "post_main_parse_complete": 1798,
        "post_main_parse_incomplete": 98,
        "eligible_parse_complete": 1640,
        "eligible_parse_incomplete_excluded": 27,
        "representative_unit_price_groups": 1368,
        "representative_fallback_groups": 71,
        "representative_changed_groups": 30,
        "vocabulary_keys": 25549,
    }
    assert len(manifest.input_sha256) == 15
    assert manifest.input_sha256["detail_raw_envelopes"] == (
        "c1a7d9ee0956e25094cb08f50f23cf5959ef290bb13d196124d1487939736a35"
    )
    assert manifest.created_at == "2026-08-11T03:56:21.192700Z"


def test_parquet_roundtrip_tokens_reselection_and_full_group_exclusion(builds) -> None:
    first, _ = builds
    table = pq.read_table(pa.BufferReader(first.parquet_bytes))
    assert table.schema == PARQUET_SCHEMA
    assert table.num_rows == 1439
    assert all(count == 0 for count in first.manifest.column_null_counts.values())
    rows = {row["product_id"]: row for row in table.to_pylist()}
    normal = rows["A000000261442"]
    assert normal["main_ingredient_tokens"][0] == {
        "position": 1,
        "token": "정제수",
        "normalized_key": "정제수",
    }
    for row in rows.values():
        tokens = row["main_ingredient_tokens"]
        assert [token["position"] for token in tokens] == list(
            range(1, len(tokens) + 1)
        )
        assert all(
            token["normalized_key"] == normalize_identity(token["token"])
            for token in tokens
        )
        assert row["ingredient_parse_complete"] is True
        assert row["category_keys"][0] == row["category_key"]

    # A digit at the end of one ingredient does not make the following list
    # separator part of ``1,2-헥산다이올``.  These are the six observed cases.
    numeric_boundaries = {
        "A000000229789": (6, "메틸글루세스-20"),
        "A000000212009": (5, "메틸글루세스-20"),
        "A000000238244": (5, "메틸글루세스-20"),
        "B000000187886": (10, "메틸글루세스-20"),
        "A000000214287": (5, "폴리글리세린-3"),
        "A000000208896": (30, "폴리쿼터늄-51"),
    }
    for product_id, (position, left) in numeric_boundaries.items():
        tokens = rows[product_id]["main_ingredient_tokens"]
        assert tokens[position - 1]["token"] == left
        assert tokens[position]["token"] == "1,2-헥산다이올"

    # The pre-eligibility representative A258833 is unusable; selection must
    # be repeated inside the surviving members.
    group_rows = [
        row
        for row in rows.values()
        if row["product_group_id"] == "pg_a41b9de65c076fd79bcf711b"
    ]
    assert [row["product_id"] for row in group_rows] == ["A000000254908"]

    # The approved Belif group is a scope group but has no recommendation row.
    assert not any(
        row["product_group_id"] == "pg_e3888a67380785f9a89b6838"
        for row in rows.values()
    )


def test_same_clean_commit_and_inputs_are_byte_deterministic(builds) -> None:
    first, second = builds
    assert first.parquet_bytes == second.parquet_bytes
    assert first.manifest_bytes == second.manifest_bytes
    assert first.manifest.parquet_sha256 == second.manifest.parquet_sha256


def test_manifest_invariants_fail_closed() -> None:
    column_dtypes = {field.name: str(field.type) for field in PARQUET_SCHEMA}
    column_null_counts = {field.name: 0 for field in PARQUET_SCHEMA}
    column_null_rates = {field.name: 0.0 for field in PARQUET_SCHEMA}
    payload = {
        "schema_version": "products-handoff-1.1.0",
        "created_at": "2026-08-11T00:00:00Z",
        "producer_commit": TEST_COMMIT,
        "producer_dirty": False,
        "input_sha256": {key: "7" * 64 for key in INPUT_SHA256_KEYS},
        "row_grain": "product_group_eligible_representative",
        "parquet_sha256": "2" * 64,
        "decision_csv_sha256": "3" * 64,
        "scope_run_id": "scope_test",
        "scope_row_set_sha256": "4" * 64,
        "scope_input_fingerprint": "5" * 64,
        "scope_policy_version": "v1",
        "scope_implementation_sha256": "6" * 64,
        "decision_mode": "candidate_review",
        "decisions_complete": True,
        "expected_counts_match": True,
        "ready_for_collection": True,
        "source_products": 2,
        "eligible_products": 2,
        "scope_final_groups": 2,
        "parquet_rows": 1,
        "partially_filtered_groups": 0,
        "category_counts": {"cream": 1},
        "excluded_product_counts_by_reason": {"x": 1},
        "fully_excluded_group_counts_by_reason": {"x": 1},
        "diagnostic_counts": {},
        "column_dtypes": column_dtypes,
        "column_null_counts": column_null_counts,
        "column_null_rates": column_null_rates,
        "reviews_included": False,
        "local_images_included": False,
        "reproduction_command": "python build.py",
    }
    with pytest.raises(ValidationError, match="product exclusion invariant"):
        ProductsManifest.model_validate(payload)


def test_manifest_rejects_malformed_provenance_and_negative_counts(builds) -> None:
    first, _ = builds
    payload = first.manifest.model_dump(mode="json")
    payload["created_at"] = "not-a-time"
    with pytest.raises((ValidationError, ValueError), match="created_at"):
        ProductsManifest.model_validate(payload)

    payload = first.manifest.model_dump(mode="json")
    payload["input_sha256"] = {}
    with pytest.raises(ValidationError, match="exact 15-key"):
        ProductsManifest.model_validate(payload)

    payload = first.manifest.model_dump(mode="json")
    payload["partially_filtered_groups"] = -1
    with pytest.raises(ValidationError):
        ProductsManifest.model_validate(payload)


@pytest.mark.parametrize(
    "command",
    [
        "python C:/Users/example/build.py",
        r"python C:\Users\example\build.py",
        "python /home/example/build.py",
        "python build.py --project-root=/tmp/project",
        r"python \\server\share\build.py",
    ],
)
def test_manifest_rejects_absolute_paths_inside_reproduction_command(
    builds, command: str
) -> None:
    first, _ = builds
    payload = first.manifest.model_dump(mode="json")
    payload["reproduction_command"] = command
    with pytest.raises(ValidationError, match="absolute path"):
        ProductsManifest.model_validate(payload)


def test_policy_rejects_reordered_exclusion_priority(tmp_path: Path) -> None:
    source = yaml.safe_load(
        (PROJECT_ROOT / "config/products_handoff.yaml").read_text(encoding="utf-8")
    )
    source["exclusion_priority"] = list(reversed(source["exclusion_priority"]))
    target = tmp_path / "products_handoff.yaml"
    target.write_text(yaml.safe_dump(source, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValidationError, match="exclusion_priority order"):
        load_products_handoff_policy(target)


def test_build_rejects_colliding_output_paths(tmp_path: Path) -> None:
    source = yaml.safe_load(
        (PROJECT_ROOT / "config/products_handoff.yaml").read_text(encoding="utf-8")
    )
    source["outputs"]["manifest"] = source["outputs"]["parquet"]
    target = PROJECT_ROOT / "config/.products_handoff_collision_test.yaml"
    try:
        target.write_text(yaml.safe_dump(source, allow_unicode=True), encoding="utf-8")
        with patch(
            "cosmetic.preprocess.products_handoff._git_metadata",
            return_value=(TEST_COMMIT, False),
        ), pytest.raises(ValueError, match="distinct"):
            build_products_handoff(PROJECT_ROOT, config_path=target)
    finally:
        target.unlink(missing_ok=True)


def test_build_rejects_dirty_producer_tree() -> None:
    with patch(
        "cosmetic.preprocess.products_handoff._git_metadata",
        return_value=(TEST_COMMIT, True),
    ), pytest.raises(ValueError, match="clean producer"):
        build_products_handoff(PROJECT_ROOT)


def test_build_rejects_policy_changed_during_build() -> None:
    source = (PROJECT_ROOT / "config/products_handoff.yaml").read_text(encoding="utf-8")
    target = PROJECT_ROOT / "config/.products_handoff_mutation_test.yaml"
    from cosmetic.preprocess import products_handoff as module

    original = module._serialize_parquet

    def mutate_policy(rows, policy):
        target.write_text(source + "\n", encoding="utf-8")
        return original(rows, policy)

    try:
        target.write_text(source, encoding="utf-8")
        with patch(
            "cosmetic.preprocess.products_handoff._git_metadata",
            return_value=(TEST_COMMIT, False),
        ), patch(
            "cosmetic.preprocess.products_handoff._serialize_parquet",
            side_effect=mutate_policy,
        ), pytest.raises(ValueError, match="policy changed during build"):
            build_products_handoff(PROJECT_ROOT, config_path=target)
    finally:
        target.unlink(missing_ok=True)


@pytest.mark.parametrize("payload_kind", ["parquet", "manifest"])
def test_writer_rejects_forged_build_bytes(builds, payload_kind: str) -> None:
    first, _ = builds
    forged = (
        replace(first, parquet_bytes=first.parquet_bytes + b"x")
        if payload_kind == "parquet"
        else replace(first, manifest_bytes=first.manifest_bytes + b"\n")
    )
    with pytest.raises(ValueError, match="bytes do not match"):
        write_products_handoff(PROJECT_ROOT, forged)


@pytest.mark.parametrize("value", [True, 1.9, "1000"])
def test_representative_price_rejects_non_integer_source(value) -> None:
    class Row:
        source_product_id = "A1"

    with pytest.raises(ValueError, match="strict integer"):
        _price(Row(), {"price_sale": value, "price_original": 2000})


def test_guard_hash_ignores_question_copy_but_not_guard_keys(tmp_path: Path) -> None:
    base = {
        "questions": [{"text": "old"}],
        "avoid_groups": {"fragrance": {"ingredients": ["향료", "리모넨"]}},
        "safety_exclusions": {
            "pregnant_or_nursing": {"ingredients": ["레티놀"]}
        },
    }
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    third = tmp_path / "third.yaml"
    first.write_text(yaml.safe_dump(base, allow_unicode=True), encoding="utf-8")
    changed_copy = {**base, "questions": [{"text": "new"}]}
    second.write_text(
        yaml.safe_dump(changed_copy, allow_unicode=True), encoding="utf-8"
    )
    changed_guard = json.loads(json.dumps(base, ensure_ascii=False))
    changed_guard["avoid_groups"]["fragrance"]["ingredients"].append("유제놀")
    third.write_text(
        yaml.safe_dump(changed_guard, allow_unicode=True), encoding="utf-8"
    )
    assert _guard_policy_hash(first) == _guard_policy_hash(second)
    assert _guard_policy_hash(first) != _guard_policy_hash(third)
