"""Validation and real-snapshot checks for the completed G2.5 freeze."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from cosmetic.preprocess.ingredient_labels import AxisScores, IngredientLabel
from cosmetic.preprocess.ingredient_review_finalize import (
    DispositionRow,
    _frozen_labels,
    _load_machine_audit,
    _validate_decisions,
    _validate_machine_manifest,
    build_ingredient_review_freeze,
    load_dispositions,
    load_evidence_review,
    load_finalize_policy,
    write_ingredient_review_freeze,
)
from cosmetic.preprocess.ingredient_identity import file_sha256


def _decision(**changes):
    payload = {
        "ingredient_key": "시험성분",
        "review_phase": "D0",
        "machine_row_sha256": "a" * 64,
        "disposition": "revise_score",
        "canonical_key": "시험성분",
        "role": "active",
        "oiliness": 0.0,
        "redness": 0.0,
        "acne": 0.2,
        "sensitivity": 0.0,
        "pore": 0.0,
        "pigment": 0.0,
        "aging": 0.0,
        "evidence_level": "clinical_ingredient",
        "evidence_urls": ("https://pubmed.ncbi.nlm.nih.gov/1/",),
        "evidence_summary": "사람 국소 vehicle 대조에서 직접 축을 확인했다.",
        "reviewer": "reviewer",
        "reviewed_at": "2026-08-13T00:00:00+09:00",
        "revision_id": "g25-test",
        "note": "시험 판정",
    }
    payload.update(changes)
    return payload


def test_score_decision_requires_primary_human_topical_evidence() -> None:
    with pytest.raises(ValidationError, match="human topical evidence"):
        DispositionRow.model_validate(
            _decision(evidence_level="mechanistic")
        )
    with pytest.raises(ValidationError, match="primary-source URLs"):
        DispositionRow.model_validate(_decision(evidence_urls=()))


def test_no_score_decision_requires_blank_axes() -> None:
    with pytest.raises(ValidationError, match="leave every axis blank"):
        DispositionRow.model_validate(_decision(disposition="remove_score"))
    payload = _decision(
        disposition="remove_score",
        canonical_key="",
        role=None,
        evidence_level="none",
        evidence_urls=(),
        **{axis: None for axis in AxisScores.model_fields},
    )
    assert DispositionRow.model_validate(payload).disposition == "remove_score"


def test_frozen_view_excludes_domain_prior_and_zero_rows() -> None:
    root = Path(__file__).parents[1]
    policy = load_finalize_policy(root / "config" / "ingredient_review_finalize.yaml")
    source = {
        "prior": IngredientLabel(
            ingredient_key="prior",
            korean_name="prior",
            role="active",
            axes=AxisScores(acne=0.5),
            confidence=0.2,
            evidence_source="domain_prior",
        ),
        "zero": IngredientLabel(
            ingredient_key="zero",
            korean_name="zero",
            role="active",
            axes=AxisScores(),
            confidence=0.2,
            evidence_source="aihub_text",
        ),
        "kept": IngredientLabel(
            ingredient_key="kept",
            korean_name="kept",
            role="active",
            axes=AxisScores(aging=0.2),
            confidence=0.2,
            evidence_source="aihub_text",
        ),
    }
    labels = _frozen_labels(source, (), policy)
    assert [label.ingredient_key for label in labels] == ["kept"]


def test_machine_manifest_rejects_a_stale_source_input(tmp_path: Path) -> None:
    paths = {}
    for name in (
        "machine_audit",
        "machine_queue",
        "identity_csv",
        "products_parquet",
        "products_manifest",
        "source_labels",
        "survey",
        "recommender",
        "fixtures",
    ):
        path = tmp_path / name
        path.write_text(name, encoding="utf-8")
        paths[name] = path
    output_names = {
        "audit_json": "machine_audit",
        "queue_csv": "machine_queue",
        "identity_csv": "identity_csv",
    }
    input_names = {
        "products_parquet": "products_parquet",
        "products_manifest": "products_manifest",
        "labels": "source_labels",
        "survey": "survey",
        "recommender": "recommender",
        "fixtures": "fixtures",
    }
    manifest = {
        "contract_version": "ingredient-g25-machine-manifest-v1",
        "output_sha256": {
            key: file_sha256(paths[value]) for key, value in output_names.items()
        },
        "input_sha256": {
            key: file_sha256(paths[value]) for key, value in input_names.items()
        },
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    paths["machine_manifest"] = manifest_path
    _validate_machine_manifest(paths)
    paths["source_labels"].write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="stale G2.5 machine input SHA"):
        _validate_machine_manifest(paths)


def test_evidence_table_must_match_disposition_scores() -> None:
    root = Path(__file__).parents[1]
    audit = _load_machine_audit(
        root / "data" / "processed" / "ingredient_g25_priority_audit.json"
    )
    decisions = load_dispositions(
        root / "data" / "external" / "ingredient_g25_dispositions.csv"
    )
    evidence = list(
        load_evidence_review(
            root / "data" / "external" / "ingredient_g25_evidence_review.csv"
        )
    )
    score_index = next(
        index for index, row in enumerate(evidence)
        if row.disposition == "revise_score"
    )
    evidence[score_index] = evidence[score_index].model_copy(
        update={"proposed_scores_json": AxisScores(acne=0.9)}
    )
    with pytest.raises(ValueError, match="evidence score differs"):
        _validate_decisions(audit, decisions, evidence)


def test_identity_blocked_keeps_canonical_identity_blank() -> None:
    root = Path(__file__).parents[1]
    decisions = load_dispositions(
        root / "data" / "external" / "ingredient_g25_dispositions.csv"
    )
    blocked = [row for row in decisions if row.disposition == "identity_blocked"]
    assert len(blocked) == 1
    assert blocked[0].canonical_key == ""
    assert blocked[0].role is None


@pytest.fixture(scope="module")
def real_freeze():
    return build_ingredient_review_freeze()


def test_real_freeze_closes_every_g25_decision(real_freeze) -> None:
    audit = real_freeze.audit
    assert audit.disposition_rows == 225
    assert audit.evidence_review_rows == 225
    assert sum(audit.disposition_counts.values()) == 225
    assert audit.phase_counts == {"D0": 91, "D1": 51, "D2": 54, "U0": 29}
    assert audit.nonzero_domain_prior_before == 196
    assert audit.nonzero_domain_prior_after == 0
    assert audit.zero_axis_labels_after == 0
    assert audit.products == 1439
    assert audit.recommendation_cases == 34
    assert audit.hard_filter_violations == 0
    assert isinstance(real_freeze.producer_dirty, bool)


def test_freeze_writer_is_byte_deterministic(real_freeze, tmp_path: Path) -> None:
    policy = real_freeze.policy.model_copy(
        update={
            "outputs": real_freeze.policy.outputs.model_copy(
                update={
                    "frozen_labels": "data/processed/labels.jsonl",
                    "final_audit": "data/processed/audit.json",
                    "freeze_manifest": "data/processed/manifest.json",
                }
            )
        }
    )
    result = real_freeze.model_copy(update={"policy": policy})
    first = write_ingredient_review_freeze(result, tmp_path)
    first_bytes = {name: path.read_bytes() for name, path in first.items()}
    second = write_ingredient_review_freeze(result, tmp_path)
    assert {name: path.read_bytes() for name, path in second.items()} == first_bytes
    manifest = json.loads(first["freeze_manifest"].read_text(encoding="utf-8"))
    assert manifest["handoff_ready"] is (not real_freeze.producer_dirty)


def test_freeze_writer_rejects_input_output_collision(real_freeze) -> None:
    policy = real_freeze.policy.model_copy(
        update={
            "outputs": real_freeze.policy.outputs.model_copy(
                update={"frozen_labels": "data/processed/products.parquet"}
            )
        }
    )
    result = real_freeze.model_copy(update={"policy": policy})
    with pytest.raises(ValueError, match="output overlaps an input"):
        write_ingredient_review_freeze(result, Path(__file__).parents[1])
