"""Reproducible evidence check for the G4 boundary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.recommender.input_audit import (
    audit_g4_input_contract,
    resolve_project_path,
)


def test_real_g4_audit_checks_three_outcomes_and_artifact_lineage() -> None:
    result = audit_g4_input_contract(PROJECT_ROOT)

    assert result["stage"] == "G4"
    assert result["exit_code"] == 0
    assert result["observed_summary"] == {
        "fixtures": 3,
        "valid_fixtures": 2,
        "valid_fixture_required_missing": 0,
        "expected_rejections": 1,
        "normal_status": "ready",
        "normal_image_quality": 0.9,
        "normal_acne": 0.25,
        "normal_pigment": None,
        "low_quality_status": "retake",
        "low_quality_image_quality": 0.3,
        "low_quality_reasons": ["unaligned"],
        "g25_handoff_ready": True,
        "g3_read_only_load": True,
        "photo_survey_id_mismatches": 0,
        "network_requests": 0,
    }
    assert [sample["outcome"] for sample in result["samples"]] == [
        "ready",
        "retake",
        "rejected",
    ]
    assert result["input_sha256"]["artifact_acne"].startswith("01ee414d")
    assert result["input_sha256"]["artifact_dry_oily"].startswith("d1013aca")
    assert result["handoff_scope"] == "g4_adapter_contract_for_g5_development"
    assert result["runtime_photo_ingestion_ready"] is False
    assert result["trusted_wrapper_implemented"] is False
    assert result["quality_evaluator_implemented"] is False
    assert result["privacy"] == {
        "subject_id_preserved": False,
        "raw_safety_enum_preserved": False,
        "normalized_safety_flags_ephemeral": True,
        "manifest_contains_health_values": False,
        "payload_persisted_by_adapter": False,
    }
    serialized = json.dumps(result, ensure_ascii=False)
    assert "7f4c60f0-4f20-4f2f-9c71-43013fb0c8cd" not in serialized
    assert "b365700e-26cf-453e-b6dc-ab880fce6f38" not in serialized
    assert "pregnant_or_nursing" not in serialized
    assert "under_dermatological_care" not in serialized


@pytest.mark.parametrize("value", ["../outside.json", "C:/outside.json"])
def test_g4_audit_paths_cannot_escape_project(value: str) -> None:
    with pytest.raises(ValueError):
        resolve_project_path(PROJECT_ROOT, value)


def test_g4_audit_path_resolves_inside_project() -> None:
    assert resolve_project_path(PROJECT_ROOT, "config/photo_adapter.yaml") == (
        PROJECT_ROOT / Path("config/photo_adapter.yaml")
    ).resolve()
