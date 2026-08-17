"""G4 contract tests: strict wire input, conservative conversion and joining."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from cosmetic.recommender.input_adapter import (
    SafetyAnswerRequiredError,
    adapt_photo,
    resolve_user_profile,
)
from cosmetic.recommender.input_contract import (
    AdaptedSurvey,
    G4InputEnvelope,
    ResolvedUserProfile,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _normal() -> dict:
    return _fixture("g4_input_normal.json")


def test_normal_fixture_resolves_to_ready_profile() -> None:
    result = resolve_user_profile(_normal())

    assert result.recommendation_status == "ready"
    assert result.status_reasons == ()
    assert result.profile.image_quality == pytest.approx(0.9)
    assert result.profile.oiliness == pytest.approx(0.8)
    assert result.profile.acne == pytest.approx(0.25)
    assert result.profile.pigment is None
    assert result.profile.rule_weights()["pigment"] == pytest.approx(0.0)
    assert result.preferences.sensitivity == pytest.approx(0.5)
    assert result.preferences.avoid_groups == ("fragrance",)
    assert result.preferences.budget_max == 30000
    assert result.habitual_context.classification == "oily"
    assert not result.oiliness_context_conflict
    assert not result.fallback_used


def test_low_quality_fixture_requests_retake_without_survey_fallback() -> None:
    result = resolve_user_profile(_fixture("g4_input_low_quality.json"))

    assert result.recommendation_status == "retake"
    assert result.status_reasons == ("photo_capture_quality_below_threshold",)
    assert result.profile.image_quality == pytest.approx(0.3)
    assert result.profile.oiliness == pytest.approx(0.3)
    assert result.habitual_context.classification == "dry"
    assert result.photo_quality_reasons == ("unaligned",)
    assert "photo_retake_required" in result.warnings
    assert not result.fallback_used


def test_missing_required_fixture_is_rejected() -> None:
    with pytest.raises(ValidationError, match="quality"):
        G4InputEnvelope.model_validate(_fixture("g4_input_missing_required.json"))


def test_timezone_naive_capture_is_rejected() -> None:
    payload = _normal()
    payload["photo"]["payload"]["captured_at"] = "2026-08-13T09:00:00"
    with pytest.raises(ValidationError):
        resolve_user_profile(payload)


def test_photo_and_survey_ids_must_match() -> None:
    payload = _normal()
    payload["survey"]["analysis_id"] = "047470b1-b4ec-429e-9fcc-3ac18db4c284"
    with pytest.raises(ValueError, match="photo/survey analysis_id mismatch") as exc_info:
        resolve_user_profile(payload)
    assert payload["photo"]["payload"]["analysis_id"] not in str(exc_info.value)
    assert payload["survey"]["analysis_id"] not in str(exc_info.value)


@pytest.mark.parametrize("field", ["producer", "preprocess", "acne", "dry_oily"])
def test_unknown_artifact_hash_is_rejected(field: str) -> None:
    payload = _normal()
    payload["photo"]["artifact_sha256"][field] = "0" * 64
    with pytest.raises(ValueError, match=f"artifact_sha256.{field} mismatch"):
        resolve_user_profile(payload)


@pytest.mark.parametrize(
    "path,value",
    [
        (("contract_version",), "g4-input-0.9"),
        (("photo", "contract_version"), "legacy-photo"),
        (("photo", "payload", "schema_version"), "2.0"),
        (("photo", "payload", "source"), "demo_heuristic"),
    ],
)
def test_unknown_contract_or_source_is_rejected(path: tuple[str, ...], value: str) -> None:
    payload = _normal()
    target = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValidationError):
        resolve_user_profile(payload)


def test_unknown_wire_field_is_rejected() -> None:
    payload = _normal()
    payload["photo"]["payload"]["photo"]["acne"]["acne_scoree"] = 0.5
    with pytest.raises(ValidationError):
        resolve_user_profile(payload)


def test_numeric_strings_and_nan_are_rejected() -> None:
    grade_as_text = _normal()
    grade_as_text["photo"]["payload"]["photo"]["acne"]["grade"] = "0"
    with pytest.raises(ValidationError):
        resolve_user_profile(grade_as_text)

    nan_probability = _normal()
    nan_probability["photo"]["payload"]["photo"]["acne"]["probs"][0] = float("nan")
    with pytest.raises(ValidationError):
        resolve_user_profile(nan_probability)


def test_acne_probability_sum_and_argmax_are_checked() -> None:
    bad_sum = _normal()
    bad_sum["photo"]["payload"]["photo"]["acne"]["probs"] = [0.8, 0.1, 0.05, 0.0]
    with pytest.raises(ValueError, match="probabilities must sum to 1"):
        resolve_user_profile(bad_sum)

    bad_argmax = _normal()
    bad_argmax["photo"]["payload"]["photo"]["acne"]["probs"] = [0.1, 0.8, 0.05, 0.05]
    with pytest.raises(ValueError, match="acne grade/probs mismatch"):
        resolve_user_profile(bad_argmax)


def test_acne_name_and_description_are_exact() -> None:
    payload = _normal()
    payload["photo"]["payload"]["photo"]["acne"]["grade_desc"] = "None"
    with pytest.raises(ValueError, match="acne.grade_desc mismatch"):
        resolve_user_profile(payload)


@pytest.mark.parametrize(
    "grade,name,description,score",
    [
        (0, "Grade 0", "Mild", 0.25),
        (1, "Grade 1", "Moderate", 0.50),
        (2, "Grade 2", "Severe", 0.75),
        (3, "Grade 3", "Very Severe", 1.00),
    ],
)
def test_acne_grade_mapping_is_explicit(
    grade: int, name: str, description: str, score: float
) -> None:
    payload = _normal()["photo"]
    acne = payload["payload"]["photo"]["acne"]
    acne.update(
        {
            "grade": grade,
            "grade_name": name,
            "grade_desc": description,
            "probs": [1.0 if index == grade else 0.0 for index in range(4)],
        }
    )
    assert adapt_photo(payload).profile.acne == pytest.approx(score)


def test_dry_oily_label_confidence_and_sum_are_checked() -> None:
    bad_label = _normal()
    bad_label["photo"]["payload"]["photo"]["dry_oily"]["label"] = "dry"
    with pytest.raises(ValueError, match="dry_oily.label mismatch"):
        resolve_user_profile(bad_label)

    bad_confidence = _normal()
    bad_confidence["photo"]["payload"]["photo"]["dry_oily"]["confidence"] = 0.7
    with pytest.raises(ValueError, match="confidence"):
        resolve_user_profile(bad_confidence)


def test_model_frame_counts_must_match_capture() -> None:
    payload = _normal()
    payload["photo"]["payload"]["photo"]["dry_oily"]["frames"] = 4
    with pytest.raises(ValueError, match="capture/dry_oily frames mismatch"):
        resolve_user_profile(payload)


def test_classifier_confidence_is_not_image_quality() -> None:
    payload = _normal()
    dry_oily = payload["photo"]["payload"]["photo"]["dry_oily"]
    dry_oily.update(
        {
            "confidence": 0.51,
            "dry_probability": 0.49,
            "oily_probability": 0.51,
        }
    )
    result = resolve_user_profile(payload)
    assert result.profile.image_quality == pytest.approx(0.9)


@pytest.mark.parametrize(
    "score,status,reasons,error",
    [
        (0.4, "pass", [], "quality status/score mismatch"),
        (0.9, "retake", ["blur"], "quality status/score mismatch"),
        (0.9, "pass", ["blur"], "passing quality"),
        (0.3, "retake", [], "retake quality"),
    ],
)
def test_independent_quality_status_score_and_reasons_are_consistent(
    score: float,
    status: str,
    reasons: list[str],
    error: str,
) -> None:
    payload = _normal()
    payload["photo"]["quality"].update(
        {"score": score, "status": status, "reasons": reasons}
    )
    with pytest.raises(ValueError, match=error):
        resolve_user_profile(payload)


def test_unaligned_or_incomplete_capture_cannot_be_declared_passing() -> None:
    unaligned = _normal()
    unaligned["photo"]["payload"]["capture"]["fullface_status"] = (
        "ok_unaligned_fallback"
    )
    with pytest.raises(ValueError, match="cannot pass"):
        resolve_user_profile(unaligned)

    incomplete = _normal()
    incomplete["photo"]["payload"]["capture"]["frames"] = 4
    incomplete["photo"]["payload"]["photo"]["acne"]["frames"] = 4
    incomplete["photo"]["payload"]["photo"]["dry_oily"]["frames"] = 4
    with pytest.raises(ValueError, match="cannot pass"):
        resolve_user_profile(incomplete)


def test_retake_quality_must_explain_capture_failures() -> None:
    unaligned = _fixture("g4_input_low_quality.json")
    unaligned["photo"]["quality"]["reasons"] = ["blur"]
    with pytest.raises(ValueError, match="must declare unaligned"):
        resolve_user_profile(unaligned)

    incomplete = _fixture("g4_input_low_quality.json")
    incomplete["photo"]["payload"]["capture"]["frames"] = 4
    incomplete["photo"]["payload"]["photo"]["acne"]["frames"] = 4
    incomplete["photo"]["payload"]["photo"]["dry_oily"]["frames"] = 4
    incomplete["photo"]["quality"]["reasons"] = [
        "unaligned",
        "insufficient_frames",
    ]
    assert resolve_user_profile(incomplete).recommendation_status == "retake"


def test_safety_question_is_required_and_decline_fails_closed() -> None:
    missing = _normal()
    del missing["survey"]["safety_status"]
    with pytest.raises(ValidationError):
        resolve_user_profile(missing)

    declined = _normal()
    declined["survey"]["safety_status"] = ["decline"]
    with pytest.raises(SafetyAnswerRequiredError):
        resolve_user_profile(declined)


@pytest.mark.parametrize("field", ["avoid_groups", "safety_status"])
def test_none_choice_must_be_selected_alone(field: str) -> None:
    payload = _normal()
    other = "fragrance" if field == "avoid_groups" else "pregnant_or_nursing"
    payload["survey"][field] = ["none", other]
    with pytest.raises(ValidationError):
        resolve_user_profile(payload)


def test_safety_flags_and_category_are_mapped_without_defaults() -> None:
    payload = _normal()
    payload["survey"]["safety_status"] = [
        "pregnant_or_nursing",
        "under_dermatological_care",
    ]
    payload["survey"]["routine_step"] = "serum"
    result = resolve_user_profile(payload)
    assert result.preferences.pregnant_or_nursing
    assert result.preferences.under_dermatological_care
    assert result.preferences.categories == ("serum",)


def test_severe_symptoms_block_and_mild_symptoms_warn() -> None:
    severe = _normal()
    severe["survey"]["current_symptoms"] = "severe"
    blocked = resolve_user_profile(severe)
    assert blocked.recommendation_status == "blocked"
    assert blocked.status_reasons == ("severe_current_symptoms",)

    mild = _normal()
    mild["survey"]["current_symptoms"] = "mild_irritation"
    warned = resolve_user_profile(mild)
    assert warned.recommendation_status == "ready"
    assert "mild_current_irritation" in warned.warnings


def test_severe_symptoms_take_priority_over_photo_retake() -> None:
    payload = _fixture("g4_input_low_quality.json")
    payload["survey"]["current_symptoms"] = "severe"

    result = resolve_user_profile(payload)

    assert result.recommendation_status == "blocked"
    assert result.status_reasons == ("severe_current_symptoms",)
    assert result.photo_quality_reasons == ("unaligned",)


def test_missing_and_unknown_habitual_answers_stay_distinct() -> None:
    missing = _normal()
    del missing["survey"]["post_cleanse_feel"]
    del missing["survey"]["later_oiliness"]
    missing_result = resolve_user_profile(missing)
    assert missing_result.habitual_context.post_cleanse_feel == "not_answered"
    assert missing_result.habitual_context.later_oiliness == "not_answered"

    unknown = _normal()
    unknown["survey"]["post_cleanse_feel"] = "unknown"
    unknown["survey"]["later_oiliness"] = "unknown"
    unknown_result = resolve_user_profile(unknown)
    assert unknown_result.habitual_context.post_cleanse_feel == "unknown"
    assert unknown_result.habitual_context.later_oiliness == "unknown"


def test_habitual_context_never_overwrites_photo_oiliness() -> None:
    payload = _normal()
    payload["survey"]["post_cleanse_feel"] = "whole_face_tight"
    payload["survey"]["later_oiliness"] = "almost_none"
    before = copy.deepcopy(payload["photo"]["payload"]["photo"]["dry_oily"])

    result = resolve_user_profile(payload)

    assert result.habitual_context.classification == "dry"
    assert result.oiliness_context_conflict
    assert result.profile.oiliness == pytest.approx(before["oily_probability"])
    assert not result.fallback_used


def test_normal_habitual_class_conflicts_with_current_oily_photo() -> None:
    payload = _normal()
    payload["survey"]["post_cleanse_feel"] = "comfortable"
    payload["survey"]["later_oiliness"] = "comfortable_slight"

    result = resolve_user_profile(payload)

    assert result.habitual_context.classification == "normal"
    assert result.oiliness_context_conflict


def test_whole_face_answers_preserve_included_spatial_meaning() -> None:
    payload = _normal()
    payload["survey"]["post_cleanse_feel"] = "whole_face_tight"
    payload["survey"]["later_oiliness"] = "whole_face"

    context = resolve_user_profile(payload).habitual_context

    assert context.cheeks_dry
    assert context.t_zone_oily


def test_resolved_profile_drops_subject_id_and_raw_safety_enums() -> None:
    payload = _normal()
    payload["photo"]["payload"]["subject_id"] = "member-123"
    result = resolve_user_profile(payload).model_dump(mode="json")

    assert "subject_id" not in result
    assert "current_symptoms" not in result
    assert "safety_status" not in result
    assert result["preferences"]["pregnant_or_nursing"] is False
    assert result["preferences"]["under_dermatological_care"] is False


def test_validation_errors_hide_subject_and_safety_input_values() -> None:
    payload = _normal()
    payload["photo"]["payload"]["subject_id"] = "secret-member-123"
    payload["survey"]["safety_status"] = ["secret-health-answer"]

    with pytest.raises(ValidationError) as exc_info:
        resolve_user_profile(payload)

    message = str(exc_info.value)
    assert "secret-member-123" not in message
    assert "secret-health-answer" not in message


def test_only_ready_resolved_profile_exposes_recommendation_inputs() -> None:
    ready = resolve_user_profile(_normal())
    profile, preferences = ready.recommendation_inputs()
    assert profile == ready.profile
    assert preferences == ready.preferences

    retake = resolve_user_profile(_fixture("g4_input_low_quality.json"))
    with pytest.raises(ValueError, match="unless status is ready"):
        retake.recommendation_inputs()

    severe = _normal()
    severe["survey"]["current_symptoms"] = "severe"
    blocked = resolve_user_profile(severe)
    with pytest.raises(ValueError, match="unless status is ready"):
        blocked.recommendation_inputs()


def test_internal_join_objects_require_explicit_safety_completion_proof() -> None:
    assert AdaptedSurvey.model_fields["safety_answer_complete"].is_required()
    assert ResolvedUserProfile.model_fields["safety_answer_complete"].is_required()


def test_explicit_empty_policy_is_not_replaced_by_production_policy() -> None:
    with pytest.raises(KeyError):
        resolve_user_profile(_normal(), photo_config={})
    with pytest.raises(ValueError, match="current_symptoms policy"):
        resolve_user_profile(_normal(), survey_config={})


def test_survey_safety_policy_typo_fails_closed() -> None:
    from cosmetic.recommender.input_adapter import load_survey_v2_config

    policy = copy.deepcopy(load_survey_v2_config())
    policy["current_symptoms"]["severe"]["recommendation_status"] = "blockd"

    with pytest.raises(ValueError, match="current_symptoms.severe status mismatch"):
        resolve_user_profile(_normal(), survey_config=policy)


def test_unmeasured_pigment_cannot_form_a_matrix_case_id() -> None:
    result = resolve_user_profile(_normal())
    with pytest.raises(ValueError, match="case_id requires"):
        result.profile.case_id()
