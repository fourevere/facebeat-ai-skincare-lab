"""Strict G4 adapters from Jetson JSON to recommender domain objects.

The functions in this module are intentionally small and pure.  They validate
the producer payload, convert only values whose meaning has been approved, and
keep photo measurements separate from survey context.  They never run a model,
read a user image, recommend a product, or persist a response.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from cosmetic.common.paths import CONFIG_DIR
from cosmetic.recommender.input_contract import (
    AdaptedPhoto,
    AdaptedSurvey,
    G4InputEnvelope,
    HabitualSkinContext,
    PhotoInput,
    PhotoProvenance,
    ResolvedUserProfile,
    SurveyResponseV2,
)
from cosmetic.recommender.schema import (
    MIN_TRUSTED_IMAGE_QUALITY,
    SkinProfile,
    UserPreferences,
    bucket,
)

PHOTO_ADAPTER_CONFIG = CONFIG_DIR / "photo_adapter.yaml"
SURVEY_V2_CONFIG = CONFIG_DIR / "survey_contract_v2.yaml"


class SafetyAnswerRequiredError(ValueError):
    """Raised when the user declined the mandatory safety question."""


@lru_cache(maxsize=4)
def load_photo_adapter_config(path: Path | None = None) -> dict[str, Any]:
    """Load the approved model, grade and capture-gate policy."""

    target = path or PHOTO_ADAPTER_CONFIG
    payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    if payload.get("contract_version") != "photo-adapter-1.0.0":
        raise ValueError("unsupported photo adapter config")
    return payload


@lru_cache(maxsize=4)
def load_survey_v2_config(path: Path | None = None) -> dict[str, Any]:
    """Load survey-v2 answer mappings without duplicating ingredient rules."""

    target = path or SURVEY_V2_CONFIG
    payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    if payload.get("contract_version") != "survey-contract-2.0.0":
        raise ValueError("unsupported survey-v2 config")
    _validate_survey_policy(payload)
    return payload


def _validate_survey_policy(settings: Mapping[str, Any]) -> None:
    """Keep a typo in the safety policy from turning a block into ready."""

    expected_status = {
        "none": "ready",
        "mild_irritation": "ready",
        "severe": "blocked",
    }
    symptom_policy = settings.get("current_symptoms")
    if not isinstance(symptom_policy, Mapping):
        raise ValueError("current_symptoms policy must be a mapping")
    if set(symptom_policy) != set(expected_status):
        raise ValueError("current_symptoms policy keys mismatch")
    for symptom, status in expected_status.items():
        policy = symptom_policy[symptom]
        if not isinstance(policy, Mapping) or policy.get("recommendation_status") != status:
            raise ValueError(f"current_symptoms.{symptom} status mismatch")


def _require_equal(label: str, actual: object, expected: object) -> None:
    if actual != expected:
        raise ValueError(f"{label} mismatch: expected {expected!r}, got {actual!r}")


def _validate_artifacts(photo: PhotoInput, settings: Mapping[str, Any]) -> None:
    expected = {
        "producer": settings["producer"]["sha256"],
        "preprocess": settings["preprocess"]["sha256"],
        "acne": settings["models"]["acne"]["sha256"],
        "dry_oily": settings["models"]["dry_oily"]["sha256"],
    }
    supplied = photo.artifact_sha256.model_dump()
    for key, expected_hash in expected.items():
        _require_equal(f"artifact_sha256.{key}", supplied[key], expected_hash)


def _validate_photo_policy(settings: Mapping[str, Any]) -> None:
    """Fail if duplicated policy values drift into an unsafe combination."""

    expected_artifacts = {
        "producer": settings["producer"]["sha256"],
        "preprocess": settings["preprocess"]["sha256"],
        "acne": settings["models"]["acne"]["sha256"],
        "dry_oily": settings["models"]["dry_oily"]["sha256"],
    }
    payload = json.dumps(
        expected_artifacts,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    expected_model_version = "sha256:" + hashlib.sha256(payload).hexdigest()
    _require_equal("model_version", settings["model_version"], expected_model_version)

    policy = settings["quality"]
    threshold = float(policy["threshold"])
    if not math.isclose(threshold, MIN_TRUSTED_IMAGE_QUALITY):
        raise ValueError("quality threshold must match SkinProfile trust threshold")
    required_frames = int(policy["required_frames"])
    if required_frames < 1 or required_frames > 5:
        raise ValueError("quality required_frames must be in 1..5")
    reasons = list(policy["allowed_reasons"])
    if not reasons or len(reasons) != len(set(reasons)):
        raise ValueError("quality allowed_reasons must be non-empty and unique")


def _unique_argmax(values: tuple[float, ...], label: str) -> int:
    maximum = max(values)
    winners = [index for index, value in enumerate(values) if value == maximum]
    if len(winners) != 1:
        raise ValueError(f"{label} has no unique argmax")
    return winners[0]


def _validate_probability_sum(
    values: tuple[float, ...], *, label: str, tolerance: float
) -> None:
    if not math.isclose(sum(values), 1.0, rel_tol=0.0, abs_tol=tolerance):
        raise ValueError(f"{label} probabilities must sum to 1")


def _validate_measurements(photo: PhotoInput, settings: Mapping[str, Any]) -> None:
    raw = photo.payload
    acne = raw.photo.acne
    dry_oily = raw.photo.dry_oily
    tolerance = float(settings["acne"]["probability_tolerance"])

    grades = settings["acne"]["grades"]
    grade = grades.get(acne.grade)
    if grade is None:
        raise ValueError(f"unsupported acne grade: {acne.grade}")
    _require_equal("acne.grade_name", acne.grade_name, grade["name"])
    _require_equal("acne.grade_desc", acne.grade_desc, grade["description"])
    _validate_probability_sum(acne.probs, label="acne", tolerance=tolerance)
    _require_equal("acne grade/probs", _unique_argmax(acne.probs, "acne"), acne.grade)

    oil_probs = (dry_oily.dry_probability, dry_oily.oily_probability)
    _validate_probability_sum(oil_probs, label="dry_oily", tolerance=tolerance)
    oil_index = _unique_argmax(oil_probs, "dry_oily")
    expected_label = "dry" if oil_index == 0 else "oily"
    _require_equal("dry_oily.label", dry_oily.label, expected_label)
    if not math.isclose(
        dry_oily.confidence,
        max(oil_probs),
        rel_tol=0.0,
        abs_tol=tolerance,
    ):
        raise ValueError("dry_oily.confidence must equal the winning probability")

    _require_equal("capture/acne frames", raw.capture.frames, acne.frames)
    _require_equal("capture/dry_oily frames", raw.capture.frames, dry_oily.frames)
    _require_equal(
        "dry_oily.input_preprocessing",
        dry_oily.input_preprocessing,
        settings["preprocess"]["input_preprocessing"],
    )
    _require_equal("models.acne", raw.models.acne, settings["models"]["acne"]["name"])
    _require_equal(
        "models.dry_oily",
        raw.models.dry_oily,
        settings["models"]["dry_oily"]["name"],
    )


def _validate_quality(photo: PhotoInput, settings: Mapping[str, Any]) -> float:
    """Validate the independent wrapper result; never invent quality here."""

    policy = settings["quality"]
    quality = photo.quality
    _require_equal("quality.policy_version", quality.policy_version, policy["policy_version"])
    if len(quality.reasons) != len(set(quality.reasons)):
        raise ValueError("quality reasons must not contain duplicates")
    if not set(quality.reasons) <= set(policy["allowed_reasons"]):
        raise ValueError("quality contains an unsupported reason")

    threshold = float(policy["threshold"])
    score_passes = quality.score >= threshold
    _require_equal("quality status/score", quality.status, "pass" if score_passes else "retake")
    if quality.status == "pass" and quality.reasons:
        raise ValueError("passing quality must not contain failure reasons")
    if quality.status == "retake" and not quality.reasons:
        raise ValueError("retake quality must contain at least one reason")

    raw = photo.payload
    frames_complete = raw.capture.frames == int(policy["required_frames"])
    aligned = raw.capture.fullface_status == "ok"
    if quality.status == "pass" and (not frames_complete or not aligned):
        raise ValueError("quality cannot pass an incomplete or unaligned capture")
    if not frames_complete and "insufficient_frames" not in quality.reasons:
        raise ValueError("incomplete capture must declare insufficient_frames")
    if not aligned and "unaligned" not in quality.reasons:
        raise ValueError("unaligned capture must declare unaligned")
    return quality.score


def adapt_photo(
    value: PhotoInput | Mapping[str, Any],
    *,
    config: Mapping[str, Any] | None = None,
) -> AdaptedPhoto:
    """Validate one producer result and convert approved axes only."""

    photo = value if isinstance(value, PhotoInput) else PhotoInput.model_validate(value)
    settings = load_photo_adapter_config() if config is None else config
    _validate_photo_policy(settings)
    _require_equal(
        "photo contract_version", photo.contract_version, settings["wire_contract_version"]
    )
    _require_equal(
        "raw schema_version", photo.payload.schema_version, settings["raw_schema_version"]
    )
    _require_equal("raw source", photo.payload.source, settings["source"])
    _validate_artifacts(photo, settings)
    _validate_measurements(photo, settings)

    raw = photo.payload
    acne_score = float(settings["acne"]["grades"][raw.photo.acne.grade]["score"])
    quality = _validate_quality(photo, settings)
    profile = SkinProfile(
        model_version=settings["model_version"],
        captured_at=raw.captured_at,
        image_quality=quality,
        oiliness=raw.photo.dry_oily.oily_probability,
        acne=acne_score,
        pigment=None,
        redness=None,
        wrinkle=None,
        pore=None,
    )
    provenance = PhotoProvenance(
        raw_schema_version=raw.schema_version,
        wire_contract_version=photo.contract_version,
        source=raw.source,
        device_id=raw.device_id,
        model_version=settings["model_version"],
        quality_policy_version=settings["quality"]["policy_version"],
        oiliness_mapping_version=settings["oiliness"]["mapping_version"],
        acne_mapping_version=settings["acne"]["mapping_version"],
        producer_sha256=photo.artifact_sha256.producer,
        preprocess_sha256=photo.artifact_sha256.preprocess,
        acne_model_sha256=photo.artifact_sha256.acne,
        dry_oily_model_sha256=photo.artifact_sha256.dry_oily,
        limitations=(
            "oiliness_is_oily_class_probability_not_direct_sebum",
            "oiliness_probability_is_an_internal_demo_proxy_not_calibrated_skin_severity",
            "image_quality_is_declared_by_the_trusted_jetson_wrapper",
            "acne_mapping_is_internal_demo_not_clinical_calibration",
            "pigment_redness_wrinkle_pore_are_unmeasured",
        ),
    )
    return AdaptedPhoto(
        analysis_id=raw.analysis_id,
        profile=profile,
        raw_oil_label=raw.photo.dry_oily.label,
        quality_reasons=photo.quality.reasons,
        provenance=provenance,
    )


def _habitual_context(
    survey: SurveyResponseV2, settings: Mapping[str, Any]
) -> HabitualSkinContext:
    post = survey.post_cleanse_feel
    later = survey.later_oiliness
    post_value = post or "not_answered"
    later_value = later or "not_answered"

    classification = "uncertain"
    if post is not None and later is not None and "unknown" not in (post, later):
        pair = [post, later]
        exact_pairs = settings["habitual_context"]["exact_pairs"]
        for name in ("dry", "normal", "oily"):
            if pair == exact_pairs[name]:
                classification = name
                break
        else:
            # Spatial answers describe combination skin.  A whole-face oily
            # answer paired with dry cheeks is contradictory, so it stays
            # uncertain instead of being forced into a class.
            if (post == "cheeks_tight" and later != "whole_face") or later == "t_zone":
                classification = "combination"

    return HabitualSkinContext(
        post_cleanse_feel=post_value,
        later_oiliness=later_value,
        classification=classification,
        cheeks_dry=post in {"whole_face_tight", "cheeks_tight"},
        t_zone_oily=later in {"t_zone", "whole_face"},
    )


def adapt_survey(
    value: SurveyResponseV2 | Mapping[str, Any],
    *,
    config: Mapping[str, Any] | None = None,
) -> AdaptedSurvey:
    """Convert Q0-Q7 without defaulting a missing safety answer to ``false``."""

    survey = (
        value if isinstance(value, SurveyResponseV2) else SurveyResponseV2.model_validate(value)
    )
    settings = load_survey_v2_config() if config is None else config
    _validate_survey_policy(settings)
    _require_equal(
        "survey schema_version", survey.schema_version, settings["wire_schema_version"]
    )

    if survey.safety_status == ("decline",):
        raise SafetyAnswerRequiredError(
            "mandatory safety question was declined; recommendation is not allowed"
        )

    avoid_groups = tuple(group for group in survey.avoid_groups if group != "none")
    allowed_groups = set(settings["avoid_groups"])
    if not set(avoid_groups) <= allowed_groups:
        raise ValueError("survey contains an unsupported avoid group")

    safety = set(survey.safety_status)
    allowed_safety = set(settings["safety_flags"])
    if safety != {"none"} and not safety <= allowed_safety:
        raise ValueError("survey contains an unsupported safety flag")

    categories = tuple(settings["routine_steps"][survey.routine_step])
    budget_max = settings["budget_max"][survey.budget]
    preferences = UserPreferences(
        sensitivity=float(settings["reaction_history_scores"][survey.reaction_history]),
        avoid_groups=avoid_groups,
        budget_max=budget_max,
        pregnant_or_nursing="pregnant_or_nursing" in safety,
        under_dermatological_care="under_dermatological_care" in safety,
        categories=categories,
    )

    symptom_policy = settings["current_symptoms"][survey.current_symptoms]
    warnings: list[str] = []
    if symptom_policy.get("warning"):
        warnings.append(str(symptom_policy["warning"]))
    if survey.reaction_history == "unknown":
        warnings.append("reaction_history_unknown_uses_conservative_half_weight")

    return AdaptedSurvey(
        analysis_id=survey.analysis_id,
        preferences=preferences,
        current_symptoms=survey.current_symptoms,
        reaction_history=survey.reaction_history,
        habitual_context=_habitual_context(survey, settings),
        warnings=tuple(warnings),
        blocks_recommendation=symptom_policy["recommendation_status"] == "blocked",
        safety_answer_complete=True,
    )


def _oiliness_context_conflict(photo: AdaptedPhoto, survey: AdaptedSurvey) -> bool:
    habitual = survey.habitual_context.classification
    if habitual not in {"dry", "normal", "oily"}:
        return False
    current = {"low": "dry", "mid": "normal", "high": "oily"}[
        bucket(photo.profile.oiliness)
    ]
    return habitual != current


def resolve_user_profile(
    value: G4InputEnvelope | Mapping[str, Any],
    *,
    photo_config: Mapping[str, Any] | None = None,
    survey_config: Mapping[str, Any] | None = None,
) -> ResolvedUserProfile:
    """Join one photo and one survey by UUID and return an ephemeral profile."""

    envelope = (
        value if isinstance(value, G4InputEnvelope) else G4InputEnvelope.model_validate(value)
    )
    photo = adapt_photo(envelope.photo, config=photo_config)
    survey = adapt_survey(envelope.survey, config=survey_config)
    if photo.analysis_id != survey.analysis_id:
        # Request identifiers must not be copied into an exception that a web
        # server could log.  The field name is enough to diagnose the failure.
        raise ValueError("photo/survey analysis_id mismatch")

    reasons: list[str] = []
    warnings = list(survey.warnings)
    if survey.blocks_recommendation:
        status = "blocked"
        reasons.append("severe_current_symptoms")
    elif not photo.profile.is_trusted:
        status = "retake"
        reasons.append("photo_capture_quality_below_threshold")
        warnings.append("photo_retake_required")
    else:
        status = "ready"

    conflict = _oiliness_context_conflict(photo, survey)
    if conflict:
        warnings.append("oiliness_context_conflict")

    return ResolvedUserProfile(
        contract_version="resolved-user-profile-1.0",
        analysis_id=photo.analysis_id,
        profile=photo.profile,
        preferences=survey.preferences,
        recommendation_status=status,
        status_reasons=tuple(reasons),
        photo_quality_reasons=photo.quality_reasons,
        warnings=tuple(warnings),
        habitual_context=survey.habitual_context,
        oiliness_context_conflict=conflict,
        fallback_used=False,
        safety_answer_complete=survey.safety_answer_complete,
        photo_provenance=photo.provenance,
        survey_schema_version=envelope.survey.schema_version,
    )
