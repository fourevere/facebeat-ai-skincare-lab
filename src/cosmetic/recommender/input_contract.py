"""Versioned wire contracts for G4 photo and survey input.

The face models stay in their Jetson process.  This module describes only the
small JSON boundary consumed by the recommendation process.  The raw values are
kept separate from :class:`SkinProfile` and :class:`UserPreferences` so a model
field can never silently become a recommendation field.
"""

from __future__ import annotations

from typing import Annotated, Literal

from typing_extensions import Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    UUID4,
    model_validator,
)

from cosmetic.recommender.schema import SkinProfile, UserPreferences


class WireModel(BaseModel):
    """Common boundary behaviour: immutable and reject unknown fields."""

    # Validation errors may reach a web error logger.  Hiding input values keeps
    # subject IDs and health-adjacent answers out of the exception text.
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        hide_input_in_errors=True,
    )


Probability = Annotated[
    float,
    Field(strict=True, ge=0.0, le=1.0, allow_inf_nan=False),
]
NonNegativeFloat = Annotated[
    float,
    Field(strict=True, ge=0.0, allow_inf_nan=False),
]
Sha256 = Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]


class RawAcneResult(WireModel):
    grade: Annotated[StrictInt, Field(ge=0, le=3)]
    grade_name: StrictStr
    grade_desc: StrictStr
    probs: tuple[Probability, Probability, Probability, Probability]
    acne_count: Annotated[StrictInt, Field(ge=1, le=65)]
    infer_ms: NonNegativeFloat
    frames: Annotated[StrictInt, Field(ge=1, le=5)]


class RawDryOilyResult(WireModel):
    label: Literal["dry", "oily"]
    confidence: Probability
    dry_probability: Probability
    oily_probability: Probability
    infer_ms: NonNegativeFloat
    frames: Annotated[StrictInt, Field(ge=1, le=5)]
    input_preprocessing: StrictStr


class RawPhotoMeasurements(WireModel):
    acne: RawAcneResult
    dry_oily: RawDryOilyResult


class RawPhotoOverall(WireModel):
    """Display-only producer summary; adapters validate but never score it."""

    profile_ko: StrictStr
    skin_type_ko: StrictStr
    priority_concerns: tuple[StrictStr, ...]


class RawCapture(WireModel):
    frames: Annotated[StrictInt, Field(ge=1, le=5)]
    fullface_status: Literal["ok", "ok_unaligned_fallback"]
    fullface_rotation_deg: Annotated[
        float,
        Field(strict=True, ge=-180.0, le=180.0, allow_inf_nan=False),
    ]


class RawModelNames(WireModel):
    acne: StrictStr
    dry_oily: StrictStr


class RawPhotoPayload(WireModel):
    """Exact JSON emitted by the approved TensorRT photo producer."""

    schema_version: Literal["1.0"]
    analysis_id: UUID4
    subject_id: Annotated[StrictStr | None, Field(default=None, max_length=128)]
    captured_at: AwareDatetime
    device_id: Annotated[StrictStr, Field(min_length=1, max_length=128)]
    source: Literal["jetson_photo_analysis"]
    photo: RawPhotoMeasurements
    overall: RawPhotoOverall
    capture: RawCapture
    models: RawModelNames
    notice: tuple[StrictStr, ...]


class PhotoArtifactHashes(WireModel):
    """Deployment hashes supplied by the Jetson orchestrator, not filenames."""

    producer: Sha256
    preprocess: Sha256
    acne: Sha256
    dry_oily: Sha256


PhotoQualityReason = Literal[
    "blur",
    "underexposed",
    "overexposed",
    "face_too_small",
    "face_not_centered",
    "occluded",
    "unaligned",
    "insufficient_frames",
]


class PhotoQuality(WireModel):
    """Independent quality result supplied by the trusted Jetson wrapper."""

    policy_version: Literal["photo-quality-input-1.0.0"]
    score: Probability
    status: Literal["pass", "retake"]
    reasons: tuple[PhotoQualityReason, ...]


class PhotoInput(WireModel):
    """Versioned wrapper around the team producer's raw v1.0 payload."""

    contract_version: Literal["jetson-photo-input-v1"]
    artifact_sha256: PhotoArtifactHashes
    quality: PhotoQuality
    payload: RawPhotoPayload


SurveyAvoidChoice = Literal[
    "fragrance",
    "alcohol",
    "essential_oil",
    "acid",
    "none",
]
SurveySafetyChoice = Literal[
    "pregnant_or_nursing",
    "under_dermatological_care",
    "none",
    "decline",
]


class SurveyResponseV2(WireModel):
    """Q0-Q7 response with missing, ``none`` and ``unknown`` kept distinct."""

    schema_version: Literal["survey-response-2.0"]
    analysis_id: UUID4
    current_symptoms: Literal["none", "mild_irritation", "severe"]
    reaction_history: Literal["frequent", "sometimes", "rare", "unknown"]
    avoid_groups: Annotated[tuple[SurveyAvoidChoice, ...], Field(min_length=1)]
    safety_status: Annotated[tuple[SurveySafetyChoice, ...], Field(min_length=1)]
    routine_step: Literal["toner", "serum", "moisturizer", "all"]
    budget: Literal["under_10000", "under_30000", "under_50000", "no_limit"]
    post_cleanse_feel: (
        Literal["whole_face_tight", "cheeks_tight", "comfortable", "unknown"]
        | None
    ) = None
    later_oiliness: (
        Literal["almost_none", "t_zone", "whole_face", "comfortable_slight", "unknown"]
        | None
    ) = None

    @model_validator(mode="after")
    def _exclusive_choices_are_unambiguous(self) -> Self:
        if len(set(self.avoid_groups)) != len(self.avoid_groups):
            raise ValueError("avoid_groups must not contain duplicates")
        if "none" in self.avoid_groups and len(self.avoid_groups) != 1:
            raise ValueError("avoid_groups 'none' must be selected alone")

        if len(set(self.safety_status)) != len(self.safety_status):
            raise ValueError("safety_status must not contain duplicates")
        if "none" in self.safety_status and len(self.safety_status) != 1:
            raise ValueError("safety_status 'none' must be selected alone")
        if "decline" in self.safety_status and len(self.safety_status) != 1:
            raise ValueError("safety_status 'decline' must be selected alone")
        return self


class G4InputEnvelope(WireModel):
    """Server-internal join envelope; browsers must never construct it."""

    contract_version: Literal["g4-input-1.0"]
    photo: PhotoInput
    survey: SurveyResponseV2


HabitualClass = Literal["dry", "normal", "oily", "combination", "uncertain"]


class HabitualSkinContext(WireModel):
    """Q6/Q7 context; it never overwrites the current photo measurement."""

    post_cleanse_feel: StrictStr
    later_oiliness: StrictStr
    classification: HabitualClass
    cheeks_dry: bool
    t_zone_oily: bool


class PhotoProvenance(WireModel):
    raw_schema_version: StrictStr
    wire_contract_version: StrictStr
    source: StrictStr
    device_id: StrictStr
    model_version: StrictStr
    quality_policy_version: StrictStr
    oiliness_mapping_version: StrictStr
    acne_mapping_version: StrictStr
    producer_sha256: Sha256
    preprocess_sha256: Sha256
    acne_model_sha256: Sha256
    dry_oily_model_sha256: Sha256
    limitations: tuple[StrictStr, ...]


class AdaptedPhoto(WireModel):
    analysis_id: UUID4
    profile: SkinProfile
    raw_oil_label: Literal["dry", "oily"]
    quality_reasons: tuple[PhotoQualityReason, ...]
    provenance: PhotoProvenance


class AdaptedSurvey(WireModel):
    analysis_id: UUID4
    preferences: UserPreferences
    current_symptoms: Literal["none", "mild_irritation", "severe"]
    reaction_history: Literal["frequent", "sometimes", "rare", "unknown"]
    habitual_context: HabitualSkinContext
    warnings: tuple[StrictStr, ...]
    blocks_recommendation: bool
    safety_answer_complete: Literal[True]


class ResolvedUserProfile(WireModel):
    """Ephemeral request object passed to G5; never persist or log it."""

    contract_version: Literal["resolved-user-profile-1.0"]
    analysis_id: UUID4
    profile: SkinProfile
    preferences: UserPreferences
    recommendation_status: Literal["ready", "retake", "blocked"]
    status_reasons: tuple[StrictStr, ...]
    photo_quality_reasons: tuple[PhotoQualityReason, ...]
    warnings: tuple[StrictStr, ...]
    habitual_context: HabitualSkinContext
    oiliness_context_conflict: bool
    fallback_used: Literal[False] = False
    safety_answer_complete: Literal[True]
    photo_provenance: PhotoProvenance
    survey_schema_version: Literal["survey-response-2.0"]

    @model_validator(mode="after")
    def _status_matches_inputs(self) -> Self:
        if self.recommendation_status == "ready" and not self.profile.is_trusted:
            raise ValueError("a ready profile must have trusted photo quality")
        return self

    def recommendation_inputs(self) -> tuple[SkinProfile, UserPreferences]:
        """Return G5 inputs only when every G4 gate is ready."""

        if self.recommendation_status != "ready" or not self.safety_answer_complete:
            raise ValueError("recommendation inputs are unavailable unless status is ready")
        return self.profile, self.preferences
