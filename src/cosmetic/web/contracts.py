"""Small browser and runtime contracts for the G7 Flask boundary."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Literal, Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictStr, model_validator

from cosmetic.rag.response import ExplanationProductCard
from cosmetic.recommender.input_contract import (
    SurveyAvoidChoice,
    SurveyResponseV2,
    SurveySafetyChoice,
)


class _WebModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        hide_input_in_errors=True,
    )


class BrowserSurveyV2(_WebModel):
    """Survey fields accepted from a browser; server-owned IDs are absent."""

    schema_version: Literal["survey-response-2.0"]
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

    def with_analysis_id(self, analysis_id: UUID) -> SurveyResponseV2:
        """Apply the canonical survey validator after adding the server UUID."""

        return SurveyResponseV2.model_validate(
            {"analysis_id": analysis_id, **self.model_dump(mode="python")}
        )


Unit = Annotated[float, Field(strict=True, ge=0.0, le=1.0)]


class AnalyzeRequest(_WebModel):
    """The complete public POST body; photo and provenance fields are forbidden."""

    survey: BrowserSurveyV2


class PetCheckinRequest(_WebModel):
    """A single supported daily care action."""

    key: Literal["cleanse", "sunscreen", "moisturize"]


class PetYogaCompleteRequest(_WebModel):
    """Bounded FACE BEAT result written to the existing pet record."""

    score: Annotated[int, Field(strict=True, ge=0, le=99999)]
    actions: Annotated[int, Field(strict=True, ge=0, le=999)]
    victory: bool = Field(strict=True)


class FaceYogaPrediction(_WebModel):
    """Display-safe six-class FaceBeat response."""

    label: Literal["big_o", "brow_raise", "cheek_lift", "lip_pucker", "neutral", "other"]
    probability: Unit


class PhotoSummary(_WebModel):
    """Display-safe photo summary, intentionally excluding raw payload and IDs."""

    model_version: StrictStr | None = None
    image_quality: Unit | None = None
    oiliness: Unit | None = None
    acne: Unit | None = None
    quality_reasons: tuple[StrictStr, ...] = ()
    limitations: tuple[StrictStr, ...] = ()


class WebAnalysisResult(_WebModel):
    """Only data that may cross from the trusted runtime back to the browser."""

    status: Literal["ready", "retake", "blocked", "no_candidates", "error", "busy"]
    items: tuple[ExplanationProductCard, ...] = Field(default=(), max_length=3)
    fallback_used: bool = False
    applied_filters: tuple[StrictStr, ...] = ()
    warnings: tuple[StrictStr, ...] = ()
    notices: tuple[StrictStr, ...] = ()
    photo_summary: PhotoSummary | None = None
    reasons: tuple[StrictStr, ...] = ()
    message: StrictStr | None = None

    @model_validator(mode="after")
    def _status_matches_items(self) -> "WebAnalysisResult":
        if self.status == "ready" and not self.items:
            raise ValueError("ready web result must contain recommendation cards")
        if self.status != "ready" and self.items:
            raise ValueError("only a ready web result may contain recommendation cards")
        if self.status in {"retake", "blocked", "error", "busy"} and not (
            self.reasons or self.message
        ):
            raise ValueError("non-ready web result must explain its status")
        return self


RuntimeReturn = WebAnalysisResult | Mapping[str, object]


class AnalysisRuntime(Protocol):
    """Trusted server-side owner of capture, inference, G4, G5, and G6."""

    def analyze(
        self,
        survey: Mapping[str, object],
        analysis_id: UUID,
    ) -> RuntimeReturn:
        """Run one ephemeral request without storing photo or survey data."""
