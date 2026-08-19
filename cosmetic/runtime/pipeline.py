"""Request-local G7 flow: survey → capture → models → G4 → G5 → G6."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol
from uuid import UUID

from cosmetic.rag.generate import OllamaExplanationClient
from cosmetic.rag.response import ExplanationResponse, NOTICES
from cosmetic.rag.service import explain_recommendation
from cosmetic.recommender.g5_contract import G5Policy, load_g5_policy
from cosmetic.recommender.g5_recommender import recommend_top3
from cosmetic.recommender.input_adapter import (
    SafetyAnswerRequiredError,
    adapt_survey,
    resolve_user_profile,
)
from cosmetic.recommender.input_contract import G4InputEnvelope, SurveyResponseV2
from cosmetic.recommender.sqlite_runtime import RuntimeCatalog, load_sqlite_runtime
from cosmetic.runtime.jetson_backend import CaptureRetakeError, PreparedCapture
from cosmetic.runtime.photo_wrapper import TrustedPhotoWrapper
from cosmetic.web.contracts import PhotoSummary, WebAnalysisResult


class PhotoBackend(Protocol):
    """Small seam implemented by the real Jetson and deterministic fake backends."""

    def start(self) -> None: ...

    def close(self) -> None: ...

    def health(self) -> Mapping[str, object]: ...

    def preview_stream(self) -> Any: ...

    def capture(self) -> PreparedCapture: ...

    def infer(self, capture: PreparedCapture, analysis_id: UUID) -> Mapping[str, object]: ...


ExplainFunction = Callable[[Any], ExplanationResponse]


class AnalysisPipeline:
    """Connect all frozen gates without persisting request data."""

    def __init__(
        self,
        backend: PhotoBackend,
        wrapper: TrustedPhotoWrapper,
        *,
        catalog: RuntimeCatalog | None = None,
        g5_policy: G5Policy | None = None,
        explanation_client: OllamaExplanationClient | None = None,
        explain: ExplainFunction | None = None,
        photo_config: Mapping[str, Any] | None = None,
        survey_config: Mapping[str, Any] | None = None,
    ) -> None:
        if explanation_client is not None and explain is not None:
            raise ValueError("inject either explanation_client or explain, not both")
        self.backend = backend
        self.wrapper = wrapper
        self.catalog = catalog or load_sqlite_runtime()
        self.g5_policy = g5_policy or load_g5_policy()
        self._explanation_client = explanation_client
        self._explain = explain
        self._photo_config = photo_config
        self._survey_config = survey_config
        self.ready = False
        self._closed = False
        self._prepared_capture: PreparedCapture | None = None

    def start(self) -> None:
        if self._closed:
            raise RuntimeError("a closed analysis pipeline cannot be restarted")
        self.backend.start()
        self.ready = True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.ready = False
        self._prepared_capture = None
        try:
            self.backend.close()
        finally:
            if self._explanation_client is not None:
                self._explanation_client.close()

    def health(self) -> dict[str, object]:
        backend = dict(self.backend.health())
        camera = backend.get("camera")
        camera_ready = (
            isinstance(camera, Mapping)
            and camera.get("opened") is True
            and camera.get("has_fresh_frame") is True
        )
        # The pipeline owns the public readiness decision.  A future backend
        # must not be able to overwrite it by returning its own ``ready`` key.
        return {**backend, "ready": self.ready and camera_ready}

    def camera_stream(self) -> Any:
        return self.backend.preview_stream()

    def prepare_capture(self) -> dict[str, object]:
        """촬영 시점의 프레임을 RAM에 임시 보관합니다."""

        self._prepared_capture = None

        try:
            capture = self.backend.capture()
        except CaptureRetakeError as exc:
            return {
                "status": "retake",
                "reasons": list(exc.reasons),
                "message": "얼굴 위치와 조명을 확인하고 다시 촬영해 주세요.",
            }

        try:
            quality = self.wrapper.evaluate_quality(
                capture.frames_bgr,
                capture.model_crops_bgr,
                capture.metadata,
            )
        except (TypeError, ValueError):
            return {
                "status": "retake",
                "reasons": ["unaligned"],
                "message": "정면 얼굴을 확인하지 못했습니다.",
            }

        if quality.status != "pass":
            return {
                "status": "retake",
                "reasons": list(quality.reasons),
                "message": "사진 품질을 확인하고 다시 촬영해 주세요.",
            }

        self._prepared_capture = capture

        return {
            "status": "ready",
            "message": "사진 촬영이 완료되었습니다.",
        }

    def _consume_prepared_capture(self) -> PreparedCapture:
        """저장한 촬영 프레임을 한 번만 사용합니다."""

        capture = self._prepared_capture
        self._prepared_capture = None

        if capture is None:
            raise CaptureRetakeError(("capture_required",))

        return capture


    def _explain_recommendation(self, recommendation: Any) -> ExplanationResponse:
        if self._explain is not None:
            return self._explain(recommendation)
        if self._explanation_client is None:
            # The client is shared by the serial G7 pipeline and closed at
            # shutdown; requests do not create an unbounded connection pool.
            self._explanation_client = OllamaExplanationClient()
        return explain_recommendation(
            recommendation,
            client=self._explanation_client,
        )

    @staticmethod
    def _survey(
        value: Mapping[str, object],
        analysis_id: UUID,
    ) -> SurveyResponseV2:
        return SurveyResponseV2.model_validate(
            {"analysis_id": analysis_id, **dict(value)}
        )

    @staticmethod
    def _blocked(reason: str, message: str) -> WebAnalysisResult:
        return WebAnalysisResult(
            status="blocked",
            reasons=(reason,),
            message=message,
            notices=NOTICES,
        )

    @staticmethod
    def _retake(reasons: tuple[str, ...]) -> WebAnalysisResult:
        values = reasons or ("photo_capture_quality_below_threshold",)
        return WebAnalysisResult(
            status="retake",
            reasons=values,
            message="사진 품질 기준을 통과하지 못해 모델 추론을 진행하지 않았습니다.",
            photo_summary=PhotoSummary(
                image_quality=0.0,
                quality_reasons=values,
                limitations=("uncalibrated_internal_demo_quality_thresholds",),
            ),
            notices=NOTICES,
        )

    def analyze(
        self,
        survey: Mapping[str, object],
        analysis_id: UUID,
    ) -> WebAnalysisResult:
        """Run one request; photo arrays and survey values die with this call."""

        canonical_survey = self._survey(survey, analysis_id)
        try:
            adapted_survey = adapt_survey(
                canonical_survey,
                config=self._survey_config,
            )
        except SafetyAnswerRequiredError:
            return self._blocked(
                "safety_answer_required",
                "필수 안전 문항에 답해야 화장품 추천을 진행할 수 있습니다.",
            )
        if adapted_survey.blocks_recommendation:
            return self._blocked(
                "severe_current_symptoms",
                "현재 심한 증상이 있어 사진 촬영과 제품 추천을 중단했습니다.",
            )

        try:
            capture = self._consume_prepared_capture()
        except CaptureRetakeError as exc:
            return self._retake(exc.reasons)
        try:
            quality = self.wrapper.evaluate_quality(
                capture.frames_bgr,
                capture.model_crops_bgr,
                capture.metadata,
            )
        except (TypeError, ValueError):
            return self._retake(("unaligned",))
        if quality.status != "pass":
            return self._retake(quality.reasons)

        if getattr(self.backend, "inference_enabled", True) is False:
            return WebAnalysisResult(
                status="skipped",
                reasons=("tensorrt_engine_jetson_only",),
                message=(
                    "PC 웹캠 촬영과 사진 품질 검사는 완료했습니다. "
                    "TensorRT 피부 분석과 제품 추천은 실행하지 않았습니다."
                ),
                photo_summary=PhotoSummary(
                    image_quality=quality.score,
                    quality_reasons=quality.reasons,
                    limitations=(
                        "pc_webcam_quality_check_only",
                        "tensorrt_skin_inference_skipped",
                    ),
                ),
                notices=NOTICES,
            )

        raw_photo = self.backend.infer(capture, analysis_id)
        photo_input = self.wrapper.wrap(
            raw_photo,
            capture.frames_bgr,
            capture.model_crops_bgr,
            capture.metadata,
        )
        resolved = resolve_user_profile(
            G4InputEnvelope(
                contract_version="g4-input-1.0",
                photo=photo_input,
                survey=canonical_survey,
            ),
            photo_config=self._photo_config,
            survey_config=self._survey_config,
        )
        recommendation = recommend_top3(
            resolved,
            runtime=self.catalog,
            policy=self.g5_policy,
        )
        explanation = self._explain_recommendation(recommendation)
        profile = resolved.profile
        summary = PhotoSummary(
            model_version=profile.model_version,
            image_quality=profile.image_quality,
            oiliness=profile.oiliness,
            acne=profile.acne,
            quality_reasons=resolved.photo_quality_reasons,
            limitations=resolved.photo_provenance.limitations,
        )
        combined_warnings = tuple(
            dict.fromkeys((*resolved.warnings, *explanation.warnings))
        )
        return WebAnalysisResult(
            status=explanation.status,
            items=explanation.items,
            fallback_used=explanation.fallback_used,
            applied_filters=explanation.applied_filters,
            warnings=combined_warnings,
            notices=explanation.notices,
            photo_summary=summary,
            message=(
                None
                if explanation.status == "ready"
                else "현재 조건을 모두 지키면서 설명 가능한 추천 후보를 찾지 못했습니다."
            ),
        )
