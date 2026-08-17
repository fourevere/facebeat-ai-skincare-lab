"""Flask app factory for the G7 same-board service boundary."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from threading import Lock
from typing import Any
from uuid import uuid4

from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from pydantic import BaseModel, ValidationError
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge, UnsupportedMediaType

from cosmetic.web.contracts import (
    AnalysisRuntime,
    AnalyzeRequest,
    FaceYogaPrediction,
    PetCheckinRequest,
    PetYogaCompleteRequest,
    WebAnalysisResult,
)
from cosmetic.web.db_chat import DatabaseChatService
from cosmetic.web.db_chat_contracts import ChatRequest
from cosmetic.web.follow_up import FollowUpStore, register_follow_up_route

MAX_REQUEST_BYTES = 16 * 1024
STATUS_CODES = {
    "ready": 200,
    "no_candidates": 200,
    "retake": 422,
    "blocked": 422,
    "error": 503,
}


def _error(message: str, status_code: int, reason: str) -> tuple[Response, int]:
    """Return a stable error without reflecting request data or exception text."""

    return (
        jsonify(status="error", message=message, reasons=[reason]),
        status_code,
    )


def _validated_result(value: object) -> WebAnalysisResult:
    if isinstance(value, WebAnalysisResult):
        return value
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="python")
    if not isinstance(value, Mapping):
        raise TypeError("runtime result must be a mapping or WebAnalysisResult")
    return WebAnalysisResult.model_validate(dict(value))


def _camera_response(runtime: AnalysisRuntime | None) -> Response | tuple[Response, int]:
    if runtime is None:
        return _error("카메라 런타임을 사용할 수 없습니다.", 503, "runtime_unavailable")
    stream_provider = getattr(runtime, "camera_stream", None)
    if not callable(stream_provider):
        return _error("카메라 스트림을 사용할 수 없습니다.", 503, "camera_unavailable")
    try:
        stream = stream_provider()
    except Exception:
        return _error("카메라 스트림을 시작할 수 없습니다.", 503, "camera_unavailable")
    if isinstance(stream, Response):
        return stream
    if isinstance(stream, (bytes, str, Mapping)) or not isinstance(stream, Iterable):
        return _error("카메라 스트림 형식이 올바르지 않습니다.", 503, "camera_unavailable")
    return Response(
        stream_with_context(stream),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


def create_app(
    runtime: AnalysisRuntime | None = None,
    *,
    max_request_bytes: int = MAX_REQUEST_BYTES,
    pet_service: object | None = None,
    face_yoga_service: object | None = None,
    follow_up_service: FollowUpStore | None = None,
    db_chat_service: DatabaseChatService | None = None,
) -> Flask:
    """Create an app without opening a camera or starting model inference."""

    if not 1024 <= max_request_bytes <= 1_048_576:
        raise ValueError("max_request_bytes is outside the supported range")
    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=max_request_bytes,
        JSON_SORT_KEYS=False,
    )
    app.extensions["cosmetic_runtime"] = runtime
    app.extensions["cosmetic_pet_service"] = pet_service
    app.extensions["cosmetic_face_yoga_service"] = face_yoga_service
    follow_up_store = follow_up_service or FollowUpStore()
    app.extensions["cosmetic_follow_up_store"] = follow_up_store
    register_follow_up_route(app, follow_up_store)
    chat_service = db_chat_service or DatabaseChatService()
    app.extensions["cosmetic_db_chat_service"] = chat_service
    operation_lock = Lock()

    @app.after_request
    def _privacy_headers(response: Response) -> Response:
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def _too_large(_error_value: RequestEntityTooLarge) -> tuple[Response, int]:
        return _error("요청 본문이 너무 큽니다.", 413, "request_too_large")

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/health")
    @app.get("/api/health")
    def health() -> tuple[Response, int] | Response:
        components: Mapping[str, object] = {}
        ready = False
        health_provider = getattr(runtime, "health", None)
        if callable(health_provider):
            try:
                value = health_provider()
                if isinstance(value, Mapping):
                    components = value
                    if isinstance(value.get("ready"), bool):
                        ready = bool(value["ready"])
            except Exception:
                ready = False
        elif runtime is not None:
            runtime_ready = getattr(runtime, "ready", True)
            ready = runtime_ready if isinstance(runtime_ready, bool) else True
        response = jsonify(
            status="ok" if ready else "unavailable",
            runtime_ready=ready,
            components=components,
        )
        return response if ready else (response, 503)

    @app.get("/api/camera/stream")
    def camera_stream() -> Response | tuple[Response, int]:
        return _camera_response(runtime)

    @app.post("/api/chat")
    def database_chat() -> tuple[Response, int] | Response:
        if not request.is_json:
            return _error("JSON 요청만 허용됩니다.", 415, "json_required")
        try:
            body = ChatRequest.model_validate(request.get_json(silent=False))
        except (BadRequest, UnsupportedMediaType, ValidationError):
            return _error("챗봇 요청 형식이 올바르지 않습니다.", 400, "invalid_chat_request")
        result = chat_service.answer(body)
        return jsonify(result.model_dump(mode="json"))

    @app.get("/api/pet")
    def pet_state() -> tuple[Response, int] | Response:
        provider = getattr(pet_service, "get", None)
        if not callable(provider):
            return _error("피부요정 상태를 사용할 수 없습니다.", 503, "pet_unavailable")
        try:
            value = provider()
            if not isinstance(value, Mapping):
                raise TypeError("pet result must be a mapping")
            return jsonify(dict(value))
        except Exception:
            return _error("피부요정 상태를 불러오지 못했습니다.", 500, "pet_failed")

    @app.post("/api/pet/checkin")
    def pet_checkin() -> tuple[Response, int] | Response:
        if not request.is_json:
            return _error("JSON 요청만 허용됩니다.", 415, "json_required")
        try:
            body = PetCheckinRequest.model_validate(request.get_json(silent=False))
        except (BadRequest, UnsupportedMediaType, ValidationError):
            return _error("체크인 형식이 올바르지 않습니다.", 400, "invalid_pet_checkin")
        provider = getattr(pet_service, "checkin", None)
        if not callable(provider):
            return _error("피부요정 상태를 사용할 수 없습니다.", 503, "pet_unavailable")
        try:
            value = provider(body.key)
            if not isinstance(value, Mapping):
                raise TypeError("pet result must be a mapping")
            return jsonify(dict(value))
        except Exception:
            return _error("체크인을 저장하지 못했습니다.", 500, "pet_failed")

    @app.post("/api/pet/yoga-complete")
    def pet_yoga_complete() -> tuple[Response, int] | Response:
        if not request.is_json:
            return _error("JSON 요청만 허용됩니다.", 415, "json_required")
        try:
            body = PetYogaCompleteRequest.model_validate(request.get_json(silent=False))
        except (BadRequest, UnsupportedMediaType, ValidationError):
            return _error("레이드 결과 형식이 올바르지 않습니다.", 400, "invalid_yoga_result")
        provider = getattr(pet_service, "yoga_complete", None)
        if not callable(provider):
            return _error("피부요정 상태를 사용할 수 없습니다.", 503, "pet_unavailable")
        try:
            value = provider(body.score, body.actions, body.victory)
            if not isinstance(value, Mapping):
                raise TypeError("pet result must be a mapping")
            return jsonify(dict(value))
        except Exception:
            return _error("레이드 결과를 저장하지 못했습니다.", 500, "pet_failed")

    @app.get("/api/face-yoga/status")
    def face_yoga_status() -> Response:
        provider = getattr(face_yoga_service, "status", None)
        if not callable(provider):
            return jsonify(available=False, loaded=False, classes=[])
        try:
            value = provider()
            if not isinstance(value, Mapping):
                raise TypeError("face yoga status must be a mapping")
            allowed_classes = {
                "big_o", "brow_raise", "cheek_lift", "lip_pucker", "neutral", "other"
            }
            classes = value.get("classes", ())
            safe_classes = [item for item in classes if item in allowed_classes] if isinstance(classes, (list, tuple)) else []
            return jsonify(
                available=value.get("available") is True,
                loaded=value.get("loaded") is True,
                classes=safe_classes,
            )
        except Exception:
            return jsonify(available=False, loaded=False, classes=[])

    @app.post("/api/face-yoga/predict")
    def face_yoga_predict() -> tuple[Response, int] | Response:
        if request.content_length not in (None, 0):
            return _error("브라우저 사진 업로드는 허용되지 않습니다.", 400, "frame_upload_forbidden")
        provider = getattr(face_yoga_service, "predict", None)
        if not callable(provider):
            return _error("FACE BEAT를 사용할 수 없습니다.", 503, "facebeat_unavailable")
        if not operation_lock.acquire(blocking=False):
            return jsonify(status="busy", message="다른 분석이 진행 중입니다.", reasons=["busy"]), 409
        try:
            value = provider()
            result = FaceYogaPrediction.model_validate(value)
            return jsonify(result.model_dump(mode="json"))
        except (ValidationError, TypeError, ValueError):
            return _error("표정 결과를 검증할 수 없습니다.", 500, "invalid_facebeat_result")
        except Exception:
            return _error("표정 분석을 완료하지 못했습니다.", 500, "facebeat_failed")
        finally:
            operation_lock.release()



    @app.post("/api/capture")
    def prepare_capture() -> tuple[Response, int] | Response:
        if runtime is None:
            return _error(
                "촬영 런타임을 사용할 수 없습니다.",
                503,
                "runtime_unavailable",
            )

        provider = getattr(runtime, "prepare_capture", None)
        if not callable(provider):
            return _error(
                "촬영 기능을 사용할 수 없습니다.",
                503,
                "capture_unavailable",
            )

        if not operation_lock.acquire(blocking=False):
            return (
                jsonify(
                    status="busy",
                    message="다른 촬영 또는 분석이 진행 중입니다.",
                    reasons=["busy"],
                ),
                409,
            )

        try:
            result = provider()

            if not isinstance(result, Mapping):
                raise TypeError("capture result must be a mapping")

            status = result.get("status")

            if status == "ready":
                return jsonify(dict(result))

            if status == "retake":
                return jsonify(dict(result)), 422

            raise ValueError("invalid capture status")

        except Exception:
            return _error(
                "사진 촬영을 완료하지 못했습니다.",
                500,
                "capture_failed",
            )

        finally:
            operation_lock.release()





    @app.post("/api/analyze")
    def analyze() -> tuple[Response, int] | Response:
        if not request.is_json:
            return _error("JSON 요청만 허용됩니다.", 415, "json_required")
        try:
            raw_body: Any = request.get_json(silent=False)
        except (BadRequest, UnsupportedMediaType):
            return _error("JSON 요청 형식이 올바르지 않습니다.", 400, "invalid_json")
        try:
            body = AnalyzeRequest.model_validate(raw_body)
        except ValidationError:
            return _error("설문 응답 형식이 올바르지 않습니다.", 400, "invalid_survey")
        if runtime is None:
            return _error("분석 런타임을 사용할 수 없습니다.", 503, "runtime_unavailable")
        if not operation_lock.acquire(blocking=False):
            return (
                jsonify(status="busy", message="다른 분석이 진행 중입니다.", reasons=["busy"]),
                409,
            )

        try:
            follow_up_store.clear()
            analysis_id = uuid4()
            # Revalidate against the canonical survey contract, but pass the
            # public fields and server UUID separately across the runtime seam.
            canonical = body.survey.with_analysis_id(analysis_id)
            survey = canonical.model_dump(
                mode="python",
                exclude={"analysis_id"},
            )
            result = _validated_result(runtime.analyze(survey, analysis_id))
            payload = result.model_dump(mode="json", exclude_none=True)
            context = follow_up_store.publish(result.items)
            if context is not None:
                payload["follow_up_context"] = context.model_dump(mode="json")
            response = jsonify(payload)
            return response, STATUS_CODES[result.status]
        except (ValidationError, TypeError, ValueError):
            return _error("분석 결과를 검증할 수 없습니다.", 500, "invalid_runtime_result")
        except Exception:
            # Do not log the exception here: third-party model errors can embed
            # raw photo paths or payload fragments in their text.
            return _error("분석을 완료하지 못했습니다.", 500, "analysis_failed")
        finally:
            operation_lock.release()

    return app


__all__ = ["AnalysisRuntime", "WebAnalysisResult", "create_app"]
