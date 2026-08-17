"""G7 same-board integration tests without a real camera, models, or network."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Mapping
from pathlib import Path
from uuid import UUID

import pytest
import numpy as np

from cosmetic.rag.grounding import deterministic_fallback_plan
from cosmetic.pet_state import PetStateDB
from cosmetic.rag.response import assemble_response
from cosmetic.recommender.g5_contract import G5Recommendation, load_g5_policy
from cosmetic.recommender.sqlite_runtime import RuntimeCatalog, load_sqlite_runtime
from cosmetic.runtime.fake_backend import FakePhotoBackend
from cosmetic.runtime.jetson_backend import (
    JetsonPhotoBackend,
    artifact_paths,
    facebeat_engine_path,
    load_jetson_runtime_policy,
)
from cosmetic.runtime.photo_wrapper import ArtifactPaths, TrustedPhotoWrapper
from cosmetic.runtime.pipeline import AnalysisPipeline
from cosmetic.runtime.quality import evaluate_photo_quality
from cosmetic.web import create_app


EXPECTED_ARTIFACT_SHA256 = {
    "producer": "0d5d07498f045dbc489f69e5bb8db5c2cd5da98e07ca0b9bf15a9dcdb38f99f0",
    "preprocess": "8f4ad1b7614322b4663ffa769fdadee8b71b36649fd36960ed2ea005b6182029",
    "acne": "01ee414d58571afef26e841718d8c6b0d027197f49c7cbe99a13b468939b21e1",
    "dry_oily": "55359d1d3c2092307d3103814b99d40051f5efbaa8a2c123e7ce02518508b220",
}
NORMAL_GOLDEN_IDS = (
    "A000000161571",
    "A000000206874",
    "A000000145835",
)
FALLBACK_WARNING = "ollama_plan_rejected_using_deterministic_fallback"


def _survey(**updates: object) -> dict[str, object]:
    value: dict[str, object] = {
        "schema_version": "survey-response-2.0",
        "current_symptoms": "none",
        "reaction_history": "sometimes",
        "avoid_groups": ["fragrance"],
        "safety_status": ["none"],
        "routine_step": "all",
        "budget": "under_30000",
        "post_cleanse_feel": "comfortable",
        "later_oiliness": "whole_face",
    }
    value.update(updates)
    return value


def _request(**updates: object) -> dict[str, object]:
    return {"survey": _survey(**updates)}


def _offline_explain(recommendation: G5Recommendation):
    """Use the same validated fallback path without opening an HTTP client."""

    fallback = recommendation.status == "ready"
    return assemble_response(
        recommendation,
        deterministic_fallback_plan(recommendation),
        fallback_used=fallback,
        warnings=((FALLBACK_WARNING,) if fallback else ()),
    )


@pytest.fixture(scope="module")
def wrapper() -> TrustedPhotoWrapper:
    policy = load_jetson_runtime_policy()
    paths = artifact_paths(policy)
    # TrustedPhotoWrapper reads and hashes all four real deployment artifacts.
    return TrustedPhotoWrapper(ArtifactPaths(**paths))


@pytest.fixture(scope="module")
def catalog() -> RuntimeCatalog:
    return load_sqlite_runtime()


def _pipeline(
    wrapper: TrustedPhotoWrapper,
    catalog: RuntimeCatalog,
    backend: FakePhotoBackend,
) -> AnalysisPipeline:
    return AnalysisPipeline(
        backend,
        wrapper,
        catalog=catalog,
        g5_policy=load_g5_policy(),
        explain=_offline_explain,
    )


def _post(pipeline: AnalysisPipeline, payload: Mapping[str, object]):
    app = create_app(pipeline)
    app.config.update(TESTING=True)
    with app.test_client() as client:
        return client.post("/api/analyze", json=dict(payload))


def test_trusted_wrapper_hashes_the_four_real_team_artifacts(
    wrapper: TrustedPhotoWrapper,
) -> None:
    assert wrapper.artifact_sha256.model_dump(mode="json") == EXPECTED_ARTIFACT_SHA256

    policy = load_jetson_runtime_policy()
    paths = artifact_paths(policy)
    assert set(paths) == {"producer", "preprocess", "acne", "dry_oily"}
    assert all(Path(path).is_file() and Path(path).stat().st_size > 0 for path in paths.values())
    assert facebeat_engine_path(policy).name == "facebeat_yolo26s_best_sm87_trt103_fp16.engine"


def test_facebeat_backend_uses_only_a_fresh_camera_snapshot() -> None:
    frame = np.full((20, 30, 3), 7, dtype=np.uint8)

    class Camera:
        def status(self) -> dict[str, object]:
            return {"has_fresh_frame": True}

        def snapshot(self) -> np.ndarray:
            return frame.copy()

    class Model:
        observed: np.ndarray | None = None

        def predict(self, value: np.ndarray) -> dict[str, object]:
            self.observed = value
            return {"label": "neutral", "probability": 0.8}

    backend = object.__new__(JetsonPhotoBackend)
    backend._closed = False
    backend.camera = Camera()
    backend.facebeat_model = Model()

    assert backend.predict() == {"label": "neutral", "probability": 0.8}
    assert np.array_equal(backend.facebeat_model.observed, frame)


def test_facebeat_backend_rejects_a_stale_camera_frame() -> None:
    class Camera:
        def status(self) -> dict[str, object]:
            return {"has_fresh_frame": False}

    backend = object.__new__(JetsonPhotoBackend)
    backend._closed = False
    backend.camera = Camera()

    with pytest.raises(RuntimeError, match="fresh camera frame"):
        backend.predict()


def test_normal_request_returns_exact_top3_and_offline_fallback(
    wrapper: TrustedPhotoWrapper,
    catalog: RuntimeCatalog,
) -> None:
    backend = FakePhotoBackend("normal")
    pipeline = _pipeline(wrapper, catalog, backend)
    pipeline.start()
    try:
        response = _post(pipeline, _request())
    finally:
        pipeline.close()

    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "ready"
    assert tuple(item["product_id"] for item in body["items"]) == NORMAL_GOLDEN_IDS
    assert tuple(item["group"] for item in body["items"]) == (
        "toner",
        "serum",
        "moisturizer",
    )
    assert body["fallback_used"] is True
    assert FALLBACK_WARNING in body["warnings"]
    assert backend.capture_calls == 1
    assert backend.infer_calls == 1


def test_failed_photo_quality_returns_422_without_model_inference(
    wrapper: TrustedPhotoWrapper,
    catalog: RuntimeCatalog,
) -> None:
    backend = FakePhotoBackend("retake")
    pipeline = _pipeline(wrapper, catalog, backend)
    pipeline.start()
    try:
        response = _post(pipeline, _request())
    finally:
        pipeline.close()

    assert response.status_code == 422
    body = response.get_json()
    assert body["status"] == "retake"
    assert body["items"] == []
    assert body["reasons"]
    assert backend.capture_calls == 1
    assert backend.infer_calls == 0


def test_one_bad_frame_fails_the_all_five_quality_gate() -> None:
    capture = FakePhotoBackend("normal").capture()
    crops = list(capture.model_crops_bgr)
    crops[2] = np.full_like(crops[2], 8)

    result = evaluate_photo_quality(
        capture.frames_bgr,
        crops,
        capture.metadata,
    )

    assert result.status == "retake"
    assert result.score == 0.0
    assert "blur" in result.reasons
    assert "underexposed" in result.reasons


def test_quality_rejects_four_frames_and_unequal_inputs() -> None:
    capture = FakePhotoBackend("normal").capture()
    four = evaluate_photo_quality(
        capture.frames_bgr[:4],
        capture.model_crops_bgr[:4],
        capture.metadata[:4],
    )
    assert four.status == "retake"
    assert four.reasons == ("insufficient_frames",)

    with pytest.raises(ValueError, match="one-to-one correspondence"):
        evaluate_photo_quality(
            capture.frames_bgr,
            capture.model_crops_bgr[:4],
            capture.metadata,
        )


@pytest.mark.parametrize(
    ("survey_update", "reason"),
    [
        ({"current_symptoms": "severe"}, "severe_current_symptoms"),
        ({"safety_status": ["decline"]}, "safety_answer_required"),
    ],
)
def test_safety_blocks_before_camera_capture(
    survey_update: dict[str, object],
    reason: str,
    wrapper: TrustedPhotoWrapper,
    catalog: RuntimeCatalog,
) -> None:
    backend = FakePhotoBackend("normal")
    pipeline = _pipeline(wrapper, catalog, backend)
    pipeline.start()
    try:
        response = _post(pipeline, _request(**survey_update))
    finally:
        pipeline.close()

    assert response.status_code == 422
    body = response.get_json()
    assert body["status"] == "blocked"
    assert body["reasons"] == [reason]
    assert body["items"] == []
    assert backend.capture_calls == 0
    assert backend.infer_calls == 0


@pytest.mark.parametrize(
    "extra",
    [
        {"analysis_id": "browser-owned-id-is-forbidden"},
        {"artifact_sha256": {"producer": "browser-sha-is-forbidden"}},
        {"photo": {"raw": "raw-face-data-must-not-be-reflected"}},
    ],
)
def test_public_body_rejects_server_owned_photo_and_lineage_fields(
    extra: dict[str, object],
    wrapper: TrustedPhotoWrapper,
    catalog: RuntimeCatalog,
) -> None:
    backend = FakePhotoBackend("normal")
    pipeline = _pipeline(wrapper, catalog, backend)
    pipeline.start()
    payload = _request()
    payload.update(extra)
    try:
        response = _post(pipeline, payload)
    finally:
        pipeline.close()

    assert response.status_code == 400
    body = response.get_json()
    assert body == {
        "status": "error",
        "message": "설문 응답 형식이 올바르지 않습니다.",
        "reasons": ["invalid_survey"],
    }
    serialized = json.dumps(body, ensure_ascii=False)
    assert all(str(value) not in serialized for value in extra.values())
    assert backend.capture_calls == 0
    assert backend.infer_calls == 0


def test_survey_level_analysis_id_is_also_rejected(
    wrapper: TrustedPhotoWrapper,
    catalog: RuntimeCatalog,
) -> None:
    backend = FakePhotoBackend("normal")
    pipeline = _pipeline(wrapper, catalog, backend)
    pipeline.start()
    payload = _request()
    payload["survey"]["analysis_id"] = "browser-id"  # type: ignore[index]
    try:
        response = _post(pipeline, payload)
    finally:
        pipeline.close()

    assert response.status_code == 400
    assert response.get_json()["reasons"] == ["invalid_survey"]
    assert backend.capture_calls == 0
    assert backend.infer_calls == 0


class _RecordingBackend(FakePhotoBackend):
    def __init__(self) -> None:
        super().__init__("normal")
        self.analysis_id: UUID | None = None

    def infer(self, capture, analysis_id: UUID):
        self.analysis_id = analysis_id
        return super().infer(capture, analysis_id)


def _keys(value: object) -> set[str]:
    if isinstance(value, dict):
        result = set(value)
        for nested in value.values():
            result.update(_keys(nested))
        return result
    if isinstance(value, list):
        result: set[str] = set()
        for nested in value:
            result.update(_keys(nested))
        return result
    return set()


def test_public_response_excludes_ids_health_answers_and_raw_model_payload(
    wrapper: TrustedPhotoWrapper,
    catalog: RuntimeCatalog,
) -> None:
    backend = _RecordingBackend()
    pipeline = _pipeline(wrapper, catalog, backend)
    pipeline.start()
    try:
        response = _post(
            pipeline,
            _request(safety_status=["pregnant_or_nursing"]),
        )
    finally:
        pipeline.close()

    assert response.status_code == 200
    body = response.get_json()
    forbidden_keys = {
        "analysis_id",
        "subject_id",
        "survey",
        "safety_status",
        "artifact_sha256",
        "payload",
        "capture",
        "models",
        "probs",
        "infer_ms",
        "frames",
    }
    assert not (_keys(body) & forbidden_keys)
    assert backend.analysis_id is not None
    assert str(backend.analysis_id) not in response.get_data(as_text=True)
    assert "pregnant_or_nursing" not in response.get_data(as_text=True)


def test_real_sqlite_can_return_no_candidate_without_policy_relaxation(
    wrapper: TrustedPhotoWrapper,
    catalog: RuntimeCatalog,
) -> None:
    backend = FakePhotoBackend("normal")
    pipeline = _pipeline(wrapper, catalog, backend)
    pipeline.start()
    strict = _request(
        avoid_groups=["fragrance", "alcohol", "essential_oil", "acid"],
        safety_status=["pregnant_or_nursing", "under_dermatological_care"],
        routine_step="toner",
        budget="under_10000",
    )
    try:
        response = _post(pipeline, strict)
    finally:
        pipeline.close()

    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "no_candidates"
    assert body["items"] == []
    assert body["fallback_used"] is False
    assert body["applied_filters"] == [
        "safety",
        "avoid:fragrance",
        "avoid:alcohol",
        "avoid:essential_oil",
        "avoid:acid",
        "budget",
        "category",
    ]
    assert backend.capture_calls == 1
    assert backend.infer_calls == 1


def test_health_and_mjpeg_stream_use_the_fake_backend(
    wrapper: TrustedPhotoWrapper,
    catalog: RuntimeCatalog,
) -> None:
    backend = FakePhotoBackend("normal")
    pipeline = _pipeline(wrapper, catalog, backend)
    pipeline.start()
    app = create_app(pipeline)
    app.config.update(TESTING=True)
    try:
        with app.test_client() as client:
            health = client.get("/api/health")
            stream = client.get("/api/camera/stream", buffered=False)
            first_chunk = next(iter(stream.response))
            stream.close()
    finally:
        pipeline.close()

    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"
    assert health.get_json()["runtime_ready"] is True
    assert health.get_json()["components"]["backend"] == "fake_normal"
    assert stream.status_code == 200
    assert stream.mimetype == "multipart/x-mixed-replace"
    assert first_chunk.startswith(b"--frame\r\nContent-Type: image/jpeg")


class _BlockingRuntime:
    ready = True

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def analyze(self, _survey: Mapping[str, object], _analysis_id: UUID):
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError("test release was not signalled")
        return {
            "status": "no_candidates",
            "items": [],
            "fallback_used": False,
            "message": "동시성 테스트",
        }


def test_second_analysis_is_rejected_with_busy_409() -> None:
    runtime = _BlockingRuntime()
    app = create_app(runtime)
    app.config.update(TESTING=True)
    first_result: dict[str, object] = {}

    def first_request() -> None:
        with app.test_client() as client:
            first_result["response"] = client.post("/api/analyze", json=_request())

    worker = threading.Thread(target=first_request, daemon=True)
    worker.start()
    assert runtime.entered.wait(timeout=2)
    with app.test_client() as client:
        busy = client.post("/api/analyze", json=_request())
    runtime.release.set()
    worker.join(timeout=2)

    assert not worker.is_alive()
    assert busy.status_code == 409
    assert busy.get_json() == {
        "status": "busy",
        "message": "다른 분석이 진행 중입니다.",
        "reasons": ["busy"],
    }
    assert first_result["response"].status_code == 200  # type: ignore[union-attr]


class _FakePetService:
    def get(self) -> dict[str, object]:
        return {"stage": "pet", "today": {"cleanse": False}}

    def checkin(self, key: str) -> dict[str, object]:
        return {"stage": "pet", "checked": key}

    def yoga_complete(self, score: int, actions: int, victory: bool) -> dict[str, object]:
        return {"score": score, "actions": actions, "victory": victory}


class _FakeFaceYogaService:
    def status(self) -> dict[str, object]:
        return {"available": True, "loaded": True, "classes": ["big_o", "secret"]}

    def predict(self) -> dict[str, object]:
        return {"label": "big_o", "probability": 0.9}


def test_pet_and_face_yoga_routes_validate_narrow_contracts() -> None:
    app = create_app(
        pet_service=_FakePetService(),
        face_yoga_service=_FakeFaceYogaService(),
    )
    app.config.update(TESTING=True)
    with app.test_client() as client:
        state = client.get("/api/pet")
        checkin = client.post("/api/pet/checkin", json={"key": "cleanse"})
        invalid = client.post(
            "/api/pet/yoga-complete",
            json={"score": 10, "actions": 1, "victory": False, "extra": True},
        )
        status = client.get("/api/face-yoga/status")
        prediction = client.post("/api/face-yoga/predict")
        upload = client.post("/api/face-yoga/predict", data=b"jpeg")

    assert state.get_json()["stage"] == "pet"
    assert checkin.get_json()["checked"] == "cleanse"
    assert invalid.status_code == 400
    assert status.get_json()["classes"] == ["big_o"]
    assert prediction.get_json() == {"label": "big_o", "probability": 0.9}
    assert upload.status_code == 400
    assert upload.get_json()["reasons"] == ["frame_upload_forbidden"]


def test_pet_state_uses_existing_schema_without_migration(tmp_path: Path) -> None:
    database = tmp_path / "pet.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """CREATE TABLE pet_state (
                subject_id TEXT PRIMARY KEY, stage TEXT NOT NULL,
                hatch_checkin_count INTEGER NOT NULL, hatched_at TEXT,
                stats_json TEXT NOT NULL, today_json TEXT NOT NULL,
                last_visit_date TEXT, streak INTEGER NOT NULL,
                streak_bumped_today INTEGER NOT NULL, xp INTEGER NOT NULL,
                coins INTEGER NOT NULL, total_yoga INTEGER NOT NULL,
                best_score INTEGER NOT NULL, achievements_json TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        before = tuple(connection.execute("PRAGMA table_info(pet_state)"))

    state = PetStateDB(database).get()

    with sqlite3.connect(database) as connection:
        after = tuple(connection.execute("PRAGMA table_info(pet_state)"))
    assert state["subject_id"] == "local"
    assert before == after


def test_pet_state_creates_writable_database_on_first_start(tmp_path: Path) -> None:
    database = tmp_path / "runtime" / "pet_state.sqlite3"

    state = PetStateDB(database).get()

    assert database.is_file()
    assert state["stage"] == "egg"
    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert connection.execute(
            "SELECT COUNT(*) FROM pet_state WHERE subject_id = ?", ("local",)
        ).fetchone() == (1,)
