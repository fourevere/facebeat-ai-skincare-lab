"""Offline G7 integration audit using in-memory camera/model fixtures."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import yaml

from cosmetic.rag.generate import OllamaExplanationClient, load_ollama_policy
from cosmetic.recommender.g5_contract import load_g5_policy
from cosmetic.recommender.input_adapter import (
    load_photo_adapter_config,
    load_survey_v2_config,
)
from cosmetic.recommender.input_audit import resolve_project_path
from cosmetic.recommender.sqlite_runtime import load_sqlite_runtime
from cosmetic.runtime.fake_backend import FakePhotoBackend
from cosmetic.runtime.jetson_backend import artifact_paths, load_jetson_runtime_policy
from cosmetic.runtime.photo_wrapper import ArtifactPaths, TrustedPhotoWrapper
from cosmetic.runtime.pipeline import AnalysisPipeline
from cosmetic.runtime.quality import load_photo_quality_policy
from cosmetic.web import create_app

AUDIT_VERSION = "g7-runtime-audit-1.0.0"
FORBIDDEN_PUBLIC_KEYS = {
    "analysis_id",
    "subject_id",
    "artifact_sha256",
    "payload",
    "safety_status",
    "pregnant_or_nursing",
    "under_dermatological_care",
    "captured_at",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _logical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _git_metadata(root: Path) -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return commit, bool(status.strip())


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


def _public_forbidden_keys(value: object) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key) in FORBIDDEN_PUBLIC_KEYS:
                found.add(str(key))
            found.update(_public_forbidden_keys(item))
    elif isinstance(value, list):
        for item in value:
            found.update(_public_forbidden_keys(item))
    return found


def _stage_current_hashes(
    root: Path,
    stage: str,
    audit_policy_path: Path,
) -> tuple[dict[str, str], dict[str, str]]:
    """Rebuild the file-hash portion declared by one upstream audit policy."""

    policy = yaml.safe_load(audit_policy_path.read_text(encoding="utf-8"))
    inputs: dict[str, Path] = {"audit_policy": audit_policy_path}
    if stage == "G4":
        inputs.update(
            {
                name: resolve_project_path(root, policy[name])
                for name in (
                    "photo_policy",
                    "survey_policy",
                    "frozen_guard_policy",
                    "g3_runtime_manifest",
                    "g25_freeze_manifest",
                )
            }
        )
        inputs.update(
            {
                f"fixture_{name}": resolve_project_path(root, value)
                for name, value in policy["fixtures"].items()
            }
        )
        inputs.update(
            {
                f"artifact_{name}": resolve_project_path(root, value)
                for name, value in policy["official_artifacts"].items()
            }
        )
    elif stage == "G5":
        inputs.update(
            {
                name: resolve_project_path(root, policy[name])
                for name in ("runtime_manifest", "g4_manifest", "policy")
            }
        )
        inputs.update(
            {
                f"fixture_{name}": resolve_project_path(root, value)
                for name, value in policy["fixtures"].items()
            }
        )
    elif stage == "G6":
        inputs.update(
            {
                name: resolve_project_path(root, policy[name])
                for name in (
                    "g5_manifest",
                    "g3_runtime_manifest",
                    "g4_fixture",
                    "explanation_policy",
                )
            }
        )
    else:  # pragma: no cover - the caller owns this closed stage set.
        raise ValueError(f"unsupported upstream stage: {stage}")
    implementation = {
        name: resolve_project_path(root, value)
        for name, value in policy["implementation"].items()
    }
    return (
        {name: _sha256(path) for name, path in inputs.items()},
        {name: _sha256(path) for name, path in implementation.items()},
    )


def _completed_manifest(
    path: Path,
    stage: str,
    *,
    root: Path,
    audit_policy_path: Path,
) -> dict[str, Any]:
    payload = _read_json(path)
    if (
        payload.get("stage") != stage
        or payload.get("status") != "DONE"
        or payload.get("producer_dirty") is not False
        or payload.get("handoff_ready") is not True
    ):
        raise ValueError(f"G7 requires a clean completed {stage} handoff")
    expected_input, expected_implementation = _stage_current_hashes(
        root,
        stage,
        audit_policy_path,
    )
    if payload.get("input_sha256") != expected_input:
        raise ValueError(f"{stage} input lineage is stale")
    if payload.get("implementation_sha256") != expected_implementation:
        raise ValueError(f"{stage} implementation lineage is stale")
    return payload


def audit_g7_runtime(project_root: Path, policy_path: Path | None = None) -> dict[str, Any]:
    """Exercise every public result state without a camera, GPU or network."""

    root = project_root.resolve()
    audit_file = (policy_path or root / "config" / "g7_audit.yaml").resolve()
    try:
        audit_file.relative_to(root)
    except ValueError as exc:
        raise ValueError("G7 audit policy must stay inside the project root") from exc
    settings = yaml.safe_load(audit_file.read_text(encoding="utf-8"))
    if settings.get("contract_version") != AUDIT_VERSION:
        raise ValueError("unsupported G7 audit policy")
    inputs = {
        name: resolve_project_path(root, path)
        for name, path in settings["inputs"].items()
    }
    implementation = {
        name: resolve_project_path(root, path)
        for name, path in settings["implementation"].items()
    }
    for path in [audit_file, *inputs.values(), *implementation.values()]:
        if not path.is_file():
            raise FileNotFoundError(path)
    for stage in ("G4", "G5", "G6"):
        _completed_manifest(
            inputs[f"{stage.lower()}_manifest"],
            stage,
            root=root,
            audit_policy_path=inputs[f"{stage.lower()}_audit_policy"],
        )

    runtime_policy = load_jetson_runtime_policy(inputs["runtime_policy"])
    paths = artifact_paths(runtime_policy, project_root=root)
    wrapper = TrustedPhotoWrapper(
        ArtifactPaths(**paths),
        quality_policy=load_photo_quality_policy(inputs["photo_quality_policy"]),
        photo_adapter_config_path=inputs["photo_adapter_policy"],
    )
    catalog = load_sqlite_runtime(root, inputs["g3_manifest"])
    g5_policy = load_g5_policy(inputs["g5_policy"])
    photo_config = load_photo_adapter_config(inputs["photo_adapter_policy"])
    survey_config = load_survey_v2_config(inputs["survey_policy"])
    pipeline_settings = {
        "catalog": catalog,
        "g5_policy": g5_policy,
        "photo_config": photo_config,
        "survey_config": survey_config,
    }

    quality_capture = FakePhotoBackend("normal").capture()
    single_bad_crops = list(quality_capture.model_crops_bgr)
    single_bad_crops[2] = single_bad_crops[2].copy()
    single_bad_crops[2].fill(8)
    single_bad_quality = wrapper.evaluate_quality(
        quality_capture.frames_bgr,
        single_bad_crops,
        quality_capture.metadata,
    )
    four_frame_quality = wrapper.evaluate_quality(
        quality_capture.frames_bgr[:4],
        quality_capture.model_crops_bgr[:4],
        quality_capture.metadata[:4],
    )
    if single_bad_quality.status != "retake" or four_frame_quality.reasons != (
        "insufficient_frames",
    ):
        raise ValueError("G7 all-five-frame quality boundary changed")
    unequal_input_rejections = 0
    try:
        wrapper.evaluate_quality(
            quality_capture.frames_bgr,
            quality_capture.model_crops_bgr[:4],
            quality_capture.metadata,
        )
    except ValueError:
        unequal_input_rejections = 1
    if unequal_input_rejections != 1:
        raise ValueError("G7 accepted unequal quality input sequences")

    offline_calls = 0

    def offline_handler(request: httpx.Request) -> httpx.Response:
        nonlocal offline_calls
        offline_calls += 1
        raise httpx.ConnectError("offline", request=request)

    client = OllamaExplanationClient(
        policy=load_ollama_policy(inputs["explanation_policy"]),
        client=httpx.Client(transport=httpx.MockTransport(offline_handler))
    )
    normal_backend = FakePhotoBackend("normal")
    normal_pipeline = AnalysisPipeline(
        normal_backend,
        wrapper,
        **pipeline_settings,
        explanation_client=client,
    )
    normal_pipeline.start()
    app = create_app(normal_pipeline)
    browser = app.test_client()
    normal_http = browser.post("/api/analyze", json={"survey": _survey()})
    normal = normal_http.get_json()
    if normal_http.status_code != 200 or normal.get("status") != "ready":
        raise ValueError("G7 normal browser request did not return ready")
    product_ids = [item["product_id"] for item in normal["items"]]
    expected_ids = ["A000000161571", "A000000206874", "A000000145835"]
    if product_ids != expected_ids or normal.get("fallback_used") is not True:
        raise ValueError("G7 normal Top 3 or Ollama-down fallback changed")
    if offline_calls != 2:
        raise ValueError("G7 did not retry the unavailable Ollama exactly once")
    forbidden = _public_forbidden_keys(normal)
    if forbidden:
        raise ValueError(f"private fields escaped to the browser: {sorted(forbidden)}")
    normal_pipeline.close()

    retake_backend = FakePhotoBackend("retake")
    retake_pipeline = AnalysisPipeline(
        retake_backend, wrapper, **pipeline_settings
    )
    retake_pipeline.start()
    retake = retake_pipeline.analyze(_survey(), uuid4())
    if retake.status != "retake" or retake_backend.infer_calls != 0:
        raise ValueError("G7 retake did not stop before model inference")
    retake_pipeline.close()

    blocked_backend = FakePhotoBackend("normal")
    blocked_pipeline = AnalysisPipeline(
        blocked_backend, wrapper, **pipeline_settings
    )
    blocked_pipeline.start()
    blocked = blocked_pipeline.analyze(
        _survey(current_symptoms="severe"), uuid4()
    )
    declined = blocked_pipeline.analyze(
        _survey(safety_status=["decline"]), uuid4()
    )
    if (
        blocked.status != "blocked"
        or declined.status != "blocked"
        or blocked_backend.capture_calls != 0
    ):
        raise ValueError("G7 safety gates did not stop before capture")
    blocked_pipeline.close()

    empty_backend = FakePhotoBackend("normal")
    empty_pipeline = AnalysisPipeline(
        empty_backend, wrapper, **pipeline_settings
    )
    empty_pipeline.start()
    calls_before_empty = offline_calls
    empty = empty_pipeline.analyze(
        _survey(
            avoid_groups=["fragrance", "alcohol", "essential_oil", "acid"],
            routine_step="toner",
            budget="under_10000",
        ),
        uuid4(),
    )
    if empty.status != "no_candidates" or offline_calls != calls_before_empty:
        raise ValueError("G7 no-candidate path called Ollama or changed status")
    empty_pipeline.close()

    invalid = create_app(FakeWebRuntime()).test_client().post(
        "/api/analyze",
        json={"survey": {**_survey(), "analysis_id": "browser-owned"}},
    )
    if invalid.status_code != 400:
        raise ValueError("G7 accepted a browser-owned analysis identifier")

    producer_commit, producer_dirty = _git_metadata(root)
    outputs = {
        "normal": normal,
        "retake": retake.model_dump(mode="json"),
        "blocked": blocked.model_dump(mode="json"),
        "no_candidates": empty.model_dump(mode="json"),
    }
    return {
        "contract_version": "g7-runtime-manifest-v1",
        "stage": "G7",
        "status": "VERIFYING" if producer_dirty else "DONE",
        "verified_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "producer_commit": producer_commit,
        "producer_dirty": producer_dirty,
        "handoff_ready": not producer_dirty,
        "command": (
            ".\\.venv\\Scripts\\python.exe -B -X utf8 "
            "scripts\\validate_g7_runtime.py --project-root . --write"
        ),
        "exit_code": 0,
        "input_sha256": {
            "audit_policy": _sha256(audit_file),
            **{name: _sha256(path) for name, path in inputs.items()},
            **{f"artifact_{name}": _sha256(path) for name, path in paths.items()},
        },
        "implementation_sha256": {
            name: _sha256(path) for name, path in implementation.items()
        },
        "output_sha256": {
            name: _logical_sha256(value) for name, value in outputs.items()
        },
        "observed_summary": {
            "catalog_products": len(catalog.products),
            "normal_items": len(normal["items"]),
            "normal_model_inference_calls": normal_backend.infer_calls,
            "retake_model_inference_calls": retake_backend.infer_calls,
            "blocked_capture_calls": blocked_backend.capture_calls,
            "no_candidate_items": len(empty.items),
            "ollama_down_retry_calls": offline_calls,
            "browser_private_field_violations": len(forbidden),
            "browser_owned_id_rejections": 1,
            "single_bad_frame_retakes": 1,
            "four_frame_retakes": 1,
            "unequal_quality_input_rejections": unequal_input_rejections,
            "required_output_missing": 0,
            "external_network_requests": 0,
        },
        "samples": [
            {"case": "normal", "status": normal["status"], "product_ids": product_ids},
            {"case": "retake", "status": retake.status, "reasons": list(retake.reasons)},
            {"case": "blocked", "status": blocked.status, "reasons": list(blocked.reasons)},
        ],
        "declared_privacy_policy": {
            "persist_frames": False,
            "persist_photo_payload": False,
            "persist_survey": False,
            "public_forbidden_keys": sorted(FORBIDDEN_PUBLIC_KEYS),
            "observed_public_forbidden_key_violations": len(forbidden),
        },
        "limitations": [
            "Windows audit uses deterministic in-memory frames and does not execute CUDA, TensorRT, webcam, or Gemma",
            "photo-quality thresholds are uncalibrated internal-demo defaults pending Jetson camera samples",
            "actual same-board cold/warm latency, token rate, peak RAM, engine compatibility, and camera quality remain G8",
        ],
        "evidence_path": settings["output"],
    }


class FakeWebRuntime:
    """Never reached by the invalid public-body audit request."""

    ready = True

    def analyze(self, _survey: Mapping[str, object], _analysis_id: Any) -> dict[str, object]:
        raise AssertionError("invalid browser request reached the runtime")
