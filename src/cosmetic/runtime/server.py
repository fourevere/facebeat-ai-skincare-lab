"""Executable same-board Flask service for camera and TensorRT inference."""

from __future__ import annotations

import argparse
import atexit
import json
import time
from pathlib import Path
from typing import Literal

from waitress import serve

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.pet_state import PetStateDB
from cosmetic.rag.generate import OllamaExplanationClient, load_ollama_policy
from cosmetic.recommender.g5_contract import load_g5_policy
from cosmetic.recommender.input_adapter import (
    load_photo_adapter_config,
    load_survey_v2_config,
)
from cosmetic.recommender.sqlite_runtime import load_sqlite_runtime
from cosmetic.runtime.fake_backend import FakePhotoBackend
from cosmetic.runtime.jetson_backend import (
    JetsonPhotoBackend,
    artifact_paths,
    load_jetson_runtime_policy,
)
from cosmetic.runtime.photo_wrapper import ArtifactPaths, TrustedPhotoWrapper
from cosmetic.runtime.pipeline import AnalysisPipeline
from cosmetic.runtime.quality import load_photo_quality_policy
from cosmetic.web import create_app
from cosmetic.web.db_chat import DatabaseChatService

BackendName = Literal["jetson", "fake-normal", "fake-retake"]


def build_pipeline(
    backend_name: BackendName = "jetson",
    *,
    project_root: Path | None = None,
) -> AnalysisPipeline:
    """Validate lineage, load frozen SQLite, then initialize one photo backend."""

    root = (project_root or PROJECT_ROOT).resolve()
    policy = load_jetson_runtime_policy(root / "config" / "jetson_runtime.yaml")
    paths = artifact_paths(policy, project_root=root)
    # Hash the approved engine-only helper before importing it.
    wrapper = TrustedPhotoWrapper(
        ArtifactPaths(**paths),
        quality_policy=load_photo_quality_policy(root / "config" / "photo_quality.yaml"),
        photo_adapter_config_path=root / "config" / "photo_adapter.yaml",
    )
    if backend_name == "jetson":
        backend = JetsonPhotoBackend(policy, project_root=root)
    elif backend_name == "fake-normal":
        backend = FakePhotoBackend("normal")
    elif backend_name == "fake-retake":
        backend = FakePhotoBackend("retake")
    else:  # pragma: no cover - argparse and Literal keep this unreachable.
        raise ValueError("unsupported runtime backend")
    return AnalysisPipeline(
        backend,
        wrapper,
        catalog=load_sqlite_runtime(
            root, root / "data" / "processed" / "catalog.runtime.json"
        ),
        g5_policy=load_g5_policy(root / "config" / "g5_recommender.yaml"),
        explanation_client=OllamaExplanationClient(
            policy=load_ollama_policy(root / "config" / "explanation.yaml")
        ),
        photo_config=load_photo_adapter_config(root / "config" / "photo_adapter.yaml"),
        survey_config=load_survey_v2_config(
            root / "config" / "survey_contract_v2.yaml"
        ),
    )


def run_server(
    *,
    backend_name: BackendName,
    host: str,
    port: int,
    threads: int,
    check: bool,
    pet_database_path: Path | None = None,
    project_root: Path | None = None,
) -> None:
    root = (project_root or PROJECT_ROOT).resolve()
    policy = load_jetson_runtime_policy(root / "config" / "jetson_runtime.yaml")
    pipeline = build_pipeline(backend_name, project_root=root)
    atexit.register(pipeline.close)
    pipeline.start()
    if check:
        # Camera opening happens in its single owner thread.  Wait briefly for
        # a first frame; this is a startup check, not a model benchmark.
        deadline = time.monotonic() + 10.0
        health = pipeline.health()
        while time.monotonic() < deadline:
            camera = health.get("camera")
            if isinstance(camera, dict) and camera.get("has_fresh_frame") is True:
                break
            time.sleep(0.1)
            health = pipeline.health()
        print(json.dumps(health, ensure_ascii=False, sort_keys=True))
        pipeline.close()
        if health.get("ready") is not True:
            raise SystemExit(1)
        return
    # Keep the SHA-verified product catalog immutable. Skin-fairy progress is
    # mutable, so it lives in a dedicated SQLite database created on demand.
    pet_path = (pet_database_path or root / "data" / "runtime" / "pet_state.sqlite3").resolve()
    pet_service = PetStateDB(pet_path)
    chat_service = DatabaseChatService(
        manifest_path=root / "data" / "processed" / "catalog.runtime.json",
        policy=load_ollama_policy(root / "config" / "explanation.yaml"),
    )
    atexit.register(chat_service.close)
    app = create_app(
        pipeline,
        max_request_bytes=policy.server.max_request_bytes,
        pet_service=pet_service,
        face_yoga_service=(pipeline.backend if backend_name == "jetson" else None),
        db_chat_service=chat_service,
    )
    serve(
        app,
        host=host,
        port=port,
        threads=threads,
        clear_untrusted_proxy_headers=True,
        ident="cosmetic-g7",
    )


def parse_args() -> argparse.Namespace:
    policy = load_jetson_runtime_policy()
    parser = argparse.ArgumentParser(
        description="Run the webcam → three TensorRT models → Top 3 Jetson demonstration.",
    )
    parser.add_argument(
        "--backend",
        choices=("jetson", "fake-normal", "fake-retake"),
        default="jetson",
        help="Use fake-normal only for Windows contract demonstrations.",
    )
    parser.add_argument("--host", default=policy.server.host)
    parser.add_argument("--port", type=int, default=policy.server.port)
    parser.add_argument("--threads", type=int, default=policy.server.threads)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Initialize artifacts/models/camera, print sanitized health, then exit.",
    )
    parser.add_argument(
        "--pet-db",
        type=Path,
        default=None,
        help="Optional pet DB path; default: data/runtime/pet_state.sqlite3.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_server(
        backend_name=args.backend,
        host=args.host,
        port=args.port,
        threads=args.threads,
        check=args.check,
        pet_database_path=args.pet_db,
    )


if __name__ == "__main__":
    main()
