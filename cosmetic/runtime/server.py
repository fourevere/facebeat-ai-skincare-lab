"""Executable same-board Flask service for camera and TensorRT inference."""

from __future__ import annotations

import argparse
import atexit
import ipaddress
import json
import logging
import socket
import time
from pathlib import Path

from waitress import create_server

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.pet_state import PetStateDB
from cosmetic.rag.generate import OllamaExplanationClient, load_ollama_policy
from cosmetic.recommender.g5_contract import load_g5_policy
from cosmetic.recommender.input_adapter import (
    load_photo_adapter_config,
    load_survey_v2_config,
)
from cosmetic.recommender.sqlite_runtime import load_sqlite_runtime
from cosmetic.runtime.jetson_backend import (
    JetsonPhotoBackend,
    artifact_paths,
    load_jetson_runtime_policy,
)
from cosmetic.runtime.photo_wrapper import ArtifactPaths, TrustedPhotoWrapper
from cosmetic.runtime.pc_webcam import PCQualityWrapper, PCWebcamBackend
from cosmetic.runtime.pipeline import AnalysisPipeline
from cosmetic.runtime.quality import load_photo_quality_policy
from cosmetic.web import create_app
from cosmetic.web.db_chat import DatabaseChatService

def build_pipeline(
    *,
    project_root: Path | None = None,
    pc_webcam: bool = False,
    camera_source: int | str | None = None,
) -> AnalysisPipeline:
    """Validate lineage, load frozen SQLite, then initialize one photo backend."""

    root = (project_root or PROJECT_ROOT).resolve()
    policy = load_jetson_runtime_policy()
    if pc_webcam:
        # This branch intentionally does not resolve, hash, import, deserialize,
        # or execute any TensorRT engine file.
        wrapper = PCQualityWrapper(load_photo_quality_policy())
        backend = PCWebcamBackend(
            policy,
            project_root=root,
            camera_source=camera_source,
        )
    else:
        paths = artifact_paths(policy, project_root=root)
        wrapper = TrustedPhotoWrapper(
            ArtifactPaths(**paths),
            quality_policy=load_photo_quality_policy(),
        )
        backend = JetsonPhotoBackend(policy, project_root=root)
    return AnalysisPipeline(
        backend,
        wrapper,
        catalog=load_sqlite_runtime(root, root / "data" / "catalog.runtime.json"),
        g5_policy=load_g5_policy(),
        explanation_client=OllamaExplanationClient(policy=load_ollama_policy()),
        photo_config=load_photo_adapter_config(),
        survey_config=load_survey_v2_config(),
    )


def _lan_ipv4_addresses() -> tuple[str, ...]:
    addresses: set[str] = set()
    try:
        candidates = (
            item[4][0]
            for item in socket.getaddrinfo(
                socket.gethostname(), None, socket.AF_INET, socket.SOCK_STREAM
            )
        )
        addresses.update(candidates)
    except OSError:
        pass
    try:
        # A UDP connect sends no payload; it only asks the routing table which
        # local interface would be used for an ordinary outbound connection.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            addresses.add(probe.getsockname()[0])
    except OSError:
        pass
    return tuple(
        sorted(
            address
            for address in addresses
            if not (
                (parsed := ipaddress.ip_address(address)).is_loopback
                or parsed.is_link_local
                or parsed.is_unspecified
            )
        )
    )


def _print_urls(host: str, port: int) -> None:
    urls = [f"http://127.0.0.1:{port}"]
    if host in {"0.0.0.0", "::"}:
        urls.extend(f"http://{address}:{port}" for address in _lan_ipv4_addresses())
    elif host not in {"127.0.0.1", "localhost"}:
        urls = [f"http://{host}:{port}"]
    print("\nFACE BEAT 서버가 시작되었습니다.", flush=True)
    for url in dict.fromkeys(urls):
        print(f"  {url}", flush=True)
    print("종료: Ctrl+C\n", flush=True)


def run_server(
    *,
    host: str,
    port: int,
    threads: int,
    check: bool,
    pet_database_path: Path | None = None,
    project_root: Path | None = None,
    pc_webcam: bool = False,
    camera_source: int | str | None = None,
) -> None:
    root = (project_root or PROJECT_ROOT).resolve()
    policy = load_jetson_runtime_policy()
    pipeline = build_pipeline(
        project_root=root,
        pc_webcam=pc_webcam,
        camera_source=camera_source,
    )
    atexit.register(pipeline.close)
    pipeline.start()
    if check:
        # Camera opening happens in its single owner thread.  Wait briefly for
        # a first frame; this is a startup check, not a model benchmark.
        # Some Windows DirectShow drivers take tens of seconds to deliver the
        # first frame after negotiating resolution and MJPEG mode.
        deadline = time.monotonic() + (45.0 if pc_webcam else 10.0)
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
        manifest_path=root / "data" / "catalog.runtime.json",
        policy=load_ollama_policy(),
    )
    atexit.register(chat_service.close)
    app = create_app(
        pipeline,
        max_request_bytes=policy.server.max_request_bytes,
        pet_service=pet_service,
        face_yoga_service=(None if pc_webcam else pipeline.backend),
        db_chat_service=chat_service,
    )
    logging.basicConfig()
    server = create_server(
        app,
        host=host,
        port=port,
        threads=threads,
        clear_untrusted_proxy_headers=True,
        ident="face-beat",
    )
    _print_urls(host, port)
    server.run()


def parse_args() -> argparse.Namespace:
    policy = load_jetson_runtime_policy()
    parser = argparse.ArgumentParser(
        description="Run either the Jetson TensorRT service or PC webcam-only check.",
    )
    parser.add_argument("--host", default=policy.server.host)
    parser.add_argument("--port", type=int, default=policy.server.port)
    parser.add_argument("--threads", type=int, default=policy.server.threads)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Initialize the selected runtime and camera, print sanitized health, then exit.",
    )
    parser.add_argument(
        "--pet-db",
        type=Path,
        default=None,
        help="Optional pet DB path; default: data/runtime/pet_state.sqlite3.",
    )
    parser.add_argument(
        "--pc-webcam",
        action="store_true",
        help="Use the PC webcam and quality gate while skipping all TensorRT engines.",
    )
    parser.add_argument(
        "--camera",
        default=None,
        help="Camera index or OpenCV source for --pc-webcam; default: 0.",
    )
    return parser.parse_args()


def _camera_source(value: str | None) -> int | str | None:
    if value is None:
        return None
    stripped = value.strip()
    return int(stripped) if stripped.isdigit() else stripped


def main() -> None:
    args = parse_args()
    run_server(
        host=args.host,
        port=args.port,
        threads=args.threads,
        check=args.check,
        pet_database_path=args.pet_db,
        pc_webcam=args.pc_webcam,
        camera_source=_camera_source(args.camera),
    )


if __name__ == "__main__":
    main()
