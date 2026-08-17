"""One-camera adapter for the approved TensorRT skin and FACE BEAT models.

The approved helper module contains MediaPipe/OpenCV preprocessing only.  All
three model calls use TensorRT engines and captured frames are never persisted.
"""

from __future__ import annotations

import hashlib

import importlib.util
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import UUID

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cosmetic.common.paths import CONFIG_DIR, PROJECT_ROOT
from cosmetic.runtime.camera import BufferedCamera
from cosmetic.runtime.trt_models import (
    FACEBEAT_LABELS,
    AcneTensorRTModel,
    DryOilyTensorRTModel,
    FaceBeatTensorRTModel,
)
from cosmetic.runtime.tensorrt_runner import cuda_device_count

JETSON_RUNTIME_CONFIG = CONFIG_DIR / "jetson_runtime.yaml"


class _PolicyModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ServerPolicy(_PolicyModel):
    host: str
    port: int = Field(ge=1, le=65535)
    threads: int = Field(ge=1, le=8)
    max_request_bytes: int = Field(ge=1024, le=1_048_576)


class CameraPolicy(_PolicyModel):
    source: int | str
    width: int = Field(ge=320, le=4096)
    height: int = Field(ge=240, le=2160)
    fps: int = Field(ge=1, le=120)
    required_frames: int = Field(ge=1, le=5)
    capture_interval_seconds: float = Field(ge=0.0, le=2.0)
    capture_timeout_seconds: float = Field(gt=0.0, le=30.0)
    jpeg_quality: int = Field(ge=40, le=95)


class PhotoPathsPolicy(_PolicyModel):
    device_id: str = Field(min_length=1, max_length=128)
    producer: str
    preprocess: str
    acne_model: str
    dry_oily_model: str


class FaceBeatPolicy(_PolicyModel):
    engine: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class PrivacyPolicy(_PolicyModel):
    persist_frames: bool
    persist_photo_payload: bool
    persist_survey: bool
    log_analysis_id: bool
    log_health_answers: bool

    @model_validator(mode="after")
    def _ephemeral_only(self) -> "PrivacyPolicy":
        if any(self.model_dump().values()):
            raise ValueError("G7 runtime must keep photo and survey data ephemeral")
        return self


class JetsonRuntimePolicy(_PolicyModel):
    contract_version: str
    server: ServerPolicy
    camera: CameraPolicy
    photo: PhotoPathsPolicy
    facebeat: FaceBeatPolicy
    privacy: PrivacyPolicy

    @model_validator(mode="after")
    def _known_version(self) -> "JetsonRuntimePolicy":
        if self.contract_version != "jetson-runtime-policy-1.1.0":
            raise ValueError("unsupported Jetson runtime policy")
        if self.camera.required_frames != 5:
            raise ValueError("the approved photo contract requires exactly five frames")
        return self


def load_jetson_runtime_policy(path: Path | None = None) -> JetsonRuntimePolicy:
    target = path or JETSON_RUNTIME_CONFIG
    return JetsonRuntimePolicy.model_validate(yaml.safe_load(target.read_text(encoding="utf-8")))


def _inside_root(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("Jetson artifact path must stay inside project root") from exc
    if not path.is_file():
        raise FileNotFoundError(f"Jetson artifact is missing: {path.name}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def facebeat_engine_path(
    policy: JetsonRuntimePolicy,
    *,
    project_root: Path | None = None,
) -> Path:
    """Resolve and hash the separate FACE BEAT artifact without changing G4."""

    root = (project_root or PROJECT_ROOT).resolve()
    path = _inside_root(root, policy.facebeat.engine)
    if _sha256(path) != policy.facebeat.sha256:
        raise ValueError("FaceBeat engine SHA-256 is not approved")
    return path


def artifact_paths(
    policy: JetsonRuntimePolicy,
    *,
    project_root: Path | None = None,
) -> dict[str, Path]:
    root = (project_root or PROJECT_ROOT).resolve()
    return {
        "producer": _inside_root(root, policy.photo.producer),
        "preprocess": _inside_root(root, policy.photo.preprocess),
        "acne": _inside_root(root, policy.photo.acne_model),
        "dry_oily": _inside_root(root, policy.photo.dry_oily_model),
    }


def _load_team_producer(path: Path, approved_preprocess_path: Path) -> ModuleType:
    module_name = "cosmetic_team_photo_producer"
    parent = str(path.parent)
    # The engine-only helper performs a bare import. Load the approved preprocessor
    # explicitly and pin that exact module object before executing producer code.
    preprocess_path = approved_preprocess_path.resolve()
    if preprocess_path != path.with_name("skin_fullface_preprocess.py").resolve():
        raise ValueError("approved preprocessor must be the producer sibling it imports")
    preprocess_spec = importlib.util.spec_from_file_location(
        "skin_fullface_preprocess", preprocess_path
    )
    if preprocess_spec is None or preprocess_spec.loader is None:
        raise ImportError("team full-face preprocessor could not be loaded")
    preprocess = importlib.util.module_from_spec(preprocess_spec)
    sys.modules["skin_fullface_preprocess"] = preprocess
    preprocess_spec.loader.exec_module(preprocess)
    if Path(preprocess.__file__ or "").resolve() != preprocess_path:
        raise ImportError("loaded preprocessor path differs from approved artifact")
    original_sys_path = sys.path[:]
    try:
        if parent in sys.path:
            sys.path.remove(parent)
        sys.path.insert(0, parent)
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError("team photo producer could not be loaded")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    finally:
        # The producer needs its directory only while its bare imports run.
        # Restoring the search path prevents later imports from being shadowed.
        sys.path[:] = original_sys_path
    if Path(module.__file__ or "").resolve() != path.resolve():
        raise ImportError("loaded producer path differs from approved artifact")
    return module


@dataclass(frozen=True, slots=True)
class PreparedCapture:
    frames_bgr: tuple[Any, ...]
    acne_faces_bgr: tuple[Any, ...]
    model_crops_bgr: tuple[Any, ...]
    metadata: tuple[Any, ...]
    rotations: tuple[float, ...]


class CaptureRetakeError(RuntimeError):
    def __init__(self, reasons: tuple[str, ...]) -> None:
        super().__init__("photo capture must be repeated")
        self.reasons = reasons


class JetsonPhotoBackend:
    """Own one camera, one FaceMesh instance and three TensorRT models."""

    def __init__(
        self,
        policy: JetsonRuntimePolicy | None = None,
        *,
        project_root: Path | None = None,
    ) -> None:
        self.policy = policy or load_jetson_runtime_policy()
        self.project_root = (project_root or PROJECT_ROOT).resolve()
        self.paths = artifact_paths(self.policy, project_root=self.project_root)
        self.facebeat_path = facebeat_engine_path(
            self.policy,
            project_root=self.project_root,
        )
        self.team = _load_team_producer(
            self.paths["producer"],
            self.paths["preprocess"],
        )
        self.camera = BufferedCamera(
            source=self.policy.camera.source,
            width=self.policy.camera.width,
            height=self.policy.camera.height,
            fps=self.policy.camera.fps,
            jpeg_quality=self.policy.camera.jpeg_quality,
        )
        self.acne_model = AcneTensorRTModel(self.paths["acne"])
        self.acne_model.warmup()
        self.dry_oily_model = DryOilyTensorRTModel(self.paths["dry_oily"])
        self.dry_oily_model.warmup()
        self.facebeat_model = FaceBeatTensorRTModel(self.facebeat_path)
        self.facebeat_model.warmup()
        self.face_mesh = self.team.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )
        self._closed = False

    def start(self) -> None:
        self.camera.start()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.camera.stop()
        self.face_mesh.close()
        self.facebeat_model.close()
        self.dry_oily_model.close()
        self.acne_model.close()

    def health(self) -> dict[str, object]:
        return {
            "backend": "jetson_tensorrt_three_model",
            "models_loaded": not self._closed,
            "facebeat_loaded": not self._closed,
            "camera": self.camera.status(),
            "runtime_versions": {
                "python": sys.version.split()[0],
                "opencv": str(getattr(self.team.cv2, "__version__", "unknown")),
                "mediapipe": str(getattr(self.team.mp, "__version__", "unknown")),
                "numpy": str(getattr(self.team.np, "__version__", "unknown")),
                "tensorrt": str(
                    getattr(self.acne_model.runner.trt, "__version__", "unknown")
                ),
            },
            "cuda_available": cuda_device_count() > 0,
        }

    def preview_jpeg(self) -> bytes | None:
        return self.camera.jpeg()

    def preview_stream(self) -> Any:
        return self.camera.mjpeg()

    def status(self) -> dict[str, object]:
        loaded = not self._closed
        return {
            "available": loaded,
            "loaded": loaded,
            "classes": FACEBEAT_LABELS,
        }

    def predict(self) -> dict[str, object]:
        if self._closed:
            raise RuntimeError("FaceBeat backend is closed")
        if self.camera.status().get("has_fresh_frame") is not True:
            raise RuntimeError("fresh camera frame is unavailable")
        frame = self.camera.snapshot()
        if frame is None:
            raise RuntimeError("camera frame is unavailable")
        return self.facebeat_model.predict(frame)

    def capture(self) -> PreparedCapture:
        camera = self.policy.camera
        try:
            frames = self.camera.fresh_frames(
                camera.required_frames,
                interval_seconds=camera.capture_interval_seconds,
                timeout_seconds=camera.capture_timeout_seconds,
            )
        except (TimeoutError, RuntimeError) as exc:
            raise CaptureRetakeError(("insufficient_frames",)) from exc

        acne_faces: list[Any] = []
        crops: list[Any] = []
        metadata: list[Any] = []
        rotations: list[float] = []
        from cosmetic.runtime.quality import FrameFaceMetadata

        for frame in frames:
            landmarks = self.team.detect_landmarks(self.face_mesh, frame)
            if landmarks is None:
                raise CaptureRetakeError(("unaligned",))
            bbox = self.team.get_face_bbox(frame, landmarks)
            if bbox is None:
                raise CaptureRetakeError(("face_too_small",))
            fullface = self.team.natural_fullface_crop(
                frame,
                self.face_mesh,
                self.team.FACE_OVAL_IDX,
                self.team.LEFT_EYE_IDX,
                self.team.RIGHT_EYE_IDX,
                first_landmarks=landmarks,
            )
            crop = fullface.get("crop_bgr")
            if crop is None:
                raise CaptureRetakeError(("unaligned",))
            x1, y1, x2, y2 = bbox
            acne_face = frame[y1:y2, x1:x2].copy()
            if acne_face.size == 0:
                raise CaptureRetakeError(("face_too_small",))
            status = str(fullface.get("status") or "")
            metadata.append(FrameFaceMetadata(fullface_status=status, face_bbox=bbox))
            rotations.append(float(fullface.get("rotation_deg", 0.0)))
            acne_faces.append(acne_face)
            crops.append(crop)
        return PreparedCapture(
            frames_bgr=frames,
            acne_faces_bgr=tuple(acne_faces),
            model_crops_bgr=tuple(crops),
            metadata=tuple(metadata),
            rotations=tuple(rotations),
        )

    def infer(self, capture: PreparedCapture, analysis_id: UUID) -> dict[str, object]:
        acne = self.acne_model.predict_faces(list(capture.acne_faces_bgr))
        dry_oily = self.dry_oily_model.infer_crops(list(capture.model_crops_bgr))
        overall = self.team.make_photo_overall(acne, dry_oily)
        return {
            "schema_version": "1.0",
            "analysis_id": str(analysis_id),
            "subject_id": None,
            "captured_at": datetime.now().astimezone().isoformat(),
            "device_id": self.policy.photo.device_id,
            "source": "jetson_photo_analysis",
            "photo": {"acne": acne, "dry_oily": dry_oily},
            "overall": overall,
            "capture": {
                "frames": len(capture.frames_bgr),
                "fullface_status": "ok",
                # Match the official producer's representative valid[-1].
                "fullface_rotation_deg": capture.rotations[-1] if capture.rotations else 0.0,
            },
            "models": {
                "acne": self.paths["acne"].name,
                "dry_oily": self.paths["dry_oily"].name,
            },
            "notice": [
                "Dry/Oily probability is a classifier probability, not a direct sebum measurement.",
                "This system is for cosmetic skin analysis, not medical diagnosis.",
            ],
        }
