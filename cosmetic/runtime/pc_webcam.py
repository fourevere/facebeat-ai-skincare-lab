"""PC webcam backend that never imports, deserializes, or executes TensorRT."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.recommender.input_contract import PhotoQuality
from cosmetic.runtime.camera import BufferedCamera
from cosmetic.runtime.jetson_backend import (
    CaptureRetakeError,
    JetsonRuntimePolicy,
    PreparedCapture,
    _inside_root,
    _load_team_producer,
    load_jetson_runtime_policy,
)
from cosmetic.runtime.quality import (
    FrameFaceMetadata,
    PhotoQualityPolicy,
    evaluate_photo_quality,
    load_photo_quality_policy,
)


class PCQualityWrapper:
    """Evaluate camera quality without reading either TensorRT engine file."""

    def __init__(self, policy: PhotoQualityPolicy | None = None) -> None:
        self._policy = policy or load_photo_quality_policy()

    def evaluate_quality(
        self,
        frames_bgr: Sequence[np.ndarray],
        crops_bgr: Sequence[np.ndarray],
        metadata: Sequence[FrameFaceMetadata | Mapping[str, Any]],
    ) -> PhotoQuality:
        return evaluate_photo_quality(
            frames_bgr,
            crops_bgr,
            metadata,
            policy=self._policy,
        )

    def wrap(self, *_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("TensorRT photo wrapping is disabled in PC webcam mode")


class PCWebcamBackend:
    """Own the real PC camera and MediaPipe quality path, with inference off."""

    inference_enabled = False

    def __init__(
        self,
        policy: JetsonRuntimePolicy | None = None,
        *,
        project_root: Path | None = None,
        camera_source: int | str | None = None,
    ) -> None:
        self.policy = policy or load_jetson_runtime_policy()
        self.project_root = (project_root or PROJECT_ROOT).resolve()
        producer = _inside_root(self.project_root, self.policy.photo.producer)
        preprocess = _inside_root(self.project_root, self.policy.photo.preprocess)
        self.team = _load_team_producer(producer, preprocess)
        self.camera = BufferedCamera(
            source=(self.policy.camera.source if camera_source is None else camera_source),
            width=self.policy.camera.width,
            height=self.policy.camera.height,
            fps=self.policy.camera.fps,
            jpeg_quality=self.policy.camera.jpeg_quality,
        )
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

    def health(self) -> dict[str, object]:
        return {
            "backend": "pc_webcam_no_inference",
            "mode": "pc_webcam",
            "inference_enabled": False,
            "models_loaded": False,
            "facebeat_loaded": False,
            "engine_status": "skipped",
            "capabilities": {
                "camera": True,
                "quality_check": True,
                "skin_inference": False,
                "face_yoga": False,
            },
            "camera": self.camera.status(),
            "runtime_versions": {
                "python": sys.version.split()[0],
                "opencv": str(getattr(self.team.cv2, "__version__", "unknown")),
                "mediapipe": str(getattr(self.team.mp, "__version__", "unknown")),
                "numpy": str(getattr(self.team.np, "__version__", "unknown")),
                "tensorrt": "skipped",
            },
            "cuda_available": False,
        }

    def preview_stream(self) -> Any:
        return self.camera.mjpeg()

    def status(self) -> dict[str, object]:
        return {"available": False, "loaded": False, "classes": ()}

    def predict(self) -> dict[str, object]:
        raise RuntimeError("FACE BEAT TensorRT inference is skipped in PC webcam mode")

    def capture(self) -> PreparedCapture:
        camera_policy = self.policy.camera
        try:
            frames = self.camera.fresh_frames(
                camera_policy.required_frames,
                interval_seconds=camera_policy.capture_interval_seconds,
                timeout_seconds=camera_policy.capture_timeout_seconds,
            )
        except (TimeoutError, RuntimeError) as exc:
            raise CaptureRetakeError(("insufficient_frames",)) from exc

        acne_faces: list[Any] = []
        crops: list[Any] = []
        metadata: list[Any] = []
        rotations: list[float] = []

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

    def infer(self, _capture: PreparedCapture, _analysis_id: UUID) -> dict[str, object]:
        raise RuntimeError("TensorRT skin inference is skipped in PC webcam mode")
