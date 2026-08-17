"""Deterministic camera/model stand-in for Windows G7 integration tests."""

from __future__ import annotations

import base64
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

import numpy as np

from cosmetic.runtime.jetson_backend import PreparedCapture
from cosmetic.runtime.quality import FrameFaceMetadata

# A tiny valid JPEG keeps the development UI endpoint testable without OpenCV.
_JPEG = base64.b64decode(
    b"/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////2wBDAf//////////////////////////////////////////////////////////////////////////////////////wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAf/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIQAxAAAAF//8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABBQJ//8QAFBEBAAAAAAAAAAAAAAAAAAAAAP/aAAgBAwEBPwF//8QAFBEBAAAAAAAAAAAAAAAAAAAAAP/aAAgBAgEBPwF//8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQAGPwJ//8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPyF//9oADAMBAAIAAwAAABAf/8QAFBEBAAAAAAAAAAAAAAAAAAAAAP/aAAgBAwEBPxB//8QAFBEBAAAAAAAAAAAAAAAAAAAAAP/aAAgBAgEBPxB//8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxB//9k="
)


def _textured_image(height: int, width: int) -> np.ndarray:
    rows, columns = np.indices((height, width))
    # One-pixel texture stays comfortably above the uncalibrated Laplacian
    # threshold, which makes this a contract fixture rather than a camera claim.
    checker = ((rows + columns) % 2).astype(np.uint8)
    gray = np.where(checker == 0, 72, 184).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


class FakePhotoBackend:
    """Return model-shaped data while recording whether expensive stages ran."""

    def __init__(self, mode: Literal["normal", "retake"] = "normal") -> None:
        self.mode = mode
        self.capture_calls = 0
        self.infer_calls = 0
        self.started = False

    def start(self) -> None:
        self.started = True

    def close(self) -> None:
        self.started = False

    def health(self) -> dict[str, object]:
        return {
            "backend": f"fake_{self.mode}",
            "models_loaded": True,
            "camera": {"opened": self.started, "has_fresh_frame": self.started, "error": None},
        }

    def preview_jpeg(self) -> bytes:
        return _JPEG

    def preview_stream(self) -> Any:
        while self.started:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + _JPEG + b"\r\n"

    def capture(self) -> PreparedCapture:
        self.capture_calls += 1
        if self.mode == "retake":
            frame = np.full((480, 640, 3), 8, dtype=np.uint8)
            crop = np.full((256, 256, 3), 8, dtype=np.uint8)
        else:
            frame = _textured_image(480, 640)
            crop = _textured_image(256, 256)
        frames = tuple(frame.copy() for _ in range(5))
        crops = tuple(crop.copy() for _ in range(5))
        metadata = tuple(
            FrameFaceMetadata(fullface_status="ok", face_bbox=(160, 60, 480, 420))
            for _ in range(5)
        )
        return PreparedCapture(
            frames_bgr=frames,
            acne_faces_bgr=crops,
            model_crops_bgr=crops,
            metadata=metadata,
            rotations=(0.0,) * 5,
        )

    def infer(self, capture: PreparedCapture, analysis_id: UUID) -> dict[str, object]:
        self.infer_calls += 1
        frames = len(capture.frames_bgr)
        return {
            "schema_version": "1.0",
            "analysis_id": str(analysis_id),
            "subject_id": None,
            "captured_at": datetime.now().astimezone().isoformat(),
            "device_id": "windows-contract-fixture",
            "source": "jetson_photo_analysis",
            "photo": {
                "acne": {
                    "grade": 0,
                    "grade_name": "Grade 0",
                    "grade_desc": "Mild",
                    "probs": [0.86, 0.12, 0.015, 0.005],
                    "acne_count": 1,
                    "infer_ms": 19.2,
                    "frames": frames,
                },
                "dry_oily": {
                    "label": "oily",
                    "confidence": 0.8,
                    "dry_probability": 0.2,
                    "oily_probability": 0.8,
                    "infer_ms": 626.0,
                    "frames": frames,
                    "input_preprocessing": "mediapipe_eye_alignment_natural_fullface_square_crop",
                },
            },
            "overall": {
                "profile_ko": "지성 경향 / 여드름 Grade 0",
                "skin_type_ko": "지성 경향",
                "priority_concerns": ["유분/지성"],
            },
            "capture": {
                "frames": frames,
                "fullface_status": "ok",
                "fullface_rotation_deg": 0.0,
            },
            "models": {
                "acne": "acne_lds_fold0_fp16.engine",
                "dry_oily": "skin_type_resnet50_sm87_trt103_fp16.engine",
            },
            "notice": [
                "Dry/Oily probability is a classifier probability, not a direct sebum measurement.",
                "This system is for cosmetic skin analysis, not medical diagnosis.",
            ],
        }
