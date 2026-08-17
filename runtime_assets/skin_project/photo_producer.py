"""Torch-free MediaPipe helpers used by the TensorRT photo runtime."""

from __future__ import annotations

from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from skin_fullface_preprocess import connection_indices, natural_fullface_crop


FACE_MARGIN_X = 0.08
FACE_MARGIN_Y = 0.08
MIN_FACE_AREA_RATIO = 0.08

mp_face_mesh = mp.solutions.face_mesh
FACE_OVAL_IDX = connection_indices(mp_face_mesh.FACEMESH_FACE_OVAL)
LEFT_EYE_IDX = connection_indices(mp_face_mesh.FACEMESH_LEFT_EYE)
RIGHT_EYE_IDX = connection_indices(mp_face_mesh.FACEMESH_RIGHT_EYE)


def detect_landmarks(face_mesh: Any, frame_bgr: np.ndarray) -> Any | None:
    """Return the first MediaPipe face mesh detected in one BGR frame."""

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)
    if not result.multi_face_landmarks:
        return None
    return result.multi_face_landmarks[0]


def get_face_bbox(
    frame_bgr: np.ndarray,
    face_landmarks: Any,
) -> tuple[int, int, int, int] | None:
    """Build the legacy acne crop box without loading either model."""

    height, width = frame_bgr.shape[:2]
    xs = np.asarray(
        [landmark.x * width for landmark in face_landmarks.landmark],
        dtype=np.float32,
    )
    ys = np.asarray(
        [landmark.y * height for landmark in face_landmarks.landmark],
        dtype=np.float32,
    )
    x1, x2 = int(np.min(xs)), int(np.max(xs))
    y1, y2 = int(np.min(ys)), int(np.max(ys))
    box_width, box_height = x2 - x1, y2 - y1
    margin_x = int(box_width * FACE_MARGIN_X)
    margin_y = int(box_height * FACE_MARGIN_Y)
    x1, y1 = max(0, x1 - margin_x), max(0, y1 - margin_y)
    x2, y2 = min(width, x2 + margin_x), min(height, y2 + margin_y)
    if x2 <= x1 or y2 <= y1:
        return None
    area_ratio = ((x2 - x1) * (y2 - y1)) / float(width * height)
    return None if area_ratio < MIN_FACE_AREA_RATIO else (x1, y1, x2, y2)


def make_photo_overall(
    acne_result: dict[str, Any],
    oil_result: dict[str, Any],
) -> dict[str, Any]:
    """Preserve the legacy display summary for the strict photo contract."""

    skin_type_ko = "지성 경향" if oil_result["label"] == "oily" else "건성 경향"
    priorities: list[str] = []
    if acne_result["grade"] >= 2:
        priorities.append("여드름")
    if oil_result["label"] == "oily" and oil_result["oily_probability"] >= 0.65:
        priorities.append("유분/지성")
    elif oil_result["label"] == "dry" and oil_result["dry_probability"] >= 0.65:
        priorities.append("건조 경향")
    if not priorities:
        priorities.append("사진 모델에서 뚜렷한 우선 항목 없음")
    return {
        "profile_ko": f"{skin_type_ko} / 여드름 {acne_result['grade_name']}",
        "skin_type_ko": skin_type_ko,
        "priority_concerns": priorities,
    }
