"""Natural full-face preprocessing used by the v8 FULL-FACE training notebook.

The classifier input is intentionally limited to geometric operations:

1. detect FaceMesh landmarks on the original BGR frame;
2. rotate around the eye midpoint so the eye line is horizontal;
3. detect landmarks again on the aligned frame;
4. expand the face oval by small fixed margins;
5. return a natural square crop, using reflected padding only at image edges.

No skin mask, feature removal, color fill, white balance, histogram operation,
CLAHE, blur, or skin-color normalization is applied.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np


SIDE_MARGIN_RATIO = 0.08
TOP_MARGIN_RATIO = 0.12
BOTTOM_MARGIN_RATIO = 0.06
MIN_FACE_SIZE = 80
MAX_ABS_ROTATION_DEG = 35.0


def connection_indices(connections: Iterable[Tuple[int, int]]) -> Sequence[int]:
    indices = set()
    for left, right in connections:
        indices.add(left)
        indices.add(right)
    return sorted(indices)


def lm_xy_float(face_landmarks: Any, index: int, width: int, height: int) -> np.ndarray:
    landmark = face_landmarks.landmark[index]
    return np.array(
        [
            np.clip(landmark.x * width, 0, width - 1),
            np.clip(landmark.y * height, 0, height - 1),
        ],
        dtype=np.float32,
    )


def points_from_indices(
    face_landmarks: Any,
    indices: Sequence[int],
    width: int,
    height: int,
) -> np.ndarray:
    return np.array(
        [lm_xy_float(face_landmarks, index, width, height) for index in indices],
        dtype=np.float32,
    )


def detect_first_face(frame_bgr: np.ndarray, face_mesh: Any) -> Optional[Any]:
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)
    if not result.multi_face_landmarks:
        return None
    return result.multi_face_landmarks[0]


def eye_center(
    face_landmarks: Any,
    indices: Sequence[int],
    width: int,
    height: int,
) -> Optional[np.ndarray]:
    points = points_from_indices(face_landmarks, indices, width, height)
    if len(points) == 0:
        return None
    return points.mean(axis=0)


def transform_point(matrix: np.ndarray, point: np.ndarray) -> np.ndarray:
    homogeneous = np.array([point[0], point[1], 1.0], dtype=np.float32)
    return matrix @ homogeneous


def choose_rotation_angle(
    face_landmarks: Any,
    width: int,
    height: int,
    left_eye_indices: Sequence[int],
    right_eye_indices: Sequence[int],
) -> Tuple[float, Optional[np.ndarray]]:
    left = eye_center(face_landmarks, left_eye_indices, width, height)
    right = eye_center(face_landmarks, right_eye_indices, width, height)
    if left is None or right is None:
        return 0.0, None

    if left[0] > right[0]:
        left, right = right, left

    dx = float(right[0] - left[0])
    dy = float(right[1] - left[1])
    center = (left + right) * 0.5
    if abs(dx) < 1e-6:
        return 0.0, center

    raw_angle = float(np.degrees(np.arctan2(dy, dx)))
    if abs(raw_angle) > MAX_ABS_ROTATION_DEG:
        return 0.0, center

    best_angle = 0.0
    best_error = float("inf")
    for angle in (raw_angle, -raw_angle):
        matrix = cv2.getRotationMatrix2D(tuple(center), angle, 1.0)
        transformed_left = transform_point(matrix, left)
        transformed_right = transform_point(matrix, right)
        error = abs(float(transformed_left[1] - transformed_right[1]))
        if error < best_error:
            best_error = error
            best_angle = float(angle)
    return best_angle, center


def rotate_face(
    frame_bgr: np.ndarray,
    face_landmarks: Any,
    left_eye_indices: Sequence[int],
    right_eye_indices: Sequence[int],
) -> Tuple[np.ndarray, float]:
    height, width = frame_bgr.shape[:2]
    angle, eye_midpoint = choose_rotation_angle(
        face_landmarks,
        width,
        height,
        left_eye_indices,
        right_eye_indices,
    )
    if eye_midpoint is None or abs(angle) < 0.15:
        return frame_bgr.copy(), 0.0

    matrix = cv2.getRotationMatrix2D(tuple(eye_midpoint), angle, 1.0)
    aligned = cv2.warpAffine(
        frame_bgr,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return aligned, angle


def expanded_face_box(
    frame_bgr: np.ndarray,
    face_landmarks: Any,
    face_oval_indices: Sequence[int],
) -> Optional[Tuple[float, float, float, float]]:
    height, width = frame_bgr.shape[:2]
    points = points_from_indices(face_landmarks, face_oval_indices, width, height)
    if len(points) < 3:
        return None

    x1 = float(np.min(points[:, 0]))
    x2 = float(np.max(points[:, 0]))
    y1 = float(np.min(points[:, 1]))
    y2 = float(np.max(points[:, 1]))
    face_width = x2 - x1
    face_height = y2 - y1
    if face_width < MIN_FACE_SIZE or face_height < MIN_FACE_SIZE:
        return None

    return (
        x1 - face_width * SIDE_MARGIN_RATIO,
        y1 - face_height * TOP_MARGIN_RATIO,
        x2 + face_width * SIDE_MARGIN_RATIO,
        y2 + face_height * BOTTOM_MARGIN_RATIO,
    )


def natural_square_crop(
    frame_bgr: np.ndarray,
    box: Tuple[float, float, float, float],
) -> Optional[np.ndarray]:
    x1, y1, x2, y2 = box
    side = int(np.ceil(max(x2 - x1, y2 - y1)))
    if side < MIN_FACE_SIZE:
        return None

    center_x = (x1 + x2) * 0.5
    center_y = (y1 + y2) * 0.5
    square_x1 = int(np.floor(center_x - side * 0.5))
    square_y1 = int(np.floor(center_y - side * 0.5))
    square_x2 = square_x1 + side
    square_y2 = square_y1 + side

    height, width = frame_bgr.shape[:2]
    pad_left = max(0, -square_x1)
    pad_top = max(0, -square_y1)
    pad_right = max(0, square_x2 - width)
    pad_bottom = max(0, square_y2 - height)

    if any((pad_left, pad_top, pad_right, pad_bottom)):
        working = cv2.copyMakeBorder(
            frame_bgr,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_REFLECT_101,
        )
        square_x1 += pad_left
        square_x2 += pad_left
        square_y1 += pad_top
        square_y2 += pad_top
    else:
        working = frame_bgr

    crop = working[square_y1:square_y2, square_x1:square_x2]
    if crop.size == 0:
        return None
    return crop.copy()


def face_bbox_with_margin(
    frame_bgr: np.ndarray,
    face_landmarks: Any,
    face_oval_indices: Sequence[int],
    margin_x: float = 0.08,
    margin_y: float = 0.08,
    min_area_ratio: float = 0.0,
) -> Optional[Tuple[int, int, int, int]]:
    height, width = frame_bgr.shape[:2]
    points = points_from_indices(face_landmarks, face_oval_indices, width, height)
    if len(points) < 3:
        return None

    x1 = float(np.min(points[:, 0]))
    x2 = float(np.max(points[:, 0]))
    y1 = float(np.min(points[:, 1]))
    y2 = float(np.max(points[:, 1]))
    face_width = x2 - x1
    face_height = y2 - y1
    x1 = max(0, int(np.floor(x1 - face_width * margin_x)))
    y1 = max(0, int(np.floor(y1 - face_height * margin_y)))
    x2 = min(width, int(np.ceil(x2 + face_width * margin_x)))
    y2 = min(height, int(np.ceil(y2 + face_height * margin_y)))
    if x2 <= x1 or y2 <= y1:
        return None
    if ((x2 - x1) * (y2 - y1)) / float(width * height) < min_area_ratio:
        return None
    return x1, y1, x2, y2


def natural_fullface_crop(
    frame_bgr: np.ndarray,
    face_mesh: Any,
    face_oval_indices: Sequence[int],
    left_eye_indices: Sequence[int],
    right_eye_indices: Sequence[int],
    first_landmarks: Optional[Any] = None,
) -> Dict[str, Any]:
    if frame_bgr is None or frame_bgr.size == 0:
        return {"crop_bgr": None, "status": "empty_frame", "rotation_deg": 0.0}

    if first_landmarks is None:
        first_landmarks = detect_first_face(frame_bgr, face_mesh)
    if first_landmarks is None:
        return {"crop_bgr": None, "status": "face_fail", "rotation_deg": 0.0}

    aligned_bgr, angle = rotate_face(
        frame_bgr,
        first_landmarks,
        left_eye_indices,
        right_eye_indices,
    )
    aligned_landmarks = detect_first_face(aligned_bgr, face_mesh)
    if aligned_landmarks is None:
        working_bgr = frame_bgr
        working_landmarks = first_landmarks
        angle = 0.0
        status = "ok_unaligned_fallback"
    else:
        working_bgr = aligned_bgr
        working_landmarks = aligned_landmarks
        status = "ok"

    box = expanded_face_box(working_bgr, working_landmarks, face_oval_indices)
    if box is None:
        return {"crop_bgr": None, "status": "crop_box_fail", "rotation_deg": angle}

    crop = natural_square_crop(working_bgr, box)
    if crop is None:
        return {"crop_bgr": None, "status": "crop_fail", "rotation_deg": angle}

    return {
        "crop_bgr": crop,
        "status": status,
        "rotation_deg": float(angle),
        "aligned_bgr": working_bgr,
        "aligned_landmarks": working_landmarks,
        "expanded_box": tuple(float(value) for value in box),
    }
