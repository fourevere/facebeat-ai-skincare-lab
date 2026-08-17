"""Independent, uncalibrated photo-quality checks for the trusted wrapper.

The evaluator sees the same in-memory BGR frames and full-face crops that are
handed to the team models.  It does not use either classifier's confidence and
does not retain an image after the function returns.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, model_validator

from cosmetic.common.paths import CONFIG_DIR
from cosmetic.recommender.input_contract import PhotoQuality, PhotoQualityReason

PHOTO_QUALITY_CONFIG = CONFIG_DIR / "photo_quality.yaml"


class _QualityModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        hide_input_in_errors=True,
        allow_inf_nan=False,
    )


class PhotoQualityPolicy(_QualityModel):
    """Named internal-demo thresholds; these values are not calibrated."""

    contract_version: Literal["photo-quality-runtime-1.0.0"]
    policy_version: Literal["photo-quality-input-1.0.0"]
    calibration_status: Literal["uncalibrated_internal_demo"]
    required_frames: Literal[5]
    min_face_area_ratio: float = Field(ge=0.08, le=1.0)
    max_face_center_offset_ratio: float = Field(ge=0.0, le=1.0)
    min_laplacian_variance: float = Field(ge=0.0)
    min_mean_luminance: float = Field(ge=0.0, le=255.0)
    max_mean_luminance: float = Field(ge=0.0, le=255.0)
    dark_luminance_threshold: int = Field(ge=0, le=255)
    bright_luminance_threshold: int = Field(ge=0, le=255)
    max_dark_clip_fraction: float = Field(ge=0.0, le=1.0)
    max_bright_clip_fraction: float = Field(ge=0.0, le=1.0)
    pass_score: Literal[1.0]
    retake_score: Literal[0.0]
    reason_order: tuple[PhotoQualityReason, ...]

    @model_validator(mode="after")
    def _thresholds_are_coherent(self) -> "PhotoQualityPolicy":
        if self.min_face_area_ratio != 0.08:
            raise ValueError("the approved minimum face area ratio is exactly 0.08")
        if self.min_mean_luminance >= self.max_mean_luminance:
            raise ValueError("minimum luminance must be lower than maximum luminance")
        if self.dark_luminance_threshold >= self.bright_luminance_threshold:
            raise ValueError("dark threshold must be lower than bright threshold")
        expected_reasons = (
            "blur",
            "underexposed",
            "overexposed",
            "face_too_small",
            "face_not_centered",
            "occluded",
            "unaligned",
            "insufficient_frames",
        )
        if self.reason_order != expected_reasons:
            raise ValueError("quality reason order must match the existing G4 enum")
        return self


class FrameFaceMetadata(_QualityModel):
    """Trusted metadata already produced for one team-model input frame."""

    fullface_status: StrictStr = Field(min_length=1)
    face_bbox: tuple[StrictInt, StrictInt, StrictInt, StrictInt]


class FrameQualityMetrics(_QualityModel):
    """Auditable measurements for one frame/crop pair; no image is retained."""

    face_area_ratio: float = Field(ge=0.0, le=1.0)
    face_center_offset_ratio: float = Field(ge=0.0, le=1.0)
    laplacian_variance: float = Field(ge=0.0)
    mean_luminance: float = Field(ge=0.0, le=255.0)
    dark_clip_fraction: float = Field(ge=0.0, le=1.0)
    bright_clip_fraction: float = Field(ge=0.0, le=1.0)


@lru_cache(maxsize=4)
def load_photo_quality_policy(path: Path | None = None) -> PhotoQualityPolicy:
    target = path or PHOTO_QUALITY_CONFIG
    value = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError("photo quality config root must be a mapping")
    return PhotoQualityPolicy.model_validate(value)


def _bgr_image(value: object, label: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{label} must be a numpy array")
    if value.dtype != np.uint8:
        raise TypeError(f"{label} must use uint8 BGR pixels")
    if value.ndim != 3 or value.shape[2] != 3 or value.shape[0] < 3 or value.shape[1] < 3:
        raise ValueError(f"{label} must be a non-empty HxWx3 BGR image")
    return value


def _grayscale(image_bgr: np.ndarray) -> np.ndarray:
    pixels = image_bgr.astype(np.float32, copy=False)
    # Team inputs are OpenCV BGR, not RGB.
    return (
        pixels[:, :, 0] * 0.114
        + pixels[:, :, 1] * 0.587
        + pixels[:, :, 2] * 0.299
    )


def _laplacian_variance(gray: np.ndarray) -> float:
    center = gray[1:-1, 1:-1]
    laplacian = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * center
    )
    return float(np.var(laplacian, dtype=np.float64))


def _bbox_metrics(
    frame_bgr: np.ndarray,
    face_bbox: tuple[int, int, int, int],
) -> tuple[float, float]:
    height, width = frame_bgr.shape[:2]
    x1, y1, x2, y2 = face_bbox
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("face_bbox must be ordered and stay inside its frame")

    area_ratio = ((x2 - x1) * (y2 - y1)) / float(width * height)
    face_center_x = (x1 + x2) / 2.0
    face_center_y = (y1 + y2) / 2.0
    frame_center_x = width / 2.0
    frame_center_y = height / 2.0
    distance = float(
        np.hypot(face_center_x - frame_center_x, face_center_y - frame_center_y)
    )
    half_diagonal = float(np.hypot(frame_center_x, frame_center_y))
    center_offset = distance / half_diagonal
    return float(area_ratio), float(center_offset)


def measure_frame_quality(
    frame_bgr: np.ndarray,
    crop_bgr: np.ndarray,
    metadata: FrameFaceMetadata | Mapping[str, Any],
    *,
    policy: PhotoQualityPolicy | None = None,
) -> FrameQualityMetrics:
    """Measure one original-frame/full-face-crop pair without retaining it."""

    selected_policy = policy or load_photo_quality_policy()
    frame = _bgr_image(frame_bgr, "frame_bgr")
    crop = _bgr_image(crop_bgr, "crop_bgr")
    meta = (
        metadata
        if isinstance(metadata, FrameFaceMetadata)
        else FrameFaceMetadata.model_validate(metadata)
    )
    area_ratio, center_offset = _bbox_metrics(frame, meta.face_bbox)
    gray = _grayscale(crop)
    return FrameQualityMetrics(
        face_area_ratio=area_ratio,
        face_center_offset_ratio=center_offset,
        laplacian_variance=_laplacian_variance(gray),
        mean_luminance=float(np.mean(gray, dtype=np.float64)),
        dark_clip_fraction=float(
            np.mean(gray <= selected_policy.dark_luminance_threshold, dtype=np.float64)
        ),
        bright_clip_fraction=float(
            np.mean(gray >= selected_policy.bright_luminance_threshold, dtype=np.float64)
        ),
    )


def _metric_reasons(
    metadata: FrameFaceMetadata,
    metrics: FrameQualityMetrics,
    policy: PhotoQualityPolicy,
) -> set[PhotoQualityReason]:
    reasons: set[PhotoQualityReason] = set()
    if metadata.fullface_status != "ok":
        reasons.add("unaligned")
    if metrics.face_area_ratio < policy.min_face_area_ratio:
        reasons.add("face_too_small")
    if metrics.face_center_offset_ratio > policy.max_face_center_offset_ratio:
        reasons.add("face_not_centered")
    if metrics.laplacian_variance < policy.min_laplacian_variance:
        reasons.add("blur")
    if (
        metrics.mean_luminance < policy.min_mean_luminance
        or metrics.dark_clip_fraction > policy.max_dark_clip_fraction
    ):
        reasons.add("underexposed")
    if (
        metrics.mean_luminance > policy.max_mean_luminance
        or metrics.bright_clip_fraction > policy.max_bright_clip_fraction
    ):
        reasons.add("overexposed")
    return reasons


def evaluate_photo_quality(
    frames_bgr: Sequence[np.ndarray],
    crops_bgr: Sequence[np.ndarray],
    metadata: Sequence[FrameFaceMetadata | Mapping[str, Any]],
    *,
    policy: PhotoQualityPolicy | None = None,
) -> PhotoQuality:
    """Require every one of the same five team-model frame/crop pairs to pass."""

    if isinstance(frames_bgr, np.ndarray) or isinstance(crops_bgr, np.ndarray):
        raise TypeError("frames_bgr and crops_bgr must be sequences of BGR images")
    selected_policy = policy or load_photo_quality_policy()
    frames = tuple(frames_bgr)
    crops = tuple(crops_bgr)
    metadata_values = tuple(metadata)
    if not (len(frames) == len(crops) == len(metadata_values)):
        raise ValueError("frames, crops, and metadata must have a one-to-one correspondence")
    if len(frames) > selected_policy.required_frames:
        raise ValueError("quality evaluator accepts at most the required five frames")

    failures: set[PhotoQualityReason] = set()
    if len(frames) != selected_policy.required_frames:
        failures.add("insufficient_frames")

    for index, (frame, crop, raw_metadata) in enumerate(
        zip(frames, crops, metadata_values)
    ):
        meta = (
            raw_metadata
            if isinstance(raw_metadata, FrameFaceMetadata)
            else FrameFaceMetadata.model_validate(raw_metadata)
        )
        try:
            metrics = measure_frame_quality(frame, crop, meta, policy=selected_policy)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"quality frame {index}: {exc}") from exc
        failures.update(_metric_reasons(meta, metrics, selected_policy))

    ordered_reasons = tuple(
        reason for reason in selected_policy.reason_order if reason in failures
    )
    passed = not ordered_reasons
    return PhotoQuality(
        policy_version=selected_policy.policy_version,
        score=(selected_policy.pass_score if passed else selected_policy.retake_score),
        status=("pass" if passed else "retake"),
        reasons=ordered_reasons,
    )
