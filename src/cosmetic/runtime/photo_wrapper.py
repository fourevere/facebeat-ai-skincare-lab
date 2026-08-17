"""Trusted in-memory wrapper for the TensorRT photo producer's raw JSON.

Artifact paths come from server/deployment code, never from the browser.  The
wrapper hashes those files at construction time, validates the frozen G4
allowlist, and does not import or execute either face model.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from cosmetic.recommender.input_adapter import load_photo_adapter_config
from cosmetic.recommender.input_contract import (
    PhotoArtifactHashes,
    PhotoInput,
    PhotoQuality,
    RawPhotoPayload,
)
from cosmetic.runtime.quality import (
    FrameFaceMetadata,
    PhotoQualityPolicy,
    evaluate_photo_quality,
    load_photo_quality_policy,
)


class ArtifactPaths(BaseModel):
    """Deployment-owned paths for the four approved executable artifacts."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    producer: Path
    preprocess: Path
    acne: Path
    dry_oily: Path


def _sha256(path: Path) -> str:
    target = path.resolve()
    if not target.is_file():
        raise FileNotFoundError(target)
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TrustedPhotoWrapper:
    """Validate deployment lineage once, then build request-local PhotoInput."""

    def __init__(
        self,
        artifact_paths: ArtifactPaths | Mapping[str, Any],
        *,
        quality_policy: PhotoQualityPolicy | None = None,
        photo_adapter_config_path: Path | None = None,
    ) -> None:
        paths = (
            artifact_paths
            if isinstance(artifact_paths, ArtifactPaths)
            else ArtifactPaths.model_validate(artifact_paths)
        )
        adapter = load_photo_adapter_config(photo_adapter_config_path)
        policy = quality_policy or load_photo_quality_policy()
        self._validate_policy_boundary(policy, adapter)

        computed = PhotoArtifactHashes(
            producer=_sha256(paths.producer),
            preprocess=_sha256(paths.preprocess),
            acne=_sha256(paths.acne),
            dry_oily=_sha256(paths.dry_oily),
        )
        expected = PhotoArtifactHashes(
            producer=adapter["producer"]["sha256"],
            preprocess=adapter["preprocess"]["sha256"],
            acne=adapter["models"]["acne"]["sha256"],
            dry_oily=adapter["models"]["dry_oily"]["sha256"],
        )
        if computed != expected:
            raise ValueError("one or more startup artifact SHA-256 values are not approved")

        # No frames, crops, raw payload, or subject data are retained here.
        self._artifact_sha256 = computed
        self._quality_policy = policy
        self._wire_contract_version = str(adapter["wire_contract_version"])

    @staticmethod
    def _validate_policy_boundary(
        policy: PhotoQualityPolicy,
        adapter: Mapping[str, Any],
    ) -> None:
        quality = adapter["quality"]
        if policy.policy_version != quality["policy_version"]:
            raise ValueError("runtime and G4 photo quality policy versions differ")
        if policy.required_frames != int(quality["required_frames"]):
            raise ValueError("runtime and G4 required frame counts differ")
        if policy.pass_score < float(quality["threshold"]):
            raise ValueError("binary pass score is below the G4 trust threshold")
        if policy.retake_score >= float(quality["threshold"]):
            raise ValueError("binary retake score reaches the G4 trust threshold")
        if set(policy.reason_order) != set(quality["allowed_reasons"]):
            raise ValueError("runtime quality reasons differ from the G4 allowlist")

    @property
    def artifact_sha256(self) -> PhotoArtifactHashes:
        return self._artifact_sha256

    def evaluate_quality(
        self,
        frames_bgr: Sequence[np.ndarray],
        crops_bgr: Sequence[np.ndarray],
        metadata: Sequence[FrameFaceMetadata | Mapping[str, Any]],
    ) -> PhotoQuality:
        """Evaluate before model inference so a retake can skip both models."""

        return evaluate_photo_quality(
            frames_bgr,
            crops_bgr,
            metadata,
            policy=self._quality_policy,
        )

    def wrap(
        self,
        raw_payload: RawPhotoPayload | Mapping[str, Any],
        frames_bgr: Sequence[np.ndarray],
        crops_bgr: Sequence[np.ndarray],
        metadata: Sequence[FrameFaceMetadata | Mapping[str, Any]],
    ) -> PhotoInput:
        """Build the strict G4 envelope without running a model or storing images."""

        payload = (
            raw_payload
            if isinstance(raw_payload, RawPhotoPayload)
            else RawPhotoPayload.model_validate(raw_payload)
        )
        quality = self.evaluate_quality(frames_bgr, crops_bgr, metadata)
        frame_count = len(frames_bgr)
        if payload.capture.frames != frame_count:
            raise ValueError("raw payload frame count differs from quality input frames")
        if metadata:
            final_metadata = metadata[-1]
            final_status = (
                final_metadata.fullface_status
                if isinstance(final_metadata, FrameFaceMetadata)
                else FrameFaceMetadata.model_validate(final_metadata).fullface_status
            )
            if payload.capture.fullface_status != final_status:
                raise ValueError("raw payload status differs from the final quality frame")

        return PhotoInput(
            contract_version=self._wire_contract_version,
            artifact_sha256=self._artifact_sha256,
            quality=quality,
            payload=payload,
        )
