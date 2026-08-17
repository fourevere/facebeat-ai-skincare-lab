"""Validate measurements collected on the physical Jetson for gate G8.

The validator deliberately has no latency or RAM target.  G8 closes when the
required measurements exist, the real-board flows work, no OOM occurred, and
the privacy and restart checks passed.  Blank measurements remain ``null`` or
empty CSV cells; they are never converted to zero.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import statistics
import tempfile
import zipfile
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cosmetic.common.paths import CONFIG_DIR, PROJECT_ROOT

G8_ACCEPTANCE_CONFIG = CONFIG_DIR / "g8_acceptance.yaml"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
PRODUCT_ID_PATTERN = re.compile(r"^A[0-9]{12}$")
RUN_ID_PATTERN = re.compile(r"^g8_[a-z0-9_]{1,48}$")
SAMPLE_ID_PATTERN = re.compile(r"^g8_[a-z0-9_]{1,48}$")
UUID_PATTERN = re.compile(
    r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b"
)
IMAGE_PATH_PATTERN = re.compile(r"(?i)(?:^|[/\\])[^/\\]+\.(?:jpe?g|png|webp|bmp)$")
FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
SAFE_EVIDENCE_FILES = (
    "preflight",
    "measurements",
    "quality_trials",
    "camera_reconnect",
    "privacy_check",
)
FORBIDDEN_EVIDENCE_KEYS = {
    "analysis_id",
    "subject_id",
    "survey",
    "survey_response",
    "current_symptoms",
    "reaction_history",
    "avoid_groups",
    "safety_status",
    "pregnant_or_nursing",
    "under_dermatological_care",
    "image_bytes",
    "image_base64",
    "photo",
    "frames",
    "frames_bgr",
    "crops_bgr",
    "raw",
    "frame_path",
    "photo_path",
    "raw_photo_json",
    "payload",
    "journal_raw",
    "journal_lines",
    "journal_path",
    "raw_log",
    "log_lines",
    "hostname",
    "machine_id",
    "serial_number",
    "mac_address",
    "ip_address",
}

StageStatus = Literal[
    "WAITING",
    "READY",
    "IN_PROGRESS",
    "BLOCKED",
    "VERIFYING",
    "DONE",
    "STALE",
    "DEFERRED",
]
Acceptance = Literal["INCOMPLETE", "PASS", "FAIL"]
CheckStatus = Literal["not_run", "pass", "fail", "blocked"]

LATENCY_COLUMNS = (
    "contract_version",
    "recorded_at",
    "run_id",
    "scenario",
    "cold_or_warm",
    "iteration",
    "status",
    "http_status",
    "e2e_ms",
    "model_load_and_warm_ms",
    "capture_quality_ms",
    "acne_ms",
    "dry_oily_ms",
    "recommendation_ms",
    "gemma_total_ms",
    "gemma_eval_count",
    "gemma_eval_duration_ns",
    "gemma_tokens_per_second",
    "fallback_used",
    "item_count",
    "system_ram_used_mb",
    "runtime_rss_mb",
    "ollama_rss_mb",
)

QUALITY_COLUMNS = (
    "contract_version",
    "recorded_at",
    "sample_id",
    "condition",
    "repeat_index",
    "frame_count",
    "expected_status",
    "observed_status",
    "reasons",
    "face_area_ratio_min",
    "face_center_offset_ratio_max",
    "laplacian_variance_min",
    "mean_luminance_min",
    "mean_luminance_max",
    "dark_clip_fraction_max",
    "bright_clip_fraction_max",
    "passed",
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        hide_input_in_errors=True,
        allow_inf_nan=False,
    )


class ResultFiles(_StrictModel):
    preflight: str
    measurements: str
    quality_trials: str
    camera_reconnect: str
    privacy_check: str
    result: str
    latency: str
    quality: str
    restart: str
    validation_manifest: str
    return_bundle: str
    return_sha256: str

    @model_validator(mode="after")
    def _leaf_names_only(self) -> "ResultFiles":
        values = self.model_dump().values()
        if len(set(values)) != len(tuple(values)):
            raise ValueError("G8 result filenames must be unique")
        for value in self.model_dump().values():
            path = Path(value)
            if path.name != value or value in {".", ".."}:
                raise ValueError("G8 result files must use leaf filenames")
        return self


class FunctionalExpectation(_StrictModel):
    expected_status: Literal["ready", "retake", "blocked"]
    http_status: int
    item_count: int = Field(ge=0, le=3)
    fallback_used: bool
    routine_steps: tuple[Literal["toner", "serum", "moisturizer"], ...]


class PerformanceRecords(_StrictModel):
    cold_e2e: int = Field(ge=1)
    warm_e2e: int = Field(ge=1)
    acne_model: int = Field(ge=1)
    dry_oily_model: int = Field(ge=1)
    gemma: int = Field(ge=1)
    ram: int = Field(ge=1)


class QualityRequirement(_StrictModel):
    required: int = Field(ge=0)
    required_expected_outcome: int = Field(ge=0)

    @model_validator(mode="after")
    def _outcomes_fit_samples(self) -> "QualityRequirement":
        if self.required_expected_outcome > self.required:
            raise ValueError("required quality outcomes exceed required samples")
        return self


class G8AcceptancePolicy(_StrictModel):
    contract_version: Literal["g8-acceptance-policy-1.0.0"]
    result_contract_version: Literal["g8-jetson-result-1.0.0"]
    restart_contract_version: Literal["g8-restart-result-1.0.0"]
    latency_contract_version: Literal["g8-latency-row-1.0.0"]
    quality_contract_version: Literal["g8-quality-row-1.0.0"]
    files: ResultFiles
    required_checks: tuple[str, ...]
    functional_cases: dict[str, FunctionalExpectation]
    performance_records: PerformanceRecords
    quality_samples: dict[str, QualityRequirement]
    privacy_zero_fields: tuple[str, ...]
    expected_catalog_products: int = Field(gt=0)
    required_report_samples: tuple[str, ...]

    @model_validator(mode="after")
    def _closed_contract_sets(self) -> "G8AcceptancePolicy":
        expected_cases = {"normal", "retake", "blocked", "ollama_fallback"}
        if set(self.functional_cases) != expected_cases:
            raise ValueError("G8 functional case set changed")
        expected_conditions = {
            "normal",
            "blur",
            "underexposed",
            "overexposed",
            "occluded_observation",
        }
        if set(self.quality_samples) != expected_conditions:
            raise ValueError("G8 quality condition set changed")
        if self.required_report_samples != ("normal", "retake", "blocked"):
            raise ValueError("G8 report samples must remain normal/retake/blocked")
        if len(self.required_checks) != len(set(self.required_checks)):
            raise ValueError("G8 required checks contain duplicates")
        return self


class CheckResult(_StrictModel):
    status: CheckStatus
    exit_code: int | None


class SourceResult(_StrictModel):
    bundle_filename: str | None
    bundle_sha256: str | None
    embedded_manifest_sha256: str | None
    source_commit: str | None
    source_dirty: bool | None
    verified_files: int | None = Field(default=None, ge=1)


class InputHashes(_StrictModel):
    jetson_runtime_policy: str | None
    photo_quality_policy: str | None
    catalog_runtime: str | None
    artifact_producer: str | None
    artifact_preprocess: str | None
    artifact_acne: str | None
    artifact_dry_oily: str | None


class EnvironmentResult(_StrictModel):
    board_model: str | None
    memory_total_mb: int | None = Field(default=None, ge=7500)
    jetpack_version: str | None
    l4t_version: str | None
    ubuntu_version: str | None
    python_version: str | None
    cuda_version: str | None
    tensorrt_version: str | None
    opencv_version: str | None
    mediapipe_version: str | None
    ollama_version: str | None
    ollama_model: str | None
    cuda_available: bool | None
    camera_device: str | None
    camera_driver: str | None
    camera_width: int | None = Field(default=None, gt=0)
    camera_height: int | None = Field(default=None, gt=0)
    camera_fps: float | None = Field(default=None, gt=0)


class FunctionalCase(_StrictModel):
    case_id: str
    expected_status: Literal["ready", "retake", "blocked"]
    observed_status: Literal["ready", "retake", "blocked", "error"]
    http_status: int
    product_ids: tuple[str, ...]
    routine_steps: tuple[str, ...]
    item_count: int = Field(ge=0, le=3)
    fallback_used: bool
    required_output_missing: int = Field(ge=0)
    passed: bool


class PerformanceResult(_StrictModel):
    cold_e2e_ms: float | None = Field(default=None, gt=0)
    warm_e2e_samples: int | None = Field(default=None, ge=1)
    warm_e2e_median_ms: float | None = Field(default=None, gt=0)
    warm_e2e_p95_ms: float | None = Field(default=None, gt=0)
    model_load_and_warm_ms: float | None = Field(default=None, gt=0)
    acne_samples: int | None = Field(default=None, ge=1)
    acne_median_ms: float | None = Field(default=None, gt=0)
    dry_oily_samples: int | None = Field(default=None, ge=1)
    dry_oily_median_ms: float | None = Field(default=None, gt=0)
    gemma_eval_count: int | None = Field(default=None, ge=1)
    gemma_eval_duration_ns: int | None = Field(default=None, ge=1)
    gemma_tokens_per_second: float | None = Field(default=None, gt=0)
    ram_sampler: Literal["tegrastats", "proc_meminfo"] | None
    ram_samples: int | None = Field(default=None, ge=1)
    baseline_ram_used_mb: float | None = Field(default=None, gt=0)
    peak_system_ram_used_mb: float | None = Field(default=None, gt=0)
    runtime_rss_peak_mb: float | None = Field(default=None, gt=0)
    ollama_rss_peak_mb: float | None = Field(default=None, gt=0)
    oom_detected: bool | None


class QualityCounts(_StrictModel):
    normal: int | None = Field(default=None, ge=0)
    blur: int | None = Field(default=None, ge=0)
    underexposed: int | None = Field(default=None, ge=0)
    overexposed: int | None = Field(default=None, ge=0)


class QualityResult(_StrictModel):
    policy_version: Literal["photo-quality-input-1.0.0"]
    config_calibration_status: Literal["uncalibrated_internal_demo"]
    board_sample_validation: Literal["not_run", "pass", "fail"]
    counts: QualityCounts
    normal_passes: int | None = Field(default=None, ge=0)
    blur_expected_retakes: int | None = Field(default=None, ge=0)
    underexposed_expected_retakes: int | None = Field(default=None, ge=0)
    overexposed_expected_retakes: int | None = Field(default=None, ge=0)
    occlusion_detector_supported: Literal[False]


class RobustnessResult(_StrictModel):
    camera_disconnect_observed: bool | None
    camera_unavailable_observed: bool | None
    camera_recovered: bool | None
    camera_recovery_seconds: float | None = Field(default=None, gt=0)
    systemd_enabled: bool | None
    linger_enabled: bool | None
    reboot_completed: bool | None
    service_active_after_reboot: bool | None
    health_ready_after_reboot: bool | None
    reboot_ready_seconds: float | None = Field(default=None, gt=0)


class PrivacyResult(_StrictModel):
    journal_window_start: str | None
    journal_window_end: str | None
    uuid_pattern_matches: int | None = Field(default=None, ge=0)
    survey_key_matches: int | None = Field(default=None, ge=0)
    health_answer_key_matches: int | None = Field(default=None, ge=0)
    image_payload_matches: int | None = Field(default=None, ge=0)
    persisted_sensitive_files: int | None = Field(default=None, ge=0)
    matching_lines_saved: bool


class ObservedSummary(_StrictModel):
    catalog_products: int | None = Field(default=None, ge=0)
    normal_items: int | None = Field(default=None, ge=0)
    required_output_missing: int | None = Field(default=None, ge=0)
    privacy_violations: int | None = Field(default=None, ge=0)
    functional_failures: int | None = Field(default=None, ge=0)


class ReportSample(_StrictModel):
    case_id: str
    status: str
    product_ids: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


class FailureRecord(_StrictModel):
    code: str = Field(pattern=r"^[a-z0-9_]+$")
    phase: str = Field(pattern=r"^[a-z0-9_]+$")
    message_ko: str = Field(min_length=1, max_length=500)
    evidence_path: str = Field(min_length=1, max_length=300)


class EvidencePaths(_StrictModel):
    latency_csv: str
    quality_csv: str
    restart_json: str
    result: str


class G8Result(_StrictModel):
    contract_version: Literal["g8-jetson-result-1.0.0"]
    stage: Literal["G8"]
    stage_status: StageStatus
    acceptance: Acceptance
    started_at: str | None
    verified_at: str | None
    producer_commit: str | None
    source: SourceResult
    input_sha256: InputHashes
    environment: EnvironmentResult
    checks: dict[str, CheckResult]
    functional_cases: tuple[FunctionalCase, ...]
    performance: PerformanceResult
    quality: QualityResult
    robustness: RobustnessResult
    privacy: PrivacyResult
    observed_summary: ObservedSummary
    samples: tuple[ReportSample, ...]
    commands: tuple[str, ...]
    failures: tuple[FailureRecord, ...]
    limitations: tuple[str, ...]
    evidence_paths: EvidencePaths


class RestartResult(_StrictModel):
    contract_version: Literal["g8-restart-result-1.0.0"]
    prepared_at: str | None
    verified_at: str | None
    boot_id_before_sha256: str | None
    boot_id_after_sha256: str | None
    boot_id_changed: bool | None
    systemd_enabled: bool | None
    linger_enabled: bool | None
    reboot_completed: bool | None
    service_active_after_reboot: bool | None
    health_ready_after_reboot: bool | None
    ready_seconds: float | None = Field(default=None, gt=0)


def load_g8_acceptance_policy(path: Path | None = None) -> G8AcceptancePolicy:
    target = path or G8_ACCEPTANCE_CONFIG
    value = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError("G8 acceptance config root must be a mapping")
    # JSON-mode validation accepts YAML sequences for tuple contracts while
    # keeping strict scalar validation (for example, "3" is not an integer).
    return G8AcceptancePolicy.model_validate_json(
        json.dumps(value, ensure_ascii=False, allow_nan=False)
    )


def load_g8_result(path: Path) -> G8Result:
    payload = path.read_text(encoding="utf-8")
    value = json.loads(payload)
    if not isinstance(value, Mapping):
        raise ValueError("G8 result JSON root must be an object")
    return G8Result.model_validate_json(payload)


def load_g8_restart(path: Path) -> RestartResult:
    payload = path.read_text(encoding="utf-8")
    value = json.loads(payload)
    if not isinstance(value, Mapping):
        raise ValueError("G8 restart JSON root must be an object")
    return RestartResult.model_validate_json(payload)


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


def _scan_safe_evidence(value: object) -> None:
    """Reject request data and raw logs before they enter the return ZIP."""

    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key).lower()
            if key in FORBIDDEN_EVIDENCE_KEYS:
                raise ValueError(f"unsafe G8 evidence key: {key}")
            _scan_safe_evidence(item)
        return
    if isinstance(value, list):
        for item in value:
            _scan_safe_evidence(item)
        return
    if isinstance(value, str):
        if len(value) > 4096:
            raise ValueError("G8 evidence contains an unexpectedly large string")
        if UUID_PATTERN.search(value):
            raise ValueError("G8 evidence contains a UUID")
        if value.lower().startswith("data:image/") or IMAGE_PATH_PATTERN.search(value):
            raise ValueError("G8 evidence contains an image payload or path")


def _load_safe_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"G8 evidence root must be an object: {path.name}")
    _scan_safe_evidence(value)
    return value


def _safe_auxiliary_results(
    paths: Mapping[str, Path],
    producer_commit: str | None,
) -> dict[str, dict[str, Any]]:
    """Load safe machine reports, including valid reports of failed checks.

    A measured failure is evidence, not malformed input.  It is converted to
    stable acceptance error codes later.  Contract, lineage, and privacy-shape
    violations still raise immediately because they cannot be trusted.
    """

    values = {name: _load_safe_json(paths[name]) for name in SAFE_EVIDENCE_FILES}
    expected = {
        "preflight": ("g8-preflight-1.0.0", None),
        "measurements": ("g8-measurement-1.0.0", "performance"),
        "quality_trials": ("g8-measurement-1.0.0", "quality"),
        "camera_reconnect": ("g8-camera-reconnect-1.0.0", None),
        "privacy_check": ("g8-privacy-check-1.0.0", None),
    }
    privacy_fields = (
        "stored_analysis_ids",
        "stored_survey_responses",
        "stored_raw_payloads",
        "stored_frames",
    )
    for name, value in values.items():
        contract_version, mode = expected[name]
        if value.get("contract_version") != contract_version:
            raise ValueError(f"{name} contract version differs")
        if value.get("source_commit") != producer_commit:
            raise ValueError(f"{name} source commit differs")
        _timestamp(value.get("created_at"), f"{name} created_at")
        if mode is None:
            if value.get("status") not in {"pass", "fail"}:
                raise ValueError(f"{name} status is invalid")
            if name == "preflight":
                summary = value.get("summary")
                checks = value.get("checks")
                if not isinstance(summary, Mapping) or not isinstance(checks, list):
                    raise ValueError("preflight summary or checks are missing")
                passed = sum(
                    isinstance(check, Mapping) and check.get("status") == "pass"
                    for check in checks
                )
                failed = sum(
                    isinstance(check, Mapping) and check.get("status") == "fail"
                    for check in checks
                )
                if (
                    summary.get("check_count") != len(checks)
                    or summary.get("passed") != passed
                    or summary.get("failed") != failed
                    or passed + failed != len(checks)
                    or not checks
                    or any(
                        not isinstance(check, Mapping)
                        or not isinstance(check.get("check_id"), str)
                        or re.fullmatch(r"[a-z0-9_]+", check["check_id"]) is None
                        or not isinstance(check.get("reason"), str)
                        or re.fullmatch(r"[a-z0-9_]+", check["reason"]) is None
                        for check in checks
                    )
                ):
                    raise ValueError("preflight checks are incomplete")
            elif name == "camera_reconnect":
                for phase in ("initial_ready", "disconnect", "reconnect"):
                    item = value.get(phase)
                    if (
                        not isinstance(item, Mapping)
                        or not isinstance(item.get("observed"), bool)
                    ):
                        raise ValueError(f"camera reconnect {phase} is malformed")
                if not _safe_reason_codes(value.get("failure_reasons")):
                    raise ValueError("camera reconnect failure reasons are malformed")
            elif name == "privacy_check":
                counts = value.get("counts")
                if not isinstance(counts, Mapping):
                    raise ValueError("privacy check counts are missing")
                expected_counts = {
                    "uuid_pattern_matches",
                    "survey_key_matches",
                    "health_answer_key_matches",
                    "image_payload_matches",
                    "persisted_sensitive_files",
                }
                if set(counts) != expected_counts or any(
                    isinstance(counts.get(field), bool)
                    or not isinstance(counts.get(field), int)
                    or counts[field] < 0
                    for field in expected_counts
                ):
                    raise ValueError("privacy check counts are malformed")
                _timestamp(
                    value.get("journal_window_start"),
                    "privacy_check journal_window_start",
                )
                _timestamp(
                    value.get("journal_window_end"),
                    "privacy_check journal_window_end",
                )
                if value.get("matching_lines_saved") is not False:
                    raise ValueError("privacy check retained matching lines")
        else:
            if value.get("measurement_mode") != mode:
                raise ValueError(f"{name} measurement mode differs")
            summary = value.get("summary")
            if (
                not isinstance(summary, Mapping)
                or summary.get("status") not in {"pass", "fail"}
                or not _safe_reason_codes(summary.get("failure_reasons"))
            ):
                raise ValueError(f"{name} summary is malformed")
            if not isinstance(value.get("runs"), list):
                raise ValueError(f"{name} runs are malformed")
            startup = value.get("startup")
            if (
                not isinstance(startup, Mapping)
                or not isinstance(startup.get("ready"), bool)
            ):
                raise ValueError(f"{name} startup is malformed")
        if name != "privacy_check":
            privacy = value.get("privacy")
            if not isinstance(privacy, Mapping):
                raise ValueError(f"{name} privacy summary is missing")
            if any(
                isinstance(privacy.get(field), bool)
                or not isinstance(privacy.get(field), int)
                or privacy[field] < 0
                for field in privacy_fields
            ):
                raise ValueError(f"{name} privacy counters are malformed")
    return values


def _safe_reason_codes(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(reason, str)
        and re.fullmatch(r"[a-z0-9_]+", reason) is not None
        for reason in value
    )


def _auxiliary_acceptance_errors(
    values: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Turn valid failed machine reports into stable, non-identifying codes."""

    errors: list[str] = []
    privacy_fields = (
        "stored_analysis_ids",
        "stored_survey_responses",
        "stored_raw_payloads",
        "stored_frames",
    )
    for name, value in values.items():
        summary = value.get("summary")
        status = (
            summary.get("status")
            if name in {"measurements", "quality_trials"}
            and isinstance(summary, Mapping)
            else value.get("status")
        )
        if status != "pass":
            errors.append(f"auxiliary_not_passed:{name}")
        if name == "preflight":
            for check in value["checks"]:
                if check["status"] != "pass":
                    errors.append(f"preflight_check_failed:{check['check_id']}")
        elif name in {"measurements", "quality_trials"}:
            assert isinstance(summary, Mapping)
            if value["startup"]["ready"] is not True:
                errors.append(f"auxiliary_startup_not_ready:{name}")
            for reason in summary["failure_reasons"]:
                errors.append(f"auxiliary_failure:{name}:{reason}")
        elif name == "camera_reconnect":
            for phase in ("initial_ready", "disconnect", "reconnect"):
                if value[phase]["observed"] is not True:
                    errors.append(f"camera_phase_not_observed:{phase}")
            for reason in value["failure_reasons"]:
                errors.append(f"auxiliary_failure:{name}:{reason}")
        elif name == "privacy_check":
            for field, count in value["counts"].items():
                if count != 0:
                    errors.append(f"privacy_auxiliary_violation:{field}")
        if name != "privacy_check":
            for field in privacy_fields:
                if value["privacy"][field] != 0:
                    errors.append(f"auxiliary_privacy_violation:{name}:{field}")
    return errors


def _timestamp(value: str | None, label: str) -> datetime:
    if value is None:
        raise ValueError(f"{label} is missing")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"{label} is not ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{label} must include a timezone")
    return parsed


def _read_csv(path: Path, expected_columns: Sequence[str]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != tuple(expected_columns):
            raise ValueError(f"CSV header differs from the G8 contract: {path.name}")
        rows = list(reader)
    for row in rows:
        if None in row:
            raise ValueError(f"CSV row has extra values: {path.name}")
    return rows


def _integer(value: str, label: str, *, allow_blank: bool = False) -> int | None:
    if value == "" and allow_blank:
        return None
    if not re.fullmatch(r"0|[1-9][0-9]*", value):
        raise ValueError(f"{label} must be a non-negative integer")
    return int(value)


def _number(value: str, label: str, *, allow_blank: bool = False) -> float | None:
    if value == "" and allow_blank:
        return None
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"{label} must be finite and non-negative")
    return parsed


def _boolean(value: str, label: str, *, allow_blank: bool = False) -> bool | None:
    if value == "" and allow_blank:
        return None
    if value not in {"true", "false"}:
        raise ValueError(f"{label} must be true or false")
    return value == "true"


def _positive(value: float | int | None) -> bool:
    return value is not None and value > 0


def _close(left: float | None, right: float) -> bool:
    return left is not None and math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-3)


def _nearest_rank_p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    rank = max(1, math.ceil(0.95 * len(ordered)))
    return ordered[rank - 1]


def _parse_latency_rows(
    path: Path,
    policy: G8AcceptancePolicy,
) -> list[dict[str, Any]]:
    raw_rows = _read_csv(path, LATENCY_COLUMNS)
    parsed: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, int]] = set()
    scenarios = {
        "startup",
        "normal_e2e",
        "acne_model",
        "dry_oily_model",
        "gemma",
        "camera_reconnect",
        "reboot_ready",
    }
    for index, row in enumerate(raw_rows, start=2):
        label = f"latency row {index}"
        if row["contract_version"] != policy.latency_contract_version:
            raise ValueError(f"{label} contract version differs")
        _timestamp(row["recorded_at"], f"{label} recorded_at")
        if not RUN_ID_PATTERN.fullmatch(row["run_id"]):
            raise ValueError(f"{label} run_id is not a non-identifying G8 ID")
        if row["scenario"] not in scenarios:
            raise ValueError(f"{label} scenario is unsupported")
        if row["cold_or_warm"] not in {"cold", "warm", "not_applicable"}:
            raise ValueError(f"{label} cold_or_warm is unsupported")
        iteration = _integer(row["iteration"], f"{label} iteration")
        assert iteration is not None
        if iteration < 1:
            raise ValueError(f"{label} iteration must start at one")
        key = (row["run_id"], row["scenario"], row["cold_or_warm"], iteration)
        if key in seen:
            raise ValueError(f"{label} duplicates a measurement key")
        seen.add(key)
        if row["status"] not in {"pass", "ready", "retake", "blocked", "fail"}:
            raise ValueError(f"{label} status is unsupported")
        parsed_row: dict[str, Any] = dict(row)
        parsed_row["iteration"] = iteration
        parsed_row["http_status"] = _integer(
            row["http_status"], f"{label} http_status", allow_blank=True
        )
        if parsed_row["http_status"] is not None and parsed_row["http_status"] == 0:
            raise ValueError(f"{label} http_status must be positive when recorded")
        for field in (
            "e2e_ms",
            "model_load_and_warm_ms",
            "capture_quality_ms",
            "acne_ms",
            "dry_oily_ms",
            "recommendation_ms",
            "gemma_total_ms",
            "gemma_tokens_per_second",
            "system_ram_used_mb",
            "runtime_rss_mb",
            "ollama_rss_mb",
        ):
            parsed_row[field] = _number(
                row[field], f"{label} {field}", allow_blank=True
            )
            if parsed_row[field] is not None and parsed_row[field] == 0:
                raise ValueError(f"{label} {field} must be positive when recorded")
        for field in ("gemma_eval_count", "gemma_eval_duration_ns", "item_count"):
            parsed_row[field] = _integer(
                row[field], f"{label} {field}", allow_blank=True
            )
        for field in ("gemma_eval_count", "gemma_eval_duration_ns"):
            if parsed_row[field] is not None and parsed_row[field] == 0:
                raise ValueError(f"{label} {field} must be positive when recorded")
        parsed_row["fallback_used"] = _boolean(
            row["fallback_used"], f"{label} fallback_used", allow_blank=True
        )
        parsed.append(parsed_row)
    return parsed


def _parse_quality_rows(
    path: Path,
    policy: G8AcceptancePolicy,
) -> list[dict[str, Any]]:
    raw_rows = _read_csv(path, QUALITY_COLUMNS)
    parsed: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_repeats: set[tuple[str, int]] = set()
    allowed_reasons = {
        "blur",
        "underexposed",
        "overexposed",
        "face_too_small",
        "face_not_centered",
        "occluded",
        "unaligned",
        "insufficient_frames",
    }
    for index, row in enumerate(raw_rows, start=2):
        label = f"quality row {index}"
        if row["contract_version"] != policy.quality_contract_version:
            raise ValueError(f"{label} contract version differs")
        _timestamp(row["recorded_at"], f"{label} recorded_at")
        sample_id = row["sample_id"]
        if not SAMPLE_ID_PATTERN.fullmatch(sample_id) or sample_id in seen_ids:
            raise ValueError(f"{label} sample_id is invalid or duplicated")
        seen_ids.add(sample_id)
        condition = row["condition"]
        if condition not in policy.quality_samples:
            raise ValueError(f"{label} condition is unsupported")
        repeat = _integer(row["repeat_index"], f"{label} repeat_index")
        frame_count = _integer(row["frame_count"], f"{label} frame_count")
        assert repeat is not None and frame_count is not None
        if repeat < 1 or (condition, repeat) in seen_repeats:
            raise ValueError(f"{label} repeat key is invalid or duplicated")
        seen_repeats.add((condition, repeat))
        if frame_count != 5:
            raise ValueError(f"{label} must summarize exactly five frames")
        if row["expected_status"] not in {"pass", "retake", "observation"}:
            raise ValueError(f"{label} expected_status is unsupported")
        if row["observed_status"] not in {"pass", "retake"}:
            raise ValueError(f"{label} observed_status is unsupported")
        reasons = tuple(filter(None, row["reasons"].split("|")))
        if len(reasons) != len(set(reasons)) or not set(reasons) <= allowed_reasons:
            raise ValueError(f"{label} reasons are invalid")
        if row["observed_status"] == "pass" and reasons:
            raise ValueError(f"{label} pass status cannot contain failure reasons")
        if row["observed_status"] == "retake" and not reasons:
            raise ValueError(f"{label} retake status requires a reason")
        parsed_row: dict[str, Any] = dict(row)
        parsed_row.update(
            repeat_index=repeat,
            frame_count=frame_count,
            reasons=reasons,
            passed=_boolean(row["passed"], f"{label} passed"),
        )
        for field in (
            "face_area_ratio_min",
            "face_center_offset_ratio_max",
            "laplacian_variance_min",
            "mean_luminance_min",
            "mean_luminance_max",
            "dark_clip_fraction_max",
            "bright_clip_fraction_max",
        ):
            value = _number(row[field], f"{label} {field}")
            assert value is not None
            parsed_row[field] = value
        for field in (
            "face_area_ratio_min",
            "face_center_offset_ratio_max",
            "dark_clip_fraction_max",
            "bright_clip_fraction_max",
        ):
            if parsed_row[field] > 1:
                raise ValueError(f"{label} {field} must stay on the 0..1 scale")
        if parsed_row["mean_luminance_min"] > parsed_row["mean_luminance_max"]:
            raise ValueError(f"{label} luminance range is reversed")
        if parsed_row["mean_luminance_max"] > 255:
            raise ValueError(f"{label} luminance exceeds 255")
        parsed.append(parsed_row)
    return parsed


def _require(condition: bool, code: str, errors: list[str]) -> None:
    if not condition:
        errors.append(code)


@lru_cache(maxsize=4)
def _current_input_hashes(root: Path) -> dict[str, str]:
    runtime_policy = root / "config" / "jetson_runtime.yaml"
    runtime_value = yaml.safe_load(runtime_policy.read_text(encoding="utf-8"))
    photo = runtime_value["photo"]
    paths = {
        "jetson_runtime_policy": runtime_policy,
        "photo_quality_policy": root / "config" / "photo_quality.yaml",
        "catalog_runtime": root / "data" / "processed" / "catalog.runtime.json",
        "artifact_producer": root / photo["producer"],
        "artifact_preprocess": root / photo["preprocess"],
        "artifact_acne": root / photo["acne_model"],
        "artifact_dry_oily": root / photo["dry_oily_model"],
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            path.resolve().relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError("G8 input path escaped the project root") from exc
    return {name: _sha256(path) for name, path in paths.items()}


def _check_lineage(result: G8Result, root: Path, errors: list[str]) -> None:
    _require(result.stage_status == "DONE", "stage_status_not_done", errors)
    _require(result.acceptance == "PASS", "declared_acceptance_not_pass", errors)
    try:
        started = _timestamp(result.started_at, "started_at")
        verified = _timestamp(result.verified_at, "verified_at")
        _require(started <= verified, "verification_precedes_start", errors)
    except ValueError:
        errors.append("result_timestamp_missing_or_invalid")

    source = result.source
    _require(bool(source.bundle_filename), "bundle_filename_missing", errors)
    _require(
        source.bundle_sha256 is not None
        and SHA256_PATTERN.fullmatch(source.bundle_sha256) is not None,
        "bundle_sha_invalid",
        errors,
    )
    _require(
        source.embedded_manifest_sha256 is not None
        and SHA256_PATTERN.fullmatch(source.embedded_manifest_sha256) is not None,
        "embedded_manifest_sha_invalid",
        errors,
    )
    _require(source.source_dirty is False, "source_was_dirty", errors)
    _require(_positive(source.verified_files), "verified_file_count_missing", errors)
    _require(
        result.producer_commit is not None
        and COMMIT_PATTERN.fullmatch(result.producer_commit) is not None,
        "producer_commit_invalid",
        errors,
    )
    _require(
        source.source_commit == result.producer_commit,
        "source_commit_mismatch",
        errors,
    )
    declared_hashes = result.input_sha256.model_dump()
    for name, value in declared_hashes.items():
        _require(
            isinstance(value, str) and SHA256_PATTERN.fullmatch(value) is not None,
            f"input_sha_invalid:{name}",
            errors,
        )
    _require(
        declared_hashes == _current_input_hashes(root),
        "runtime_input_sha_mismatch",
        errors,
    )


def _check_environment(result: G8Result, errors: list[str]) -> None:
    environment = result.environment
    required_strings = (
        "board_model",
        "jetpack_version",
        "l4t_version",
        "ubuntu_version",
        "python_version",
        "cuda_version",
        "tensorrt_version",
        "opencv_version",
        "mediapipe_version",
        "ollama_version",
        "camera_device",
        "camera_driver",
    )
    for field in required_strings:
        value = getattr(environment, field)
        observed = isinstance(value, str) and bool(value.strip())
        _require(observed, f"environment_missing:{field}", errors)
        if observed:
            _require(
                value.strip().lower() not in {"unknown", "n/a", "none", "null"},
                f"environment_unknown:{field}",
                errors,
            )
    _require(
        environment.python_version == "3.10.12",
        "jetson_python_not_3_10_12",
        errors,
    )
    _require(environment.ollama_model == "gemma3:4b", "ollama_model_missing", errors)
    _require(
        isinstance(environment.board_model, str)
        and "Jetson Orin Nano" in environment.board_model,
        "wrong_jetson_board",
        errors,
    )
    _require(
        environment.memory_total_mb is not None
        and environment.memory_total_mb >= 7500,
        "jetson_memory_below_8gb_class",
        errors,
    )
    _require(environment.cuda_available is True, "cuda_not_available", errors)
    _require(environment.camera_device == "/dev/video0", "camera_device_changed", errors)
    _require(_positive(environment.camera_width), "camera_width_missing", errors)
    _require(_positive(environment.camera_height), "camera_height_missing", errors)
    _require(_positive(environment.camera_fps), "camera_fps_missing", errors)


def _check_named_checks(
    result: G8Result,
    policy: G8AcceptancePolicy,
    errors: list[str],
) -> None:
    _require(
        set(result.checks) == set(policy.required_checks),
        "required_check_set_mismatch",
        errors,
    )
    for name in policy.required_checks:
        check = result.checks.get(name)
        if check is None:
            continue
        _require(check.status == "pass", f"check_not_pass:{name}", errors)
        if name in {"bundle_integrity", "runtime_install", "startup_check"}:
            _require(check.exit_code == 0, f"check_exit_nonzero:{name}", errors)
        elif check.exit_code is not None:
            _require(check.exit_code == 0, f"check_exit_nonzero:{name}", errors)


def _check_functional_cases(
    result: G8Result,
    policy: G8AcceptancePolicy,
    errors: list[str],
) -> dict[str, FunctionalCase]:
    by_id = {case.case_id: case for case in result.functional_cases}
    _require(
        len(by_id) == len(result.functional_cases)
        and set(by_id) == set(policy.functional_cases),
        "functional_case_set_mismatch",
        errors,
    )
    for case_id, expected in policy.functional_cases.items():
        case = by_id.get(case_id)
        if case is None:
            continue
        _require(case.expected_status == expected.expected_status, f"expected_status_changed:{case_id}", errors)
        _require(case.observed_status == expected.expected_status, f"observed_status_failed:{case_id}", errors)
        _require(case.http_status == expected.http_status, f"http_status_failed:{case_id}", errors)
        _require(case.item_count == expected.item_count, f"item_count_failed:{case_id}", errors)
        _require(case.item_count == len(case.product_ids), f"product_count_mismatch:{case_id}", errors)
        _require(case.fallback_used is expected.fallback_used, f"fallback_flag_failed:{case_id}", errors)
        _require(case.routine_steps == expected.routine_steps, f"routine_steps_failed:{case_id}", errors)
        _require(case.required_output_missing == 0, f"required_output_missing:{case_id}", errors)
        _require(case.passed, f"functional_case_not_passed:{case_id}", errors)
        _require(len(case.product_ids) == len(set(case.product_ids)), f"duplicate_product:{case_id}", errors)
        for product_id in case.product_ids:
            _require(PRODUCT_ID_PATTERN.fullmatch(product_id) is not None, f"invalid_product_id:{case_id}", errors)
    normal = by_id.get("normal")
    fallback = by_id.get("ollama_fallback")
    if normal is not None and fallback is not None:
        _require(
            normal.product_ids == fallback.product_ids,
            "ollama_fallback_changed_products",
            errors,
        )
    return by_id


def _check_latency(
    result: G8Result,
    rows: Sequence[Mapping[str, Any]],
    policy: G8AcceptancePolicy,
    errors: list[str],
) -> None:
    _require(all(row["status"] != "fail" for row in rows), "latency_row_failed", errors)
    cold = [
        row
        for row in rows
        if row["scenario"] == "normal_e2e" and row["cold_or_warm"] == "cold"
    ]
    warm = [
        row
        for row in rows
        if row["scenario"] == "normal_e2e" and row["cold_or_warm"] == "warm"
    ]
    acne = [row for row in rows if row["scenario"] == "acne_model" and _positive(row["acne_ms"])]
    dry = [row for row in rows if row["scenario"] == "dry_oily_model" and _positive(row["dry_oily_ms"])]
    gemma = [
        row
        for row in rows
        if _positive(row["gemma_eval_count"])
        and _positive(row["gemma_eval_duration_ns"])
        and _positive(row["gemma_tokens_per_second"])
        and row["fallback_used"] is False
    ]
    startup = [row for row in rows if _positive(row["model_load_and_warm_ms"])]

    _require(len(cold) >= policy.performance_records.cold_e2e, "cold_e2e_rows_missing", errors)
    _require(len(warm) >= policy.performance_records.warm_e2e, "warm_e2e_rows_missing", errors)
    _require(len(acne) >= policy.performance_records.acne_model, "acne_rows_missing", errors)
    _require(len(dry) >= policy.performance_records.dry_oily_model, "dry_oily_rows_missing", errors)
    _require(len(gemma) >= policy.performance_records.gemma, "gemma_metrics_missing", errors)
    _require(bool(startup), "model_load_measurement_missing", errors)

    for row in (*cold, *warm):
        _require(row["status"] == "ready", "e2e_measurement_not_ready", errors)
        # The performance tool calls the same pipeline in-process so timing is
        # not distorted by HTTP.  Public HTTP 200 is proved separately by the
        # required normal functional case.
        _require(
            row["http_status"] in {None, 200},
            "e2e_measurement_http_failed",
            errors,
        )
        _require(_positive(row["e2e_ms"]), "e2e_measurement_missing", errors)
        _require(row["fallback_used"] is False, "e2e_used_fallback", errors)
        _require(row["item_count"] == 3, "e2e_item_count_failed", errors)

    performance = result.performance
    if cold and _positive(cold[0]["e2e_ms"]):
        _require(
            _close(performance.cold_e2e_ms, float(cold[0]["e2e_ms"])),
            "cold_e2e_summary_mismatch",
            errors,
        )
    warm_values = [float(row["e2e_ms"]) for row in warm if _positive(row["e2e_ms"])]
    if warm_values:
        _require(performance.warm_e2e_samples == len(warm_values), "warm_sample_count_mismatch", errors)
        _require(_close(performance.warm_e2e_median_ms, statistics.median(warm_values)), "warm_median_mismatch", errors)
        _require(_close(performance.warm_e2e_p95_ms, _nearest_rank_p95(warm_values)), "warm_p95_mismatch", errors)
    acne_values = [float(row["acne_ms"]) for row in acne]
    if acne_values:
        _require(performance.acne_samples == len(acne_values), "acne_sample_count_mismatch", errors)
        _require(_close(performance.acne_median_ms, statistics.median(acne_values)), "acne_median_mismatch", errors)
    dry_values = [float(row["dry_oily_ms"]) for row in dry]
    if dry_values:
        _require(performance.dry_oily_samples == len(dry_values), "dry_sample_count_mismatch", errors)
        _require(_close(performance.dry_oily_median_ms, statistics.median(dry_values)), "dry_median_mismatch", errors)
    if startup:
        _require(
            any(_close(performance.model_load_and_warm_ms, float(row["model_load_and_warm_ms"])) for row in startup),
            "model_load_summary_mismatch",
            errors,
        )
    if gemma:
        _require(
            any(
                performance.gemma_eval_count == row["gemma_eval_count"]
                and performance.gemma_eval_duration_ns == row["gemma_eval_duration_ns"]
                and _close(performance.gemma_tokens_per_second, float(row["gemma_tokens_per_second"]))
                for row in gemma
            ),
            "gemma_summary_mismatch",
            errors,
        )
    _require(performance.ram_sampler is not None, "ram_sampler_missing", errors)
    _require(
        performance.ram_samples is not None
        and performance.ram_samples >= policy.performance_records.ram,
        "ram_samples_missing",
        errors,
    )
    _require(performance.baseline_ram_used_mb is not None, "baseline_ram_missing", errors)
    _require(_positive(performance.peak_system_ram_used_mb), "peak_ram_missing", errors)
    _require(_positive(performance.runtime_rss_peak_mb), "runtime_rss_missing", errors)
    _require(_positive(performance.ollama_rss_peak_mb), "ollama_rss_missing", errors)
    _require(performance.oom_detected is False, "oom_detected", errors)


def _quality_expected(row: Mapping[str, Any]) -> bool:
    condition = row["condition"]
    if condition == "normal":
        return row["expected_status"] == "pass" and row["observed_status"] == "pass"
    if condition in {"blur", "underexposed", "overexposed"}:
        return (
            row["expected_status"] == "retake"
            and row["observed_status"] == "retake"
            and condition in row["reasons"]
        )
    return row["expected_status"] == "observation"


def _check_quality(
    result: G8Result,
    rows: Sequence[Mapping[str, Any]],
    policy: G8AcceptancePolicy,
    errors: list[str],
) -> None:
    counts = Counter(str(row["condition"]) for row in rows)
    expected_counts = Counter(
        str(row["condition"])
        for row in rows
        if _quality_expected(row) and row["passed"] is True
    )
    for condition, requirement in policy.quality_samples.items():
        _require(counts[condition] >= requirement.required, f"quality_samples_missing:{condition}", errors)
        _require(
            expected_counts[condition] >= requirement.required_expected_outcome,
            f"quality_outcomes_missing:{condition}",
            errors,
        )
    quality = result.quality
    _require(quality.board_sample_validation == "pass", "board_quality_validation_failed", errors)
    declared_counts = quality.counts.model_dump()
    for condition in ("normal", "blur", "underexposed", "overexposed"):
        _require(declared_counts[condition] == counts[condition], f"quality_count_mismatch:{condition}", errors)
    _require(quality.normal_passes == expected_counts["normal"], "normal_quality_summary_mismatch", errors)
    _require(quality.blur_expected_retakes == expected_counts["blur"], "blur_quality_summary_mismatch", errors)
    _require(
        quality.underexposed_expected_retakes == expected_counts["underexposed"],
        "underexposed_quality_summary_mismatch",
        errors,
    )
    _require(
        quality.overexposed_expected_retakes == expected_counts["overexposed"],
        "overexposed_quality_summary_mismatch",
        errors,
    )


def _check_restart_and_robustness(
    result: G8Result,
    restart: RestartResult,
    errors: list[str],
) -> None:
    try:
        prepared = _timestamp(restart.prepared_at, "restart prepared_at")
        verified = _timestamp(restart.verified_at, "restart verified_at")
        _require(prepared < verified, "restart_time_order_invalid", errors)
    except ValueError:
        errors.append("restart_timestamp_missing_or_invalid")
    before = restart.boot_id_before_sha256
    after = restart.boot_id_after_sha256
    _require(before is not None and SHA256_PATTERN.fullmatch(before) is not None, "restart_before_boot_id_invalid", errors)
    _require(after is not None and SHA256_PATTERN.fullmatch(after) is not None, "restart_after_boot_id_invalid", errors)
    _require(before != after and restart.boot_id_changed is True, "reboot_not_proven", errors)
    _require(restart.systemd_enabled is True, "restart_systemd_not_enabled", errors)
    _require(restart.linger_enabled is not None, "restart_linger_not_recorded", errors)
    _require(restart.reboot_completed is True, "restart_not_completed", errors)
    _require(restart.service_active_after_reboot is True, "service_not_active_after_reboot", errors)
    _require(restart.health_ready_after_reboot is True, "health_not_ready_after_reboot", errors)
    _require(_positive(restart.ready_seconds), "reboot_ready_time_missing", errors)

    robust = result.robustness
    _require(robust.camera_disconnect_observed is True, "camera_disconnect_not_observed", errors)
    _require(robust.camera_unavailable_observed is True, "camera_unavailable_not_observed", errors)
    _require(robust.camera_recovered is True, "camera_not_recovered", errors)
    _require(_positive(robust.camera_recovery_seconds), "camera_recovery_time_missing", errors)
    _require(robust.systemd_enabled == restart.systemd_enabled, "systemd_summary_mismatch", errors)
    _require(robust.linger_enabled == restart.linger_enabled, "linger_summary_mismatch", errors)
    _require(robust.reboot_completed == restart.reboot_completed, "reboot_summary_mismatch", errors)
    _require(
        robust.service_active_after_reboot == restart.service_active_after_reboot,
        "service_restart_summary_mismatch",
        errors,
    )
    _require(
        robust.health_ready_after_reboot == restart.health_ready_after_reboot,
        "health_restart_summary_mismatch",
        errors,
    )
    if restart.ready_seconds is not None:
        _require(_close(robust.reboot_ready_seconds, restart.ready_seconds), "reboot_time_summary_mismatch", errors)


def _check_privacy_and_report(
    result: G8Result,
    policy: G8AcceptancePolicy,
    cases: Mapping[str, FunctionalCase],
    errors: list[str],
) -> None:
    privacy = result.privacy
    try:
        start = _timestamp(privacy.journal_window_start, "journal_window_start")
        end = _timestamp(privacy.journal_window_end, "journal_window_end")
        _require(start <= end, "privacy_window_reversed", errors)
    except ValueError:
        errors.append("privacy_window_missing_or_invalid")
    for field in policy.privacy_zero_fields:
        _require(getattr(privacy, field) == 0, f"privacy_violation:{field}", errors)
    _require(privacy.matching_lines_saved is False, "privacy_matching_lines_saved", errors)

    summary = result.observed_summary
    _require(summary.catalog_products == policy.expected_catalog_products, "catalog_product_count_mismatch", errors)
    _require(summary.normal_items == 3, "normal_summary_item_count_mismatch", errors)
    _require(summary.required_output_missing == 0, "summary_required_output_missing", errors)
    _require(summary.privacy_violations == 0, "summary_privacy_violation", errors)
    _require(summary.functional_failures == 0, "summary_functional_failure", errors)
    _require(not result.failures, "failure_records_not_empty", errors)
    _require(len(result.commands) >= 5 and all(command.strip() for command in result.commands), "commands_missing", errors)
    _require(len(result.limitations) >= 2 and all(value.strip() for value in result.limitations), "limitations_missing", errors)

    samples = {sample.case_id: sample for sample in result.samples}
    _require(
        len(samples) == len(result.samples)
        and set(samples) == set(policy.required_report_samples),
        "report_samples_missing",
        errors,
    )
    for case_id in policy.required_report_samples:
        sample = samples.get(case_id)
        case = cases.get(case_id)
        if sample is None or case is None:
            continue
        _require(sample.status == case.observed_status, f"report_sample_status_mismatch:{case_id}", errors)
        if case_id == "normal":
            _require(sample.product_ids == case.product_ids, "normal_report_products_mismatch", errors)
        else:
            _require(bool(sample.reasons), f"report_sample_reason_missing:{case_id}", errors)

    expected_paths = {
        "latency_csv": "outputs/g8/g8_latency.csv",
        "quality_csv": "outputs/g8/g8_quality_samples.csv",
        "restart_json": "outputs/g8/g8_restart.json",
        "result": "outputs/g8/g8_result.json",
    }
    _require(result.evidence_paths.model_dump() == expected_paths, "evidence_paths_changed", errors)


def audit_g8_results(
    project_root: Path | None = None,
    result_dir: Path | None = None,
    policy_path: Path | None = None,
) -> dict[str, Any]:
    """Return a deterministic acceptance manifest for one board result set."""

    root = (project_root or PROJECT_ROOT).resolve()
    policy_file = (policy_path or root / "config" / "g8_acceptance.yaml").resolve()
    policy = load_g8_acceptance_policy(policy_file)
    directory = (result_dir or root / "outputs" / "g8").resolve()
    paths = {
        "preflight": directory / policy.files.preflight,
        "measurements": directory / policy.files.measurements,
        "quality_trials": directory / policy.files.quality_trials,
        "camera_reconnect": directory / policy.files.camera_reconnect,
        "privacy_check": directory / policy.files.privacy_check,
        "result": directory / policy.files.result,
        "latency": directory / policy.files.latency,
        "quality": directory / policy.files.quality,
        "restart": directory / policy.files.restart,
    }
    for path in (policy_file, *paths.values()):
        if not path.is_file():
            raise FileNotFoundError(path)

    result = load_g8_result(paths["result"])
    restart = load_g8_restart(paths["restart"])
    auxiliary = _safe_auxiliary_results(paths, result.producer_commit)
    latency_rows = _parse_latency_rows(paths["latency"], policy)
    quality_rows = _parse_quality_rows(paths["quality"], policy)
    errors = _auxiliary_acceptance_errors(auxiliary)
    _check_lineage(result, root, errors)
    _check_environment(result, errors)
    _check_named_checks(result, policy, errors)
    cases = _check_functional_cases(result, policy, errors)
    _check_latency(result, latency_rows, policy, errors)
    _check_quality(result, quality_rows, policy, errors)
    _check_restart_and_robustness(result, restart, errors)
    _check_privacy_and_report(result, policy, cases, errors)
    errors = sorted(set(errors))
    passed = not errors
    observed = {
        "catalog_products": result.observed_summary.catalog_products,
        "functional_cases": len(result.functional_cases),
        "safe_auxiliary_json_files": len(SAFE_EVIDENCE_FILES),
        "latency_rows": len(latency_rows),
        "quality_rows": len(quality_rows),
        "warm_e2e_rows": sum(
            row["scenario"] == "normal_e2e" and row["cold_or_warm"] == "warm"
            for row in latency_rows
        ),
        "privacy_violations": result.observed_summary.privacy_violations,
        "required_output_missing": result.observed_summary.required_output_missing,
        "acceptance_errors": len(errors),
    }
    projection = {
        "acceptance": "PASS" if passed else "FAIL",
        "observed_summary": observed,
        "errors": errors,
    }
    manifest_path = directory / policy.files.validation_manifest
    try:
        evidence_path = manifest_path.relative_to(root).as_posix()
    except ValueError:
        # Direct unit tests may use an OS temporary directory.  The CLI keeps
        # real board outputs inside the project root before calling here.
        evidence_path = str(manifest_path)
    return {
        "contract_version": "g8-validation-manifest-v1",
        "stage": "G8",
        "status": "DONE" if passed else "BLOCKED",
        "acceptance": "PASS" if passed else "FAIL",
        # Use the board result timestamp so the validation manifest and return
        # archive are byte-deterministic for unchanged evidence.
        "verified_at": result.verified_at,
        "producer_commit": result.producer_commit,
        "producer_dirty": result.source.source_dirty,
        "handoff_ready": passed,
        "command": (
            "python3 -B -X utf8 scripts/validate_g8_results.py "
            "--project-root . --result-dir outputs/g8 --write"
        ),
        "exit_code": 0 if passed else 1,
        "input_sha256": {
            "acceptance_policy": _sha256(policy_file),
            **{name: _sha256(path) for name, path in paths.items()},
        },
        "output_sha256": {"acceptance_projection": _logical_sha256(projection)},
        "observed_summary": observed,
        "samples": [sample.model_dump(mode="json") for sample in result.samples],
        "errors": errors,
        "limitations": [
            "G8 records measured latency and memory without inventing a service-level threshold",
            "occlusion detection remains unsupported and is not counted as a passed quality classifier",
            "H-021 independent ingredient approval and G9 operational acceptance are outside G8",
        ],
        "evidence_path": evidence_path,
    }


def _write_zip_member(
    archive: zipfile.ZipFile,
    name: str,
    payload: bytes,
) -> None:
    info = zipfile.ZipInfo(name, FIXED_ZIP_TIME)
    info.compress_type = zipfile.ZIP_STORED
    info.external_attr = (0o644 & 0xFFFF) << 16
    archive.writestr(info, payload)


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_g8_return_bundle(
    result_dir: Path,
    policy: G8AcceptancePolicy | None = None,
) -> dict[str, Any]:
    """Package only sanitized G8 evidence for transfer to the source PC."""

    directory = result_dir.resolve()
    selected = policy or load_g8_acceptance_policy()
    filenames = (
        selected.files.preflight,
        selected.files.measurements,
        selected.files.quality_trials,
        selected.files.camera_reconnect,
        selected.files.privacy_check,
        selected.files.restart,
        selected.files.result,
        selected.files.latency,
        selected.files.quality,
        selected.files.validation_manifest,
    )
    files = tuple(directory / filename for filename in filenames)
    for path in files:
        if path.parent != directory or not path.is_file():
            raise FileNotFoundError(path)
    validation_path = directory / selected.files.validation_manifest
    validation = _load_safe_json(validation_path)
    if (
        validation.get("stage") != "G8"
        or validation.get("status") != "DONE"
        or validation.get("acceptance") != "PASS"
        or validation.get("exit_code") != 0
        or validation.get("handoff_ready") is not True
    ):
        raise ValueError("G8 return bundle requires a passed validation manifest")
    for path in files:
        if path.suffix.lower() == ".json":
            _load_safe_json(path)
    validation_hashes = validation.get("input_sha256")
    if not isinstance(validation_hashes, Mapping):
        raise ValueError("G8 validation manifest input hashes are missing")
    validated_files = {
        "preflight": selected.files.preflight,
        "measurements": selected.files.measurements,
        "quality_trials": selected.files.quality_trials,
        "camera_reconnect": selected.files.camera_reconnect,
        "privacy_check": selected.files.privacy_check,
        "restart": selected.files.restart,
        "result": selected.files.result,
        "latency": selected.files.latency,
        "quality": selected.files.quality,
    }
    for evidence_name, filename in validated_files.items():
        current = _sha256(directory / filename)
        if validation_hashes.get(evidence_name) != current:
            raise ValueError(
                f"G8 evidence changed after validation: {evidence_name}"
            )

    facts = {
        f"outputs/g8/{path.name}": {
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in files
    }
    return_manifest = {
        "contract_version": "g8-return-manifest-v1",
        "stage": "G8",
        "status": "DONE",
        "acceptance": "PASS",
        "producer_commit": validation.get("producer_commit"),
        "verified_at": validation.get("verified_at"),
        "file_count": len(facts),
        "files": facts,
        "forbidden_content": [
            "photos or image paths",
            "survey answers or health-adjacent fields",
            "analysis UUIDs",
            "raw journal lines",
        ],
    }
    output = directory / selected.files.return_bundle
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=directory
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    temporary.unlink()
    try:
        with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
            for path in files:
                _write_zip_member(
                    archive,
                    f"outputs/g8/{path.name}",
                    path.read_bytes(),
                )
            _write_zip_member(
                archive,
                "RETURN_MANIFEST.json",
                (
                    json.dumps(return_manifest, ensure_ascii=False, indent=2)
                    + "\n"
                ).encode("utf-8"),
            )
        with zipfile.ZipFile(temporary, "r") as archive:
            if archive.testzip() is not None:
                raise ValueError("G8 return ZIP is corrupt")
            expected_names = set(facts) | {"RETURN_MANIFEST.json"}
            if set(archive.namelist()) != expected_names:
                raise ValueError("G8 return ZIP contains an unexpected file")
            embedded = json.loads(archive.read("RETURN_MANIFEST.json"))
            if embedded != return_manifest:
                raise ValueError("G8 return manifest changed during ZIP creation")
            for name, expected in facts.items():
                payload = archive.read(name)
                if (
                    len(payload) != expected["size_bytes"]
                    or hashlib.sha256(payload).hexdigest() != expected["sha256"]
                ):
                    raise ValueError(f"G8 return ZIP member differs: {name}")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)

    archive_sha256 = _sha256(output)
    sidecar = directory / selected.files.return_sha256
    _atomic_bytes(
        sidecar,
        f"{archive_sha256}  {output.name}\n".encode("ascii"),
    )
    return {
        "contract_version": "g8-return-bundle-report-v1",
        "output": str(output),
        "sha256_file": str(sidecar),
        "file_count": len(facts) + 1,
        "size_bytes": output.stat().st_size,
        "sha256": archive_sha256,
        "verified_entries": len(facts),
        "archive_errors": 0,
    }


__all__ = [
    "G8AcceptancePolicy",
    "G8Result",
    "RestartResult",
    "audit_g8_results",
    "build_g8_return_bundle",
    "load_g8_acceptance_policy",
    "load_g8_restart",
    "load_g8_result",
]
