#!/usr/bin/env python3
"""Convert sanitized G8 board evidence into the strict acceptance files.

Only values already present in the machine reports or in the small, explicit
``g8_observations.json`` are copied.  Missing observations remain ``null`` or
produce an IN_PROGRESS/INCOMPLETE candidate; they are never guessed as zero.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from cosmetic.runtime.g8_acceptance import (
    LATENCY_COLUMNS,
    QUALITY_COLUMNS,
    _scan_safe_evidence,
)

OBSERVATION_VERSION = "g8-observations-1.0.0"
LATENCY_VERSION = "g8-latency-row-1.0.0"
QUALITY_VERSION = "g8-quality-row-1.0.0"
QUALITY_CONDITIONS = {
    "normal": ("normal", "pass"),
    "blur": ("blur", "retake"),
    "dark": ("underexposed", "retake"),
    "bright": ("overexposed", "retake"),
}
PRIVACY_FIELDS = (
    "uuid_pattern_matches",
    "survey_key_matches",
    "health_answer_key_matches",
    "image_payload_matches",
    "persisted_sensitive_files",
)


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path.name}")
    _scan_safe_evidence(value)
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _atomic_csv(
    path: Path,
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        key: (
                            ""
                            if row.get(key) is None
                            else str(row[key]).lower()
                            if isinstance(row.get(key), bool)
                            else row.get(key)
                        )
                        for key in columns
                    }
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _check(report: Mapping[str, Any], check_id: str) -> Mapping[str, Any]:
    checks = report.get("checks")
    if not isinstance(checks, list):
        return {}
    return next(
        (
            item
            for item in checks
            if isinstance(item, Mapping) and item.get("check_id") == check_id
        ),
        {},
    )


def _facts(report: Mapping[str, Any], check_id: str) -> Mapping[str, Any]:
    value = _check(report, check_id).get("facts")
    return value if isinstance(value, Mapping) else {}


def _positive(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _measured_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and value >= 0
    )


def _sum_positive(*values: object) -> float | None:
    selected = [float(value) for value in values if _positive(value)]
    return round(sum(selected), 3) if selected else None


def _median(values: Sequence[float]) -> float | None:
    return round(float(statistics.median(values)), 3) if values else None


def _p95(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(1, math.ceil(0.95 * len(ordered))) - 1], 3)


def _maximum(values: Sequence[object]) -> float | None:
    selected = [float(value) for value in values if _positive(value)]
    return round(max(selected), 3) if selected else None


def _input_hashes(root: Path) -> dict[str, str]:
    runtime_path = root / "config" / "jetson_runtime.yaml"
    runtime = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    photo = runtime["photo"]
    paths = {
        "jetson_runtime_policy": runtime_path,
        "photo_quality_policy": root / "config" / "photo_quality.yaml",
        "catalog_runtime": root / "data" / "processed" / "catalog.runtime.json",
        "artifact_producer": root / photo["producer"],
        "artifact_preprocess": root / photo["preprocess"],
        "artifact_acne": root / photo["acne_model"],
        "artifact_dry_oily": root / photo["dry_oily_model"],
    }
    return {name: _sha256(path) for name, path in paths.items()}


def _latency_rows(performance: Mapping[str, Any]) -> list[dict[str, Any]]:
    created_at = performance.get("created_at")
    runs = performance.get("runs") if isinstance(performance.get("runs"), list) else []
    rows: list[dict[str, Any]] = []

    startup = performance.get("startup")
    if isinstance(startup, Mapping):
        resources = startup.get("resources")
        resources = resources if isinstance(resources, Mapping) else {}
        rows.append(
            {
                "contract_version": LATENCY_VERSION,
                "recorded_at": created_at,
                "run_id": "g8_startup_1",
                "scenario": "startup",
                "cold_or_warm": "cold",
                "iteration": 1,
                "status": "pass" if startup.get("ready") is True else "fail",
                "model_load_and_warm_ms": _sum_positive(
                    startup.get("pipeline_build_ms"),
                    startup.get("pipeline_start_ms"),
                ),
                "system_ram_used_mb": resources.get("global_ram_peak_mb"),
                "runtime_rss_mb": resources.get("runtime_rss_peak_mb"),
                "ollama_rss_mb": resources.get("ollama_rss_peak_mb"),
            }
        )

    gemma_index = 0
    for run in runs:
        if not isinstance(run, Mapping) or run.get("mode") not in {
            "cold_service",
            "warm",
        }:
            continue
        phase = "cold" if run.get("mode") == "cold_service" else "warm"
        iteration = int(run.get("index") or 1)
        timings = run.get("timings_ms")
        timings = timings if isinstance(timings, Mapping) else {}
        resources = run.get("resources")
        resources = resources if isinstance(resources, Mapping) else {}
        base = {
            "contract_version": LATENCY_VERSION,
            "recorded_at": created_at,
            "cold_or_warm": phase,
            "iteration": iteration,
            "status": run.get("status"),
            "http_status": run.get("http_status"),
            "fallback_used": run.get("fallback_used"),
            "item_count": run.get("item_count"),
            "system_ram_used_mb": resources.get("global_ram_peak_mb"),
            "runtime_rss_mb": (
                resources.get("runtime_rss_peak_mb")
                or resources.get("runtime_process_max_rss_mb_to_date")
            ),
            "ollama_rss_mb": resources.get("ollama_rss_peak_mb"),
        }
        rows.append(
            {
                **base,
                "run_id": f"g8_normal_{phase}_{iteration}",
                "scenario": "normal_e2e",
                "e2e_ms": timings.get("pipeline_e2e"),
                "capture_quality_ms": _sum_positive(
                    timings.get("capture_and_face"), timings.get("quality")
                ),
                "acne_ms": timings.get("acne_device_only"),
                "dry_oily_ms": timings.get("dry_oily_device_only"),
                "recommendation_ms": timings.get("g4_g5_and_overhead_residual"),
                "gemma_total_ms": timings.get("g6_explanation"),
            }
        )
        if phase == "warm":
            rows.extend(
                (
                    {
                        "contract_version": LATENCY_VERSION,
                        "recorded_at": created_at,
                        "run_id": f"g8_acne_{iteration}",
                        "scenario": "acne_model",
                        "cold_or_warm": "warm",
                        "iteration": iteration,
                        "status": "pass" if _positive(timings.get("acne_device_only")) else "fail",
                        "acne_ms": timings.get("acne_device_only"),
                    },
                    {
                        "contract_version": LATENCY_VERSION,
                        "recorded_at": created_at,
                        "run_id": f"g8_dry_oily_{iteration}",
                        "scenario": "dry_oily_model",
                        "cold_or_warm": "warm",
                        "iteration": iteration,
                        "status": "pass" if _positive(timings.get("dry_oily_device_only")) else "fail",
                        "dry_oily_ms": timings.get("dry_oily_device_only"),
                    },
                )
            )
        calls = run.get("ollama_calls")
        if isinstance(calls, list):
            for call in calls:
                if not isinstance(call, Mapping):
                    continue
                gemma_index += 1
                rows.append(
                    {
                        "contract_version": LATENCY_VERSION,
                        "recorded_at": created_at,
                        "run_id": f"g8_gemma_{gemma_index}",
                        "scenario": "gemma",
                        "cold_or_warm": phase,
                        "iteration": gemma_index,
                        "status": "pass" if call.get("usage_available") is True else "fail",
                        "http_status": call.get("http_status"),
                        "gemma_total_ms": call.get("total_ms"),
                        "gemma_eval_count": call.get("eval_count"),
                        "gemma_eval_duration_ns": call.get("eval_duration_ns"),
                        "gemma_tokens_per_second": call.get("tokens_per_second"),
                        "fallback_used": run.get("fallback_used"),
                        "item_count": run.get("item_count"),
                    }
                )
    return [{column: row.get(column) for column in LATENCY_COLUMNS} for row in rows]


def _quality_rows(quality: Mapping[str, Any]) -> list[dict[str, Any]]:
    created_at = quality.get("created_at")
    runs = quality.get("runs") if isinstance(quality.get("runs"), list) else []
    rows: list[dict[str, Any]] = []
    for run in runs:
        if not isinstance(run, Mapping):
            continue
        scene = run.get("scene_label")
        if scene not in QUALITY_CONDITIONS:
            continue
        condition, expected = QUALITY_CONDITIONS[str(scene)]
        observed = run.get("quality")
        observed = observed if isinstance(observed, Mapping) else {}
        metrics = observed.get("metrics")
        metrics = [item for item in metrics if isinstance(item, Mapping)] if isinstance(metrics, list) else []

        def values(key: str) -> list[float]:
            return [
                float(item[key])
                for item in metrics
                if _measured_number(item.get(key))
            ]

        reasons = [str(value) for value in observed.get("reasons", []) if isinstance(value, str)]
        observed_status = observed.get("status")
        expectation_met = (
            observed_status == "pass"
            if condition == "normal"
            else observed_status == "retake" and condition in reasons
        )
        row = {
            "contract_version": QUALITY_VERSION,
            "recorded_at": created_at,
            "sample_id": f"g8_{condition}_{int(run.get('index') or 1)}",
            "condition": condition,
            "repeat_index": int(run.get("index") or 1),
            "frame_count": observed.get("frame_count"),
            "expected_status": expected,
            "observed_status": observed_status,
            "reasons": "|".join(reasons),
            "face_area_ratio_min": min(values("face_area_ratio"), default=None),
            "face_center_offset_ratio_max": max(
                values("face_center_offset_ratio"), default=None
            ),
            "laplacian_variance_min": min(
                values("laplacian_variance"), default=None
            ),
            "mean_luminance_min": min(values("mean_luminance"), default=None),
            "mean_luminance_max": max(values("mean_luminance"), default=None),
            "dark_clip_fraction_max": max(
                values("dark_clip_fraction"), default=None
            ),
            "bright_clip_fraction_max": max(
                values("bright_clip_fraction"), default=None
            ),
            "passed": expectation_met,
        }
        rows.append({column: row.get(column) for column in QUALITY_COLUMNS})
    return rows


def _functional_cases(observations: Mapping[str, Any]) -> list[dict[str, Any]]:
    values = observations.get("functional_cases")
    if not isinstance(values, list):
        return []
    cases: list[dict[str, Any]] = []
    for raw in values:
        if not isinstance(raw, Mapping) or raw.get("observed_status") is None:
            continue
        product_ids = raw.get("product_ids") if isinstance(raw.get("product_ids"), list) else []
        routine_steps = raw.get("routine_steps") if isinstance(raw.get("routine_steps"), list) else []
        cases.append(
            {
                "case_id": raw.get("case_id"),
                "expected_status": raw.get("expected_status"),
                "observed_status": raw.get("observed_status"),
                "http_status": raw.get("http_status"),
                "product_ids": product_ids,
                "routine_steps": routine_steps,
                "item_count": len(product_ids),
                "fallback_used": raw.get("fallback_used"),
                "required_output_missing": raw.get("required_output_missing"),
                "passed": raw.get("passed"),
            }
        )
    return cases


def _status(auxiliary_passed: bool, observations_complete: bool, failed: bool) -> tuple[str, str]:
    if failed:
        return "BLOCKED", "FAIL"
    if auxiliary_passed and observations_complete:
        return "DONE", "PASS"
    return "IN_PROGRESS", "INCOMPLETE"


def finalize(
    root: Path,
    result_dir: Path,
    observations_path: Path,
) -> dict[str, Any]:
    preflight = _read_object(result_dir / "preflight.json")
    performance = _read_object(result_dir / "measurements.json")
    quality = _read_object(result_dir / "quality_trials.json")
    reconnect = _read_object(result_dir / "camera_reconnect.json")
    privacy_report = _read_object(result_dir / "privacy_check.json")
    restart = _read_object(result_dir / "g8_restart.json")
    observations = _read_object(observations_path)
    if observations.get("contract_version") != OBSERVATION_VERSION:
        raise ValueError("G8 observations contract version differs")
    source_commit = preflight.get("source_commit")
    reports = (performance, quality, reconnect, privacy_report)
    if any(report.get("source_commit") != source_commit for report in reports):
        raise ValueError("G8 auxiliary source commits differ")
    observed_commit = observations.get("source_commit")
    if observed_commit is not None and observed_commit != source_commit:
        raise ValueError("G8 observations source commit differs")

    latency_rows = _latency_rows(performance)
    quality_rows = _quality_rows(quality)
    _atomic_csv(result_dir / "g8_latency.csv", LATENCY_COLUMNS, latency_rows)
    _atomic_csv(
        result_dir / "g8_quality_samples.csv", QUALITY_COLUMNS, quality_rows
    )

    bundle_manifest_path = root / "BUNDLE_MANIFEST.json"
    bundle_manifest = _read_object(bundle_manifest_path)
    bundle_check = _facts(preflight, "bundle_integrity")
    platform = _facts(preflight, "jetson_platform")
    python = _facts(preflight, "python_version")
    imports = _facts(preflight, "runtime_imports")
    versions = imports.get("versions") if isinstance(imports.get("versions"), Mapping) else {}
    catalog = _facts(preflight, "catalog_sqlite")
    environment_observed = observations.get("environment")
    environment_observed = environment_observed if isinstance(environment_observed, Mapping) else {}
    source_observed = observations.get("source")
    source_observed = source_observed if isinstance(source_observed, Mapping) else {}
    functional = _functional_cases(observations)
    by_case = {case["case_id"]: case for case in functional}

    warm_rows = [
        row
        for row in latency_rows
        if row["scenario"] == "normal_e2e" and row["cold_or_warm"] == "warm"
    ]
    cold_rows = [
        row
        for row in latency_rows
        if row["scenario"] == "normal_e2e" and row["cold_or_warm"] == "cold"
    ]
    acne_values = [float(row["acne_ms"]) for row in latency_rows if row["scenario"] == "acne_model" and _positive(row["acne_ms"])]
    dry_values = [float(row["dry_oily_ms"]) for row in latency_rows if row["scenario"] == "dry_oily_model" and _positive(row["dry_oily_ms"])]
    warm_values = [float(row["e2e_ms"]) for row in warm_rows if _positive(row["e2e_ms"])]
    gemma_rows = [
        row
        for row in latency_rows
        if row["scenario"] == "gemma"
        and _positive(row["gemma_eval_count"])
        and _positive(row["gemma_eval_duration_ns"])
        and _positive(row["gemma_tokens_per_second"])
        and row["fallback_used"] is False
    ]
    resource_rows = [
        run.get("resources")
        for run in performance.get("runs", [])
        if isinstance(run, Mapping) and isinstance(run.get("resources"), Mapping)
    ]
    startup = performance.get("startup")
    startup = startup if isinstance(startup, Mapping) else {}
    startup_resources = startup.get("resources")
    if isinstance(startup_resources, Mapping):
        resource_rows.append(startup_resources)
    performance_observed = observations.get("performance")
    performance_observed = performance_observed if isinstance(performance_observed, Mapping) else {}
    automatic_baseline_ram = startup_resources.get("global_ram_baseline_mb")
    if not _positive(automatic_baseline_ram):
        automatic_baseline_ram = next(
            (
                item.get("global_ram_baseline_mb")
                for item in resource_rows
                if _positive(item.get("global_ram_baseline_mb"))
            ),
            None,
        )
    baseline_ram_used_mb = (
        automatic_baseline_ram
        if _positive(automatic_baseline_ram)
        else performance_observed.get("baseline_ram_used_mb")
    )
    automatic_ollama_rss = _maximum(
        [item.get("ollama_rss_peak_mb") for item in resource_rows]
    )
    ollama_rss_peak_mb = (
        automatic_ollama_rss
        if _positive(automatic_ollama_rss)
        else performance_observed.get("ollama_rss_peak_mb")
    )

    condition_counts = {
        name: sum(row["condition"] == name for row in quality_rows)
        for name in ("normal", "blur", "underexposed", "overexposed")
    }
    expected_counts = {
        name: sum(row["condition"] == name and row["passed"] is True for row in quality_rows)
        for name in condition_counts
    }
    privacy_counts = privacy_report.get("counts")
    privacy_counts = privacy_counts if isinstance(privacy_counts, Mapping) else {}
    privacy = {
        "journal_window_start": privacy_report.get("journal_window_start"),
        "journal_window_end": privacy_report.get("journal_window_end"),
        **{field: privacy_counts.get(field) for field in PRIVACY_FIELDS},
        "matching_lines_saved": privacy_report.get("matching_lines_saved"),
    }
    privacy_complete = all(
        isinstance(privacy.get(field), int) for field in PRIVACY_FIELDS
    ) and privacy.get("matching_lines_saved") is False
    privacy_zero = privacy_complete and all(
        privacy.get(field) == 0 for field in PRIVACY_FIELDS
    )
    functional_complete = len(functional) == 4 and all(
        case.get("http_status") is not None
        and case.get("fallback_used") is not None
        and case.get("required_output_missing") is not None
        and case.get("passed") is not None
        for case in functional
    )
    environment_complete = all(
        environment_observed.get(field) not in {None, ""}
        for field in (
            "jetpack_version",
            "ubuntu_version",
            "cuda_version",
            "ollama_version",
            "camera_driver",
            "camera_width",
            "camera_height",
            "camera_fps",
        )
    )
    source_complete = source_observed.get("bundle_sha256") not in {None, ""}
    performance_summary = performance.get("summary")
    performance_summary = (
        performance_summary if isinstance(performance_summary, Mapping) else {}
    )
    measured_oom_events = performance_summary.get("oom_events_observed")
    if isinstance(measured_oom_events, bool):
        oom_detected = measured_oom_events
    elif (
        isinstance(measured_oom_events, int)
        and not isinstance(measured_oom_events, bool)
        and measured_oom_events >= 0
    ):
        oom_detected = measured_oom_events > 0
    else:
        # The measurement tool intentionally does not inspect raw system logs.
        # Keep this as an explicit safe observation instead of assuming zero.
        manual_oom = performance_observed.get("oom_detected")
        oom_detected = manual_oom if isinstance(manual_oom, bool) else None
    performance_complete = bool(
        _positive(baseline_ram_used_mb)
        and _positive(ollama_rss_peak_mb)
        and isinstance(oom_detected, bool)
    )
    commands = observations.get("commands") if isinstance(observations.get("commands"), list) else []
    limitations = observations.get("limitations") if isinstance(observations.get("limitations"), list) else []
    observation_complete = bool(
        observations.get("verified_at")
        and source_complete
        and environment_complete
        and functional_complete
        and performance_complete
        and privacy_complete
        and privacy.get("journal_window_start")
        and privacy.get("journal_window_end")
        and len(commands) >= 5
        and len(limitations) >= 2
    )
    auxiliary_passed = bool(
        preflight.get("status") == "pass"
        and performance_summary.get("status") == "pass"
        and quality.get("summary", {}).get("status") == "pass"
        and reconnect.get("status") == "pass"
        and privacy_report.get("status") == "pass"
        and restart.get("boot_id_changed") is True
        and restart.get("service_active_after_reboot") is True
        and restart.get("health_ready_after_reboot") is True
    )
    observed_failure = bool(
        any(
            value == "fail"
            for value in (
                preflight.get("status"),
                performance.get("summary", {}).get("status"),
                quality.get("summary", {}).get("status"),
                reconnect.get("status"),
                privacy_report.get("status"),
            )
        )
        or (functional_complete and any(case.get("passed") is not True for case in functional))
        or (privacy_complete and not privacy_zero)
        or oom_detected is True
        or restart.get("boot_id_changed") is False
        or restart.get("service_active_after_reboot") is False
        or restart.get("health_ready_after_reboot") is False
    )
    stage_status, acceptance = _status(
        auxiliary_passed, observation_complete, observed_failure
    )

    quality_pass = quality.get("summary", {}).get("status") == "pass"
    performance_pass = performance_summary.get("status") == "pass"
    reconnect_pass = reconnect.get("status") == "pass"
    restart_pass = all(
        restart.get(field) is True
        for field in (
            "boot_id_changed",
            "systemd_enabled",
            "reboot_completed",
            "service_active_after_reboot",
            "health_ready_after_reboot",
        )
    ) and _positive(restart.get("ready_seconds"))

    def check(passed: bool, completed: bool = True) -> dict[str, Any]:
        return {
            "status": "pass" if passed else "fail" if completed else "not_run",
            "exit_code": 0 if passed else 1 if completed else None,
        }

    runtime_versions = versions if isinstance(versions, Mapping) else {}
    l4t = platform.get("jetpack_release")
    result: dict[str, Any] = {
        "contract_version": "g8-jetson-result-1.0.0",
        "stage": "G8",
        "stage_status": stage_status,
        "acceptance": acceptance,
        "started_at": preflight.get("created_at"),
        "verified_at": observations.get("verified_at"),
        "producer_commit": source_commit,
        "source": {
            "bundle_filename": source_observed.get("bundle_filename"),
            "bundle_sha256": source_observed.get("bundle_sha256"),
            "embedded_manifest_sha256": _sha256(bundle_manifest_path),
            "source_commit": bundle_manifest.get("source_commit"),
            "source_dirty": bundle_manifest.get("source_dirty"),
            "verified_files": bundle_check.get("checked_files"),
        },
        "input_sha256": _input_hashes(root),
        "environment": {
            "board_model": platform.get("device_model"),
            "memory_total_mb": platform.get("memory_total_mb"),
            "jetpack_version": environment_observed.get("jetpack_version"),
            "l4t_version": l4t,
            "ubuntu_version": (
                platform.get("ubuntu_version")
                if platform.get("ubuntu_version") not in {None, "unknown"}
                else environment_observed.get("ubuntu_version")
            ),
            "python_version": python.get("version"),
            "cuda_version": (
                platform.get("cuda_version")
                if platform.get("cuda_version") not in {None, "unknown"}
                else environment_observed.get("cuda_version")
            ),
            "tensorrt_version": runtime_versions.get("tensorrt"),
            "opencv_version": runtime_versions.get("cv2"),
            "mediapipe_version": runtime_versions.get("mediapipe"),
            "ollama_version": (
                _facts(preflight, "ollama_model").get("version")
                or environment_observed.get("ollama_version")
            ),
            "ollama_model": "gemma3:4b",
            "cuda_available": imports.get("cuda_available"),
            "camera_device": "/dev/video0",
            "camera_driver": environment_observed.get("camera_driver"),
            "camera_width": environment_observed.get("camera_width"),
            "camera_height": environment_observed.get("camera_height"),
            "camera_fps": environment_observed.get("camera_fps"),
        },
        "checks": {
            "bundle_integrity": check(_check(preflight, "bundle_integrity").get("status") == "pass"),
            "runtime_install": check(preflight.get("status") == "pass"),
            "startup_check": check(_check(preflight, "runtime_startup").get("status") == "pass"),
            "normal_e2e": check(by_case.get("normal", {}).get("passed") is True, "normal" in by_case),
            "retake": check(by_case.get("retake", {}).get("passed") is True, "retake" in by_case),
            "blocked": check(by_case.get("blocked", {}).get("passed") is True, "blocked" in by_case),
            "ollama_fallback": check(by_case.get("ollama_fallback", {}).get("passed") is True, "ollama_fallback" in by_case),
            "quality_samples": check(quality_pass),
            "performance": check(performance_pass),
            "camera_reconnect": check(reconnect_pass),
            "reboot_restart": check(restart_pass, restart.get("verified_at") is not None),
            "privacy": check(privacy_zero, privacy_complete),
        },
        "functional_cases": functional,
        "performance": {
            "cold_e2e_ms": cold_rows[0]["e2e_ms"] if cold_rows else None,
            "warm_e2e_samples": len(warm_values) or None,
            "warm_e2e_median_ms": _median(warm_values),
            "warm_e2e_p95_ms": _p95(warm_values),
            "model_load_and_warm_ms": _sum_positive(startup.get("pipeline_build_ms"), startup.get("pipeline_start_ms")),
            "acne_samples": len(acne_values) or None,
            "acne_median_ms": _median(acne_values),
            "dry_oily_samples": len(dry_values) or None,
            "dry_oily_median_ms": _median(dry_values),
            "gemma_eval_count": gemma_rows[0]["gemma_eval_count"] if gemma_rows else None,
            "gemma_eval_duration_ns": gemma_rows[0]["gemma_eval_duration_ns"] if gemma_rows else None,
            "gemma_tokens_per_second": gemma_rows[0]["gemma_tokens_per_second"] if gemma_rows else None,
            "ram_sampler": "tegrastats" if any(_positive(item.get("sample_count")) for item in resource_rows) else None,
            "ram_samples": sum(int(item.get("sample_count") or 0) for item in resource_rows) or None,
            "baseline_ram_used_mb": baseline_ram_used_mb,
            "peak_system_ram_used_mb": _maximum([item.get("global_ram_peak_mb") for item in resource_rows]),
            "runtime_rss_peak_mb": _maximum([item.get("runtime_process_max_rss_mb_to_date") for item in resource_rows]),
            "ollama_rss_peak_mb": ollama_rss_peak_mb,
            "oom_detected": oom_detected,
        },
        "quality": {
            "policy_version": "photo-quality-input-1.0.0",
            "config_calibration_status": "uncalibrated_internal_demo",
            "board_sample_validation": "pass" if quality_pass else "fail",
            "counts": condition_counts,
            "normal_passes": expected_counts["normal"],
            "blur_expected_retakes": expected_counts["blur"],
            "underexposed_expected_retakes": expected_counts["underexposed"],
            "overexposed_expected_retakes": expected_counts["overexposed"],
            "occlusion_detector_supported": False,
        },
        "robustness": {
            "camera_disconnect_observed": reconnect.get("disconnect", {}).get("observed"),
            "camera_unavailable_observed": reconnect.get("disconnect", {}).get("runtime_ready") is False if isinstance(reconnect.get("disconnect"), Mapping) else None,
            "camera_recovered": reconnect.get("reconnect", {}).get("observed"),
            "camera_recovery_seconds": round(float(reconnect.get("reconnect", {}).get("elapsed_ms")) / 1000.0, 3) if isinstance(reconnect.get("reconnect", {}).get("elapsed_ms"), (int, float)) and reconnect.get("reconnect", {}).get("elapsed_ms") > 0 else None,
            "systemd_enabled": restart.get("systemd_enabled"),
            "linger_enabled": restart.get("linger_enabled"),
            "reboot_completed": restart.get("reboot_completed"),
            "service_active_after_reboot": restart.get("service_active_after_reboot"),
            "health_ready_after_reboot": restart.get("health_ready_after_reboot"),
            "reboot_ready_seconds": restart.get("ready_seconds"),
        },
        "privacy": {
            **{field: privacy.get(field) for field in ("journal_window_start", "journal_window_end", *PRIVACY_FIELDS)},
            "matching_lines_saved": privacy.get("matching_lines_saved", False),
        },
        "observed_summary": {
            "catalog_products": catalog.get("product_count"),
            "normal_items": by_case.get("normal", {}).get("item_count"),
            "required_output_missing": sum(case.get("required_output_missing", 0) for case in functional) if functional_complete else None,
            "privacy_violations": sum(int(privacy.get(field) or 0) for field in PRIVACY_FIELDS) if privacy_complete else None,
            "functional_failures": sum(case.get("passed") is not True for case in functional) if functional_complete else None,
        },
        "samples": [
            {
                "case_id": case_id,
                "status": by_case[case_id]["observed_status"],
                "product_ids": by_case[case_id]["product_ids"] if case_id == "normal" else [],
                "reasons": next((raw.get("reasons", []) for raw in observations.get("functional_cases", []) if isinstance(raw, Mapping) and raw.get("case_id") == case_id), []),
            }
            for case_id in ("normal", "retake", "blocked")
            if case_id in by_case
        ],
        "commands": commands,
        "failures": [],
        "limitations": limitations,
        "evidence_paths": {
            "latency_csv": "outputs/g8/g8_latency.csv",
            "quality_csv": "outputs/g8/g8_quality_samples.csv",
            "restart_json": "outputs/g8/g8_restart.json",
            "result": "outputs/g8/g8_result.json",
        },
    }
    _atomic_json(result_dir / "g8_result.json", result)
    return {
        "stage_status": stage_status,
        "acceptance": acceptance,
        "latency_rows": len(latency_rows),
        "quality_rows": len(quality_rows),
        "functional_cases": len(functional),
        "observation_complete": observation_complete,
    }


def _inside_outputs(root: Path, path: Path) -> Path:
    allowed = (root / "outputs" / "g8").resolve()
    target = (path if path.is_absolute() else root / path).resolve()
    try:
        target.relative_to(allowed)
    except ValueError as exc:
        raise ValueError("G8 finalizer path must stay inside outputs/g8") from exc
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--result-dir", type=Path, default=Path("outputs/g8"))
    parser.add_argument(
        "--observations",
        type=Path,
        default=Path("outputs/g8/g8_observations.json"),
    )
    parser.add_argument("--init-observations", action="store_true")
    args = parser.parse_args()
    root = args.project_root.resolve()
    result_dir = _inside_outputs(root, args.result_dir)
    observations = _inside_outputs(root, args.observations)
    if args.init_observations:
        template = root / "deploy" / "jetson" / "templates" / "g8_observations_template.json"
        if observations.exists():
            raise FileExistsError("G8 observations file already exists")
        _atomic_json(observations, _read_object(template))
        print(json.dumps({"created": str(observations)}, ensure_ascii=False))
        return
    summary = finalize(root, result_dir, observations)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    if summary["acceptance"] == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
