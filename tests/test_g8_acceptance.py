"""G8 result-contract tests; no Jetson, camera, model, or network is used."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from cosmetic.runtime.g8_acceptance import (
    LATENCY_COLUMNS,
    QUALITY_COLUMNS,
    audit_g8_results,
    load_g8_acceptance_policy,
    load_g8_restart,
    load_g8_result,
    build_g8_return_bundle,
)

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "deploy" / "jetson" / "templates"
STAMP = "2026-08-13T12:00:00+09:00"
LATER = "2026-08-13T12:30:00+09:00"
PRODUCTS = ("A000000161571", "A000000206874", "A000000145835")


def _template(name: str) -> dict[str, object]:
    return json.loads((TEMPLATES / name).read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _current_input_hashes() -> dict[str, str]:
    runtime_path = ROOT / "config" / "jetson_runtime.yaml"
    runtime = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    photo = runtime["photo"]
    paths = {
        "jetson_runtime_policy": runtime_path,
        "photo_quality_policy": ROOT / "config" / "photo_quality.yaml",
        "catalog_runtime": ROOT / "data" / "processed" / "catalog.runtime.json",
        "artifact_producer": ROOT / photo["producer"],
        "artifact_preprocess": ROOT / photo["preprocess"],
        "artifact_acne": ROOT / photo["acne_model"],
        "artifact_dry_oily": ROOT / photo["dry_oily_model"],
    }
    return {name: _sha256(path) for name, path in paths.items()}


def _case(
    case_id: str,
    status: str,
    http_status: int,
    *,
    products: tuple[str, ...] = (),
    steps: tuple[str, ...] = (),
    fallback: bool = False,
) -> dict[str, object]:
    return {
        "case_id": case_id,
        "expected_status": status,
        "observed_status": status,
        "http_status": http_status,
        "product_ids": list(products),
        "routine_steps": list(steps),
        "item_count": len(products),
        "fallback_used": fallback,
        "required_output_missing": 0,
        "passed": True,
    }


def _valid_result() -> dict[str, object]:
    value = _template("g8_result_template.json")
    value.update(
        stage_status="DONE",
        acceptance="PASS",
        started_at=STAMP,
        verified_at=LATER,
        producer_commit="a" * 40,
    )
    value["source"] = {
        "bundle_filename": "cosmetic_g8_handoff.zip",
        "bundle_sha256": "1" * 64,
        "embedded_manifest_sha256": "2" * 64,
        "source_commit": "a" * 40,
        "source_dirty": False,
        "verified_files": 120,
    }
    value["input_sha256"] = dict(_current_input_hashes())
    value["environment"] = {
        "board_model": "Jetson Orin Nano",
        "memory_total_mb": 7800,
        "jetpack_version": "observed-jetpack",
        "l4t_version": "observed-l4t",
        "ubuntu_version": "observed-ubuntu",
        "python_version": "3.10.12",
        "cuda_version": "observed-cuda",
        "tensorrt_version": "observed-tensorrt",
        "opencv_version": "observed-opencv",
        "mediapipe_version": "observed-mediapipe",
        "ollama_version": "observed-ollama",
        "ollama_model": "gemma3:4b",
        "cuda_available": True,
        "camera_device": "/dev/video0",
        "camera_driver": "observed-driver",
        "camera_width": 1280,
        "camera_height": 720,
        "camera_fps": 30.0,
    }
    value["checks"] = {
        name: {"status": "pass", "exit_code": 0}
        for name in value["checks"]  # type: ignore[union-attr]
    }
    steps = ("toner", "serum", "moisturizer")
    value["functional_cases"] = [
        _case("normal", "ready", 200, products=PRODUCTS, steps=steps),
        _case("retake", "retake", 422),
        _case("blocked", "blocked", 422),
        _case(
            "ollama_fallback",
            "ready",
            200,
            products=PRODUCTS,
            steps=steps,
            fallback=True,
        ),
    ]
    value["performance"] = {
        "cold_e2e_ms": 100000.0,
        "warm_e2e_samples": 5,
        "warm_e2e_median_ms": 200002.0,
        "warm_e2e_p95_ms": 200004.0,
        "model_load_and_warm_ms": 500.0,
        "acne_samples": 5,
        "acne_median_ms": 12.0,
        "dry_oily_samples": 5,
        "dry_oily_median_ms": 22.0,
        "gemma_eval_count": 10,
        "gemma_eval_duration_ns": 1000000000,
        "gemma_tokens_per_second": 10.0,
        "ram_sampler": "tegrastats",
        "ram_samples": 20,
        "baseline_ram_used_mb": 2000.0,
        "peak_system_ram_used_mb": 5000.0,
        "runtime_rss_peak_mb": 1000.0,
        "ollama_rss_peak_mb": 2000.0,
        "oom_detected": False,
    }
    value["quality"] = {
        "policy_version": "photo-quality-input-1.0.0",
        "config_calibration_status": "uncalibrated_internal_demo",
        "board_sample_validation": "pass",
        "counts": {condition: 3 for condition in ("normal", "blur", "underexposed", "overexposed")},
        "normal_passes": 3,
        "blur_expected_retakes": 2,
        "underexposed_expected_retakes": 2,
        "overexposed_expected_retakes": 2,
        "occlusion_detector_supported": False,
    }
    value["robustness"] = {
        "camera_disconnect_observed": True,
        "camera_unavailable_observed": True,
        "camera_recovered": True,
        "camera_recovery_seconds": 3.0,
        "systemd_enabled": True,
        "linger_enabled": False,
        "reboot_completed": True,
        "service_active_after_reboot": True,
        "health_ready_after_reboot": True,
        "reboot_ready_seconds": 12.0,
    }
    value["privacy"] = {
        "journal_window_start": STAMP,
        "journal_window_end": LATER,
        "uuid_pattern_matches": 0,
        "survey_key_matches": 0,
        "health_answer_key_matches": 0,
        "image_payload_matches": 0,
        "persisted_sensitive_files": 0,
        "matching_lines_saved": False,
    }
    value["observed_summary"] = {
        "catalog_products": 1439,
        "normal_items": 3,
        "required_output_missing": 0,
        "privacy_violations": 0,
        "functional_failures": 0,
    }
    value["samples"] = [
        {"case_id": "normal", "status": "ready", "product_ids": list(PRODUCTS), "reasons": []},
        {"case_id": "retake", "status": "retake", "product_ids": [], "reasons": ["blur"]},
        {
            "case_id": "blocked",
            "status": "blocked",
            "product_ids": [],
            "reasons": ["severe_current_symptoms"],
        },
    ]
    value["commands"] = [f"safe-command-{index}" for index in range(1, 6)]
    value["failures"] = []
    return value


def _blank_row(columns: tuple[str, ...]) -> dict[str, object]:
    return {column: "" for column in columns}


def _latency_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    def add(
        run_id: str,
        scenario: str,
        phase: str,
        iteration: int,
        status: str,
        **updates: object,
    ) -> None:
        row = _blank_row(LATENCY_COLUMNS)
        row.update(
            contract_version="g8-latency-row-1.0.0",
            recorded_at=STAMP,
            run_id=run_id,
            scenario=scenario,
            cold_or_warm=phase,
            iteration=iteration,
            status=status,
        )
        row.update(updates)
        rows.append(row)

    add(
        "g8_startup_1",
        "startup",
        "cold",
        1,
        "pass",
        model_load_and_warm_ms=500.0,
        system_ram_used_mb=5000.0,
        runtime_rss_mb=1000.0,
        ollama_rss_mb=2000.0,
    )
    add(
        "g8_cold_1",
        "normal_e2e",
        "cold",
        1,
        "ready",
        http_status=200,
        e2e_ms=100000.0,
        fallback_used="false",
        item_count=3,
    )
    for index in range(5):
        add(
            "g8_warm",
            "normal_e2e",
            "warm",
            index + 1,
            "ready",
            http_status=200,
            e2e_ms=200000.0 + index,
            fallback_used="false",
            item_count=3,
        )
        add(
            "g8_acne",
            "acne_model",
            "warm",
            index + 1,
            "pass",
            acne_ms=10.0 + index,
        )
        add(
            "g8_dry_oily",
            "dry_oily_model",
            "warm",
            index + 1,
            "pass",
            dry_oily_ms=20.0 + index,
        )
    add(
        "g8_gemma_1",
        "gemma",
        "warm",
        1,
        "pass",
        gemma_total_ms=30.0,
        gemma_eval_count=10,
        gemma_eval_duration_ns=1000000000,
        gemma_tokens_per_second=10.0,
        fallback_used="false",
    )
    return rows


def _quality_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for condition in ("normal", "blur", "underexposed", "overexposed"):
        for repeat in range(1, 4):
            expected = "pass" if condition == "normal" else "retake"
            outcome_passes = condition == "normal" or repeat <= 2
            observed = expected if outcome_passes else "pass"
            reasons = condition if condition != "normal" and outcome_passes else ""
            rows.append(
                {
                    "contract_version": "g8-quality-row-1.0.0",
                    "recorded_at": STAMP,
                    "sample_id": f"g8_{condition}_{repeat}",
                    "condition": condition,
                    "repeat_index": repeat,
                    "frame_count": 5,
                    "expected_status": expected,
                    "observed_status": observed,
                    "reasons": reasons,
                    "face_area_ratio_min": 0.1,
                    "face_center_offset_ratio_max": 0.1,
                    "laplacian_variance_min": 100.0,
                    "mean_luminance_min": 80.0,
                    "mean_luminance_max": 120.0,
                    "dark_clip_fraction_max": 0.1,
                    "bright_clip_fraction_max": 0.1,
                    "passed": "true" if outcome_passes else "false",
                }
            )
    return rows


def _restart() -> dict[str, object]:
    return {
        "contract_version": "g8-restart-result-1.0.0",
        "prepared_at": STAMP,
        "verified_at": LATER,
        "boot_id_before_sha256": "b" * 64,
        "boot_id_after_sha256": "c" * 64,
        "boot_id_changed": True,
        "systemd_enabled": True,
        "linger_enabled": False,
        "reboot_completed": True,
        "service_active_after_reboot": True,
        "health_ready_after_reboot": True,
        "ready_seconds": 12.0,
    }


def _privacy_counters() -> dict[str, int]:
    return {
        "stored_analysis_ids": 0,
        "stored_survey_responses": 0,
        "stored_raw_payloads": 0,
        "stored_frames": 0,
    }


def _auxiliary_files() -> dict[str, dict[str, object]]:
    common = {"source_commit": "a" * 40, "created_at": STAMP}
    return {
        "preflight.json": {
            "contract_version": "g8-preflight-1.0.0",
            **common,
            "status": "pass",
            "summary": {"check_count": 1, "passed": 1, "failed": 0},
            "checks": [{"check_id": "runtime", "status": "pass", "reason": "ok"}],
            "privacy": _privacy_counters(),
        },
        "measurements.json": {
            "contract_version": "g8-measurement-1.0.0",
            **common,
            "measurement_mode": "performance",
            "startup": {"ready": True},
            "runs": [{"run_id": "g8_performance_1", "status": "pass"}],
            "summary": {"status": "pass", "failure_reasons": []},
            "privacy": _privacy_counters(),
        },
        "quality_trials.json": {
            "contract_version": "g8-measurement-1.0.0",
            **common,
            "measurement_mode": "quality",
            "startup": {"ready": True},
            "runs": [{"run_id": "g8_quality_1", "status": "pass"}],
            "summary": {"status": "pass", "failure_reasons": []},
            "privacy": _privacy_counters(),
        },
        "camera_reconnect.json": {
            "contract_version": "g8-camera-reconnect-1.0.0",
            **common,
            "status": "pass",
            "initial_ready": {"observed": True},
            "disconnect": {"observed": True},
            "reconnect": {"observed": True},
            "failure_reasons": [],
            "privacy": _privacy_counters(),
        },
        "privacy_check.json": {
            "contract_version": "g8-privacy-check-1.0.0",
            **common,
            "status": "pass",
            "journal_window_start": STAMP,
            "journal_window_end": LATER,
            "counts": {
                "uuid_pattern_matches": 0,
                "survey_key_matches": 0,
                "health_answer_key_matches": 0,
                "image_payload_matches": 0,
                "persisted_sensitive_files": 0,
            },
            "matching_lines_saved": False,
        },
    }


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_result_set(
    directory: Path,
    *,
    result: dict[str, object] | None = None,
    latency: list[dict[str, object]] | None = None,
    quality: list[dict[str, object]] | None = None,
    restart: dict[str, object] | None = None,
) -> None:
    directory.mkdir(parents=True)
    for filename, value in _auxiliary_files().items():
        (directory / filename).write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    (directory / "g8_result.json").write_text(
        json.dumps(result or _valid_result(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (directory / "g8_restart.json").write_text(
        json.dumps(restart or _restart(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_csv(directory / "g8_latency.csv", LATENCY_COLUMNS, latency or _latency_rows())
    _write_csv(directory / "g8_quality_samples.csv", QUALITY_COLUMNS, quality or _quality_rows())


def test_policy_and_empty_templates_are_strictly_readable() -> None:
    policy = load_g8_acceptance_policy()
    result = load_g8_result(TEMPLATES / "g8_result_template.json")
    restart = load_g8_restart(TEMPLATES / "g8_restart_template.json")
    observations = _template("g8_observations_template.json")

    assert policy.performance_records.warm_e2e == 5
    assert result.stage_status == "IN_PROGRESS"
    assert result.acceptance == "INCOMPLETE"
    assert result.performance.cold_e2e_ms is None
    assert restart.reboot_completed is None
    assert observations["performance"]["oom_detected"] is None
    assert (TEMPLATES / "g8_latency_template.csv").read_text(encoding="utf-8").strip().split(",") == list(LATENCY_COLUMNS)
    assert (TEMPLATES / "g8_quality_samples_template.csv").read_text(encoding="utf-8").strip().split(",") == list(QUALITY_COLUMNS)


def test_complete_board_result_passes_without_an_invented_latency_limit(tmp_path: Path) -> None:
    result_dir = tmp_path / "g8"
    _write_result_set(result_dir)

    audit = audit_g8_results(ROOT, result_dir)

    assert audit["status"] == "DONE"
    assert audit["acceptance"] == "PASS"
    assert audit["exit_code"] == 0
    assert audit["errors"] == []
    # Deliberately huge values prove that only measurement presence is gated.
    assert load_g8_result(result_dir / "g8_result.json").performance.cold_e2e_ms == 100000.0


def test_return_bundle_is_deterministic_and_contains_only_allowlisted_evidence(
    tmp_path: Path,
) -> None:
    result_dir = tmp_path / "g8"
    _write_result_set(result_dir)
    audit = audit_g8_results(ROOT, result_dir)
    (result_dir / "g8_validation_manifest.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    first = build_g8_return_bundle(result_dir)
    first_payload = (result_dir / "cosmetic_g8_results_return.zip").read_bytes()
    second = build_g8_return_bundle(result_dir)

    assert first["sha256"] == second["sha256"]
    assert (result_dir / "cosmetic_g8_results_return.zip").read_bytes() == first_payload
    with zipfile.ZipFile(result_dir / "cosmetic_g8_results_return.zip") as archive:
        names = set(archive.namelist())
        assert "RETURN_MANIFEST.json" in names
        assert len(names) == 11
        assert not any(name.lower().endswith((".jpg", ".jpeg", ".png")) for name in names)
        manifest = json.loads(archive.read("RETURN_MANIFEST.json"))
        assert manifest["acceptance"] == "PASS"
        assert manifest["file_count"] == 10
    assert (
        result_dir / "cosmetic_g8_results_return.zip.sha256.txt"
    ).read_text(encoding="ascii").startswith(first["sha256"])


def test_return_bundle_rejects_sensitive_request_content(tmp_path: Path) -> None:
    result_dir = tmp_path / "g8"
    _write_result_set(result_dir)
    audit = audit_g8_results(ROOT, result_dir)
    (result_dir / "g8_validation_manifest.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    preflight = json.loads((result_dir / "preflight.json").read_text(encoding="utf-8"))
    preflight["analysis_id"] = "123e4567-e89b-42d3-a456-426614174000"
    (result_dir / "preflight.json").write_text(json.dumps(preflight), encoding="utf-8")

    with pytest.raises(ValueError, match="unsafe G8 evidence key"):
        build_g8_return_bundle(result_dir)


def test_return_bundle_rejects_evidence_changed_after_validation(
    tmp_path: Path,
) -> None:
    result_dir = tmp_path / "g8"
    _write_result_set(result_dir)
    audit = audit_g8_results(ROOT, result_dir)
    (result_dir / "g8_validation_manifest.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    latency_path = result_dir / "g8_latency.csv"
    latency_path.write_text(
        latency_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="changed after validation: latency"):
        build_g8_return_bundle(result_dir)


def test_valid_failed_auxiliary_report_becomes_stable_error_codes(
    tmp_path: Path,
) -> None:
    result_dir = tmp_path / "g8"
    _write_result_set(result_dir)
    privacy = json.loads(
        (result_dir / "privacy_check.json").read_text(encoding="utf-8")
    )
    privacy["status"] = "fail"
    privacy["counts"]["uuid_pattern_matches"] = 1
    (result_dir / "privacy_check.json").write_text(
        json.dumps(privacy, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    audit = audit_g8_results(ROOT, result_dir)

    assert audit["status"] == "BLOCKED"
    assert audit["acceptance"] == "FAIL"
    assert "auxiliary_not_passed:privacy_check" in audit["errors"]
    assert (
        "privacy_auxiliary_violation:uuid_pattern_matches" in audit["errors"]
    )


def test_finalizer_preserves_zero_quality_metrics_and_direct_pipeline_http() -> None:
    import importlib.util

    path = ROOT / "deploy" / "jetson" / "g8_finalize.py"
    spec = importlib.util.spec_from_file_location("g8_finalize_contract_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    performance = {
        "created_at": STAMP,
        "startup": {
            "ready": True,
            "pipeline_build_ms": 10.0,
            "pipeline_start_ms": 2.0,
            "resources": {"sample_count": 1, "global_ram_peak_mb": 100.0},
        },
        "runs": [
            {
                "mode": "cold_service",
                "index": 1,
                "status": "ready",
                "http_status": None,
                "fallback_used": False,
                "item_count": 3,
                "timings_ms": {"pipeline_e2e": 20.0},
                "resources": {"sample_count": 1},
                "ollama_calls": [],
            }
        ],
    }
    quality = {
        "created_at": STAMP,
        "runs": [
            {
                "scene_label": "normal",
                "index": 1,
                "quality": {
                    "frame_count": 5,
                    "status": "pass",
                    "reasons": [],
                    "metrics": [
                        {
                            "face_area_ratio": 0.1,
                            "face_center_offset_ratio": 0.0,
                            "laplacian_variance": 100.0,
                            "mean_luminance": 100.0,
                            "dark_clip_fraction": 0.0,
                            "bright_clip_fraction": 0.0,
                        }
                    ],
                },
            }
        ],
    }

    latency = module._latency_rows(performance)
    quality_rows = module._quality_rows(quality)

    assert next(row for row in latency if row["scenario"] == "normal_e2e")["http_status"] is None
    assert quality_rows[0]["face_center_offset_ratio_max"] == 0.0
    assert quality_rows[0]["dark_clip_fraction_max"] == 0.0


def test_finalizer_builds_a_pass_candidate_from_real_observations(
    tmp_path: Path,
) -> None:
    import importlib.util
    import shutil

    path = ROOT / "deploy" / "jetson" / "g8_finalize.py"
    spec = importlib.util.spec_from_file_location("g8_finalize_integration_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    root = tmp_path / "bundle"
    result_dir = root / "outputs" / "g8"
    (root / "config").mkdir(parents=True)
    (root / "data" / "processed").mkdir(parents=True)
    (root / "artifacts").mkdir()
    shutil.copy2(ROOT / "config" / "g8_acceptance.yaml", root / "config" / "g8_acceptance.yaml")
    (root / "config" / "photo_quality.yaml").write_text("quality: observed\n", encoding="utf-8")
    (root / "data" / "processed" / "catalog.runtime.json").write_text("{}\n", encoding="utf-8")
    artifact_paths = {
        "producer": "artifacts/producer.py",
        "preprocess": "artifacts/preprocess.py",
        "acne_model": "artifacts/acne.engine",
        "dry_oily_model": "artifacts/dry.engine",
    }
    for relative in artifact_paths.values():
        (root / relative).write_text(f"observed:{relative}\n", encoding="utf-8")
    (root / "config" / "jetson_runtime.yaml").write_text(
        yaml.safe_dump({"photo": artifact_paths}, allow_unicode=True),
        encoding="utf-8",
    )
    bundle_manifest = {
        "source_commit": "a" * 40,
        "source_dirty": False,
        "file_count": 10,
        "files": {},
    }
    (root / "BUNDLE_MANIFEST.json").write_text(
        json.dumps(bundle_manifest), encoding="utf-8"
    )
    result_dir.mkdir(parents=True)
    privacy_counters = _privacy_counters()
    checks = [
        {"check_id": "bundle_integrity", "status": "pass", "reason": "ok", "facts": {"checked_files": 10}},
        {
            "check_id": "jetson_platform",
            "status": "pass",
            "reason": "ok",
            "facts": {
                "device_model": "NVIDIA Jetson Orin Nano",
                "jetpack_release": "L4T observed",
                "memory_total_mb": 7800,
            },
        },
        {"check_id": "python_version", "status": "pass", "reason": "ok", "facts": {"version": "3.10.12"}},
        {
            "check_id": "runtime_imports",
            "status": "pass",
            "reason": "ok",
            "facts": {
                "versions": {
                    "cv2": "observed-cv2",
                    "mediapipe": "observed-mediapipe",
                    "tensorrt": "observed-tensorrt",
                },
                "cuda_available": True,
            },
        },
        {"check_id": "catalog_sqlite", "status": "pass", "reason": "ok", "facts": {"product_count": 1439}},
        {"check_id": "runtime_startup", "status": "pass", "reason": "ok"},
    ]
    preflight = {
        "contract_version": "g8-preflight-1.0.0",
        "created_at": STAMP,
        "source_commit": "a" * 40,
        "status": "pass",
        "summary": {"check_count": len(checks), "passed": len(checks), "failed": 0},
        "checks": checks,
        "privacy": privacy_counters,
    }
    runs = []
    for mode, index in [("cold_service", 1), *(("warm", value) for value in range(1, 6))]:
        runs.append(
            {
                "mode": mode,
                "index": index,
                "status": "ready",
                "http_status": None,
                "fallback_used": False,
                "item_count": 3,
                "timings_ms": {
                    "pipeline_e2e": 100.0 + index,
                    "capture_and_face": 10.0,
                    "quality": 2.0,
                    "acne_device_only": 5.0,
                    "dry_oily_device_only": 7.0,
                    "g4_g5_and_overhead_residual": 20.0,
                    "g6_explanation": 30.0,
                },
                "ollama_calls": [
                    {
                        "http_status": 200,
                        "usage_available": True,
                        "total_ms": 30.0,
                        "eval_count": 20,
                        "eval_duration_ns": 1_000_000_000,
                        "tokens_per_second": 20.0,
                    }
                ],
                "resources": {
                    "sample_count": 2,
                    "global_ram_baseline_mb": 2100.0,
                    "global_ram_peak_mb": 4000.0,
                    "runtime_rss_peak_mb": 900.0,
                    "runtime_process_max_rss_mb_to_date": 1000.0,
                    "ollama_rss_peak_mb": 1400.0,
                },
            }
        )
    performance = {
        "contract_version": "g8-measurement-1.0.0",
        "created_at": STAMP,
        "source_commit": "a" * 40,
        "measurement_mode": "performance",
        "startup": {
            "ready": True,
            "pipeline_build_ms": 50.0,
            "pipeline_start_ms": 10.0,
            "resources": {
                "sample_count": 1,
                "global_ram_baseline_mb": 2000.0,
                "global_ram_peak_mb": 3500.0,
                "runtime_rss_peak_mb": 800.0,
                "ollama_rss_peak_mb": 1300.0,
            },
        },
        "runs": runs,
        "summary": {
            "status": "pass",
            "failure_reasons": [],
            "oom_events_observed": None,
        },
        "privacy": privacy_counters,
    }
    quality_runs = []
    for scene in ("normal", "blur", "dark", "bright"):
        for index in range(1, 4):
            reason = {"blur": "blur", "dark": "underexposed", "bright": "overexposed"}.get(scene)
            quality_runs.append(
                {
                    "scene_label": scene,
                    "index": index,
                    "quality": {
                        "frame_count": 5,
                        "status": "pass" if scene == "normal" else "retake",
                        "reasons": [] if reason is None else [reason],
                        "metrics": [
                            {
                                "face_area_ratio": 0.1,
                                "face_center_offset_ratio": 0.0,
                                "laplacian_variance": 100.0,
                                "mean_luminance": 100.0,
                                "dark_clip_fraction": 0.0,
                                "bright_clip_fraction": 0.0,
                            }
                            for _ in range(5)
                        ],
                    },
                }
            )
    quality = {
        "contract_version": "g8-measurement-1.0.0",
        "created_at": STAMP,
        "source_commit": "a" * 40,
        "measurement_mode": "quality",
        "startup": {"ready": True},
        "runs": quality_runs,
        "summary": {"status": "pass", "failure_reasons": []},
        "privacy": privacy_counters,
    }
    reconnect = {
        "contract_version": "g8-camera-reconnect-1.0.0",
        "created_at": STAMP,
        "source_commit": "a" * 40,
        "status": "pass",
        "failure_reasons": [],
        "initial_ready": {"observed": True},
        "disconnect": {"observed": True, "runtime_ready": False},
        "reconnect": {"observed": True, "elapsed_ms": 1000.0},
        "privacy": privacy_counters,
    }
    privacy = {
        "contract_version": "g8-privacy-check-1.0.0",
        "created_at": STAMP,
        "source_commit": "a" * 40,
        "status": "pass",
        "journal_window_start": STAMP,
        "journal_window_end": LATER,
        "counts": {
            "uuid_pattern_matches": 0,
            "survey_key_matches": 0,
            "health_answer_key_matches": 0,
            "image_payload_matches": 0,
            "persisted_sensitive_files": 0,
        },
        "matching_lines_saved": False,
    }
    restart = _restart()
    cases = [
        {**_case("normal", "ready", 200, products=PRODUCTS, steps=("toner", "serum", "moisturizer")), "reasons": []},
        {**_case("retake", "retake", 422), "reasons": ["blur"]},
        {**_case("blocked", "blocked", 422), "reasons": ["severe_current_symptoms"]},
        {
            **_case(
                "ollama_fallback",
                "ready",
                200,
                products=PRODUCTS,
                steps=("toner", "serum", "moisturizer"),
                fallback=True,
            ),
            "reasons": [],
        },
    ]
    observations = {
        "contract_version": "g8-observations-1.0.0",
        "source_commit": "a" * 40,
        "verified_at": LATER,
        "source": {"bundle_filename": "cosmetic_g8_handoff.zip", "bundle_sha256": "d" * 64},
        "environment": {
            "jetpack_version": "observed-jetpack",
            "ubuntu_version": "observed-ubuntu",
            "cuda_version": "observed-cuda",
            "ollama_version": "observed-ollama",
            "camera_driver": "observed-camera-driver",
            "camera_width": 1280,
            "camera_height": 720,
            "camera_fps": 30.0,
        },
        "functional_cases": cases,
        "performance": {
            "baseline_ram_used_mb": None,
            "ollama_rss_peak_mb": None,
            "oom_detected": False,
        },
        "commands": [f"observed-command-{index}" for index in range(1, 6)],
        "limitations": ["observed internal demo", "no approved performance SLA"],
    }
    for filename, value in {
        "preflight.json": preflight,
        "measurements.json": performance,
        "quality_trials.json": quality,
        "camera_reconnect.json": reconnect,
        "privacy_check.json": privacy,
        "g8_restart.json": restart,
        "g8_observations.json": observations,
    }.items():
        (result_dir / filename).write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    summary = module.finalize(root, result_dir, result_dir / "g8_observations.json")
    audit = audit_g8_results(root, result_dir, root / "config" / "g8_acceptance.yaml")

    assert summary == {
        "stage_status": "DONE",
        "acceptance": "PASS",
        "latency_rows": 23,
        "quality_rows": 12,
        "functional_cases": 4,
        "observation_complete": True,
    }
    assert audit["acceptance"] == "PASS"
    finalized_performance = load_g8_result(
        result_dir / "g8_result.json"
    ).performance
    assert finalized_performance.baseline_ram_used_mb == 2000.0
    assert finalized_performance.ollama_rss_peak_mb == 1400.0
    assert finalized_performance.oom_detected is False


def test_missing_measurement_is_not_silently_changed_to_zero(tmp_path: Path) -> None:
    rows = _latency_rows()
    cold = next(row for row in rows if row["scenario"] == "normal_e2e" and row["cold_or_warm"] == "cold")
    cold["e2e_ms"] = ""
    result_dir = tmp_path / "g8"
    _write_result_set(result_dir, latency=rows)

    audit = audit_g8_results(ROOT, result_dir)

    assert audit["acceptance"] == "FAIL"
    assert "e2e_measurement_missing" in audit["errors"]


def test_zero_duration_must_be_left_blank_until_it_is_measured(tmp_path: Path) -> None:
    rows = _latency_rows()
    cold = next(
        row
        for row in rows
        if row["scenario"] == "normal_e2e" and row["cold_or_warm"] == "cold"
    )
    cold["e2e_ms"] = 0
    result_dir = tmp_path / "g8"
    _write_result_set(result_dir, latency=rows)

    with pytest.raises(ValueError, match="must be positive when recorded"):
        audit_g8_results(ROOT, result_dir)


def test_privacy_match_prevents_done_pass(tmp_path: Path) -> None:
    result = _valid_result()
    result["privacy"]["uuid_pattern_matches"] = 1  # type: ignore[index]
    result["observed_summary"]["privacy_violations"] = 1  # type: ignore[index]
    result_dir = tmp_path / "g8"
    _write_result_set(result_dir, result=result)

    audit = audit_g8_results(ROOT, result_dir)

    assert audit["acceptance"] == "FAIL"
    assert "privacy_violation:uuid_pattern_matches" in audit["errors"]


def test_ollama_fallback_must_preserve_the_recommendation(tmp_path: Path) -> None:
    result = _valid_result()
    fallback = next(case for case in result["functional_cases"] if case["case_id"] == "ollama_fallback")  # type: ignore[union-attr]
    fallback["product_ids"] = ["A000000000001", *PRODUCTS[1:]]
    result_dir = tmp_path / "g8"
    _write_result_set(result_dir, result=result)

    audit = audit_g8_results(ROOT, result_dir)

    assert "ollama_fallback_changed_products" in audit["errors"]


def test_quality_requires_repeated_expected_outcomes(tmp_path: Path) -> None:
    result = _valid_result()
    result["quality"]["blur_expected_retakes"] = 0  # type: ignore[index]
    rows = _quality_rows()
    for row in rows:
        if row["condition"] == "blur":
            row.update(observed_status="pass", reasons="", passed="false")
    result_dir = tmp_path / "g8"
    _write_result_set(result_dir, result=result, quality=rows)

    audit = audit_g8_results(ROOT, result_dir)

    assert "quality_outcomes_missing:blur" in audit["errors"]


def test_reboot_requires_a_changed_boot_id_and_ready_service(tmp_path: Path) -> None:
    restart = _restart()
    restart["boot_id_after_sha256"] = restart["boot_id_before_sha256"]
    restart["boot_id_changed"] = False
    result_dir = tmp_path / "g8"
    _write_result_set(result_dir, restart=restart)

    audit = audit_g8_results(ROOT, result_dir)

    assert "reboot_not_proven" in audit["errors"]


def test_result_contract_rejects_unknown_fields() -> None:
    result = _valid_result()
    result["invented_metric"] = 0
    path = TEMPLATES / "_not_written.json"

    with pytest.raises(ValidationError):
        # JSON-mode matches the actual loader without creating a repository file.
        from cosmetic.runtime.g8_acceptance import G8Result

        G8Result.model_validate_json(json.dumps(result))
    assert not path.exists()


def test_fixture_copy_does_not_mutate_the_template() -> None:
    first = _valid_result()
    second = deepcopy(first)
    second["stage_status"] = "BLOCKED"
    assert first["stage_status"] == "DONE"
