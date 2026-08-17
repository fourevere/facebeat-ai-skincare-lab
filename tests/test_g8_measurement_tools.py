"""Windows-safe tests for G8 handoff measurement tools."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from cosmetic.runtime.g8_acceptance import (
    LATENCY_COLUMNS as ACCEPTANCE_LATENCY_COLUMNS,
    QUALITY_COLUMNS as ACCEPTANCE_QUALITY_COLUMNS,
    RestartResult,
)


ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    path = ROOT / "deploy" / "jetson" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


preflight = _load("g8_preflight")
measure = _load("g8_measure")
reconnect = _load("g8_camera_reconnect")
reboot = _load("g8_reboot_check")


def _manifest(root: Path, commit: str = "a" * 40) -> None:
    (root / "BUNDLE_MANIFEST.json").write_text(
        json.dumps(
            {
                "source_commit": commit,
                "source_dirty": False,
                "file_count": 0,
                "files": {},
            }
        ),
        encoding="utf-8",
    )


def test_bundle_source_comes_from_manifest_without_git(tmp_path: Path) -> None:
    _manifest(tmp_path, "b" * 40)
    commit, manifest = preflight.read_bundle_source(tmp_path)
    assert commit == "b" * 40
    assert manifest["files"] == {}
    assert preflight.verify_declared_bundle(tmp_path, manifest) == {
        "declared_files": 0,
        "checked_files": 0,
        "mismatches": 0,
    }


def test_bundle_verification_counts_changed_bytes(tmp_path: Path) -> None:
    payload = tmp_path / "value.txt"
    payload.write_text("approved", encoding="utf-8")
    digest = preflight.hashlib.sha256(payload.read_bytes()).hexdigest()
    manifest = {
        "source_commit": "a" * 40,
        "source_dirty": False,
        "file_count": 1,
        "files": {"value.txt": {"size_bytes": 8, "sha256": digest}},
    }
    assert preflight.verify_declared_bundle(tmp_path, manifest)["mismatches"] == 0
    payload.write_text("changed!", encoding="utf-8")
    assert preflight.verify_declared_bundle(tmp_path, manifest)["mismatches"] == 1


def test_tegrastats_parser_returns_numbers_only() -> None:
    line = (
        "RAM 1545/31919MB (lfb 10x4MB) SWAP 20/15959MB (cached 0MB) "
        "GR3D_FREQ 42% GPU@41.5C CPU@39C secret-host"
    )
    parsed = measure.parse_tegrastats_line(line)
    assert parsed == {
        "ram_used_mb": 1545,
        "ram_total_mb": 31919,
        "swap_used_mb": 20,
        "gr3d_percent": 42,
        "max_temperature_c": 41.5,
    }
    assert "secret-host" not in json.dumps(parsed)


def test_ollama_usage_hook_calculates_tokens_per_second_without_content() -> None:
    request = httpx.Request("POST", "http://127.0.0.1:11434/api/chat")
    response = httpx.Response(
        200,
        request=request,
        json={
            "done": True,
            "message": {"content": "must-not-be-stored"},
            "total_duration": 2_500_000_000,
            "load_duration": 500_000_000,
            "prompt_eval_count": 12,
            "prompt_eval_duration": 200_000_000,
            "eval_count": 20,
            "eval_duration": 1_000_000_000,
            "analysis_id": "must-not-be-stored",
        },
    )
    recorder = measure.OllamaUsageRecorder()
    recorder(response)
    assert recorder.calls == [
        {
            "http_status": 200,
            "usage_available": True,
            "total_ms": 2500.0,
            "load_ms": 500.0,
            "prompt_eval_count": 12,
            "prompt_eval_ms": 200.0,
            "eval_count": 20,
            "eval_duration_ns": 1_000_000_000,
            "eval_ms": 1000.0,
            "tokens_per_second": 20.0,
        }
    ]
    serialized = json.dumps(recorder.calls)
    assert "must-not-be-stored" not in serialized
    assert "analysis_id" not in serialized


def test_timed_backend_keeps_only_timings() -> None:
    class Backend:
        def infer(self, _capture: object, _analysis_id: object) -> dict[str, Any]:
            return {
                "analysis_id": "private",
                "photo": {
                    "acne": {"infer_ms": 4.5, "probs": [0.1, 0.9]},
                    "dry_oily": {"infer_ms": 8.25, "label": "oily"},
                },
            }

    ticks = iter([1_000_000_000, 1_012_000_000])
    timed = measure.TimedBackend(Backend(), clock=lambda: next(ticks))
    raw = timed.infer(object(), object())
    assert raw["analysis_id"] == "private"
    assert timed.last == {
        "photo_infer_wall_ms": 12.0,
        "acne_device_only_ms": 4.5,
        "dry_oily_device_only_ms": 8.25,
    }
    assert "private" not in json.dumps(timed.last)


def test_performance_summary_requires_ready_usage_grounding_and_resources() -> None:
    runs = []
    for index, mode in enumerate(("cold_service", "warm", "warm"), start=1):
        runs.append(
            {
                "mode": mode,
                "status": "ready",
                "fallback_used": False,
                "timings_ms": {"pipeline_e2e": float(index * 10)},
                "ollama_calls": [{"usage_available": True}],
                "resources": {"sample_count": 2},
            }
        )
    summary = measure._performance_summary(runs, True)
    assert summary["status"] == "pass"
    assert summary["warm_e2e_median_ms"] == 20.0
    assert summary["warm_e2e_p95_ms"] == 30.0

    runs[0]["fallback_used"] = True
    runs[1]["fallback_used"] = True
    runs[2]["fallback_used"] = True
    assert "grounded_plan_missing" in measure._performance_summary(runs, True)["failure_reasons"]


def test_quality_summary_uses_three_of_three_normal_and_two_of_three_failures() -> None:
    runs: list[dict[str, Any]] = []
    for scene in measure.QUALITY_SCENES:
        expected = measure.SCENE_EXPECTATION[scene]
        for index in range(3):
            quality = (
                {"status": "pass", "reasons": []}
                if scene == "normal"
                else {
                    "status": "retake",
                    "reasons": [expected] if index < 2 else ["unaligned"],
                }
            )
            runs.append({"scene_label": scene, "quality": quality})
    summary = measure._quality_summary(runs, 3)
    assert summary["status"] == "pass"
    assert summary["total_trials"] == 12
    assert summary["occlusion"] == "not_measured_known_limitation"


def test_latency_projection_matches_acceptance_header_and_keeps_missing_blank() -> None:
    assert measure.LATENCY_COLUMNS == ACCEPTANCE_LATENCY_COLUMNS
    result = {
        "created_at": "2026-08-13T00:00:00Z",
        "measurement_mode": "performance",
        "startup": {
            "ready": True,
            "pipeline_build_ms": 1250.0,
            "resources": {"global_ram_peak_mb": 3100},
        },
        "runs": [
            {
                "mode": "cold_service",
                "index": 1,
                "status": "ready",
                "http_status": 200,
                "item_count": 3,
                "fallback_used": False,
                "timings_ms": {
                    "pipeline_e2e": 2200.0,
                    "capture_and_face": 500.0,
                    "quality": 20.0,
                    "acne_device_only": 5.0,
                    "dry_oily_device_only": 9.0,
                    "g4_g5_and_overhead_residual": 30.0,
                },
                "ollama_calls": [
                    {
                        "usage_available": True,
                        "total_ms": 800.0,
                        "eval_count": 20,
                        "eval_duration_ns": 1_000_000_000,
                        "tokens_per_second": 20.0,
                    }
                ],
                "resources": {
                    "global_ram_peak_mb": 4000,
                    "runtime_process_max_rss_mb_to_date": 600.0,
                },
            }
        ],
    }
    rows = measure.latency_rows(result)
    assert all(tuple(row) == measure.LATENCY_COLUMNS for row in rows)
    e2e = next(row for row in rows if row["scenario"] == "normal_e2e")
    assert e2e["capture_quality_ms"] == 520.0
    assert e2e["http_status"] == 200
    assert e2e["ollama_rss_mb"] == ""
    assert not any(value == 0 for row in rows for value in row.values())


def test_quality_projection_writes_twelve_numeric_aggregates() -> None:
    assert measure.QUALITY_COLUMNS == ACCEPTANCE_QUALITY_COLUMNS
    metrics = [
        {
            "face_area_ratio": 0.1 + index / 100,
            "face_center_offset_ratio": 0.01 * index,
            "laplacian_variance": 100.0 + index,
            "mean_luminance": 80.0 + index,
            "dark_clip_fraction": 0.01 * index,
            "bright_clip_fraction": 0.02 * index,
        }
        for index in range(5)
    ]
    runs = []
    for condition in measure.QUALITY_SCENES:
        for index in range(1, 4):
            expected = measure.SCENE_EXPECTATION[condition]
            runs.append(
                {
                    "scene_label": condition,
                    "index": index,
                    "quality": {
                        "status": "pass" if condition == "normal" else "retake",
                        "reasons": [] if condition == "normal" else [expected],
                        "metrics": metrics,
                    },
                }
            )
    rows = measure.quality_rows(
        {
            "created_at": "2026-08-13T00:00:00Z",
            "measurement_mode": "quality",
            "runs": runs,
        }
    )
    assert len(rows) == 12
    assert all(tuple(row) == measure.QUALITY_COLUMNS for row in rows)
    assert all(row["frame_count"] == 5 and row["passed"] == "true" for row in rows)
    assert rows[0]["face_area_ratio_min"] == 0.1
    assert rows[0]["face_center_offset_ratio_max"] == 0.04


def test_loopback_url_rejects_remote_or_credentialed_hosts() -> None:
    assert reconnect._health_url("http://127.0.0.1:5000") == "http://127.0.0.1:5000/api/health"
    assert reboot._health_url("http://localhost:5000/") == "http://localhost:5000/api/health"
    for value in ("http://192.168.0.2:5000", "https://127.0.0.1:5000", "http://user@localhost:5000"):
        with pytest.raises(ValueError, match="base_url_must_be_loopback_http"):
            reconnect._health_url(value)


def test_reconnect_waiter_observes_ready_down_ready_without_hardware(tmp_path: Path) -> None:
    _manifest(tmp_path)
    values = iter(
        [
            {"http_status": 200, "runtime_ready": True, "camera_opened": True, "camera_fresh": True, "camera_error": None},
            {"http_status": 503, "runtime_ready": False, "camera_opened": False, "camera_fresh": False, "camera_error": "camera_read_failed"},
            {"http_status": 200, "runtime_ready": True, "camera_opened": True, "camera_fresh": True, "camera_error": None},
        ]
    )

    result = reconnect.run_reconnect_check(
        tmp_path,
        interactive=False,
        health_reader=lambda _url: next(values),
        initial_timeout_seconds=1,
        disconnect_timeout_seconds=1,
        reconnect_timeout_seconds=1,
    )
    assert result["status"] == "pass"
    assert result["disconnect"]["camera_error"] == "camera_read_failed"
    assert all(value == 0 for value in result["privacy"].values())


def test_reboot_prepare_and_verify_require_changed_boot_and_health(tmp_path: Path) -> None:
    assert reboot.SERVICE_NAME == "cosmetic-g8.service"
    _manifest(tmp_path)
    first = "11111111-1111-1111-1111-111111111111"
    second = "22222222-2222-2222-2222-222222222222"
    prepared = reboot.prepare_reboot(
        tmp_path,
        boot_id_reader=lambda: first,
        state_reader=lambda: {
            "enabled": True,
            "active": True,
            "linger_enabled": False,
        },
    )
    assert prepared["contract_version"] == reboot.CONTRACT_VERSION
    assert prepared["boot_id_changed"] is None
    assert prepared["systemd_enabled"] is True
    assert prepared["boot_id_before_sha256"] == reboot._boot_id_sha256(first)
    assert first not in json.dumps(prepared)
    verified = reboot.verify_reboot(
        tmp_path,
        prepared,
        boot_id_reader=lambda: second,
        state_reader=lambda: {
            "enabled": True,
            "active": True,
            "linger_enabled": False,
        },
        ready_waiter=lambda _url, **_kwargs: {"ready": True, "elapsed_ms": 123.0, "poll_count": 2},
    )
    assert reboot._restart_passed(verified) is True
    assert verified["boot_id_changed"] is True
    assert verified["boot_id_after_sha256"] == reboot._boot_id_sha256(second)
    RestartResult.model_validate(verified)

    failed = reboot.verify_reboot(
        tmp_path,
        prepared,
        boot_id_reader=lambda: first,
        state_reader=lambda: {
            "enabled": True,
            "active": False,
            "linger_enabled": False,
        },
        ready_waiter=lambda _url, **_kwargs: {"ready": False, "elapsed_ms": 60000.0, "poll_count": 10},
    )
    assert reboot._restart_passed(failed) is False
    assert failed["boot_id_changed"] is False
    assert failed["service_active_after_reboot"] is False
    assert failed["health_ready_after_reboot"] is False


def test_output_boundaries_reject_paths_outside_g8(tmp_path: Path) -> None:
    allowed = tmp_path / "outputs" / "g8" / "result.json"
    assert measure._safe_output(tmp_path, allowed) == allowed.resolve()
    with pytest.raises(ValueError, match="output_must_stay_inside_outputs_g8"):
        preflight._safe_output(tmp_path, tmp_path / "outside.json")


@pytest.mark.parametrize(
    "builder",
    [
        lambda: {
            "contract_version": preflight.CONTRACT_VERSION,
            "source_commit": "a" * 40,
            "checks": [],
            "privacy": {"stored_frames": 0, "stored_survey_responses": 0, "stored_analysis_ids": 0, "stored_raw_payloads": 0},
        },
        lambda: {
            "contract_version": measure.CONTRACT_VERSION,
            "source_commit": "a" * 40,
            "runs": [],
            "privacy": {"stored_frames": 0, "stored_survey_responses": 0, "stored_analysis_ids": 0, "stored_raw_payloads": 0},
        },
    ],
)
def test_sanitized_report_shapes_do_not_contain_forbidden_keys(builder: Any) -> None:
    def keys(value: object) -> set[str]:
        if isinstance(value, dict):
            return set(value) | {key for item in value.values() for key in keys(item)}
        if isinstance(value, list):
            return {key for item in value for key in keys(item)}
        return set()

    assert not keys(builder()).intersection(
        {"analysis_id", "survey", "raw_payload", "frame_bgr", "crop_bgr", "payload"}
    )
