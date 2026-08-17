#!/usr/bin/env python3
"""Measure the real G8 pipeline without persisting request-local data.

The script runs only on the Jetson handoff copy.  It keeps the fixed benign
survey and captured arrays in memory, and writes timing/resource numbers plus
stable status/reason codes.  Product details, frames, surveys, analysis UUIDs
and raw model/Ollama payloads are deliberately absent from the report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


CONTRACT_VERSION = "g8-measurement-1.0.0"
FIXTURE_ID = "normal_all_under_30000_v1"
OLLAMA_MODEL = "gemma3:4b"
LATENCY_COLUMNS = (
    "contract_version", "recorded_at", "run_id", "scenario", "cold_or_warm",
    "iteration", "status", "http_status", "e2e_ms", "model_load_and_warm_ms",
    "capture_quality_ms", "acne_ms", "dry_oily_ms", "recommendation_ms",
    "gemma_total_ms", "gemma_eval_count", "gemma_eval_duration_ns",
    "gemma_tokens_per_second", "fallback_used", "item_count",
    "system_ram_used_mb", "runtime_rss_mb", "ollama_rss_mb",
)
QUALITY_COLUMNS = (
    "contract_version", "recorded_at", "sample_id", "condition", "repeat_index",
    "frame_count", "expected_status", "observed_status", "reasons",
    "face_area_ratio_min", "face_center_offset_ratio_max", "laplacian_variance_min",
    "mean_luminance_min", "mean_luminance_max", "dark_clip_fraction_max",
    "bright_clip_fraction_max", "passed",
)
QUALITY_SCENES = ("normal", "blur", "underexposed", "overexposed")
SCENE_EXPECTATION = {
    "normal": "pass",
    "blur": "blur",
    "underexposed": "underexposed",
    "overexposed": "overexposed",
}
SAFE_REASONS = {
    "blur",
    "underexposed",
    "overexposed",
    "face_too_small",
    "face_not_centered",
    "occluded",
    "unaligned",
    "insufficient_frames",
    "severe_current_symptoms",
    "safety_answer_required",
    "photo_capture_quality_below_threshold",
    "busy",
}
RAM_PATTERN = re.compile(r"\bRAM\s+(\d+)/(\d+)MB\b")
SWAP_PATTERN = re.compile(r"\bSWAP\s+(\d+)/(\d+)MB\b")
GR3D_PATTERN = re.compile(r"\bGR3D_FREQ\s+(\d+)%")
TEMP_PATTERN = re.compile(r"(?:GPU|CPU|SOC|thermal)@([0-9]+(?:\.[0-9]+)?)C")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _read_source_commit(project_root: Path) -> str:
    manifest = json.loads(
        (project_root.resolve() / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8")
    )
    value = manifest.get("source_commit") if isinstance(manifest, Mapping) else None
    if not isinstance(value, str) or len(value) != 40:
        raise ValueError("bundle_source_commit_invalid")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError("bundle_source_commit_invalid") from exc
    return value.lower()


def _milliseconds(start_ns: int, end_ns: int) -> float:
    return round(max(0, end_ns - start_ns) / 1_000_000.0, 3)


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return round(result, 6) if math.isfinite(result) and result >= 0 else None


def _integer(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _safe_reasons(values: object) -> list[str]:
    if not isinstance(values, (list, tuple)):
        return []
    result = [str(value) for value in values if isinstance(value, str) and value in SAFE_REASONS]
    if len(result) != len(values):
        result.append("unclassified_failure")
    return list(dict.fromkeys(result))


def parse_tegrastats_line(line: str) -> dict[str, float | int | None] | None:
    """Parse only numerical system facts from one tegrastats line."""

    ram = RAM_PATTERN.search(line)
    if ram is None:
        return None
    swap = SWAP_PATTERN.search(line)
    gr3d = GR3D_PATTERN.search(line)
    temperatures = [float(value) for value in TEMP_PATTERN.findall(line)]
    return {
        "ram_used_mb": int(ram.group(1)),
        "ram_total_mb": int(ram.group(2)),
        "swap_used_mb": int(swap.group(1)) if swap else None,
        "gr3d_percent": int(gr3d.group(1)) if gr3d else None,
        "max_temperature_c": max(temperatures) if temperatures else None,
    }


def _pid_rss_mb(pid: int) -> float | None:
    path = Path("/proc") / str(pid) / "status"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        fields = line.split()
        if len(fields) >= 2 and fields[0] == "VmRSS:" and fields[1].isdigit():
            return round(int(fields[1]) / 1024.0, 3)
    return None


def _ollama_rss_mb(proc_root: Path = Path("/proc")) -> float | None:
    """Sum Ollama process RSS as a clearly labelled shared-memory approximation."""

    values: list[float] = []
    try:
        entries = tuple(proc_root.iterdir())
    except OSError:
        return None
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            name = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not name.startswith("ollama"):
            continue
        value = _pid_rss_mb(int(entry.name))
        if value is not None:
            values.append(value)
    return round(sum(values), 3) if values else None


class TegrastatsRecorder:
    """Own one tegrastats child and retain parsed numbers, never raw lines."""

    def __init__(self, interval_ms: int = 100) -> None:
        self.interval_ms = interval_ms
        self.samples: list[tuple[int, dict[str, float | int | None]]] = []
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self.available = False

    def start(self) -> None:
        executable = shutil.which("tegrastats")
        if executable is None:
            return
        try:
            self._process = subprocess.Popen(
                [executable, "--interval", str(self.interval_ms)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except (OSError, ValueError):
            self._process = None
            return
        self.available = True
        self._thread = threading.Thread(target=self._read_loop, name="g8-tegrastats", daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            parsed = parse_tegrastats_line(line)
            if parsed is not None:
                parsed["runtime_rss_mb"] = _pid_rss_mb(os.getpid())
                parsed["ollama_rss_mb"] = _ollama_rss_mb()
                with self._lock:
                    self.samples.append((time.perf_counter_ns(), parsed))

    def stop(self) -> None:
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2.0)
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)

    def summary(self, start_ns: int, end_ns: int) -> dict[str, float | int | None]:
        with self._lock:
            selected = [facts for stamp, facts in self.samples if start_ns <= stamp <= end_ns]
        if not selected:
            return {
                "sample_count": 0,
                "global_ram_peak_mb": None,
                "global_ram_baseline_mb": None,
                "global_ram_total_mb": None,
                "swap_peak_mb": None,
                "gr3d_peak_percent": None,
                "max_temperature_c": None,
                "runtime_rss_peak_mb": None,
                "ollama_rss_peak_mb": None,
            }

        def maximum(key: str) -> float | int | None:
            values = [facts[key] for facts in selected if facts.get(key) is not None]
            return max(values) if values else None

        return {
            "sample_count": len(selected),
            "global_ram_peak_mb": maximum("ram_used_mb"),
            "global_ram_baseline_mb": selected[0].get("ram_used_mb"),
            "global_ram_total_mb": maximum("ram_total_mb"),
            "swap_peak_mb": maximum("swap_used_mb"),
            "gr3d_peak_percent": maximum("gr3d_percent"),
            "max_temperature_c": maximum("max_temperature_c"),
            "runtime_rss_peak_mb": maximum("runtime_rss_mb"),
            "ollama_rss_peak_mb": maximum("ollama_rss_mb"),
        }


def _self_max_rss_mb() -> float | None:
    try:
        import resource

        value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (ImportError, OSError, ValueError):
        return None
    # Linux/Jetson reports KiB.  The script is not used for macOS acceptance.
    return round(value / 1024.0, 3)


class TimedBackend:
    def __init__(self, inner: Any, clock: Callable[[], int] = time.perf_counter_ns) -> None:
        self.inner = inner
        self.clock = clock
        self.last: dict[str, float | None] = {}

    def reset(self) -> None:
        self.last = {}

    def start(self) -> None:
        self.inner.start()

    def close(self) -> None:
        self.inner.close()

    def health(self) -> Mapping[str, object]:
        return self.inner.health()

    def preview_stream(self) -> Any:
        return self.inner.preview_stream()

    def capture(self) -> Any:
        started = self.clock()
        try:
            return self.inner.capture()
        finally:
            self.last["capture_face_ms"] = _milliseconds(started, self.clock())

    def infer(self, capture: Any, analysis_id: Any) -> Mapping[str, object]:
        started = self.clock()
        try:
            value = self.inner.infer(capture, analysis_id)
        finally:
            self.last["photo_infer_wall_ms"] = _milliseconds(started, self.clock())
        photo = value.get("photo") if isinstance(value, Mapping) else None
        acne = photo.get("acne") if isinstance(photo, Mapping) else None
        dry_oily = photo.get("dry_oily") if isinstance(photo, Mapping) else None
        self.last["acne_device_only_ms"] = _number(acne.get("infer_ms")) if isinstance(acne, Mapping) else None
        self.last["dry_oily_device_only_ms"] = _number(dry_oily.get("infer_ms")) if isinstance(dry_oily, Mapping) else None
        return value


class TimedPhotoWrapper:
    """Delegate trusted wrapping while retaining only per-frame quality numbers."""

    def __init__(self, inner: Any, clock: Callable[[], int] = time.perf_counter_ns) -> None:
        self.inner = inner
        self.clock = clock
        self.last_quality: dict[str, Any] = {}
        self.last_wrap_ms: float | None = None

    def reset(self) -> None:
        self.last_quality = {}
        self.last_wrap_ms = None

    def evaluate_quality(self, frames: Sequence[Any], crops: Sequence[Any], metadata: Sequence[Any]) -> Any:
        from cosmetic.runtime.quality import measure_frame_quality

        started = self.clock()
        metrics: list[dict[str, float]] = []
        policy = getattr(self.inner, "_quality_policy")
        try:
            for frame, crop, meta in zip(frames, crops, metadata):
                measured = measure_frame_quality(frame, crop, meta, policy=policy)
                metrics.append(
                    {
                        key: round(float(value), 6)
                        for key, value in measured.model_dump(mode="python").items()
                    }
                )
            result = self.inner.evaluate_quality(frames, crops, metadata)
            reasons = _safe_reasons(getattr(result, "reasons", ()))
            self.last_quality = {
                "frame_count": len(metrics),
                "status": str(getattr(result, "status", "retake")) if getattr(result, "status", None) in {"pass", "retake"} else "retake",
                "reasons": reasons,
                "metrics": metrics,
            }
            return result
        finally:
            self.last_quality["quality_ms"] = _milliseconds(started, self.clock())

    def wrap(self, raw_payload: Any, frames: Sequence[Any], crops: Sequence[Any], metadata: Sequence[Any]) -> Any:
        started = self.clock()
        try:
            return self.inner.wrap(raw_payload, frames, crops, metadata)
        finally:
            self.last_wrap_ms = _milliseconds(started, self.clock())


class OllamaUsageRecorder:
    """httpx response hook that discards content and keeps official usage numbers."""

    FIELDS = (
        "total_duration",
        "load_duration",
        "prompt_eval_count",
        "prompt_eval_duration",
        "eval_count",
        "eval_duration",
    )

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, response: Any) -> None:
        status_code = int(getattr(response, "status_code", 0) or 0)
        try:
            response.read()
            payload = response.json()
        except Exception:
            payload = None
        values = {
            key: _integer(payload.get(key)) if isinstance(payload, Mapping) else None
            for key in self.FIELDS
        }
        eval_count = values["eval_count"]
        eval_duration = values["eval_duration"]
        tokens_per_second = (
            round(eval_count * 1_000_000_000.0 / eval_duration, 3)
            if isinstance(eval_count, int) and isinstance(eval_duration, int) and eval_duration > 0
            else None
        )
        self.calls.append(
            {
                "http_status": status_code,
                "usage_available": all(value is not None for value in values.values()),
                "total_ms": round(values["total_duration"] / 1_000_000.0, 3) if values["total_duration"] is not None else None,
                "load_ms": round(values["load_duration"] / 1_000_000.0, 3) if values["load_duration"] is not None else None,
                "prompt_eval_count": values["prompt_eval_count"],
                "prompt_eval_ms": round(values["prompt_eval_duration"] / 1_000_000.0, 3) if values["prompt_eval_duration"] is not None else None,
                "eval_count": eval_count,
                "eval_duration_ns": eval_duration,
                "eval_ms": round(eval_duration / 1_000_000.0, 3) if eval_duration is not None else None,
                "tokens_per_second": tokens_per_second,
            }
        )


class ExplainTimer:
    def __init__(self, client: Any, clock: Callable[[], int] = time.perf_counter_ns) -> None:
        self.client = client
        self.clock = clock
        self.last_ms: float | None = None

    def __call__(self, recommendation: Any) -> Any:
        from cosmetic.rag.service import explain_recommendation

        started = self.clock()
        try:
            return explain_recommendation(recommendation, client=self.client)
        finally:
            self.last_ms = _milliseconds(started, self.clock())


def _survey_fixture() -> dict[str, object]:
    """Return the fixed benign fixture; callers must never serialize it."""

    return {
        "schema_version": "survey-response-2.0",
        "current_symptoms": "none",
        "reaction_history": "sometimes",
        "avoid_groups": ["fragrance"],
        "safety_status": ["none"],
        "routine_step": "all",
        "budget": "under_30000",
        "post_cleanse_feel": "comfortable",
        "later_oiliness": "whole_face",
    }


def _attach_recorders(pipeline: Any) -> tuple[TimedBackend, TimedPhotoWrapper, ExplainTimer, OllamaUsageRecorder]:
    backend = TimedBackend(pipeline.backend)
    wrapper = TimedPhotoWrapper(pipeline.wrapper)
    pipeline.backend = backend
    pipeline.wrapper = wrapper
    client = getattr(pipeline, "_explanation_client", None)
    if client is None:
        raise RuntimeError("ollama_client_missing")
    usage = OllamaUsageRecorder()
    event_hooks = getattr(client.client, "event_hooks", None)
    if not isinstance(event_hooks, dict) or not isinstance(event_hooks.get("response"), list):
        raise RuntimeError("ollama_response_hook_unavailable")
    event_hooks["response"].append(usage)
    explain = ExplainTimer(client)
    pipeline._explain = explain
    return backend, wrapper, explain, usage


def _wait_ready(pipeline: Any, timeout_seconds: float) -> tuple[bool, float]:
    started = time.perf_counter_ns()
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        health = pipeline.health()
        if isinstance(health, Mapping) and health.get("ready") is True:
            return True, _milliseconds(started, time.perf_counter_ns())
        time.sleep(0.1)
    return False, _milliseconds(started, time.perf_counter_ns())


def _field(result: Any, name: str, default: Any) -> Any:
    return result.get(name, default) if isinstance(result, Mapping) else getattr(result, name, default)


def _result_status(result: Any) -> str:
    value = _field(result, "status", None)
    return value if value in {"ready", "retake", "blocked", "no_candidates", "error", "busy"} else "error"


def _run_once(
    pipeline: Any,
    backend: TimedBackend,
    wrapper: TimedPhotoWrapper,
    explain: ExplainTimer,
    usage: OllamaUsageRecorder,
    resources: TegrastatsRecorder,
    *,
    mode: str,
    index: int,
    scene_label: str,
    analyze_call: Callable[[], tuple[Any, int]] | None = None,
) -> dict[str, Any]:
    backend.reset()
    wrapper.reset()
    explain.last_ms = None
    usage_start = len(usage.calls)
    started = time.perf_counter_ns()
    failure: dict[str, str] | None = None
    try:
        if analyze_call is None:
            # The UUID joins in-memory photo and survey objects only and is discarded.
            result = pipeline.analyze(_survey_fixture(), uuid4())
            http_status: int | None = None
        else:
            result, http_status = analyze_call()
        status = _result_status(result)
        reasons = _safe_reasons(_field(result, "reasons", ()))
        item_count = len(_field(result, "items", ()))
        fallback_used = bool(_field(result, "fallback_used", False))
    except Exception:
        status = "error"
        reasons = ["analysis_failed"]
        item_count = 0
        fallback_used = False
        http_status = None
        failure = {"phase": "analysis_request", "code": "analysis_request_failed"}
    ended = time.perf_counter_ns()

    capture_ms = backend.last.get("capture_face_ms")
    quality_ms = _number(wrapper.last_quality.get("quality_ms"))
    infer_ms = backend.last.get("photo_infer_wall_ms")
    wrap_ms = wrapper.last_wrap_ms
    explain_ms = explain.last_ms
    known = sum(
        value
        for value in (capture_ms, quality_ms, infer_ms, wrap_ms, explain_ms)
        if isinstance(value, (int, float))
    )
    e2e_ms = _milliseconds(started, ended)
    residual = round(max(0.0, e2e_ms - known), 3)
    quality = dict(wrapper.last_quality)
    quality.setdefault("frame_count", 0)
    quality.setdefault("status", "not_measured")
    quality.setdefault("reasons", reasons)
    quality.setdefault("metrics", [])
    quality.pop("quality_ms", None)
    return {
        "mode": mode,
        "index": index,
        "scene_label": scene_label,
        "status": status,
        "http_status": http_status,
        "reasons": reasons,
        "item_count": item_count,
        "fallback_used": fallback_used,
        "failure": failure,
        "timings_ms": {
            "pipeline_e2e": e2e_ms,
            "capture_and_face": capture_ms,
            "quality": quality_ms,
            "photo_infer_wall": infer_ms,
            "acne_device_only": backend.last.get("acne_device_only_ms"),
            "dry_oily_device_only": backend.last.get("dry_oily_device_only_ms"),
            "photo_wrap": wrap_ms,
            "g4_g5_and_overhead_residual": residual,
            "g6_explanation": explain_ms,
        },
        "ollama_calls": usage.calls[usage_start:],
        "quality": quality,
        "resources": {
            **resources.summary(started, ended),
            "runtime_process_max_rss_mb_to_date": _self_max_rss_mb(),
            "process_rss_note": "ollama_rss_sum_can_double_count_shared_memory",
        },
    }


def _nearest_rank_percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return round(ordered[rank - 1], 3)


def _performance_summary(runs: Sequence[Mapping[str, Any]], resource_available: bool) -> dict[str, Any]:
    warm_values = [
        float(run["timings_ms"]["pipeline_e2e"])
        for run in runs
        if run.get("mode") == "warm" and isinstance(run.get("timings_ms"), Mapping)
    ]
    ready_count = sum(run.get("status") == "ready" for run in runs)
    usage_count = sum(
        call.get("usage_available") is True
        for run in runs
        for call in run.get("ollama_calls", [])
        if isinstance(call, Mapping)
    )
    grounded_count = sum(
        run.get("status") == "ready" and run.get("fallback_used") is False for run in runs
    )
    failure_reasons: list[str] = []
    if ready_count != len(runs):
        failure_reasons.append("e2e_not_all_ready")
    if usage_count < 1:
        failure_reasons.append("ollama_usage_missing")
    if grounded_count < 1:
        failure_reasons.append("grounded_plan_missing")
    if not resource_available or any(run.get("resources", {}).get("sample_count", 0) == 0 for run in runs):
        failure_reasons.append("tegrastats_samples_missing")
    return {
        "status": "pass" if not failure_reasons else "fail",
        "failure_reasons": failure_reasons,
        "run_count": len(runs),
        "ready_count": ready_count,
        "cold_count": sum(run.get("mode") == "cold_service" for run in runs),
        "warm_count": sum(run.get("mode") == "warm" for run in runs),
        "ollama_usage_call_count": usage_count,
        "grounded_plan_count": grounded_count,
        "warm_e2e_median_ms": _nearest_rank_percentile(warm_values, 0.5),
        "warm_e2e_p95_ms": _nearest_rank_percentile(warm_values, 0.95),
        "warm_e2e_max_ms": round(max(warm_values), 3) if warm_values else None,
        "oom_events_observed": None,
        "oom_observation_status": "not_measured_requires_sanitized_system_log_review",
    }


def _quality_summary(runs: Sequence[Mapping[str, Any]], trials_per_scene: int) -> dict[str, Any]:
    scene_results: dict[str, dict[str, int]] = {}
    failed: list[str] = []
    required_detection = math.ceil(trials_per_scene * 2 / 3)
    for scene in QUALITY_SCENES:
        selected = [run for run in runs if run.get("scene_label") == scene]
        expected = SCENE_EXPECTATION[scene]
        if scene == "normal":
            matched = sum(run.get("quality", {}).get("status") == "pass" for run in selected)
            required = trials_per_scene
        else:
            matched = sum(expected in run.get("quality", {}).get("reasons", []) for run in selected)
            required = required_detection
        scene_results[scene] = {
            "trials": len(selected),
            "matched_expectation": matched,
            "required": required,
        }
        if len(selected) != trials_per_scene or matched < required:
            failed.append(f"quality_{scene}_insufficient")
    return {
        "status": "pass" if not failed else "fail",
        "failure_reasons": failed,
        "trials_per_scene": trials_per_scene,
        "total_trials": len(runs),
        "scene_results": scene_results,
        "occlusion": "not_measured_known_limitation",
    }


def _prepare_ollama_cold(project_root: Path) -> dict[str, Any]:
    try:
        result = subprocess.run(
            ["ollama", "stop", OLLAMA_MODEL],
            cwd=project_root,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30.0,
        )
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired):
        return {"attempted": True, "succeeded": False, "reason": "ollama_unload_failed"}
    succeeded = result.returncode == 0
    return {
        "attempted": True,
        "succeeded": succeeded,
        "reason": "ollama_unloaded" if succeeded else "ollama_unload_failed",
    }


def collect_measurements(
    project_root: Path,
    *,
    mode: str,
    warm_runs: int = 5,
    trials_per_scene: int = 3,
    ready_timeout_seconds: float = 30.0,
    interactive: bool = True,
    prepare_cold_ollama: bool = False,
    prompt: Callable[[str], str] = input,
    pipeline_factory: Callable[[Path], Any] | None = None,
    resource_recorder: TegrastatsRecorder | None = None,
) -> dict[str, Any]:
    root = project_root.resolve()
    source_commit = _read_source_commit(root)
    cold_preparation = (
        _prepare_ollama_cold(root)
        if prepare_cold_ollama
        else {"attempted": False, "succeeded": False, "reason": "ollama_unload_not_requested"}
    )
    recorder = resource_recorder or TegrastatsRecorder()
    recorder.start()
    pipeline: Any | None = None
    failures: list[dict[str, str]] = []
    phase = "pipeline_build"
    build_started = time.perf_counter_ns()
    try:
        if pipeline_factory is None:
            from cosmetic.runtime.server import build_pipeline

            pipeline = build_pipeline("jetson", project_root=root)
        else:
            pipeline = pipeline_factory(root)
        build_ended = time.perf_counter_ns()
        phase = "measurement_instrumentation"
        backend, wrapper, explain, usage = _attach_recorders(pipeline)
        from cosmetic.web import create_app

        browser = create_app(pipeline).test_client()

        def analyze_call() -> tuple[Any, int]:
            response = browser.post("/api/analyze", json={"survey": _survey_fixture()})
            body = response.get_json(silent=True)
            return (body if isinstance(body, Mapping) else {}, int(response.status_code))

        phase = "pipeline_start"
        start_started = time.perf_counter_ns()
        pipeline.start()
        ready, ready_wait_ms = _wait_ready(pipeline, ready_timeout_seconds)
        start_ended = time.perf_counter_ns()
        startup = {
            "pipeline_build_ms": _milliseconds(build_started, build_ended),
            "pipeline_start_ms": _milliseconds(start_started, start_ended),
            "camera_ready_wait_ms": ready_wait_ms,
            "ready": ready,
            "resources": recorder.summary(build_started, start_ended),
        }
        runs: list[dict[str, Any]] = []
        if ready:
            phase = "measurement_runs"
            if mode == "performance":
                if interactive:
                    prompt("정상 조명에서 얼굴을 정면으로 맞춘 뒤 Enter를 누르세요: ")
                plans = [("cold_service", 1, "normal")] + [
                    ("warm", index, "normal") for index in range(1, warm_runs + 1)
                ]
            elif mode == "quality":
                plans = []
                for scene in QUALITY_SCENES:
                    if interactive:
                        prompt(f"{scene} 장면을 준비한 뒤 Enter를 누르세요: ")
                    plans.extend(
                        ("quality_trial", index, scene)
                        for index in range(1, trials_per_scene + 1)
                    )
            else:
                raise ValueError("measurement_mode_invalid")
            for run_mode, index, scene in plans:
                runs.append(
                    _run_once(
                        pipeline,
                        backend,
                        wrapper,
                        explain,
                        usage,
                        recorder,
                        mode=run_mode,
                        index=index,
                        scene_label=scene,
                        analyze_call=analyze_call,
                    )
                )
        else:
            runs = []
    except Exception:
        failures.append({"phase": phase, "code": f"{phase}_failed"})
        build_ended = time.perf_counter_ns()
        startup = {
            "pipeline_build_ms": _milliseconds(build_started, build_ended),
            "pipeline_start_ms": None,
            "camera_ready_wait_ms": None,
            "ready": False,
            "resources": recorder.summary(build_started, build_ended),
        }
        runs = []
    finally:
        if pipeline is not None:
            try:
                pipeline.close()
            except Exception:
                failures.append({"phase": "pipeline_shutdown", "code": "pipeline_shutdown_failed"})
        recorder.stop()

    if mode == "performance":
        summary = _performance_summary(runs, recorder.available)
        if cold_preparation.get("succeeded") is not True:
            summary["status"] = "fail"
            summary["failure_reasons"] = list(
                dict.fromkeys(
                    [*summary["failure_reasons"], "cold_ollama_preparation_failed"]
                )
            )
        if not startup["ready"]:
            summary["status"] = "fail"
            summary["failure_reasons"] = list(
                dict.fromkeys([*summary["failure_reasons"], "runtime_startup_failed"])
            )
    else:
        summary = _quality_summary(runs, trials_per_scene)
        if not startup["ready"]:
            summary["status"] = "fail"
            summary["failure_reasons"] = list(
                dict.fromkeys([*summary["failure_reasons"], "runtime_startup_failed"])
            )
    return {
        "contract_version": CONTRACT_VERSION,
        "created_at": _utc_now(),
        "source_commit": source_commit,
        "measurement_mode": mode,
        "fixture_id": FIXTURE_ID,
        "cold_preparation": cold_preparation,
        "startup": startup,
        "runs": runs,
        "summary": summary,
        "failures": failures,
        "privacy": {
            "stored_frames": 0,
            "stored_survey_responses": 0,
            "stored_analysis_ids": 0,
            "stored_raw_payloads": 0,
        },
    }


def _csv_value(value: object, *, positive: bool = False) -> object:
    if value is None:
        return ""
    if positive and (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def latency_rows(result: Mapping[str, Any]) -> list[dict[str, object]]:
    """Project raw performance JSON into the strict acceptance CSV rows."""

    if result.get("measurement_mode") != "performance":
        return []
    recorded_at = str(result.get("created_at") or "")
    run_id = "g8_performance_session"
    rows: list[dict[str, object]] = []

    def empty_row() -> dict[str, object]:
        return {column: "" for column in LATENCY_COLUMNS}

    startup = result.get("startup")
    if isinstance(startup, Mapping):
        resources = startup.get("resources") if isinstance(startup.get("resources"), Mapping) else {}
        row = empty_row()
        row.update(
            contract_version="g8-latency-row-1.0.0",
            recorded_at=recorded_at,
            run_id=run_id,
            scenario="startup",
            cold_or_warm="not_applicable",
            iteration=1,
            status="pass" if startup.get("ready") is True else "fail",
            model_load_and_warm_ms=_csv_value(startup.get("pipeline_build_ms"), positive=True),
            system_ram_used_mb=_csv_value(resources.get("global_ram_peak_mb"), positive=True),
        )
        rows.append(row)

    for raw in result.get("runs", []):
        if not isinstance(raw, Mapping):
            continue
        timings = raw.get("timings_ms") if isinstance(raw.get("timings_ms"), Mapping) else {}
        resources = raw.get("resources") if isinstance(raw.get("resources"), Mapping) else {}
        calls = raw.get("ollama_calls") if isinstance(raw.get("ollama_calls"), list) else []
        cold_or_warm = "cold" if raw.get("mode") == "cold_service" else "warm"
        iteration = raw.get("index") if isinstance(raw.get("index"), int) else 1
        status = str(raw.get("status") or "fail")
        fallback_used = bool(raw.get("fallback_used"))
        capture = _number(timings.get("capture_and_face"))
        quality = _number(timings.get("quality"))
        capture_quality = (
            round(capture + quality, 6)
            if capture is not None and quality is not None
            else None
        )
        first_usage = next((call for call in calls if isinstance(call, Mapping)), {})

        e2e = empty_row()
        e2e.update(
            contract_version="g8-latency-row-1.0.0",
            recorded_at=recorded_at,
            run_id=run_id,
            scenario="normal_e2e",
            cold_or_warm=cold_or_warm,
            iteration=iteration,
            status=status,
            http_status=_csv_value(raw.get("http_status"), positive=True),
            e2e_ms=_csv_value(timings.get("pipeline_e2e"), positive=True),
            capture_quality_ms=_csv_value(capture_quality, positive=True),
            acne_ms=_csv_value(timings.get("acne_device_only"), positive=True),
            dry_oily_ms=_csv_value(timings.get("dry_oily_device_only"), positive=True),
            recommendation_ms=_csv_value(timings.get("g4_g5_and_overhead_residual"), positive=True),
            gemma_total_ms=_csv_value(first_usage.get("total_ms"), positive=True),
            gemma_eval_count=_csv_value(first_usage.get("eval_count"), positive=True),
            gemma_eval_duration_ns=_csv_value(first_usage.get("eval_duration_ns"), positive=True),
            gemma_tokens_per_second=_csv_value(first_usage.get("tokens_per_second"), positive=True),
            fallback_used=_csv_value(fallback_used),
            item_count=_csv_value(raw.get("item_count")),
            system_ram_used_mb=_csv_value(resources.get("global_ram_peak_mb"), positive=True),
            runtime_rss_mb=_csv_value(
                resources.get("runtime_rss_peak_mb")
                or resources.get("runtime_process_max_rss_mb_to_date"),
                positive=True,
            ),
            ollama_rss_mb=_csv_value(resources.get("ollama_rss_peak_mb"), positive=True),
        )
        rows.append(e2e)

        for scenario, field in (
            ("acne_model", "acne_device_only"),
            ("dry_oily_model", "dry_oily_device_only"),
        ):
            model_row = empty_row()
            measured = _csv_value(timings.get(field), positive=True)
            model_row.update(
                contract_version="g8-latency-row-1.0.0",
                recorded_at=recorded_at,
                run_id=run_id,
                scenario=scenario,
                cold_or_warm=cold_or_warm,
                iteration=iteration,
                status="pass" if measured != "" else "fail",
            )
            model_row["acne_ms" if scenario == "acne_model" else "dry_oily_ms"] = measured
            rows.append(model_row)

        for call_index, call in enumerate(calls, start=1):
            if not isinstance(call, Mapping):
                continue
            gemma = empty_row()
            gemma.update(
                contract_version="g8-latency-row-1.0.0",
                recorded_at=recorded_at,
                run_id=run_id,
                scenario="gemma",
                cold_or_warm=cold_or_warm,
                iteration=(iteration - 1) * 4 + call_index,
                status="pass" if call.get("usage_available") is True else "fail",
                gemma_total_ms=_csv_value(call.get("total_ms"), positive=True),
                gemma_eval_count=_csv_value(call.get("eval_count"), positive=True),
                gemma_eval_duration_ns=_csv_value(call.get("eval_duration_ns"), positive=True),
                gemma_tokens_per_second=_csv_value(call.get("tokens_per_second"), positive=True),
                fallback_used=_csv_value(fallback_used),
            )
            rows.append(gemma)
    return rows


def quality_rows(result: Mapping[str, Any]) -> list[dict[str, object]]:
    """Aggregate each five-frame quality trial into the acceptance CSV shape."""

    if result.get("measurement_mode") != "quality":
        return []
    recorded_at = str(result.get("created_at") or "")
    rows: list[dict[str, object]] = []
    for raw in result.get("runs", []):
        if not isinstance(raw, Mapping):
            continue
        quality = raw.get("quality") if isinstance(raw.get("quality"), Mapping) else {}
        metrics = quality.get("metrics") if isinstance(quality.get("metrics"), list) else []
        # The quality CSV contract requires all seven aggregates.  An incomplete
        # trial stays visible in raw JSON but is not replaced with fake zeroes.
        if len(metrics) != 5 or not all(isinstance(item, Mapping) for item in metrics):
            continue
        metric_keys = {
            "face_area_ratio",
            "face_center_offset_ratio",
            "laplacian_variance",
            "mean_luminance",
            "dark_clip_fraction",
            "bright_clip_fraction",
        }
        if any(
            any(
                key not in item
                or isinstance(item.get(key), bool)
                or not isinstance(item.get(key), (int, float))
                or not math.isfinite(float(item[key]))
                for key in metric_keys
            )
            for item in metrics
        ):
            continue
        condition = str(raw.get("scene_label") or "")
        if condition not in QUALITY_SCENES:
            continue
        index = raw.get("index") if isinstance(raw.get("index"), int) else 1
        observed = quality.get("status")
        if observed not in {"pass", "retake"}:
            continue
        reasons = [reason for reason in quality.get("reasons", []) if isinstance(reason, str) and reason in SAFE_REASONS]

        def values(key: str) -> list[float]:
            return [float(item[key]) for item in metrics if isinstance(item.get(key), (int, float))]

        aggregations = {
            "face_area_ratio_min": min(values("face_area_ratio")),
            "face_center_offset_ratio_max": max(values("face_center_offset_ratio")),
            "laplacian_variance_min": min(values("laplacian_variance")),
            "mean_luminance_min": min(values("mean_luminance")),
            "mean_luminance_max": max(values("mean_luminance")),
            "dark_clip_fraction_max": max(values("dark_clip_fraction")),
            "bright_clip_fraction_max": max(values("bright_clip_fraction")),
        }
        expected_status = "pass" if condition == "normal" else "retake"
        passed = (
            observed == "pass"
            if condition == "normal"
            else observed == "retake" and SCENE_EXPECTATION[condition] in reasons
        )
        rows.append(
            {
                "contract_version": "g8-quality-row-1.0.0",
                "recorded_at": recorded_at,
                "sample_id": f"g8_quality_{condition}_{index}",
                "condition": condition,
                "repeat_index": index,
                "frame_count": 5,
                "expected_status": expected_status,
                "observed_status": observed,
                "reasons": "|".join(reasons),
                **{key: round(value, 6) for key, value in aggregations.items()},
                "passed": "true" if passed else "false",
            }
        )
    return rows


def _atomic_write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _safe_output(project_root: Path, output: Path) -> Path:
    allowed = (project_root.resolve() / "outputs" / "g8").resolve()
    target = output.resolve()
    try:
        target.relative_to(allowed)
    except ValueError as exc:
        raise ValueError("output_must_stay_inside_outputs_g8") from exc
    return target


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    for name in ("performance", "quality"):
        child = subparsers.add_parser(name)
        child.add_argument("--project-root", type=Path, default=Path.cwd())
        child.add_argument("--output", type=Path)
        child.add_argument(
            "--output-dir",
            type=Path,
            help="Directory for raw JSON and acceptance CSV; default outputs/g8.",
        )
        child.add_argument("--ready-timeout-seconds", type=float, default=30.0)
        child.add_argument("--non-interactive", action="store_true")
    performance = subparsers.choices["performance"]
    performance.add_argument("--warm-runs", type=int, default=5)
    performance.add_argument("--prepare-cold-ollama", action="store_true")
    quality = subparsers.choices["quality"]
    quality.add_argument("--trials-per-scene", type=int, default=3)
    args = parser.parse_args()
    if args.mode == "performance" and not 1 <= args.warm_runs <= 20:
        parser.error("--warm-runs must be between 1 and 20")
    if args.mode == "quality" and not 1 <= args.trials_per_scene <= 10:
        parser.error("--trials-per-scene must be between 1 and 10")
    root = args.project_root.resolve()
    default_name = "measurements.json" if args.mode == "performance" else "quality_trials.json"
    if args.output_dir is not None:
        raw_directory = args.output_dir
    elif args.output is not None:
        raw_directory = args.output.parent
    else:
        raw_directory = Path("outputs/g8")
    directory = _safe_output(
        root,
        root / raw_directory if not raw_directory.is_absolute() else raw_directory,
    )
    if directory != (root / "outputs" / "g8").resolve():
        parser.error("--output-dir must resolve to outputs/g8 for acceptance")
    raw_output = args.output or directory / default_name
    output = _safe_output(root, root / raw_output if not raw_output.is_absolute() else raw_output)
    if output.parent != directory:
        parser.error("--output must be directly inside --output-dir")
    result = collect_measurements(
        root,
        mode=args.mode,
        warm_runs=getattr(args, "warm_runs", 5),
        trials_per_scene=getattr(args, "trials_per_scene", 3),
        ready_timeout_seconds=args.ready_timeout_seconds,
        interactive=not args.non_interactive,
        prepare_cold_ollama=getattr(args, "prepare_cold_ollama", False),
    )
    _atomic_write_json(output, result)
    if args.mode == "performance":
        _atomic_write_csv(directory / "g8_latency.csv", LATENCY_COLUMNS, latency_rows(result))
    else:
        _atomic_write_csv(
            directory / "g8_quality_samples.csv",
            QUALITY_COLUMNS,
            quality_rows(result),
        )
    print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
    if result["summary"]["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
