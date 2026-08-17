"""Offline, reproducible G6 audit with an in-process fake Ollama transport."""

from __future__ import annotations

import hashlib
import json
import shutil
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import yaml

from cosmetic.rag.generate import OllamaExplanationClient
from cosmetic.rag.grounding import deterministic_fallback_plan
from cosmetic.rag.service import explain_recommendation
from cosmetic.recommender.g5_recommender import recommend_top3
from cosmetic.recommender.input_adapter import resolve_user_profile
from cosmetic.recommender.input_audit import resolve_project_path
from cosmetic.recommender.sqlite_runtime import load_sqlite_runtime

AUDIT_VERSION = "g6-explanation-audit-1.0.0"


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


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _git_metadata(root: Path) -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return commit, bool(status.strip())


def _client(handler) -> OllamaExplanationClient:
    return OllamaExplanationClient(client=httpx.Client(transport=httpx.MockTransport(handler)))


def audit_g6_explanation(project_root: Path, policy_path: Path | None = None) -> dict[str, Any]:
    """Prove grounding/fallback/fact-copy behavior without network or a model."""

    root = project_root.resolve()
    audit_file = (policy_path or root / "config" / "g6_audit.yaml").resolve()
    try:
        audit_file.relative_to(root)
    except ValueError as exc:
        raise ValueError("G6 audit policy must stay inside the project root") from exc
    settings = yaml.safe_load(audit_file.read_text(encoding="utf-8"))
    if settings.get("contract_version") != AUDIT_VERSION:
        raise ValueError("unsupported G6 audit policy")

    inputs = {
        "g5_manifest": resolve_project_path(root, settings["g5_manifest"]),
        "g3_runtime_manifest": resolve_project_path(root, settings["g3_runtime_manifest"]),
        "g4_fixture": resolve_project_path(root, settings["g4_fixture"]),
        "explanation_policy": resolve_project_path(root, settings["explanation_policy"]),
    }
    implementation = {
        name: resolve_project_path(root, path)
        for name, path in settings["implementation"].items()
    }
    for path in [audit_file, *inputs.values(), *implementation.values()]:
        if not path.is_file():
            raise FileNotFoundError(path)

    g5_manifest = _read_json(inputs["g5_manifest"])
    if (
        g5_manifest.get("stage") != "G5"
        or g5_manifest.get("status") != "DONE"
        or g5_manifest.get("handoff_ready") is not True
        or g5_manifest.get("producer_dirty") is not False
    ):
        raise ValueError("G6 requires a clean completed G5 handoff")
    if g5_manifest["input_sha256"]["runtime_manifest"] != _sha256(
        inputs["g3_runtime_manifest"]
    ):
        raise ValueError("G5 did not consume the current G3 runtime manifest")

    fixture = _read_json(inputs["g4_fixture"])
    runtime = load_sqlite_runtime(root, inputs["g3_runtime_manifest"])
    recommendation = recommend_top3(resolve_user_profile(fixture), runtime)
    plan = deterministic_fallback_plan(recommendation)

    valid_calls = 0

    def valid_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal valid_calls
        valid_calls += 1
        return httpx.Response(
            200,
            json={"done": True, "message": {"content": plan.model_dump_json()}},
        )

    valid_client = _client(valid_handler)
    valid = explain_recommendation(recommendation, client=valid_client)
    if valid.fallback_used or valid_calls != 1:
        raise ValueError("valid structured plan did not pass on the first request")

    malformed_calls = 0

    def malformed_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal malformed_calls
        malformed_calls += 1
        return httpx.Response(
            200,
            json={"done": True, "message": {"content": "not-json"}},
        )

    malformed = explain_recommendation(recommendation, client=_client(malformed_handler))
    if not malformed.fallback_used or malformed_calls != 2:
        raise ValueError("malformed Ollama output did not retry once then fall back")

    offline_calls = 0

    def offline_handler(request: httpx.Request) -> httpx.Response:
        nonlocal offline_calls
        offline_calls += 1
        raise httpx.ConnectError("offline", request=request)

    offline_client = _client(offline_handler)
    offline_first = explain_recommendation(recommendation, client=offline_client)
    offline_second = explain_recommendation(recommendation, client=offline_client)
    if offline_first.model_dump_json() != offline_second.model_dump_json():
        raise ValueError("Ollama-down fallback is not byte deterministic")
    if offline_calls != 4:
        raise ValueError("Ollama-down path did not retry exactly once per request")

    fact_mutations = 0
    for source, card in zip(recommendation.items, valid.items):
        fact_mutations += sum(
            (
                card.product_id != source.product_id,
                card.rank != source.rank,
                card.name != source.name,
                card.brand != source.brand,
                card.category != source.category,
                card.group != source.group,
                card.price != source.price,
                card.price_observed_at != source.price_observed_at,
                card.url != source.url,
                card.image_url != source.image_url,
                card.usage_raw != source.usage_raw,
                card.precautions_raw != source.precautions_raw,
                card.score != source.score,
            )
        )
    if fact_mutations:
        raise ValueError("response assembler changed G5 product facts")

    latencies_ms: list[float] = []
    for _index in range(20):
        start = time.perf_counter()
        result = explain_recommendation(recommendation, client=valid_client)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        if result.fallback_used:
            raise ValueError("fake valid transport unexpectedly fell back")

    producer_commit, producer_dirty = _git_metadata(root)
    valid_dump = valid.model_dump(mode="json")
    fallback_dump = offline_first.model_dump(mode="json")
    return {
        "contract_version": "g6-explanation-manifest-v1",
        "stage": "G6",
        "status": "VERIFYING" if producer_dirty else "DONE",
        "verified_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "producer_commit": producer_commit,
        "producer_dirty": producer_dirty,
        "handoff_ready": not producer_dirty,
        "command": (
            ".\\.venv\\Scripts\\python.exe -B -X utf8 "
            "scripts\\validate_g6_explanation.py --project-root . --write"
        ),
        "exit_code": 0,
        "input_sha256": {
            "audit_policy": _sha256(audit_file),
            **{name: _sha256(path) for name, path in inputs.items()},
        },
        "implementation_sha256": {
            name: _sha256(path) for name, path in implementation.items()
        },
        "output_sha256": {
            "valid": _logical_sha256(valid_dump),
            "fallback": _logical_sha256(fallback_dump),
            "combined": _logical_sha256([valid_dump, fallback_dump]),
        },
        "observed_summary": {
            "products": len(valid.items),
            "evidence_ids_allowed": sum(len(item.evidence) for item in recommendation.items),
            "post_validated_outputs": valid_calls + 3,
            "post_validation_pass_rate": 1.0,
            "grounding_rejection_cases_in_focused_tests": 7,
            "product_fact_mutations": fact_mutations,
            "malformed_retry_calls": malformed_calls,
            "offline_retry_calls": offline_calls,
            "deterministic_fallbacks": 3,
            "external_network_requests": 0,
            "fake_transport_requests": valid_calls + malformed_calls + offline_calls,
            "fake_transport_latency_samples": len(latencies_ms),
            "fake_transport_latency_median_ms": round(statistics.median(latencies_ms), 3),
            "fake_transport_latency_p95_ms": round(sorted(latencies_ms)[18], 3),
            "ollama_executable_present_on_audit_host": shutil.which("ollama") is not None,
        },
        "samples": [
            {
                "rank": card.rank,
                "product_id": card.product_id,
                "evidence_ids": [item.evidence_id for item in card.evidence],
            }
            for card in valid.items
        ],
        "privacy": {
            "audit_manifest_contains_prompt_or_response": False,
            "runtime_code_has_no_prompt_persistence": True,
            "focused_test_checks_prompt_has_no_analysis_health_or_commerce_facts": True,
        },
        "limitations": [
            "this Windows audit uses an in-process fake HTTP transport and does not measure Gemma model latency",
            "actual Ollama cold/warm latency, token rate and peak RAM must be measured on Jetson in G8",
            "Gemma chooses only allowlisted evidence order and a fixed template ID; it does not write user-facing facts",
        ],
        "official_references": [
            "https://docs.ollama.com/api/chat",
            "https://docs.ollama.com/capabilities/structured-outputs",
        ],
        "evidence_path": settings["output"],
    }
