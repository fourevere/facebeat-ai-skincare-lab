"""Orchestrate grounded Gemma planning with a deterministic fallback."""

from __future__ import annotations

import httpx

from cosmetic.rag.generate import OllamaExplanationClient
from cosmetic.rag.grounding import deterministic_fallback_plan, validate_grounding
from cosmetic.rag.response import ExplanationResponse, assemble_response
from cosmetic.recommender.g5_contract import G5Recommendation


def explain_recommendation(
    recommendation: G5Recommendation,
    *,
    client: OllamaExplanationClient | None = None,
) -> ExplanationResponse:
    """Try one grounded LLM plan; every failure returns the same safe response."""

    if recommendation.status == "no_candidates":
        return assemble_response(
            recommendation,
            deterministic_fallback_plan(recommendation),
            fallback_used=False,
        )

    generator = client or OllamaExplanationClient()
    try:
        warnings: tuple[str, ...] = ()
        fallback_used = False
        plan = None
        for _attempt in range(generator.policy.retries + 1):
            try:
                candidate = generator.generate(recommendation)
                plan = validate_grounding(recommendation, candidate)
                break
            except (ValueError, httpx.HTTPError):
                continue
        if plan is None:
            plan = deterministic_fallback_plan(recommendation)
            validate_grounding(recommendation, plan)
            fallback_used = True
            warnings = ("ollama_plan_rejected_using_deterministic_fallback",)
        return assemble_response(
            recommendation,
            plan,
            fallback_used=fallback_used,
            warnings=warnings,
        )
    finally:
        if client is None:
            generator.close()
