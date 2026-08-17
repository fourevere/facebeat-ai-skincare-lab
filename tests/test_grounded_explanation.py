"""G6 structured-output, grounding and deterministic fallback tests."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from cosmetic.rag.generate import OllamaExplanationClient, OllamaPolicy, load_ollama_policy
from cosmetic.rag.grounding import deterministic_fallback_plan, validate_grounding
from cosmetic.rag.response import assemble_response
from cosmetic.rag.schema import ExplanationChoice, ExplanationPlan
from cosmetic.rag.service import explain_recommendation
from cosmetic.recommender.g5_contract import G5Recommendation, load_g5_policy
from cosmetic.recommender.g5_recommender import recommend_top3
from cosmetic.recommender.input_adapter import resolve_user_profile

FIXTURE = Path(__file__).parent / "fixtures" / "g4_input_normal.json"


@pytest.fixture(scope="module")
def recommendation():
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return recommend_top3(resolve_user_profile(payload))


def _response(plan: ExplanationPlan, status: int = 200) -> httpx.Response:
    return httpx.Response(
        status,
        json={"done": True, "message": {"role": "assistant", "content": plan.model_dump_json()}},
    )


def _client(handler) -> OllamaExplanationClient:
    return OllamaExplanationClient(client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_structured_request_contains_only_allowlisted_evidence(recommendation) -> None:
    observed = {}
    plan = deterministic_fallback_plan(recommendation)

    def handler(request: httpx.Request) -> httpx.Response:
        observed.update(json.loads(request.content))
        return _response(plan)

    result = explain_recommendation(recommendation, client=_client(handler))

    assert not result.fallback_used
    assert observed["model"] == "gemma3:4b"
    assert observed["stream"] is False
    assert observed["format"] == ExplanationPlan.model_json_schema()
    assert observed["options"] == {"temperature": 0, "num_ctx": 2048}
    prompt = observed["messages"][1]["content"]
    assert all(item.product_id in prompt for item in recommendation.items)
    assert all(item.evidence[0].evidence_id in prompt for item in recommendation.items)
    assert all(item.name not in prompt for item in recommendation.items)
    assert "https://" not in prompt
    assert "analysis_id" not in prompt

    # The model receives an ID/evidence allowlist, not a second copy of DB
    # product facts.  The exact shape catches accidental price, URL, usage,
    # precautions, score, or other product-field additions to the prompt.
    allowlist = json.loads(prompt.split("\nAllowlist: ", maxsplit=1)[1])
    assert all(
        set(product) == {"product_id", "allowed_evidence"}
        for product in allowlist
    )
    assert all(
        set(evidence) == {"evidence_id", "summary_ko", "limitations"}
        for product in allowlist
        for evidence in product["allowed_evidence"]
    )


def test_malformed_first_response_is_retried_once(recommendation) -> None:
    calls = 0
    valid = deterministic_fallback_plan(recommendation)

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json={"done": True, "message": {"content": "not-json"}})
        return _response(valid)

    result = explain_recommendation(recommendation, client=_client(handler))

    assert calls == 2
    assert not result.fallback_used


def test_http_500_is_retried_once_then_succeeds(recommendation) -> None:
    calls = 0
    valid = deterministic_fallback_plan(recommendation)

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(500, json={"error": "temporary failure"})
        return _response(valid)

    result = explain_recommendation(recommendation, client=_client(handler))

    assert calls == 2
    assert not result.fallback_used


def test_timeout_is_retried_once_then_uses_fallback(recommendation) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out", request=request)

    result = explain_recommendation(recommendation, client=_client(handler))

    assert calls == 2
    assert result.fallback_used
    assert result.warnings == ("ollama_plan_rejected_using_deterministic_fallback",)
    expected = assemble_response(
        recommendation,
        deterministic_fallback_plan(recommendation),
        fallback_used=True,
        warnings=("ollama_plan_rejected_using_deterministic_fallback",),
    )
    assert result.model_dump_json() == expected.model_dump_json()


@pytest.mark.parametrize("field,value", [
    ("review_status", "approved"),
    ("positive_contribution", -0.1),
    ("limitations", ()),
])
def test_grounding_rejects_unapproved_nonpositive_or_unlimited_evidence(
    recommendation, field: str, value
) -> None:
    first_product = recommendation.items[0]
    changed_evidence = first_product.evidence[0].model_copy(update={field: value})
    changed_product = first_product.model_copy(update={"evidence": (changed_evidence,)})
    changed = recommendation.model_copy(
        update={"items": (changed_product, *recommendation.items[1:])}
    )
    with pytest.raises(ValueError):
        validate_grounding(changed, deterministic_fallback_plan(changed))


def test_wrong_product_evidence_is_retried_then_accepted(recommendation) -> None:
    calls = 0
    valid = deterministic_fallback_plan(recommendation)
    wrong = valid.model_copy(
        update={
            "items": (
                valid.items[0].model_copy(
                    update={"evidence_ids": valid.items[1].evidence_ids}
                ),
                *valid.items[1:],
            )
        }
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _response(wrong if calls == 1 else valid)

    result = explain_recommendation(recommendation, client=_client(handler))

    assert calls == 2
    assert not result.fallback_used


def test_ollama_down_uses_byte_deterministic_fallback(recommendation) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("offline", request=request)

    client = _client(handler)
    first = explain_recommendation(recommendation, client=client)
    second = explain_recommendation(recommendation, client=client)

    assert calls == 4
    assert first.fallback_used and second.fallback_used
    assert first.model_dump_json() == second.model_dump_json()
    assert first.warnings == ("ollama_plan_rejected_using_deterministic_fallback",)


@pytest.mark.parametrize("mutation", ["reordered", "missing", "extra", "unknown"])
def test_grounding_rejects_product_and_evidence_drift(recommendation, mutation: str) -> None:
    valid = deterministic_fallback_plan(recommendation)
    if mutation == "reordered":
        plan = valid.model_copy(update={"items": tuple(reversed(valid.items))})
    elif mutation == "missing":
        plan = valid.model_copy(update={"items": valid.items[:-1]})
    elif mutation == "extra":
        plan = valid.model_copy(
            update={
                "items": (
                    *valid.items,
                    ExplanationChoice(
                        product_id="not-in-g5",
                        evidence_ids=(valid.items[0].evidence_ids[0],),
                        template_id="evidence_brief_with_limit_v1",
                    ),
                )
            }
        )
    else:
        plan = valid.model_copy(
            update={
                "items": (
                    valid.items[0].model_copy(update={"evidence_ids": ("unknown",)}),
                    *valid.items[1:],
                )
            }
        )
    with pytest.raises(ValueError):
        validate_grounding(recommendation, plan)


def test_plan_schema_rejects_multiple_ids_old_template_and_free_text() -> None:
    with pytest.raises(ValidationError):
        ExplanationChoice(
            product_id="P1",
            evidence_ids=("E1", "E1"),
            template_id="evidence_brief_with_limit_v1",
        )
    with pytest.raises(ValidationError):
        ExplanationChoice(
            product_id="P1",
            evidence_ids=("E1",),
            template_id="evidence_with_limit",
        )
    with pytest.raises(ValidationError, match="Extra inputs"):
        ExplanationPlan.model_validate(
            {
                "contract_version": "explanation-plan-1.1",
                "items": [],
                "explanation_ko": "모델이 만든 자유 문장",
            }
        )


def test_response_copies_every_product_fact_without_llm_override(recommendation) -> None:
    response = assemble_response(recommendation, deterministic_fallback_plan(recommendation))

    assert len(response.items) == 3
    for source, card in zip(recommendation.items, response.items):
        assert card.rank == source.rank
        assert card.product_id == source.product_id
        assert card.name == source.name
        assert card.brand == source.brand
        assert card.category == source.category
        assert card.group == source.group
        assert card.price == source.price
        assert card.price_observed_at == source.price_observed_at
        assert card.url == source.url
        assert card.image_url == source.image_url
        assert card.usage_raw == source.usage_raw
        assert card.precautions_raw == source.precautions_raw
        assert card.score == source.score
        assert len(card.explanation_ko) == len(card.evidence) == 1
        assert card.evidence[0].evidence_id == source.evidence[0].evidence_id
        assert card.evidence[0].limitations == source.evidence[0].limitations
        assert card.evidence[0].source_urls == source.evidence[0].evidence_urls
        assert "검수 요약:" not in card.explanation_ko[0]
        assert "완제품 효과를 보장하지 않습니다." in card.explanation_ko[0]


def test_g5_keeps_three_evidence_while_g6_selects_one(recommendation) -> None:
    assert load_g5_policy().explanation.max_evidence_per_product == 3
    assert load_ollama_policy().max_evidence_per_product == 1
    assert all(
        len(item.evidence_ids) == 1
        for item in deterministic_fallback_plan(recommendation).items
    )


def test_serialized_db_facts_are_byte_for_byte_equal(recommendation) -> None:
    response = assemble_response(recommendation, deterministic_fallback_plan(recommendation))
    fact_fields = {
        "rank",
        "product_id",
        "name",
        "brand",
        "category",
        "group",
        "price",
        "price_observed_at",
        "url",
        "image_url",
        "usage_raw",
        "precautions_raw",
        "score",
    }

    source_facts = [
        item.model_dump(include=fact_fields, mode="json")
        for item in recommendation.items
    ]
    response_facts = [
        item.model_dump(include=fact_fields, mode="json")
        for item in response.items
    ]
    assert response_facts == source_facts


def test_no_candidates_never_calls_ollama() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise AssertionError("Ollama must not be called for an empty G5 result")

    result = explain_recommendation(
        G5Recommendation(
            status="no_candidates",
            candidates_before=1439,
            candidates_after=0,
            warnings=("no_candidates_after_filters_and_evidence",),
        ),
        client=_client(handler),
    )
    assert calls == 0
    assert result.status == "no_candidates"
    assert result.items == ()
    assert not result.fallback_used
    assert result.warnings == ("no_candidates_after_filters_and_evidence",)


def test_policy_rejects_nonlocal_or_wrong_port_endpoint() -> None:
    base = load_ollama_policy().model_dump(mode="json")
    for endpoint in ("https://example.com/api/chat", "http://127.0.0.1:1234/api/chat"):
        with pytest.raises(ValidationError, match="localhost"):
            OllamaPolicy.model_validate({**base, "endpoint": endpoint})
