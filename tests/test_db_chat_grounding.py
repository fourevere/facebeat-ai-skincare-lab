"""Focused fail-closed checks for DB-grounded chat plans."""

from pydantic import ValidationError
import pytest

from cosmetic.web.db_chat_contracts import ChatPlan, REFUSAL
from cosmetic.web.db_chat_render import render_plan, validate_plan
from cosmetic.web.db_chat_search import allowed_intents


PRODUCTS = [
    {
        "product_id": "P1",
        "name": "테스트 세럼",
        "brand": "테스트 브랜드",
        "category": "에센스/세럼",
        "price": 12000,
        "price_observed_at": "2026-08-11T00:00:00Z",
        "url": "https://example.com/P1",
        "ingredients_raw": "정제수, 나이아신아마이드",
        "usage_raw": "적당량을 바른다.",
        "precautions_raw": "상처가 있는 부위에는 사용하지 않는다.",
    }
]

EVIDENCE = [
    {
        "evidence_id": "P1:niacinamide:R1",
        "product_id": "P1",
        "korean_name": "나이아신아마이드",
        "evidence_summary": "검수된 DB 근거 요약",
        "note": "완제품 효과를 보장하지 않음",
        "source_urls": ["https://example.com/evidence"],
    }
]


def test_price_plan_renders_only_retrieved_values() -> None:
    plan = ChatPlan(intent="price", product_ids=("P1",))
    assert validate_plan(plan, PRODUCTS, EVIDENCE, frozenset({"price"}))
    result = render_plan(plan, PRODUCTS, EVIDENCE)
    assert result.status == "ready"
    assert "테스트 세럼" in result.message
    assert "12,000원" in result.message


def test_unknown_product_or_evidence_fails_closed() -> None:
    unknown_product = ChatPlan(intent="price", product_ids=("NOT_IN_DB",))
    unknown_evidence = ChatPlan(
        intent="evidence",
        product_ids=("P1",),
        evidence_ids=("NOT_IN_DB",),
    )
    assert not validate_plan(unknown_product, PRODUCTS, EVIDENCE, frozenset({"price"}))
    assert not validate_plan(unknown_evidence, PRODUCTS, EVIDENCE, frozenset({"evidence"}))


def test_ollama_free_text_and_medical_question_are_rejected() -> None:
    with pytest.raises(ValidationError):
        ChatPlan.model_validate(
            {
                "intent": "price",
                "product_ids": ["P1"],
                "answer": "Ollama가 만든 자유 문장",
            }
        )
    assert allowed_intents("이 제품으로 피부 질병을 치료할 수 있어?") == frozenset()
    assert REFUSAL == "DB에서 확인 가능한 근거가 없어 답변할 수 없습니다."
