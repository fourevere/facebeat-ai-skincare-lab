"""Focused tests for bounded deterministic follow-up answers."""

from __future__ import annotations

from collections.abc import Mapping
from uuid import UUID

from cosmetic.web import create_app
from cosmetic.web.follow_up import FollowUpStore


def _survey() -> dict[str, object]:
    return {
        "schema_version": "survey-response-2.0",
        "current_symptoms": "none",
        "reaction_history": "sometimes",
        "avoid_groups": ["fragrance"],
        "safety_status": ["pregnant_or_nursing"],
        "routine_step": "serum",
        "budget": "under_30000",
        "post_cleanse_feel": "comfortable",
        "later_oiliness": "t_zone",
    }


def _card(product_id: str = "A000000000001") -> dict[str, object]:
    return {
        "rank": 1,
        "product_id": product_id,
        "name": "테스트 세럼",
        "brand": "테스트 브랜드",
        "category": "에센스/세럼/앰플",
        "group": "serum",
        "price": 19_900,
        "price_observed_at": "2026-08-12T12:30:00+09:00",
        "url": "https://example.com/product/1",
        "image_url": None,
        "usage_raw": "세안 후 사용",
        "precautions_raw": "상처 부위 제외",
        "score": 0.75,
        "explanation_ko": [
            "‘베타인’ 근거가 민감 반응 적합 방향 점수에 반영됐습니다. "
            "성분 근거라 완제품 효과를 보장하지 않습니다."
        ],
        "evidence": [
            {
                "evidence_id": "E-BETAINE-1",
                "ingredient_name": "베타인",
                "axis": "sensitivity",
                "summary_ko": "사람 대상 국소 적용 근거에서 보습 지표를 확인했습니다.",
                "limitations": ["성분 단위 근거입니다.", "완제품 시험이 아닙니다."],
                "source_urls": ["https://example.com/evidence/1"],
            }
        ],
    }


class _Runtime:
    ready = True

    def __init__(self) -> None:
        self.mode = "ready"
        self.analyze_calls = 0

    def analyze(self, _survey_value: Mapping[str, object], _analysis_id: UUID):
        self.analyze_calls += 1
        if self.mode == "no_candidates":
            return {
                "status": "no_candidates",
                "items": [],
                "fallback_used": False,
                "message": "조건을 만족하는 상품이 없습니다.",
            }
        return {
            "status": "ready",
            "items": [_card()],
            "fallback_used": True,
        }


def _analyze(client):
    return client.post("/api/analyze", json={"survey": _survey()})


def _ask(client, token: str, question_id: str, **extra: object):
    body: dict[str, object] = {
        "context_token": token,
        "product_id": "A000000000001",
        "question_id": question_id,
    }
    body.update(extra)
    return client.post("/api/explanation/follow-up", json=body)


def test_four_questions_copy_only_exact_public_card_facts() -> None:
    runtime = _Runtime()
    app = create_app(runtime)
    app.config.update(TESTING=True)
    with app.test_client() as client:
        analysis = _analyze(client)
        token = analysis.get_json()["follow_up_context"]["context_token"]
        answers = {
            question: _ask(client, token, question).get_json()
            for question in (
                "why_recommended",
                "evidence_detail",
                "limitations",
                "price_observed",
            )
        }

    assert runtime.analyze_calls == 1
    assert all(answer["llm_used"] is False for answer in answers.values())
    assert answers["why_recommended"]["answer_ko"] == _card()["explanation_ko"]
    assert answers["evidence_detail"]["answer_ko"] == [
        "‘베타인’ 근거 요약: 사람 대상 국소 적용 근거에서 보습 지표를 확인했습니다."
    ]
    assert answers["limitations"]["answer_ko"] == [
        "근거 한계: 성분 단위 근거입니다.",
        "근거 한계: 완제품 시험이 아닙니다.",
    ]
    assert answers["price_observed"]["answer_ko"] == [
        "수집 당시 관측 가격은 19,900원입니다.",
        "관측 시각은 2026-08-12T12:30:00+09:00이며 현재 가격·재고·배송을 보장하지 않습니다.",
    ]


def test_request_is_strict_and_requires_product_in_the_current_top3() -> None:
    runtime = _Runtime()
    app = create_app(runtime)
    app.config.update(TESTING=True)
    with app.test_client() as client:
        token = _analyze(client).get_json()["follow_up_context"]["context_token"]
        extra = _ask(client, token, "why_recommended", survey=_survey())
        wrong_product = client.post(
            "/api/explanation/follow-up",
            json={
                "context_token": token,
                "product_id": "A-NOT-IN-TOP3",
                "question_id": "why_recommended",
            },
        )
        free_text = client.post(
            "/api/explanation/follow-up",
            json={
                "context_token": token,
                "product_id": "A000000000001",
                "question_id": "이 제품은 임신 중에 안전한가요?",
            },
        )

    assert extra.status_code == 400
    assert extra.get_json()["reasons"] == ["invalid_follow_up"]
    assert wrong_product.status_code == 404
    assert wrong_product.get_json()["reasons"] == ["product_not_in_context"]
    assert free_text.status_code == 400
    assert runtime.analyze_calls == 1


def test_expiry_and_no_candidates_make_no_follow_up_available() -> None:
    now = [100.0]
    runtime = _Runtime()
    store = FollowUpStore(
        ttl_seconds=10,
        clock=lambda: now[0],
        token_factory=lambda: "fixed-context-token-12345",
    )
    app = create_app(runtime, follow_up_service=store)
    app.config.update(TESTING=True)
    with app.test_client() as client:
        ready = _analyze(client)
        token = ready.get_json()["follow_up_context"]["context_token"]
        now[0] = 110.0
        expired = _ask(client, token, "why_recommended")

        runtime.mode = "no_candidates"
        no_candidates = _analyze(client)
        old_context = _ask(client, token, "why_recommended")

    assert expired.status_code == 410
    assert expired.get_json()["reasons"] == ["context_unavailable"]
    assert "follow_up_context" not in no_candidates.get_json()
    assert old_context.status_code == 410
    assert runtime.analyze_calls == 2


def test_memory_context_contains_cards_but_no_private_analysis_inputs() -> None:
    runtime = _Runtime()
    store = FollowUpStore(token_factory=lambda: "fixed-context-token-12345")
    app = create_app(runtime, follow_up_service=store)
    app.config.update(TESTING=True)
    with app.test_client() as client:
        response = _analyze(client)

    stored = repr(store._latest)  # The bounded in-memory value is the privacy boundary.
    assert response.status_code == 200
    assert stored.count("ExplanationProductCard") == 1
    for forbidden in (
        "analysis_id",
        "survey-response-2.0",
        "pregnant_or_nursing",
        "safety_status",
        "reaction_history",
        "photo",
    ):
        assert forbidden not in stored
