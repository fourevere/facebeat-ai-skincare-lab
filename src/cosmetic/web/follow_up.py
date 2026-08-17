"""Bounded follow-up answers assembled only from the latest public cards."""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Annotated, Literal

from flask import Flask, Response, jsonify, request
from pydantic import BaseModel, ConfigDict, Field, StrictStr, ValidationError
from werkzeug.exceptions import BadRequest, UnsupportedMediaType

from cosmetic.rag.response import ExplanationProductCard


CONTEXT_TTL_SECONDS = 180
QuestionId = Literal[
    "why_recommended",
    "evidence_detail",
    "limitations",
    "price_observed",
]


class _FollowUpModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        hide_input_in_errors=True,
    )


class FollowUpRequest(_FollowUpModel):
    """Only a context token, one Top3 product, and a fixed question are accepted."""

    context_token: Annotated[StrictStr, Field(min_length=16, max_length=128)]
    product_id: Annotated[StrictStr, Field(min_length=1, max_length=128)]
    question_id: QuestionId


class FollowUpContext(_FollowUpModel):
    """Short-lived handle returned only with a ready recommendation."""

    context_token: StrictStr
    expires_in_seconds: int = Field(strict=True, ge=1, le=600)


class FollowUpAnswer(_FollowUpModel):
    """One or two deterministic sentences grounded in one public card."""

    status: Literal["ok"] = "ok"
    product_id: StrictStr
    question_id: QuestionId
    answer_ko: tuple[StrictStr, ...] = Field(min_length=1, max_length=2)
    grounding: Literal["public_recommendation_card"] = "public_recommendation_card"
    llm_used: Literal[False] = False


class FollowUpLookupError(ValueError):
    """Carry only an allowlisted public reason across the Flask boundary."""

    def __init__(self, reason: Literal["context_unavailable", "product_not_in_context"]):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class _LatestContext:
    token: str
    expires_at: float
    cards: tuple[ExplanationProductCard, ...]


class FollowUpStore:
    """Keep at most one expiring set of three already-public product cards."""

    def __init__(
        self,
        *,
        ttl_seconds: int = CONTEXT_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        token_factory: Callable[[], str] | None = None,
    ) -> None:
        if not 1 <= ttl_seconds <= 600:
            raise ValueError("follow-up TTL must be between 1 and 600 seconds")
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._token_factory = token_factory or (lambda: secrets.token_urlsafe(24))
        self._lock = Lock()
        self._latest: _LatestContext | None = None

    def clear(self) -> None:
        """Discard the previous cards before a new analysis begins."""

        with self._lock:
            self._latest = None

    def publish(self, cards: Sequence[ExplanationProductCard]) -> FollowUpContext | None:
        """Replace the single context with one validated ready Top3 set."""

        if not cards:
            self.clear()
            return None
        if len(cards) > 3 or len({card.product_id for card in cards}) != len(cards):
            raise ValueError("follow-up context must contain one to three unique cards")
        token = self._token_factory()
        if not isinstance(token, str) or not 16 <= len(token) <= 128:
            raise ValueError("follow-up token factory returned an invalid token")
        context = _LatestContext(
            token=token,
            expires_at=self._clock() + self.ttl_seconds,
            cards=tuple(cards),
        )
        with self._lock:
            self._latest = context
        return FollowUpContext(
            context_token=token,
            expires_in_seconds=self.ttl_seconds,
        )

    def answer(self, query: FollowUpRequest) -> FollowUpAnswer:
        """Find the exact card in the live context and assemble a fixed answer."""

        with self._lock:
            context = self._latest
            if context is None or context.token != query.context_token:
                raise FollowUpLookupError("context_unavailable")
            if self._clock() >= context.expires_at:
                self._latest = None
                raise FollowUpLookupError("context_unavailable")
            card = next(
                (item for item in context.cards if item.product_id == query.product_id),
                None,
            )
        if card is None:
            raise FollowUpLookupError("product_not_in_context")
        return FollowUpAnswer(
            product_id=card.product_id,
            question_id=query.question_id,
            answer_ko=_assemble(card, query.question_id),
        )


def _assemble(card: ExplanationProductCard, question_id: QuestionId) -> tuple[str, ...]:
    """Select only existing card facts and fixed non-guarantee language."""

    evidence = card.evidence[0]
    if question_id == "why_recommended":
        return card.explanation_ko
    if question_id == "evidence_detail":
        return (f"‘{evidence.ingredient_name}’ 근거 요약: {evidence.summary_ko}",)
    if question_id == "limitations":
        if evidence.limitations:
            return tuple(f"근거 한계: {value}" for value in evidence.limitations[:2])
        return ("성분 근거이므로 완제품 효과를 보장하지 않습니다.",)
    observed = card.price_observed_at.isoformat()
    return (
        f"수집 당시 관측 가격은 {card.price:,}원입니다.",
        f"관측 시각은 {observed}이며 현재 가격·재고·배송을 보장하지 않습니다.",
    )


def register_follow_up_route(app: Flask, store: FollowUpStore) -> None:
    """Attach the single strict follow-up endpoint to the existing Flask app."""

    @app.post("/api/explanation/follow-up")
    def explanation_follow_up() -> tuple[Response, int] | Response:
        if not request.is_json:
            return _error("JSON 요청만 허용됩니다.", 415, "json_required")
        try:
            query = FollowUpRequest.model_validate(request.get_json(silent=False))
        except (BadRequest, UnsupportedMediaType, ValidationError):
            return _error("후속 질문 형식이 올바르지 않습니다.", 400, "invalid_follow_up")
        try:
            return jsonify(store.answer(query).model_dump(mode="json"))
        except FollowUpLookupError as error:
            if error.reason == "product_not_in_context":
                return _error("현재 추천에 없는 상품입니다.", 404, error.reason)
            return _error("후속 질문 가능 시간이 지났습니다.", 410, error.reason)


def _error(message: str, status_code: int, reason: str) -> tuple[Response, int]:
    """Return a stable error without reflecting the token or request body."""

    return jsonify(status="error", message=message, reasons=[reason]), status_code


__all__ = [
    "FollowUpAnswer",
    "FollowUpContext",
    "FollowUpRequest",
    "FollowUpStore",
    "register_follow_up_route",
]
