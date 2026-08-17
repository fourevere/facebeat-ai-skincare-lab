"""Validated browser and Ollama contracts for DB-grounded chat."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr

REFUSAL = "DB에서 확인 가능한 근거가 없어 답변할 수 없습니다."
ProductId = Annotated[StrictStr, Field(min_length=1, max_length=64)]
EvidenceId = Annotated[StrictStr, Field(min_length=1, max_length=180)]
Intent = Literal[
    "product_overview",
    "price",
    "ingredients",
    "usage",
    "precautions",
    "evidence",
    "unsupported",
]


class _Model(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        str_strip_whitespace=True,
        hide_input_in_errors=True,
    )


class ChatRequest(_Model):
    message: Annotated[StrictStr, Field(min_length=1, max_length=500)]
    context_product_ids: Annotated[tuple[ProductId, ...], Field(max_length=3)] = ()


class ChatPlan(_Model):
    """Ollama may select IDs and an intent, but may not write an answer."""

    intent: Intent
    product_ids: Annotated[tuple[ProductId, ...], Field(max_length=3)] = ()
    evidence_ids: Annotated[tuple[EvidenceId, ...], Field(max_length=3)] = ()


class ChatSource(_Model):
    label: StrictStr
    url: StrictStr


class ChatResponse(_Model):
    status: Literal["ready", "unsupported"]
    message: StrictStr
    sources: tuple[ChatSource, ...] = ()


__all__ = [
    "ChatPlan",
    "ChatRequest",
    "ChatResponse",
    "ChatSource",
    "REFUSAL",
]
