"""Deterministically assemble user-facing cards from G5 facts and G6 IDs."""

from __future__ import annotations

from typing import Literal

from typing_extensions import Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, HttpUrl, model_validator

from cosmetic.rag.grounding import validate_grounding
from cosmetic.rag.schema import ExplanationPlan
from cosmetic.recommender.g5_contract import G5Recommendation


class _ResponseModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class EvidenceDisplay(_ResponseModel):
    evidence_id: str
    ingredient_name: str
    axis: str
    summary_ko: str
    limitations: tuple[str, ...]
    source_urls: tuple[HttpUrl, ...]


class ExplanationProductCard(_ResponseModel):
    rank: int = Field(ge=1, le=3)
    product_id: str
    name: str
    brand: str
    category: str
    group: Literal["toner", "serum", "moisturizer"]
    price: int = Field(ge=0)
    price_observed_at: AwareDatetime
    url: HttpUrl
    image_url: HttpUrl | None
    usage_raw: str | None
    precautions_raw: str | None
    score: float
    explanation_ko: tuple[str, ...] = Field(min_length=1, max_length=1)
    evidence: tuple[EvidenceDisplay, ...] = Field(min_length=1, max_length=1)


class ExplanationResponse(_ResponseModel):
    contract_version: Literal["explanation-response-1.1"] = "explanation-response-1.1"
    status: Literal["ready", "no_candidates"]
    items: tuple[ExplanationProductCard, ...] = Field(default=(), max_length=3)
    fallback_used: bool
    applied_filters: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    notices: tuple[str, ...]

    @model_validator(mode="after")
    def _status_matches_items(self) -> Self:
        if self.status == "ready" and not self.items:
            raise ValueError("ready explanation must have product cards")
        if self.status == "no_candidates" and self.items:
            raise ValueError("no_candidates explanation cannot have product cards")
        return self


NOTICES = (
    "이 결과는 화장품 내부 시연용 추천이며 의료 진단·치료 또는 안전 보장이 아닙니다.",
    "가격은 수집 당시 표시 가격이며 현재 가격·재고·배송을 보장하지 않습니다.",
    "source_checked는 내부 근거 검수 상태이며 전문가·임상 승인을 뜻하지 않습니다.",
)

AXIS_LABELS = {
    "oiliness": "유분·건조 적합 방향",
    "redness": "붉은기 적합 방향",
    "acne": "여드름 경향 적합 방향",
    "sensitivity": "민감 반응 적합 방향",
    "pore": "모공 적합 방향",
    "pigment": "색소침착 적합 방향",
    "aging": "노화 징후 적합 방향",
}


def assemble_response(
    recommendation: G5Recommendation,
    plan: ExplanationPlan,
    *,
    fallback_used: bool = False,
    warnings: tuple[str, ...] = (),
) -> ExplanationResponse:
    """Copy product facts exactly and render reviewed evidence with fixed prose."""

    validate_grounding(recommendation, plan)
    if recommendation.status == "no_candidates":
        return ExplanationResponse(
            status="no_candidates",
            fallback_used=fallback_used,
            applied_filters=recommendation.applied_filters,
            warnings=tuple(dict.fromkeys((*recommendation.warnings, *warnings))),
            notices=NOTICES,
        )

    choices = {choice.product_id: choice for choice in plan.items}
    cards: list[ExplanationProductCard] = []
    for product in recommendation.items:
        choice = choices[product.product_id]
        by_id = {item.evidence_id: item for item in product.evidence}
        evidence = tuple(by_id[evidence_id] for evidence_id in choice.evidence_ids)
        displays = tuple(
            EvidenceDisplay(
                evidence_id=item.evidence_id,
                ingredient_name=item.display_name,
                axis=item.axis,
                summary_ko=item.evidence_summary,
                limitations=item.limitations,
                source_urls=item.evidence_urls,
            )
            for item in evidence
        )
        sentences = tuple(
            f"‘{item.display_name}’ 근거가 {AXIS_LABELS[item.axis]} 점수에 반영됐습니다. "
            "성분 근거라 완제품 효과를 보장하지 않습니다."
            for item in evidence
        )
        cards.append(
            ExplanationProductCard(
                rank=product.rank,
                product_id=product.product_id,
                name=product.name,
                brand=product.brand,
                category=product.category,
                group=product.group,
                price=product.price,
                price_observed_at=product.price_observed_at,
                url=product.url,
                image_url=product.image_url,
                usage_raw=product.usage_raw,
                precautions_raw=product.precautions_raw,
                score=product.score,
                explanation_ko=sentences,
                evidence=displays,
            )
        )
    return ExplanationResponse(
        status="ready",
        items=tuple(cards),
        fallback_used=fallback_used,
        applied_filters=recommendation.applied_filters,
        warnings=tuple(dict.fromkeys((*recommendation.warnings, *warnings))),
        notices=NOTICES,
    )
