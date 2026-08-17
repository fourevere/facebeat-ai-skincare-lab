"""Validate a selected DB chat plan and render retrieved values."""

from __future__ import annotations

from cosmetic.web.db_chat_contracts import (
    ChatPlan,
    ChatResponse,
    ChatSource,
    REFUSAL,
)

INTENT_PRIORITY = (
    "evidence",
    "price",
    "ingredients",
    "usage",
    "precautions",
    "product_overview",
)


def fallback_plan(
    question: str,
    allowed_intents: frozenset[str],
    products: list[dict[str, object]],
    evidence: list[dict[str, object]],
    has_context: bool,
) -> ChatPlan:
    """Select retrieved IDs deterministically when Ollama cannot make a valid plan."""

    intent = next((value for value in INTENT_PRIORITY if value in allowed_intents), "unsupported")
    count = 3 if has_context and any(word in question for word in ("현재", "추천")) else 1
    product_ids = tuple(str(row["product_id"]) for row in products[:count])
    evidence_ids: tuple[str, ...] = ()
    if intent == "evidence":
        selected: list[str] = []
        seen_products: set[str] = set()
        for row in evidence:
            product_id = str(row["product_id"])
            if product_id in product_ids and product_id not in seen_products:
                selected.append(str(row["evidence_id"]))
                seen_products.add(product_id)
        evidence_ids = tuple(selected[:3])
    return ChatPlan(intent=intent, product_ids=product_ids, evidence_ids=evidence_ids)


def validate_plan(
    plan: ChatPlan,
    products: list[dict[str, object]],
    evidence: list[dict[str, object]],
    allowed_intents: frozenset[str],
) -> bool:
    if plan.intent == "unsupported" or plan.intent not in allowed_intents:
        return False
    product_ids = {str(row["product_id"]) for row in products}
    if not plan.product_ids or not set(plan.product_ids) <= product_ids:
        return False
    evidence_by_id = {str(row["evidence_id"]): row for row in evidence}
    if not set(plan.evidence_ids) <= set(evidence_by_id):
        return False
    if plan.intent == "evidence":
        if not plan.evidence_ids:
            return False
        return all(
            str(evidence_by_id[value]["product_id"]) in plan.product_ids
            for value in plan.evidence_ids
        )
    return not plan.evidence_ids


def render_plan(
    plan: ChatPlan,
    products: list[dict[str, object]],
    evidence: list[dict[str, object]],
) -> ChatResponse:
    by_product = {str(row["product_id"]): row for row in products}
    by_evidence = {str(row["evidence_id"]): row for row in evidence}
    lines: list[str] = []
    sources: list[ChatSource] = []
    for product_id in plan.product_ids:
        row = by_product[product_id]
        name = str(row["name"])
        if plan.intent == "product_overview":
            lines.append(f"상품명: {name}\n브랜드: {row['brand']}\n카테고리: {row['category']}")
        elif plan.intent == "price" and row["price"] is not None:
            lines.append(
                f"상품명: {name}\n수집 당시 가격: {int(row['price']):,}원\n"
                f"가격 관측일: {row['price_observed_at']}"
            )
        elif plan.intent == "ingredients":
            lines.append(f"상품명: {name}\n전성분 원문: {row['ingredients_raw']}")
        elif plan.intent == "usage" and row["usage_raw"]:
            lines.append(f"상품명: {name}\n사용법 원문: {row['usage_raw']}")
        elif plan.intent == "precautions" and row["precautions_raw"]:
            lines.append(f"상품명: {name}\n주의사항 원문: {row['precautions_raw']}")
        if row["url"]:
            sources.append(ChatSource(label=name, url=str(row["url"])))

    if plan.intent == "evidence":
        lines.clear()
        sources.clear()
        for evidence_id in plan.evidence_ids:
            row = by_evidence[evidence_id]
            lines.append(
                f"성분명: {row['korean_name']}\n근거 요약: {row['evidence_summary']}\n"
                f"근거 한계: {row['note']}"
            )
            for url in row["source_urls"]:
                sources.append(ChatSource(label=str(row["korean_name"]), url=str(url)))

    if not lines:
        return ChatResponse(status="unsupported", message=REFUSAL)
    unique_sources = tuple(dict.fromkeys((item.label, item.url) for item in sources))
    return ChatResponse(
        status="ready",
        message="\n\n".join(lines),
        sources=tuple(ChatSource(label=label, url=url) for label, url in unique_sources),
    )


__all__ = ["fallback_plan", "render_plan", "validate_plan"]
