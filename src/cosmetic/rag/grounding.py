"""Allowlist validation between a G5 result and a G6 explanation plan."""

from __future__ import annotations

from cosmetic.rag.schema import ExplanationChoice, ExplanationPlan
from cosmetic.recommender.g5_contract import G5Recommendation


def validate_grounding(
    recommendation: G5Recommendation,
    plan: ExplanationPlan,
) -> ExplanationPlan:
    """Reject every product/evidence selection not supplied by G5."""

    expected_products = tuple(item.product_id for item in recommendation.items)
    actual_products = tuple(item.product_id for item in plan.items)
    if actual_products != expected_products:
        raise ValueError("explanation plan must preserve the exact G5 product order")

    by_product = {item.product_id: item for item in recommendation.items}
    for choice in plan.items:
        product = by_product[choice.product_id]
        evidence = {item.evidence_id: item for item in product.evidence}
        if not set(choice.evidence_ids) <= set(evidence):
            raise ValueError("explanation plan contains an unknown or wrong-product evidence ID")
        for evidence_id in choice.evidence_ids:
            item = evidence[evidence_id]
            if item.review_status != "source_checked":
                raise ValueError("explanation evidence is not allowed for user-facing text")
            if item.positive_contribution <= 0:
                raise ValueError("explanation evidence must have positive contribution")
            if not item.limitations:
                raise ValueError("explanation evidence must disclose at least one limitation")
    return plan


def deterministic_fallback_plan(
    recommendation: G5Recommendation,
) -> ExplanationPlan:
    """Use G5's already deterministic evidence order without calling a model."""

    return ExplanationPlan(
        items=tuple(
            ExplanationChoice(
                product_id=item.product_id,
                evidence_ids=(item.evidence[0].evidence_id,),
                template_id="evidence_brief_with_limit_v1",
            )
            for item in recommendation.items
        )
    )
