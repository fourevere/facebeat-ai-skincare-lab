"""Strict structured-output contract for the G6 Ollama planner."""

from __future__ import annotations

from typing import Literal

from typing_extensions import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

EXPLANATION_PLAN_VERSION = "explanation-plan-1.1"
TemplateId = Literal["evidence_brief_with_limit_v1"]


class _PlanModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ExplanationChoice(_PlanModel):
    """The only decision delegated to Gemma: one evidence ID per product."""

    product_id: str = Field(min_length=1)
    evidence_ids: tuple[str, ...] = Field(min_length=1, max_length=1)
    template_id: TemplateId


class ExplanationPlan(_PlanModel):
    """A fact-free plan; prose and product facts are assembled elsewhere."""

    contract_version: Literal[EXPLANATION_PLAN_VERSION] = EXPLANATION_PLAN_VERSION
    items: tuple[ExplanationChoice, ...] = Field(default=(), max_length=3)

    @model_validator(mode="after")
    def _unique_products(self) -> Self:
        product_ids = [item.product_id for item in self.items]
        if len(set(product_ids)) != len(product_ids):
            raise ValueError("plan product IDs must be unique")
        return self
