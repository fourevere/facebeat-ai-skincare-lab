"""Small, versioned output contract for the final rule recommender."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from typing_extensions import Self

import yaml
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, HttpUrl, model_validator

from cosmetic.common.paths import CONFIG_DIR

G5_POLICY_VERSION = "g5-recommender-policy-1.0.0"
G5_OUTPUT_VERSION = "g5-recommendation-1.0"
G5_POLICY_FILE = CONFIG_DIR / "g5_recommender.yaml"


class _FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class G5ExplanationPolicy(_FrozenModel):
    allowed_review_statuses: tuple[Literal["source_checked", "approved"], ...]
    max_evidence_per_product: int = Field(ge=1, le=5)
    require_positive_contribution: Literal[True]


class G5Policy(_FrozenModel):
    contract_version: Literal[G5_POLICY_VERSION]
    top_n_total: Literal[3]
    all_routine_groups: tuple[Literal["toner", "serum", "moisturizer"], ...]
    selected_group_limit: Literal[3]
    max_per_brand: int = Field(ge=1, le=3)
    strict_budget: Literal[True]
    allow_category_backfill: Literal[False]
    tie_break: tuple[
        Literal["score_desc", "labeled_ratio_desc", "product_id_asc"], ...
    ]
    explanation: G5ExplanationPolicy

    @model_validator(mode="after")
    def _fixed_demo_policy(self) -> Self:
        if self.all_routine_groups != ("toner", "serum", "moisturizer"):
            raise ValueError("all routine must allocate toner, serum, moisturizer in order")
        if self.tie_break != (
            "score_desc",
            "labeled_ratio_desc",
            "product_id_asc",
        ):
            raise ValueError("unsupported G5 tie-break")
        if not self.explanation.allowed_review_statuses:
            raise ValueError("at least one explanation review status is required")
        return self


@lru_cache(maxsize=4)
def load_g5_policy(path: Path | None = None) -> G5Policy:
    target = path or G5_POLICY_FILE
    return G5Policy.model_validate(yaml.safe_load(target.read_text(encoding="utf-8")))


class ExplanationEvidence(_FrozenModel):
    evidence_id: str = Field(min_length=1)
    ingredient_key: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    position: int = Field(ge=1)
    axis: Literal[
        "oiliness", "redness", "acne", "sensitivity", "pore", "pigment", "aging"
    ]
    positive_contribution: float = Field(gt=0.0)
    review_status: Literal["source_checked", "approved"]
    evidence_summary: str = Field(min_length=1)
    evidence_urls: tuple[HttpUrl, ...] = Field(min_length=1)
    limitations: tuple[str, ...] = ()


class G5RecommendedProduct(_FrozenModel):
    rank: int = Field(ge=1, le=3)
    product_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    brand: str
    category: str = Field(min_length=1)
    group: Literal["toner", "serum", "moisturizer"]
    price: int = Field(ge=0)
    price_observed_at: AwareDatetime
    url: HttpUrl
    image_url: HttpUrl | None = None
    usage_raw: str | None = None
    precautions_raw: str | None = None
    score: float
    labeled_ratio: float = Field(ge=0.0, le=1.0)
    evidence: tuple[ExplanationEvidence, ...] = Field(min_length=1, max_length=5)


class G5Recommendation(_FrozenModel):
    contract_version: Literal[G5_OUTPUT_VERSION] = G5_OUTPUT_VERSION
    status: Literal["ready", "no_candidates"]
    items: tuple[G5RecommendedProduct, ...] = Field(default=(), max_length=3)
    applied_filters: tuple[str, ...] = ()
    candidates_before: int = Field(ge=0)
    candidates_after: int = Field(ge=0)
    warnings: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _status_matches_items(self) -> Self:
        if self.status == "ready" and not self.items:
            raise ValueError("ready recommendation must contain at least one item")
        if self.status == "no_candidates" and self.items:
            raise ValueError("no_candidates recommendation cannot contain items")
        if tuple(item.rank for item in self.items) != tuple(range(1, len(self.items) + 1)):
            raise ValueError("product ranks must be contiguous from one")
        if len({item.product_id for item in self.items}) != len(self.items):
            raise ValueError("recommended product IDs must be unique")
        return self
