"""Small localhost Ollama client for fact-free structured explanation plans."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cosmetic.common.paths import CONFIG_DIR
from cosmetic.rag.schema import ExplanationPlan
from cosmetic.recommender.g5_contract import G5Recommendation

EXPLANATION_CONFIG = CONFIG_DIR / "explanation.yaml"


class OllamaPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_version: Literal["ollama-explanation-policy-1.1.0"]
    endpoint: str
    model: Literal["gemma3:4b"]
    timeout_seconds: float = Field(gt=0.0, le=120.0)
    retries: Literal[1]
    temperature: Literal[0]
    num_ctx: int = Field(ge=512, le=4096)
    keep_alive: str = Field(pattern=r"^[0-9]+[smh]$")
    max_evidence_per_product: Literal[1]
    template_ids: tuple[Literal["evidence_brief_with_limit_v1"], ...]

    @model_validator(mode="after")
    def _local_chat_only(self) -> "OllamaPolicy":
        parsed = urlsplit(self.endpoint)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.port != 11434
            or parsed.path != "/api/chat"
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Ollama endpoint must be an uncredentialed localhost /api/chat URL")
        if self.template_ids != ("evidence_brief_with_limit_v1",):
            raise ValueError("unsupported explanation templates")
        return self


@lru_cache(maxsize=4)
def load_ollama_policy(path: Path | None = None) -> OllamaPolicy:
    target = path or EXPLANATION_CONFIG
    return OllamaPolicy.model_validate(yaml.safe_load(target.read_text(encoding="utf-8")))


def _prompt(recommendation: G5Recommendation, policy: OllamaPolicy) -> str:
    """Include only allowlisted IDs and reviewed text, never user or product facts."""

    evidence_payload = [
        {
            "product_id": product.product_id,
            "allowed_evidence": [
                {
                    "evidence_id": evidence.evidence_id,
                    "summary_ko": evidence.evidence_summary,
                    "limitations": list(evidence.limitations),
                }
                for evidence in product.evidence[: policy.max_evidence_per_product]
            ],
        }
        for product in recommendation.items
    ]
    schema = ExplanationPlan.model_json_schema()
    return (
        "아래 allowlist에서 제품별 근거 ID 하나만 고르세요. "
        "제품을 추가·삭제·재정렬하거나 새 사실·문장을 만들지 마세요. "
        "template_id는 evidence_brief_with_limit_v1만 사용하세요.\n"
        "JSON schema: "
        + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        + "\nAllowlist: "
        + json.dumps(evidence_payload, ensure_ascii=False, separators=(",", ":"))
    )


class OllamaExplanationClient:
    """Generate a plan; grounding and fallback remain explicit caller steps."""

    def __init__(
        self,
        policy: OllamaPolicy | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.policy = policy or load_ollama_policy()
        self.client = client or httpx.Client()
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "OllamaExplanationClient":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _request_payload(self, recommendation: G5Recommendation) -> dict[str, Any]:
        return {
            "model": self.policy.model,
            "messages": [
                {
                    "role": "system",
                    "content": "당신은 허용된 ID만 정렬하는 JSON planner입니다.",
                },
                {"role": "user", "content": _prompt(recommendation, self.policy)},
            ],
            "stream": False,
            "format": ExplanationPlan.model_json_schema(),
            "options": {
                "temperature": self.policy.temperature,
                "num_ctx": self.policy.num_ctx,
            },
            "keep_alive": self.policy.keep_alive,
        }

    def generate(self, recommendation: G5Recommendation) -> ExplanationPlan:
        response = self.client.post(
            self.policy.endpoint,
            json=self._request_payload(recommendation),
            timeout=self.policy.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("done") is not True:
            raise ValueError("Ollama response is not complete")
        message = payload.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Ollama response has no message content")
        return ExplanationPlan.model_validate_json(message["content"])
