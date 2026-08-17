"""Fail-closed DB-grounded chat for the browser UI."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import httpx

from cosmetic.common.paths import PROCESSED_DATA_DIR
from cosmetic.rag.generate import OllamaPolicy, load_ollama_policy
from cosmetic.web.db_chat_contracts import (
    ChatPlan,
    ChatRequest,
    ChatResponse,
    REFUSAL,
)
from cosmetic.web.db_chat_render import fallback_plan, render_plan, validate_plan
from cosmetic.web.db_chat_search import (
    allowed_intents,
    retrieve_evidence,
    retrieve_products,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _database_from_manifest(manifest_path: Path) -> Path:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "DONE" or manifest.get("read_only_load") is not True:
        raise ValueError("catalog runtime is not approved for read-only serving")
    database = manifest_path.with_name(str(manifest["database_file"])).resolve()
    database.relative_to(manifest_path.parent.resolve())
    if _sha256(database) != manifest.get("database_sha256"):
        raise ValueError("catalog SQLite SHA mismatch")
    return database


class DatabaseChatService:
    """Retrieve DB rows, ask Ollama for IDs, then render only retrieved values."""

    def __init__(
        self,
        manifest_path: Path | None = None,
        policy: OllamaPolicy | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        manifest = manifest_path or PROCESSED_DATA_DIR / "catalog.runtime.json"
        self.database = _database_from_manifest(manifest.resolve())
        self.policy = policy or load_ollama_policy()
        self.client = client or httpx.Client()
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            f"{self.database.as_uri()}?mode=ro&immutable=1",
            uri=True,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        return connection

    def _select_plan(
        self,
        question: str,
        products: list[dict[str, object]],
        evidence: list[dict[str, object]],
    ) -> ChatPlan:
        allowlist = {
            "question": question,
            "products": [
                {
                    "product_id": row["product_id"],
                    "name": row["name"],
                    "brand": row["brand"],
                    "category": row["category"],
                }
                for row in products
            ],
            "evidence": [
                {
                    "evidence_id": row["evidence_id"],
                    "product_id": row["product_id"],
                    "ingredient_name": row["korean_name"],
                }
                for row in evidence
            ],
        }
        payload = {
            "model": self.policy.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "당신은 DB allowlist ID 선택기입니다. 답변 문장을 만들지 마세요. "
                        "질문에 필요한 intent와 제공된 ID만 JSON으로 선택하세요. "
                        "의학·치료·일반상식 질문 또는 근거가 없으면 unsupported를 선택하세요."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(allowlist, ensure_ascii=False, separators=(",", ":")),
                },
            ],
            "stream": False,
            "format": ChatPlan.model_json_schema(),
            "options": {"temperature": 0, "num_ctx": self.policy.num_ctx},
            "keep_alive": self.policy.keep_alive,
        }
        response = self.client.post(
            self.policy.endpoint,
            json=payload,
            timeout=self.policy.timeout_seconds,
        )
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict) or body.get("done") is not True:
            raise ValueError("incomplete Ollama response")
        message = body.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("missing Ollama plan")
        return ChatPlan.model_validate_json(message["content"])

    def answer(self, request: ChatRequest) -> ChatResponse:
        """Fail closed whenever retrieval, planning, or validation is incomplete."""

        try:
            intent_allowlist = allowed_intents(
                request.message,
                has_context=bool(request.context_product_ids),
            )
            if not intent_allowlist:
                return ChatResponse(status="unsupported", message=REFUSAL)
            with self._connect() as connection:
                products = retrieve_products(
                    connection,
                    request.message,
                    request.context_product_ids,
                )
                if not products:
                    return ChatResponse(status="unsupported", message=REFUSAL)
                product_ids = tuple(str(row["product_id"]) for row in products)
                evidence = retrieve_evidence(connection, product_ids)
            try:
                plan = self._select_plan(request.message, products, evidence)
            except Exception:
                plan = fallback_plan(
                    request.message,
                    intent_allowlist,
                    products,
                    evidence,
                    bool(request.context_product_ids),
                )
            if not validate_plan(plan, products, evidence, intent_allowlist):
                plan = fallback_plan(
                    request.message,
                    intent_allowlist,
                    products,
                    evidence,
                    bool(request.context_product_ids),
                )
            if not validate_plan(plan, products, evidence, intent_allowlist):
                return ChatResponse(status="unsupported", message=REFUSAL)
            return render_plan(plan, products, evidence)
        except Exception:
            return ChatResponse(status="unsupported", message=REFUSAL)


__all__ = ["ChatRequest", "ChatResponse", "DatabaseChatService", "REFUSAL"]
