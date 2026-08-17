"""Fail-closed DB-grounded chat for the browser UI."""

from __future__ import annotations

import hashlib
import json
import re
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
from cosmetic.web.db_chat_render import render_plan, validate_plan


STOP_WORDS = {
    "가격", "상품", "제품", "추천", "성분", "사용법", "주의사항", "근거",
    "알려줘", "궁금해", "어떻게", "무엇", "현재", "이거", "저거",
}

BLOCKED_QUESTION_WORDS = (
    "치료", "완치", "진단", "처방", "의학", "질병", "병원", "피부과",
    "임신", "수유", "알레르기", "안전한가", "부작용",
)

INTENT_WORDS = {
    "product_overview": ("상품 정보", "제품 정보", "상품명", "제품명", "브랜드", "카테고리"),
    "price": ("가격", "얼마", "금액"),
    "ingredients": ("전성분", "성분표", "들어있"),
    "usage": ("사용법", "사용 방법", "어떻게 써", "바르는 법"),
    "precautions": ("주의사항", "사용상 주의", "주의할 점"),
    "evidence": ("근거", "추천 이유", "왜 추천", "성분 이유"),
}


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


def _tokens(question: str) -> tuple[str, ...]:
    values = re.findall(r"[0-9A-Za-z가-힣]{2,}", question)
    return tuple(dict.fromkeys(value for value in values if value not in STOP_WORDS))[:6]


def _allowed_intents(question: str) -> frozenset[str]:
    if any(word in question for word in BLOCKED_QUESTION_WORDS):
        return frozenset()
    return frozenset(
        intent
        for intent, words in INTENT_WORDS.items()
        if any(word in question for word in words)
    )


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

    @staticmethod
    def _product_select() -> str:
        return (
            "SELECT product_id,name,brand,category,"
            "COALESCE(price_sale,price_original) AS price,price_observed_at,url,"
            "ingredients_raw,usage_raw,precautions_raw FROM products"
        )

    def _products(
        self,
        connection: sqlite3.Connection,
        question: str,
        context_ids: tuple[str, ...],
    ) -> list[dict[str, object]]:
        rows: dict[str, sqlite3.Row] = {}
        if context_ids:
            marks = ",".join("?" for _ in context_ids)
            query = self._product_select() + f" WHERE product_id IN ({marks})"
            for row in connection.execute(query, context_ids):
                rows[str(row["product_id"])] = row

        tokens = _tokens(question)
        if tokens:
            clauses: list[str] = []
            parameters: list[str] = []
            for token in tokens:
                clauses.append(
                    "(name LIKE ? OR brand LIKE ? OR category LIKE ? OR ingredients_raw LIKE ?)"
                )
                parameters.extend([f"%{token}%"] * 4)
            query = self._product_select() + " WHERE " + " OR ".join(clauses) + " LIMIT 8"
            for row in connection.execute(query, parameters):
                rows.setdefault(str(row["product_id"]), row)

        ordered = [rows[value] for value in context_ids if value in rows]
        ordered.extend(row for key, row in rows.items() if key not in context_ids)
        return [dict(row) for row in ordered[:8]]

    @staticmethod
    def _evidence(
        connection: sqlite3.Connection,
        product_ids: tuple[str, ...],
    ) -> list[dict[str, object]]:
        if not product_ids:
            return []
        marks = ",".join("?" for _ in product_ids)
        query = (
            "SELECT pi.product_id,il.ingredient_key,il.korean_name,il.role,"
            "il.revision_id,il.evidence_summary,il.evidence_urls_json,il.note "
            "FROM product_ingredients pi JOIN ingredients i USING(observed_key) "
            "JOIN ingredient_labels il ON il.ingredient_key="
            "COALESCE(i.canonical_key,i.observed_key) "
            f"WHERE pi.product_id IN ({marks}) AND il.review_status='source_checked' "
            "ORDER BY pi.product_id,pi.position LIMIT 32"
        )
        result: list[dict[str, object]] = []
        seen: set[str] = set()
        for row in connection.execute(query, product_ids):
            evidence_id = (
                f"{row['product_id']}:{row['ingredient_key']}:{row['revision_id']}"
            )
            if evidence_id in seen:
                continue
            seen.add(evidence_id)
            item = dict(row)
            item["evidence_id"] = evidence_id
            item["source_urls"] = json.loads(str(item.pop("evidence_urls_json")))
            result.append(item)
        return result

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
            allowed_intents = _allowed_intents(request.message)
            if not allowed_intents:
                return ChatResponse(status="unsupported", message=REFUSAL)
            with self._connect() as connection:
                products = self._products(
                    connection,
                    request.message,
                    request.context_product_ids,
                )
                if not products:
                    return ChatResponse(status="unsupported", message=REFUSAL)
                product_ids = tuple(str(row["product_id"]) for row in products)
                evidence = self._evidence(connection, product_ids)
            plan = self._select_plan(request.message, products, evidence)
            if not validate_plan(plan, products, evidence, allowed_intents):
                return ChatResponse(status="unsupported", message=REFUSAL)
            return render_plan(plan, products, evidence)
        except Exception:
            return ChatResponse(status="unsupported", message=REFUSAL)


__all__ = ["ChatRequest", "ChatResponse", "DatabaseChatService", "REFUSAL"]
