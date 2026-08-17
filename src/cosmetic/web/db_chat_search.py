"""Read-only exact and fuzzy product retrieval for DB-grounded chat."""

from __future__ import annotations

import json
import re
import sqlite3
from difflib import SequenceMatcher

STOP_WORDS = {
    "가격", "상품", "제품", "추천", "성분", "사용법", "주의사항", "근거",
    "화장품", "알려줘", "궁금해", "어떻게", "무엇", "현재", "이거", "저거",
    "큰거", "큰 것", "정도", "대충",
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


def tokens(question: str) -> tuple[str, ...]:
    values = re.findall(r"[0-9A-Za-z가-힣]{2,}", question)
    return tuple(dict.fromkeys(value for value in values if value not in STOP_WORDS))[:6]


def allowed_intents(question: str, has_context: bool = False) -> frozenset[str]:
    if any(word in question for word in BLOCKED_QUESTION_WORDS):
        return frozenset()
    intents = frozenset(
        intent
        for intent, words in INTENT_WORDS.items()
        if any(word in question for word in words)
    )
    if intents:
        return intents
    if has_context and "추천" in question:
        return frozenset({"product_overview"})
    return frozenset({"product_overview"}) if tokens(question) else frozenset()


def _normalized(value: object) -> str:
    return re.sub(r"[^0-9a-z가-힣]", "", str(value).lower())


def _name_score(question: str, row: sqlite3.Row) -> float:
    query = _normalized("".join(tokens(question))) or _normalized(question)
    name = _normalized(row["name"])
    brand = _normalized(row["brand"])
    if not query or not name:
        return 0.0
    combined = brand + name
    containment = 1.0 if name in query or query in name else 0.0
    ratio = SequenceMatcher(None, query, combined).ratio()
    parts = tokens(question)
    coverage = sum(1 for part in parts if _normalized(part) in combined) / max(1, len(parts))
    return max(containment, ratio * 0.72 + coverage * 0.28)


def _product_select() -> str:
    return (
        "SELECT product_id,name,brand,category,"
        "COALESCE(price_sale,price_original) AS price,price_observed_at,url,"
        "ingredients_raw,usage_raw,precautions_raw FROM products"
    )


def retrieve_products(
    connection: sqlite3.Connection,
    question: str,
    context_ids: tuple[str, ...],
) -> list[dict[str, object]]:
    rows: dict[str, sqlite3.Row] = {}
    fuzzy_ids: list[str] = []
    if context_ids:
        marks = ",".join("?" for _ in context_ids)
        for row in connection.execute(
            _product_select() + f" WHERE product_id IN ({marks})", context_ids
        ):
            rows[str(row["product_id"])] = row
        # Result-screen selection is a hard scope, not a fuzzy-search hint.
        return [dict(rows[value]) for value in context_ids if value in rows]

    parts = tokens(question)
    if parts:
        clauses: list[str] = []
        parameters: list[str] = []
        for part in parts:
            clauses.append("(name LIKE ? OR brand LIKE ? OR category LIKE ? OR ingredients_raw LIKE ?)")
            parameters.extend([f"%{part}%"] * 4)
        query = _product_select() + " WHERE " + " OR ".join(clauses) + " LIMIT 8"
        for row in connection.execute(query, parameters):
            rows.setdefault(str(row["product_id"]), row)

        scored = sorted(
            (
                (_name_score(question, row), str(row["product_id"]))
                for row in connection.execute("SELECT product_id,name,brand FROM products")
            ),
            reverse=True,
        )
        fuzzy_ids = [product_id for score, product_id in scored[:8] if score >= 0.24]
        missing = [product_id for product_id in fuzzy_ids if product_id not in rows]
        if missing:
            marks = ",".join("?" for _ in missing)
            for row in connection.execute(
                _product_select() + f" WHERE product_id IN ({marks})", missing
            ):
                rows.setdefault(str(row["product_id"]), row)

    ordered = [rows[value] for value in context_ids if value in rows]
    ordered.extend(rows[value] for value in fuzzy_ids if value in rows and value not in context_ids)
    used = {*context_ids, *fuzzy_ids}
    ordered.extend(row for key, row in rows.items() if key not in used)
    return [dict(row) for row in ordered[:8]]


def retrieve_evidence(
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
        "JOIN ingredient_labels il ON il.ingredient_key=COALESCE(i.canonical_key,i.observed_key) "
        f"WHERE pi.product_id IN ({marks}) AND il.review_status='source_checked' "
        "ORDER BY pi.product_id,pi.position LIMIT 32"
    )
    result: list[dict[str, object]] = []
    seen: set[str] = set()
    for row in connection.execute(query, product_ids):
        evidence_id = f"{row['product_id']}:{row['ingredient_key']}:{row['revision_id']}"
        if evidence_id in seen:
            continue
        seen.add(evidence_id)
        item = dict(row)
        item["evidence_id"] = evidence_id
        item["source_urls"] = json.loads(str(item.pop("evidence_urls_json")))
        result.append(item)
    return result


__all__ = ["allowed_intents", "retrieve_evidence", "retrieve_products"]
