"""Validated request contract for the current Olive Young review cursor API.

The crawler uses one-based page ordinals for checkpoints and raw filenames.
The API itself expects ``page=0`` only on the first request; continuation
requests omit ``page`` and carry the three cursor values returned by the
previous response.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


_PRODUCT_ID_PATTERN = r"^[A-Z][0-9]{12}$"
_INITIAL_KEYS = frozenset({"goodsNumber", "page", "reviewType", "size", "sortType"})
_CONTINUATION_KEYS = frozenset(
    {
        "goodsNumber",
        "reviewType",
        "size",
        "sortType",
        "cursorId",
        "cursorScore",
        "cursorCount",
    }
)


class ReviewRequestContract(BaseModel):
    """Immutable HAR-observed constants for recent review requests."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    contract_version: Literal["oliveyoung-review-cursor-v1"] = (
        "oliveyoung-review-cursor-v1"
    )
    review_type: Literal["ALL"] = "ALL"
    page_size: Literal[10] = 10
    sort_type: Literal["DATETIME_DESC"] = "DATETIME_DESC"
    initial_api_page: Literal[0] = 0


class ReviewContinuation(BaseModel):
    """The complete cursor triple required for exactly one next request."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    cursor_id: Any
    cursor_score: Any
    cursor_count: int | None = Field(default=None, ge=0)

    @field_validator("cursor_id")
    @classmethod
    def require_cursor_value(cls, value: Any) -> Any:
        if value is None:
            raise ValueError("continuation cursor values must not be null")
        return value


class _InitialReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, populate_by_name=False)

    goods_number: str = Field(alias="goodsNumber", pattern=_PRODUCT_ID_PATTERN)
    page: Literal[0]
    review_type: Literal["ALL"] = Field(alias="reviewType")
    size: Literal[10]
    sort_type: Literal["DATETIME_DESC"] = Field(alias="sortType")


class _ContinuationReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, populate_by_name=False)

    goods_number: str = Field(alias="goodsNumber", pattern=_PRODUCT_ID_PATTERN)
    review_type: Literal["ALL"] = Field(alias="reviewType")
    size: Literal[10]
    sort_type: Literal["DATETIME_DESC"] = Field(alias="sortType")
    cursor_id: Any = Field(alias="cursorId")
    cursor_score: Any = Field(alias="cursorScore")
    cursor_count: int | None = Field(alias="cursorCount", ge=0)

    @field_validator("cursor_id")
    @classmethod
    def require_cursor_value(cls, value: Any) -> Any:
        if value is None:
            raise ValueError("continuation cursor values must not be null")
        return value


DEFAULT_REVIEW_REQUEST_CONTRACT = ReviewRequestContract()


def _exact_keys(payload: Mapping[str, Any], expected: frozenset[str]) -> None:
    actual = frozenset(str(key) for key in payload)
    if actual == expected:
        return
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    raise ValueError(
        "review request keys do not match the observed contract: "
        f"missing={missing}, unexpected={unexpected}"
    )


def validate_review_request(
    payload: Mapping[str, Any],
    *,
    contract: ReviewRequestContract = DEFAULT_REVIEW_REQUEST_CONTRACT,
) -> dict[str, Any]:
    """Validate exact initial/continuation keys and return a canonical payload."""

    if not isinstance(payload, Mapping):
        raise TypeError("review request payload must be a mapping")

    if "page" in payload:
        _exact_keys(payload, _INITIAL_KEYS)
        request = _InitialReviewRequest.model_validate(dict(payload))
    else:
        _exact_keys(payload, _CONTINUATION_KEYS)
        request = _ContinuationReviewRequest.model_validate(dict(payload))

    canonical = request.model_dump(by_alias=True)
    fixed_values = {
        "reviewType": contract.review_type,
        "size": contract.page_size,
        "sortType": contract.sort_type,
    }
    for key, expected in fixed_values.items():
        if canonical[key] != expected:
            raise ValueError(f"review request {key} does not match the active contract")
    if "page" in canonical and canonical["page"] != contract.initial_api_page:
        raise ValueError("initial review request page does not match the active contract")
    return canonical


def build_review_request(
    product_id: str,
    page: int,
    cursor_id: Any,
    score: Any,
    count: int | None,
    *,
    contract: ReviewRequestContract = DEFAULT_REVIEW_REQUEST_CONTRACT,
) -> dict[str, Any]:
    """Build page ``1`` or a continuation request from checkpoint cursor state.

    ``page`` is the one-based raw/checkpoint page, not the API's initial
    ``page`` value.  Page 1 requires no cursor values.  Page 2 and later
    require the complete ``(cursor_id, score, count)`` triple.
    """

    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ValueError("review checkpoint page must be an integer >= 1")

    common = {
        "goodsNumber": product_id,
        "reviewType": contract.review_type,
        "size": contract.page_size,
        "sortType": contract.sort_type,
    }
    cursor_values = (cursor_id, score, count)
    if page == 1:
        if any(value is not None for value in cursor_values):
            raise ValueError("the first review request must not contain cursor values")
        payload = {
            "goodsNumber": product_id,
            "page": contract.initial_api_page,
            "reviewType": contract.review_type,
            "size": contract.page_size,
            "sortType": contract.sort_type,
        }
    else:
        # The current UI includes all three continuation keys, while the HAR
        # shows cursorScore/cursorCount may legitimately be JSON null.
        if cursor_id is None:
            raise ValueError("continuation review requests require cursorId")
        payload = {
            **common,
            "cursorId": cursor_id,
            "cursorScore": score,
            "cursorCount": count,
        }
    return validate_review_request(payload, contract=contract)


def continuation_from_response(body: Mapping[str, Any]) -> ReviewContinuation | None:
    """Extract a next-cursor triple, failing closed when ``hasNext`` is incomplete."""

    if not isinstance(body, Mapping):
        raise TypeError("review response body must be a mapping")
    data = body.get("data")
    if not isinstance(data, Mapping):
        raise ValueError("review response data must be a mapping")
    if "hasNext" not in data:
        raise ValueError("review response is missing required hasNext")
    has_next = data.get("hasNext")
    if not isinstance(has_next, bool):
        raise ValueError("review response hasNext must be a boolean")
    if not has_next:
        return None

    required = ("nextCursorId", "nextCursorScore", "nextCursorCount")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"review continuation is incomplete: missing={missing}")
    if data["nextCursorId"] is None:
        raise ValueError("review continuation nextCursorId must not be null")
    return ReviewContinuation(
        cursor_id=data["nextCursorId"],
        cursor_score=data["nextCursorScore"],
        cursor_count=data["nextCursorCount"],
    )


def build_continuation_request(
    product_id: str,
    page: int,
    continuation: ReviewContinuation,
    *,
    contract: ReviewRequestContract = DEFAULT_REVIEW_REQUEST_CONTRACT,
) -> dict[str, Any]:
    """Build a continuation payload from a validated response cursor."""

    if page <= 1:
        raise ValueError("a continuation request must use checkpoint page >= 2")
    return build_review_request(
        product_id,
        page,
        continuation.cursor_id,
        continuation.cursor_score,
        continuation.cursor_count,
        contract=contract,
    )
