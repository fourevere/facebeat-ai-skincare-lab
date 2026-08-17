from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from cosmetic.crawlers.oliveyoung.review_contract import (
    ReviewRequestContract,
    build_continuation_request,
    build_review_request,
    continuation_from_response,
    validate_review_request,
)


PRODUCT_ID = "A000000000001"


def test_contract_constants_reject_obsolete_request_values() -> None:
    with pytest.raises(ValidationError):
        ReviewRequestContract(page_size=20)
    with pytest.raises(ValidationError):
        ReviewRequestContract(sort_type="RECENT")
    with pytest.raises(ValidationError):
        ReviewRequestContract(review_type="PHOTO")


def test_first_request_has_only_the_observed_page_keys() -> None:
    payload = build_review_request(PRODUCT_ID, 1, None, None, None)

    assert payload == {
        "goodsNumber": PRODUCT_ID,
        "page": 0,
        "reviewType": "ALL",
        "size": 10,
        "sortType": "DATETIME_DESC",
    }
    assert validate_review_request(payload) == payload


def test_continuation_omits_page_and_requires_cursor_count() -> None:
    payload = build_review_request(PRODUCT_ID, 2, 1001, 0.75, 10)

    assert payload == {
        "goodsNumber": PRODUCT_ID,
        "reviewType": "ALL",
        "size": 10,
        "sortType": "DATETIME_DESC",
        "cursorId": 1001,
        "cursorScore": 0.75,
        "cursorCount": 10,
    }
    assert "page" not in payload
    assert validate_review_request(payload) == payload


@pytest.mark.parametrize(
    ("page", "cursor_id", "score", "count"),
    [
        (1, 1001, 0.75, 10),
        (2, None, 0.75, 10),
    ],
)
def test_builder_fails_on_first_page_cursor_or_incomplete_continuation(
    page: int,
    cursor_id: object,
    score: object,
    count: int | None,
) -> None:
    with pytest.raises(ValueError):
        build_review_request(PRODUCT_ID, page, cursor_id, score, count)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("reviewType", "PHOTO"),
        ("size", 20),
        ("sortType", "RECENT"),
        ("page", 1),
    ],
)
def test_exact_validation_fails_on_contract_value_mismatch(
    field: str,
    bad_value: object,
) -> None:
    payload = build_review_request(PRODUCT_ID, 1, None, None, None)
    changed = deepcopy(payload)
    changed[field] = bad_value

    with pytest.raises((ValidationError, ValueError)):
        validate_review_request(changed)


def test_exact_validation_fails_on_missing_or_extra_keys() -> None:
    continuation = build_review_request(PRODUCT_ID, 2, 1001, 0.75, 10)
    without_count = {key: value for key, value in continuation.items() if key != "cursorCount"}
    with_page = {**continuation, "page": 0}

    with pytest.raises(ValueError, match="missing=.*cursorCount"):
        validate_review_request(without_count)
    with pytest.raises(ValueError, match="unexpected"):
        validate_review_request(with_page)


def test_response_helper_requires_complete_cursor_triple() -> None:
    response = {
        "data": {
            "hasNext": True,
            "nextCursorId": 1001,
            "nextCursorScore": 0.75,
        }
    }

    with pytest.raises(ValueError, match="nextCursorCount"):
        continuation_from_response(response)


def test_response_helper_distinguishes_missing_has_next_from_missing_cursor() -> None:
    with pytest.raises(ValueError, match="missing required hasNext"):
        continuation_from_response({"data": {"goodsReviewList": []}})

    with pytest.raises(ValueError, match="continuation is incomplete.*nextCursorScore"):
        continuation_from_response(
            {
                "data": {
                    "goodsReviewList": [],
                    "hasNext": True,
                    "nextCursorId": 1001,
                    "nextCursorCount": None,
                }
            }
        )


def test_response_helper_rejects_null_next_cursor_id() -> None:
    with pytest.raises(ValueError, match="nextCursorId must not be null"):
        continuation_from_response(
            {
                "data": {
                    "goodsReviewList": [],
                    "hasNext": True,
                    "nextCursorId": None,
                    "nextCursorScore": None,
                    "nextCursorCount": None,
                }
            }
        )


def test_response_helper_builds_exact_next_request_from_synthetic_data() -> None:
    response = {
        "data": {
            "goodsReviewList": [],
            "hasNext": True,
            "nextCursorId": 1001,
            "nextCursorScore": 0.75,
            "nextCursorCount": 10,
        }
    }

    continuation = continuation_from_response(response)
    assert continuation is not None
    payload = build_continuation_request(PRODUCT_ID, 2, continuation)

    assert set(payload) == {
        "goodsNumber",
        "reviewType",
        "size",
        "sortType",
        "cursorId",
        "cursorScore",
        "cursorCount",
    }
    assert payload["cursorCount"] == 10


def test_continuation_preserves_observed_null_score_and_count() -> None:
    response = {
        "data": {
            "hasNext": True,
            "nextCursorId": 1001,
            "nextCursorScore": None,
            "nextCursorCount": None,
        }
    }

    continuation = continuation_from_response(response)
    assert continuation is not None
    payload = build_continuation_request(PRODUCT_ID, 2, continuation)
    assert "cursorScore" in payload and payload["cursorScore"] is None
    assert "cursorCount" in payload and payload["cursorCount"] is None


def test_response_helper_returns_none_when_there_is_no_next_page() -> None:
    assert continuation_from_response({"data": {"hasNext": False}}) is None
