from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from cosmetic.common.http import CapturedResponse
from cosmetic.common.paths import OLIVEYOUNG_CONFIG_FILE
from cosmetic.common.raw_store import RawKind
from cosmetic.crawlers.base import (
    CrawlCheckpointV2,
    JobScope,
    ProductCrawlStateV2,
    ScopeCategory,
    StageState,
    StageStatus,
    archive_response,
    stable_json_hash,
)
from cosmetic.crawlers.oliveyoung.review_contract import build_review_request
from cosmetic.crawlers.oliveyoung.review_quality import audit_oliveyoung_reviews
from cosmetic.parsers.oliveyoung import (
    parse_review_page_json,
    parse_review_stats_json,
)
from scripts.audit_oliveyoung_reviews import app


PRODUCT_ID = "A000000000001"
REVIEW_URL = "https://m.oliveyoung.co.kr/review/api/v2/reviews/cursor"
STATS_URL = (
    "https://m.oliveyoung.co.kr/review/api/v2/reviews/"
    f"{PRODUCT_ID}/stats"
)
HASH_FIELDS = (
    "source_review_id",
    "rating",
    "text",
    "written_at",
    "review_type",
    "option_name",
    "author_skin_type",
    "author_skin_tone",
    "author_skin_concern",
    "helpful_count",
    "useful_score",
    "has_photo",
    "is_repurchase",
)


def _captured(
    *,
    method: str,
    url: str,
    body: dict[str, Any],
    request_json: dict[str, Any] | None = None,
) -> CapturedResponse:
    text = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
    return CapturedResponse(
        request_url=url,
        final_url=url,
        method=method,
        request_params={},
        request_json=request_json,
        status=200,
        fetched_at=datetime(2026, 8, 10, 10, 0, tzinfo=timezone.utc),
        headers={"content-type": "application/json"},
        content=text.encode("utf-8"),
        text=text,
    )


def _review_body(start: int, *, date: str, has_next: bool) -> dict[str, Any]:
    rows = [
        {
            "reviewId": start + offset,
            "reviewScore": 5,
            "content": f"PRIVATE-CONTENT-{start + offset}",
            "reviewType": "NORMAL",
            "recommendCount": 0,
            "usefulPoint": offset,
            "hasPhoto": False,
            "isRepurchase": False,
            "createdDateTime": date,
            "goodsDto": {"optionName": "option"},
            "profileDto": {
                "memberNickname": "DO-NOT-LEAK-NICKNAME",
                "profileKey": "DO-NOT-LEAK-PROFILE",
                "skinType": None,
                "skinTone": None,
                "skinTrouble": [],
            },
            "photoReviewList": [],
        }
        for offset in range(10)
    ]
    return {
        "data": {
            "goodsReviewList": rows,
            "hasNext": has_next,
            "nextCursorId": start + 9 if has_next else None,
            "nextCursorScore": None,
            "nextCursorCount": None,
        }
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _seed_valid_batch(tmp_path: Path) -> tuple[Path, Path, Path]:
    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True)
    shutil.copyfile(OLIVEYOUNG_CONFIG_FILE, config_dir / "oliveyoung.yaml")
    raw_root = tmp_path / "data/raw"
    interim = tmp_path / "data/interim/oliveyoung_catalog"

    stats_body = {
        "data": {
            "reviewCount": 20,
            "ratingDistribution": {
                "averageRating": 5.0,
                "ratingStatDtos": [
                    {"rating": rating, "percentage": 100 if rating == 5 else 0}
                    for rating in range(5, 0, -1)
                ],
            },
        }
    }
    stats_raw = archive_response(
        _captured(method="GET", url=STATS_URL, body=stats_body),
        kind=RawKind.REVIEW,
        id=f"{PRODUCT_ID}_stats",
        page=1,
        root=raw_root,
    )

    first_request = build_review_request(PRODUCT_ID, 1, None, None, None)
    first_body = _review_body(1000, date="2026.08.10", has_next=True)
    first_raw = archive_response(
        _captured(
            method="POST",
            url=REVIEW_URL,
            body=first_body,
            request_json=first_request,
        ),
        kind=RawKind.REVIEW,
        id=PRODUCT_ID,
        page=1,
        root=raw_root,
        request_context={
            "sort_type": "DATETIME_DESC",
            "review_type": "ALL",
            "page_size": 10,
        },
    )
    second_request = build_review_request(PRODUCT_ID, 2, 1009, None, None)
    second_body = _review_body(1010, date="2026.08.09", has_next=False)
    second_raw = archive_response(
        _captured(
            method="POST",
            url=REVIEW_URL,
            body=second_body,
            request_json=second_request,
        ),
        kind=RawKind.REVIEW,
        id=PRODUCT_ID,
        page=2,
        root=raw_root,
        request_context={
            "sort_type": "DATETIME_DESC",
            "review_type": "ALL",
            "page_size": 10,
        },
    )

    def relative(path: Path) -> str:
        return path.relative_to(tmp_path).as_posix()

    stats_ref = relative(stats_raw.path)
    first_ref = relative(first_raw.path)
    second_ref = relative(second_raw.path)
    stats = parse_review_stats_json(
        stats_body, source_product_id=PRODUCT_ID
    ).items[0].model_dump(mode="json")
    stats_envelope = json.loads(stats_raw.path.read_text(encoding="utf-8"))
    stats.update(
        {
            "raw_ref": stats_ref,
            "payload_sha256": stats_envelope["_meta"]["payload_sha256"],
            "parser_version": "oliveyoung-test",
            "parsed_at": "2026-08-10T10:00:01+00:00",
        }
    )

    reviews: list[dict[str, Any]] = []
    for page, body, ref, raw_path in (
        (1, first_body, first_ref, first_raw.path),
        (2, second_body, second_ref, second_raw.path),
    ):
        payload_sha = json.loads(raw_path.read_text(encoding="utf-8"))["_meta"][
            "payload_sha256"
        ]
        parsed = parse_review_page_json(body, source_product_id=PRODUCT_ID)
        for rank, item in enumerate(parsed.reviews, start=1):
            row = item.model_dump(mode="json")
            row.update(
                {
                    "review_content_sha256": stable_json_hash(
                        {field: row.get(field) for field in HASH_FIELDS}
                    ),
                    "request_page": page,
                    "response_rank": rank,
                    "request_sort": "DATETIME_DESC",
                    "raw_ref": ref,
                    "payload_sha256": payload_sha,
                    "content_origin": "user_review",
                    "is_user_generated": True,
                    "parser_version": "oliveyoung-test",
                    "parsed_at": "2026-08-10T10:00:02+00:00",
                }
            )
            reviews.append(row)

    scope = JobScope(
        categories=tuple(
            ScopeCategory(
                key=key,
                source_category_id=str(index),
                name=key,
            )
            for index, key in enumerate(
                ("skin_toner", "essence_serum_ampoule", "cream", "lotion"),
                start=1,
            )
        )
    )
    checkpoint = CrawlCheckpointV2.create(
        job_id="quality_test",
        contract_version="quality-v1",
        job_scope=scope,
        config_fingerprint="0" * 64,
    )
    checkpoint.product_order = [PRODUCT_ID]
    checkpoint.products[PRODUCT_ID] = ProductCrawlStateV2(
        review_stats=StageState(
            status=StageStatus.SUCCESS,
            attempts=1,
            raw_paths=[stats_ref],
            collected=1,
            implementation_version="oliveyoung-test",
        ),
        reviews=StageState(
            status=StageStatus.SUCCESS,
            attempts=2,
            raw_paths=[first_ref, second_ref],
            page=3,
            page_offset=0,
            has_next=False,
            collected=20,
            implementation_version="oliveyoung-test",
        ),
    )
    checkpoint_path = interim / "checkpoint_v2.json"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(
        json.dumps(checkpoint.model_dump(mode="json"), ensure_ascii=False),
        encoding="utf-8",
    )
    stats_path = interim / "review_stats.jsonl"
    reviews_path = interim / "reviews.jsonl"
    _write_jsonl(stats_path, [stats])
    _write_jsonl(reviews_path, reviews)
    return checkpoint_path, stats_path, reviews_path


def test_offline_review_quality_audit_passes_and_does_not_leak_source_content(
    tmp_path: Path,
) -> None:
    checkpoint, stats, reviews = _seed_valid_batch(tmp_path)
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (checkpoint, stats, reviews)
    }

    report = audit_oliveyoung_reviews(
        product_limit=1,
        review_limit=20,
        project_root=tmp_path,
    )

    assert report.passed is True
    assert report.effective_review_rows == 20
    assert report.expected_review_rows == 20
    assert report.referenced_raw_count == 3
    assert report.cursor_lineage_error_count == 0
    serialized = report.model_dump_json()
    assert "PRIVATE-CONTENT" not in serialized
    assert "DO-NOT-LEAK" not in serialized
    assert "memberNickname" not in serialized
    assert before == {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (checkpoint, stats, reviews)
    }


def test_audit_flags_privacy_image_rating_and_hash_violations(tmp_path: Path) -> None:
    _checkpoint, _stats, reviews_path = _seed_valid_batch(tmp_path)
    rows = [json.loads(line) for line in reviews_path.read_text(encoding="utf-8").splitlines()]
    rows[0]["memberNickname"] = "SECRET-NICKNAME"
    rows[0]["reviewImages"] = ["https://example.test/private.jpg"]
    rows[0]["rating"] = 9
    _write_jsonl(reviews_path, rows)

    report = audit_oliveyoung_reviews(
        product_limit=1,
        review_limit=20,
        project_root=tmp_path,
    )

    assert report.passed is False
    assert report.privacy_key_violations == 1
    assert report.review_image_policy_violations == 1
    assert report.invalid_rating_rows == 1
    codes = {issue.code for issue in report.issues}
    assert "review_content_hash_mismatch" in codes
    assert "interim_privacy_key" in codes
    assert "interim_review_image_field" in codes
    assert "SECRET-NICKNAME" not in report.model_dump_json()


def test_standalone_typer_cli_prints_only_safe_report(tmp_path: Path) -> None:
    _seed_valid_batch(tmp_path)
    result = CliRunner().invoke(
        app,
        [
            "--limit",
            "1",
            "--reviews-per-product",
            "20",
            "--project-root",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["passed"] is True
    assert "PRIVATE-CONTENT" not in result.stdout
    assert "DO-NOT-LEAK" not in result.stdout
