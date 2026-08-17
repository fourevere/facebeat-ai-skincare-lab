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
    ProductCategoryMembership,
    ProductCrawlStateV2,
    ScopeCategory,
    StageState,
    StageStatus,
    archive_response,
)
from cosmetic.crawlers.oliveyoung.catalog_quality import audit_oliveyoung_catalog
from scripts.audit_oliveyoung_catalog import app


PRODUCT_ID = "A000000000001"
DETAIL_URL = (
    "https://www.oliveyoung.co.kr/store/goods/getGoodsDetail.do?"
    f"goodsNo={PRODUCT_ID}"
)
ARTICLE_URL = "https://www.oliveyoung.co.kr/goods/api/v1/article"
IMAGE_URL = "https://image.oliveyoung.co.kr/example/product.png"


def _captured(
    *,
    method: str,
    url: str,
    text: str,
    request_params: dict[str, Any] | None = None,
    request_json: dict[str, Any] | None = None,
    content_type: str,
) -> CapturedResponse:
    return CapturedResponse(
        request_url=url,
        final_url=url,
        method=method,
        request_params=request_params or {},
        request_json=request_json,
        status=200,
        fetched_at=datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc),
        headers={"content-type": content_type},
        content=text.encode("utf-8"),
        text=text,
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _seed_valid_catalog(tmp_path: Path) -> dict[str, Path]:
    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True)
    shutil.copyfile(OLIVEYOUNG_CONFIG_FILE, config_dir / "oliveyoung.yaml")
    raw_root = tmp_path / "data/raw"
    interim = tmp_path / "data/interim/oliveyoung_catalog"

    detail_raw = archive_response(
        _captured(
            method="GET",
            url=DETAIL_URL,
            text="<html><body>saved product response</body></html>",
            request_params={"goodsNo": PRODUCT_ID},
            content_type="text/html; charset=utf-8",
        ),
        kind=RawKind.PRODUCT,
        id=PRODUCT_ID,
        page=1,
        root=raw_root,
    )
    article_request = {
        "goodsNumber": PRODUCT_ID,
        "liquorFlag": False,
        "goodsOptionInfoList": [],
    }
    article_raw = archive_response(
        _captured(
            method="POST",
            url=ARTICLE_URL,
            text=json.dumps({"data": {"article": "saved"}}, separators=(",", ":")),
            request_json=article_request,
            content_type="application/json",
        ),
        kind=RawKind.PRODUCT,
        id=f"{PRODUCT_ID}_article_v2",
        page=1,
        root=raw_root,
        request_context={"content_origin": "official_product_notice"},
    )

    detail_ref = detail_raw.path.relative_to(tmp_path).as_posix()
    article_ref = article_raw.path.relative_to(tmp_path).as_posix()
    detail_digest = json.loads(detail_raw.path.read_text(encoding="utf-8"))["_meta"][
        "payload_sha256"
    ]
    article_digest = json.loads(article_raw.path.read_text(encoding="utf-8"))["_meta"][
        "payload_sha256"
    ]

    image_payload = b"\x89PNG\r\n\x1a\n" + (b"catalog-image" * 12)
    image_digest = hashlib.sha256(image_payload).hexdigest()
    image_path = raw_root / "oliveyoung/images/20260810" / f"{image_digest}.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(image_payload)
    image_ref = image_path.relative_to(tmp_path).as_posix()

    ranking = {
        "source": "oliveyoung",
        "source_product_id": PRODUCT_ID,
        "source_category_id": "1",
        "source_category_name": "스킨/토너",
        "category_key": "skin_toner",
        "brand": "테스트브랜드",
        "name": "테스트 토너",
        "price_original": 20000,
        "price_sale": 15000,
        "url": DETAIL_URL,
        "image_url": IMAGE_URL,
        "is_sold_out": False,
        "page": 1,
        "page_rank": 1,
        "global_rank": 1,
        "rank": 1,
        "payload_sha256": "a" * 64,
        "parsed_at": "2026-08-10T12:00:01+00:00",
    }
    detail = {
        "source": "oliveyoung",
        "source_product_id": PRODUCT_ID,
        "brand": "테스트브랜드",
        "name": "테스트 토너",
        "price_original": 20000,
        "price_sale": 15000,
        "url": DETAIL_URL,
        "image_url": "https://image.oliveyoung.co.kr/example/product-large.png",
        "ranking_image_url": IMAGE_URL,
        "volume": None,
        "ingredients_raw": None,
        "functional_claims_raw": None,
        "raw_ref": detail_ref,
        "payload_sha256": detail_digest,
        "parser_version": "oliveyoung-test",
        "parsed_at": "2026-08-10T12:00:02+00:00",
    }
    article = {
        "source": "oliveyoung",
        "source_product_id": PRODUCT_ID,
        "volume": "200 ml",
        "ingredients_raw": "SECRET-FULL-INGREDIENT-TEXT",
        "functional_claims_raw": "해당사항 없음",
        "raw_ref": article_ref,
        "payload_sha256": article_digest,
        "content_origin": "official_product_notice",
        "parser_version": "oliveyoung-test",
        "parsed_at": "2026-08-10T12:00:03+00:00",
    }
    image = {
        "source": "oliveyoung",
        "source_product_id": PRODUCT_ID,
        "role": "representative",
        "source_url": IMAGE_URL,
        "final_url": IMAGE_URL,
        "sha256": image_digest,
        "mime_type": "image/png",
        "byte_size": len(image_payload),
        "local_path": image_ref,
        "fetched_at": "2026-08-10T12:00:04+00:00",
    }

    scope = JobScope(
        categories=tuple(
            ScopeCategory(key=key, source_category_id=str(index), name=key)
            for index, key in enumerate(
                ("skin_toner", "essence_serum_ampoule", "cream", "lotion"),
                start=1,
            )
        )
    )
    checkpoint = CrawlCheckpointV2.create(
        job_id="catalog_quality_test",
        contract_version="catalog-quality-v1",
        job_scope=scope,
        config_fingerprint="0" * 64,
    )
    checkpoint.product_order = [PRODUCT_ID]
    checkpoint.products[PRODUCT_ID] = ProductCrawlStateV2(
        memberships=[
            ProductCategoryMembership(
                category_key="skin_toner",
                source_category_id="1",
                page=1,
                response_rank=1,
                category_rank=1,
                is_temporarily_sold_out=False,
            )
        ],
        detail=StageState(
            status=StageStatus.WARNING,
            attempts=1,
            raw_paths=[detail_ref],
            collected=1,
            warnings=["product_information_missing", "product_ingredients_raw_missing"],
            implementation_version="oliveyoung-test",
        ),
        article=StageState(
            status=StageStatus.SUCCESS,
            attempts=1,
            raw_paths=[article_ref],
            collected=1,
            implementation_version="oliveyoung-test",
        ),
        image=StageState(
            status=StageStatus.SUCCESS,
            attempts=1,
            raw_paths=[image_ref],
            collected=1,
            implementation_version="oliveyoung-test",
        ),
    )

    paths = {
        "checkpoint": interim / "checkpoint_v2.json",
        "ranking": interim / "ranking_occurrences.jsonl",
        "details": interim / "product_details.jsonl",
        "articles": interim / "product_articles.jsonl",
        "images": interim / "images.jsonl",
        "image_file": image_path,
        "detail_raw": detail_raw.path,
        "article_raw": article_raw.path,
    }
    paths["checkpoint"].parent.mkdir(parents=True, exist_ok=True)
    paths["checkpoint"].write_text(
        json.dumps(checkpoint.model_dump(mode="json"), ensure_ascii=False),
        encoding="utf-8",
    )
    _write_jsonl(paths["ranking"], [ranking])
    _write_jsonl(paths["details"], [detail])
    _write_jsonl(paths["articles"], [article])
    _write_jsonl(paths["images"], [image])
    return paths


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_catalog_audit_passes_and_is_read_only_and_privacy_safe(tmp_path: Path) -> None:
    _seed_valid_catalog(tmp_path)
    before = _tree_hashes(tmp_path)

    report = audit_oliveyoung_catalog(
        product_limit=1,
        include_review_summary=False,
        project_root=tmp_path,
    )

    assert report.passed is True
    assert report.detail_products == 1
    assert report.article_products == 1
    assert report.image_products == 1
    assert report.referenced_product_raw_count == 2
    assert report.raw_lineage_error_count == 0
    assert all(metric.missing == 0 for metric in report.effective_missingness.values())
    assert report.samples[0].ingredient_char_count == len("SECRET-FULL-INGREDIENT-TEXT")
    serialized = report.model_dump_json()
    assert "SECRET-FULL-INGREDIENT-TEXT" not in serialized
    assert before == _tree_hashes(tmp_path)


def test_catalog_audit_flags_duplicates_missingness_raw_image_and_pii(
    tmp_path: Path,
) -> None:
    paths = _seed_valid_catalog(tmp_path)
    detail_rows = [
        json.loads(line)
        for line in paths["details"].read_text(encoding="utf-8").splitlines()
    ]
    detail_rows[0]["memberNickname"] = "DO-NOT-LEAK"
    detail_rows[0]["payload_sha256"] = "f" * 64
    _write_jsonl(paths["details"], [detail_rows[0], dict(detail_rows[0])])

    article_rows = [
        json.loads(line)
        for line in paths["articles"].read_text(encoding="utf-8").splitlines()
    ]
    article_rows[0]["ingredients_raw"] = ""
    _write_jsonl(paths["articles"], article_rows)

    image_rows = [
        json.loads(line)
        for line in paths["images"].read_text(encoding="utf-8").splitlines()
    ]
    image_rows[0]["mime_type"] = "image/jpeg"
    _write_jsonl(paths["images"], image_rows)
    paths["image_file"].write_bytes(paths["image_file"].read_bytes() + b"changed")

    checkpoint = json.loads(paths["checkpoint"].read_text(encoding="utf-8"))
    checkpoint["products"][PRODUCT_ID]["image"]["status"] = "warning"
    checkpoint["products"][PRODUCT_ID]["image"]["warnings"] = ["broken"]
    paths["checkpoint"].write_text(json.dumps(checkpoint), encoding="utf-8")

    report = audit_oliveyoung_catalog(
        product_limit=1,
        include_review_summary=False,
        project_root=tmp_path,
    )

    assert report.passed is False
    assert report.natural_key_duplicate_rows["detail"] == 1
    assert report.effective_missingness["ingredients_raw"].missing == 1
    assert report.raw_lineage_error_count >= 1
    assert report.image_size_error_count == 1
    assert report.image_hash_error_count >= 1
    assert report.image_mime_error_count == 1
    assert report.privacy_key_violations == 2
    codes = {issue.code for issue in report.issues}
    assert "detail_natural_key_duplicate" in codes
    assert "effective_field_missing_ingredients_raw" in codes
    assert "detail_row_payload_hash_mismatch" in codes
    assert "image_checkpoint_incomplete" in codes
    assert "image_hash_mismatch" in codes
    assert "image_mime_mismatch" in codes
    serialized = report.model_dump_json()
    assert "DO-NOT-LEAK" not in serialized
    assert "SECRET-FULL-INGREDIENT-TEXT" not in serialized


def test_catalog_audit_cli_prints_safe_json(tmp_path: Path) -> None:
    _seed_valid_catalog(tmp_path)

    result = CliRunner().invoke(
        app,
        [
            "--limit",
            "1",
            "--no-review-summary",
            "--project-root",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["passed"] is True
    assert payload["target_product_count"] == 1
    assert "SECRET-FULL-INGREDIENT-TEXT" not in result.stdout
