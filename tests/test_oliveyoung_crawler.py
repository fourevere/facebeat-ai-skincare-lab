from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pytest
import yaml

import cosmetic.crawlers.oliveyoung.crawler as crawler_module
from cosmetic.common.http import CapturedResponse, HttpStatusError
from cosmetic.common.paths import OLIVEYOUNG_CONFIG_FILE
from cosmetic.crawlers.oliveyoung.crawler import OliveYoungCrawler, SavedRawResponse

FIXTURES = Path(__file__).parent / "fixtures"


class FakeClient:
    """Deterministic no-network transport for one-product pipeline coverage."""

    is_offline_test_double = True

    def __init__(
        self,
        *,
        product_html: bytes | None = None,
        fail_stats: bool = False,
        fail_cursor_status: int | None = None,
        review_body: bytes | None = None,
    ) -> None:
        self.request_count = 0
        self.closed = False
        self.product_html = product_html
        self.fail_stats = fail_stats
        self.fail_cursor_status = fail_cursor_status
        self.review_body = review_body
        self.urls: list[str] = []

    def close(self) -> None:
        self.closed = True

    def request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        allow_browser_fallback: bool = True,
    ) -> CapturedResponse:
        self.request_count += 1
        self.urls.append(url)
        status = 200
        if "getBestList.do" in url:
            content = (FIXTURES / "oliveyoung_ranking_sample.html").read_bytes()
            content_type = "text/html; charset=utf-8"
        elif "getGoodsDetail.do" in url:
            content = self.product_html or (
                FIXTURES / "oliveyoung_product_sample.html"
            ).read_bytes()
            content_type = "text/html; charset=utf-8"
        elif url.endswith("/goods/api/v1/article"):
            content = (FIXTURES / "oliveyoung_product_article_sample.json").read_bytes()
            content_type = "application/json"
        elif url.endswith("/stats"):
            if self.fail_stats:
                content = b"<html><title>General Error Page</title></html>"
                content_type = "text/html; charset=utf-8"
                status = 406
            else:
                content = (FIXTURES / "oliveyoung_review_stats_sample.json").read_bytes()
                content_type = "application/json"
        elif url.endswith("/cursor"):
            if self.fail_cursor_status is not None:
                content = b"<html><title>General Error Page</title></html>"
                content_type = "text/html; charset=utf-8"
                status = self.fail_cursor_status
            else:
                content = self.review_body or (
                    FIXTURES / "oliveyoung_review_cursor_sample.json"
                ).read_bytes()
                content_type = "application/json"
        elif "image.oliveyoung.co.kr" in url:
            content = b"\xff\xd8" + b"offline-image" * 20
            content_type = "image/jpeg"
        else:
            raise AssertionError(f"unexpected fake URL: {url}")
        final_url = url
        if params:
            final_url += "?" + urlencode(params)
        captured = CapturedResponse(
            request_url=url,
            final_url=final_url,
            method=method,
            request_params=dict(params or {}),
            request_json=dict(json_body) if json_body else None,
            status=status,
            fetched_at=datetime(2026, 8, 10, 4, 0, tzinfo=timezone.utc),
            headers={"content-type": content_type},
            content=content,
            text=content.decode("utf-8", errors="replace"),
        )
        if status >= 400:
            raise HttpStatusError(captured)
        return captured


class NoRequestClient(FakeClient):
    """Resume transport that fails the test if any request is attempted."""

    def request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        allow_browser_fallback: bool = True,
    ) -> CapturedResponse:
        raise AssertionError(f"resume unexpectedly requested {method} {url}")


def test_unmarked_injected_client_cannot_bypass_offline_policy(tmp_path: Path) -> None:
    client = FakeClient()
    client.is_offline_test_double = False

    with pytest.raises(ValueError, match="is_offline_test_double"):
        OliveYoungCrawler(
            category="skincare",
            limit=1,
            review_limit=0,
            download_images=False,
            project_root=tmp_path,
            raw_root=tmp_path / "data" / "raw",
            _test_client=client,
        )


def _temporary_config(tmp_path: Path) -> Path:
    config = yaml.safe_load(OLIVEYOUNG_CONFIG_FILE.read_text(encoding="utf-8"))
    config["scope"]["max_products"] = 3
    path = tmp_path / "oliveyoung.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _current_product_html() -> bytes:
    product = {
        "goodsNumber": "A000000000001",
        "goodsName": "현재 상품명",
        "onlineBrandName": "현재 브랜드",
        "salePrice": 43_000,
        "finalPrice": 23_900,
        "liquorFlag": False,
        "options": [
            {"standardCode": "8800000000001", "optionName": "기본", "representFlag": True}
        ],
    }
    query = {
        "state": {"data": {"data": product}},
        "queryKey": ["goods", {"goodsNumber": "A000000000001"}],
    }
    flight = ["$", "$L20", None, {"state": {"queries": [query]}}]
    pushed = [1, "f:" + json.dumps(flight, ensure_ascii=False, separators=(",", ":"))]
    return (
        "<html><head><meta property='og:url' content='https://example.test/product'/></head>"
        f"<body><script>self.__next_f.push({json.dumps(pushed, ensure_ascii=False)})</script>"
        "</body></html>"
    ).encode("utf-8")


def test_pipeline_is_offline_testable_and_resume_safe(tmp_path: Path) -> None:
    config_path = _temporary_config(tmp_path)
    raw_root = tmp_path / "data/raw"
    first_client = FakeClient()
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=2,
        download_images=True,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=raw_root,
        _test_client=first_client,
    ) as crawler:
        summary = crawler.run()

    assert summary.products_discovered == 1
    assert summary.product_details_written == 1
    assert summary.product_details_missing_ingredients == 0
    assert summary.review_stats_written == 1
    assert summary.reviews_written == 2
    assert summary.images_written == 1
    assert summary.failures == 0
    assert summary.network_requests == 5
    assert first_client.closed is True
    assert len(list(raw_root.rglob("*.json"))) == 4

    interim_reviews = (tmp_path / "data/interim/oliveyoung_reviews.jsonl").read_text(
        encoding="utf-8"
    )
    assert len([line for line in interim_reviews.splitlines() if line]) == 2
    assert "저장하면안되는닉네임" not in interim_reviews
    assert "memberNickname" not in interim_reviews
    assert len(list((tmp_path / "data/raw/oliveyoung/images").rglob("*.jpg"))) == 1
    manifest = json.loads(
        (tmp_path / "data/interim/oliveyoung_images.jsonl").read_text(encoding="utf-8")
    )
    assert not Path(manifest["local_path"]).is_absolute()

    second_client = FakeClient()
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=2,
        download_images=True,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=raw_root,
        _test_client=second_client,
    ) as crawler:
        resumed = crawler.run()

    assert resumed.products_discovered == 1
    assert resumed.network_requests == 0
    assert second_client.closed is True

    no_image_client = FakeClient()
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=2,
        download_images=False,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=raw_root,
        _test_client=no_image_client,
    ) as crawler:
        no_image_resume = crawler.run()

    assert no_image_resume.network_requests == 0
    assert no_image_client.closed is True
    checkpoint = json.loads(
        (tmp_path / "data/interim/oliveyoung_checkpoint.json").read_text(encoding="utf-8")
    )
    assert checkpoint["products"]["A000000000001"]["reviews"]["status"] == "success"
    image_state = checkpoint["products"]["A000000000001"]["image"]
    assert image_state["status"] == "success"
    assert image_state["warnings"] == []


def test_current_product_uses_article_api_for_ingredients(tmp_path: Path) -> None:
    current_html = _current_product_html()

    client = FakeClient(product_html=current_html)
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=0,
        download_images=False,
        allow_network=False,
        config_path=_temporary_config(tmp_path),
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        summary = crawler.run()

    assert summary.product_articles_written == 1
    articles = [
        json.loads(line)
        for line in (tmp_path / "data/interim/oliveyoung_product_articles.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    assert len(articles) == 1
    assert articles[0]["ingredients_raw"] == "정제수, 글리세린 , 판테놀"
    checkpoint = json.loads(
        (tmp_path / "data/interim/oliveyoung_checkpoint.json").read_text(encoding="utf-8")
    )
    assert checkpoint["products"]["A000000000001"]["article"]["status"] == "success"

    resumed_client = FakeClient(product_html=current_html)
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=0,
        download_images=False,
        allow_network=False,
        config_path=_temporary_config(tmp_path),
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=resumed_client,
    ) as crawler:
        resumed = crawler.run()

    assert resumed.network_requests == 0


def test_non_retryable_review_status_is_archived_once(tmp_path: Path) -> None:
    config_path = _temporary_config(tmp_path)
    first_client = FakeClient(fail_stats=True)
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=0,
        download_images=False,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=first_client,
    ) as crawler:
        first = crawler.run()

    assert first.failures == 1
    assert first_client.request_count == 3
    quarantined = list((tmp_path / "data/raw").rglob("*_stats_http406_*.json"))
    assert len(quarantined) == 1
    checkpoint = json.loads(
        (tmp_path / "data/interim/oliveyoung_checkpoint.json").read_text(encoding="utf-8")
    )
    assert (
        checkpoint["products"]["A000000000001"]["review_stats"]["status"]
        == "permanent_failed"
    )

    resumed_client = FakeClient(fail_stats=True)
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=0,
        download_images=False,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=resumed_client,
    ) as crawler:
        resumed = crawler.run()

    assert resumed.network_requests == 0
    assert len(list((tmp_path / "data/raw").rglob("*_stats_http406_*.json"))) == 1


@pytest.mark.parametrize("status", [405, 406])
def test_non_retryable_review_cursor_is_permanent_and_not_retried(
    tmp_path: Path,
    status: int,
) -> None:
    config_path = _temporary_config(tmp_path)
    first_client = FakeClient(fail_cursor_status=status)
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=2,
        download_images=False,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=first_client,
    ) as crawler:
        first = crawler.run()

    assert first.failures == 1
    checkpoint = json.loads(
        (tmp_path / "data/interim/oliveyoung_checkpoint.json").read_text(encoding="utf-8")
    )
    assert checkpoint["products"]["A000000000001"]["reviews"]["status"] == "permanent_failed"
    assert len(list((tmp_path / "data/raw").rglob(f"*_http{status}_*.json"))) == 1

    resumed_client = NoRequestClient(fail_cursor_status=status)
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=2,
        download_images=False,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=resumed_client,
    ) as crawler:
        resumed = crawler.run()

    assert resumed.network_requests == 0


def test_live_network_is_blocked_by_global_policy(tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="H-002"):
        OliveYoungCrawler(
            category="skincare",
            limit=1,
            review_limit=0,
            download_images=False,
            allow_network=True,
            config_path=_temporary_config(tmp_path),
            project_root=tmp_path,
            raw_root=tmp_path / "data/raw",
            _test_client=FakeClient(),
        )


def test_core_collector_rejects_non_skincare_scope(tmp_path: Path) -> None:
    config_path = _temporary_config(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["scope"]["categories"]["makeup"] = {
        "id": "10000010002",
        "name": "메이크업",
        "category_l1": "메이크업",
    }
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="skincare"):
        OliveYoungCrawler(
            category="makeup",
            limit=1,
            review_limit=0,
            download_images=False,
            allow_network=False,
            config_path=config_path,
            project_root=tmp_path,
            raw_root=tmp_path / "data/raw",
            _test_client=FakeClient(),
        )


def test_increasing_limit_reparses_saved_ranking_without_refetch(tmp_path: Path) -> None:
    config_path = _temporary_config(tmp_path)
    first_client = FakeClient()
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=0,
        download_images=False,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=first_client,
    ) as crawler:
        first = crawler.run()

    assert first.products_discovered == 1

    expanded_client = FakeClient()
    with OliveYoungCrawler(
        category="skincare",
        limit=2,
        review_limit=0,
        download_images=False,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=expanded_client,
    ) as crawler:
        expanded = crawler.run()

    assert expanded.products_discovered == 2
    assert not any("getBestList.do" in url for url in expanded_client.urls)
    assert expanded.network_requests == 2
    checkpoint = json.loads(
        (tmp_path / "data/interim/oliveyoung_checkpoint.json").read_text(encoding="utf-8")
    )
    assert checkpoint["product_order"] == ["A000000000001", "B000000000002"]


def test_positive_review_limit_reopens_prior_zero_limit(tmp_path: Path) -> None:
    config_path = _temporary_config(tmp_path)
    first_client = FakeClient()
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=0,
        download_images=False,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=first_client,
    ) as crawler:
        crawler.run()

    review_client = FakeClient()
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=2,
        download_images=False,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=review_client,
    ) as crawler:
        resumed = crawler.run()

    assert resumed.reviews_written == 2
    assert resumed.network_requests == 1
    assert review_client.urls[0].endswith("/review/api/v2/reviews/cursor")


@pytest.mark.parametrize(
    ("data", "error_pattern"),
    [
        ({"goodsReviewList": []}, "missing required hasNext"),
        (
            {
                "goodsReviewList": [],
                "hasNext": True,
                "nextCursorId": 9003,
                "nextCursorCount": None,
            },
            "continuation is incomplete.*nextCursorScore",
        ),
        (
            {
                "goodsReviewList": [],
                "hasNext": True,
                "nextCursorId": None,
                "nextCursorScore": None,
                "nextCursorCount": None,
            },
            "nextCursorId must not be null",
        ),
    ],
)
def test_production_review_persistence_rejects_invalid_continuation_before_writes(
    tmp_path: Path,
    data: dict[str, Any],
    error_pattern: str,
) -> None:
    review_body = json.dumps({"data": data}).encode("utf-8")
    config_path = _temporary_config(tmp_path)
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=1,
        download_images=False,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=FakeClient(review_body=review_body),
    ) as crawler:
        summary = crawler.run()

    assert summary.reviews_written == 0
    assert not (tmp_path / "data/interim/oliveyoung_reviews.jsonl").exists()
    checkpoint = json.loads(
        (tmp_path / "data/interim/oliveyoung_checkpoint.json").read_text(encoding="utf-8")
    )
    review_state = checkpoint["products"]["A000000000001"]["reviews"]
    assert review_state["status"] == "retryable_failed"
    assert review_state["page"] == 1
    assert review_state["collected"] == 0
    assert review_state["last_error"] is not None
    assert re.search(error_pattern, review_state["last_error"])


@pytest.mark.parametrize(
    ("request_json", "request_fingerprint", "error_pattern"),
    [
        (None, None, "missing request_json provenance"),
        (
            {
                "goodsNumber": "B000000000002",
                "page": 0,
                "reviewType": "ALL",
                "size": 10,
                "sortType": "DATETIME_DESC",
            },
            None,
            "active HAR contract",
        ),
        (
            {
                "goodsNumber": "A000000000001",
                "page": 0,
                "reviewType": "ALL",
                "size": 10,
                "sortType": "DATETIME_DESC",
            },
            "0" * 64,
            "fingerprint differs",
        ),
    ],
)
def test_cached_review_raw_requires_exact_request_provenance(
    tmp_path: Path,
    request_json: dict[str, Any] | None,
    request_fingerprint: str | None,
    error_pattern: str,
) -> None:
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=1,
        download_images=False,
        allow_network=False,
        config_path=_temporary_config(tmp_path),
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=FakeClient(),
    ) as crawler:
        request_body = {
            "goodsNumber": "A000000000001",
            "page": 0,
            "reviewType": "ALL",
            "size": 10,
            "sortType": "DATETIME_DESC",
        }
        saved = SavedRawResponse(
            body='{"data":{"goodsReviewList":[],"hasNext":false}}',
            path=tmp_path / "cached.json",
            payload_sha256="1" * 64,
            page=1,
            url=crawler._endpoint_url("review_cursor_current"),
            request_json=request_json,
            request_fingerprint=request_fingerprint,
        )
        with pytest.raises(ValueError, match=error_pattern):
            crawler._validate_cached_review_request(
                saved,
                endpoint=crawler.config.endpoints["review_cursor_current"],
                url=crawler._endpoint_url("review_cursor_current"),
                request_body=request_body,
            )


def test_legacy_review_page_limit_does_not_use_catalog_scope(tmp_path: Path) -> None:
    config_path = _temporary_config(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["scope"]["max_review_pages_per_product"] = 1
    config["catalog_scope"]["max_review_pages_per_product"] = 2
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    client = FakeClient()
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=4,
        download_images=False,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        crawler.run()

    assert sum(url.endswith("/cursor") for url in client.urls) == 1
    checkpoint = json.loads(
        (tmp_path / "data/interim/oliveyoung_checkpoint.json").read_text(encoding="utf-8")
    )
    review_state = checkpoint["products"]["A000000000001"]["reviews"]
    assert review_state["collected"] == 3
    assert review_state["status"] == "warning"
    assert "review_page_limit_reached" in review_state["warnings"]


def test_increasing_positive_review_limit_consumes_cached_page_tail(tmp_path: Path) -> None:
    config_path = _temporary_config(tmp_path)
    review_body = (FIXTURES / "oliveyoung_review_cursor_sample.json").read_bytes()

    first_client = FakeClient(review_body=review_body)
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=1,
        download_images=False,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=first_client,
    ) as crawler:
        first = crawler.run()

    assert first.reviews_written == 1
    first_checkpoint = json.loads(
        (tmp_path / "data/interim/oliveyoung_checkpoint.json").read_text(encoding="utf-8")
    )
    first_state = first_checkpoint["products"]["A000000000001"]["reviews"]
    assert first_state["page"] == 1
    assert first_state["page_offset"] == 1

    no_request = NoRequestClient(review_body=review_body)
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=2,
        download_images=False,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=no_request,
    ) as crawler:
        expanded = crawler.run()

    assert expanded.network_requests == 0
    assert expanded.reviews_written == 1
    rows = [
        json.loads(line)
        for line in (tmp_path / "data/interim/oliveyoung_reviews.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    assert [row["source_review_id"] for row in rows] == ["9001", "9002"]
    expanded_checkpoint = json.loads(
        (tmp_path / "data/interim/oliveyoung_checkpoint.json").read_text(encoding="utf-8")
    )
    expanded_state = expanded_checkpoint["products"]["A000000000001"]["reviews"]
    assert expanded_state["page"] == 1
    assert expanded_state["page_offset"] == 2


def test_image_manifest_recovers_checkpoint_without_refetch(tmp_path: Path) -> None:
    config_path = _temporary_config(tmp_path)
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=0,
        download_images=True,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=FakeClient(),
    ) as crawler:
        crawler.run()

    checkpoint_path = tmp_path / "data/interim/oliveyoung_checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    image_state = checkpoint["products"]["A000000000001"]["image"]
    image_state["status"] = "pending"
    image_state["raw_paths"] = []
    image_state["collected"] = 0
    checkpoint_path.write_text(
        json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    no_request = NoRequestClient()
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=0,
        download_images=True,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=no_request,
    ) as crawler:
        resumed = crawler.run()

    assert resumed.network_requests == 0
    recovered = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    recovered_image = recovered["products"]["A000000000001"]["image"]
    assert recovered_image["status"] == "success"
    assert recovered_image["collected"] == 1


@pytest.mark.parametrize(
    ("target_name", "review_limit", "product_html", "stage", "interim_name"),
    [
        ("parse_product_html", 0, None, "detail", "oliveyoung_product_details.jsonl"),
        (
            "parse_product_article_json",
            0,
            _current_product_html(),
            "article",
            "oliveyoung_product_articles.jsonl",
        ),
        (
            "parse_review_stats_json",
            0,
            None,
            "review_stats",
            "oliveyoung_review_stats.jsonl",
        ),
        (
            "parse_review_page_json",
            2,
            None,
            "reviews",
            "oliveyoung_reviews.jsonl",
        ),
    ],
)
def test_parser_failure_resumes_from_saved_raw_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_name: str,
    review_limit: int,
    product_html: bytes | None,
    stage: str,
    interim_name: str,
) -> None:
    config_path = _temporary_config(tmp_path)
    original = getattr(crawler_module, target_name)

    def fail_parser(*_: object, **__: object) -> object:
        checkpoint_path = tmp_path / "data/interim/oliveyoung_checkpoint.json"
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        raw_paths = checkpoint["products"]["A000000000001"][stage]["raw_paths"]
        assert raw_paths, "2xx raw_ref must be checkpointed before parsing"
        raise ValueError("synthetic parser failure")

    monkeypatch.setattr(crawler_module, target_name, fail_parser)
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=review_limit,
        download_images=False,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=FakeClient(product_html=product_html),
    ) as crawler:
        crawler.run()

    failed_checkpoint = json.loads(
        (tmp_path / "data/interim/oliveyoung_checkpoint.json").read_text(encoding="utf-8")
    )
    failed_state = failed_checkpoint["products"]["A000000000001"][stage]
    assert failed_state["status"] == "retryable_failed"
    if stage == "reviews":
        assert failed_state["page"] == 1
        assert failed_state["next_cursor_id"] is None
        assert failed_state["next_cursor_score"] is None

    monkeypatch.setattr(crawler_module, target_name, original)
    no_request = NoRequestClient(product_html=product_html)
    with OliveYoungCrawler(
        category="skincare",
        limit=1,
        review_limit=review_limit,
        download_images=False,
        allow_network=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=no_request,
    ) as crawler:
        resumed = crawler.run()

    assert resumed.network_requests == 0
    output = tmp_path / "data/interim" / interim_name
    assert len([line for line in output.read_text(encoding="utf-8").splitlines() if line]) >= 1
    resumed_checkpoint = json.loads(
        (tmp_path / "data/interim/oliveyoung_checkpoint.json").read_text(encoding="utf-8")
    )
    resumed_state = resumed_checkpoint["products"]["A000000000001"][stage]
    assert resumed_state["status"] in {"success", "warning"}
    if stage == "reviews":
        assert resumed_state["page"] == 1
        assert resumed_state["page_offset"] == 2
        assert resumed_state["collected"] == 2
