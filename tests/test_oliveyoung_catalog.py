from __future__ import annotations

import json
from hashlib import sha256
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pytest
import yaml

from cosmetic.common.http import (
    CapturedResponse,
    HttpStatusError,
    RetryableHttpStatusError,
)
from cosmetic.common.paths import OLIVEYOUNG_CONFIG_FILE, PROJECT_ROOT, RAW_DATA_DIR
from cosmetic.common.raw_store import RawKind, ranking_raw_id, write_raw
from cosmetic.crawlers.base import RankingPageState, StageState, StageStatus, stable_json_hash
from cosmetic.crawlers.oliveyoung import crawler as crawler_module
from cosmetic.crawlers.oliveyoung.catalog import (
    OliveYoungCatalogCrawler,
    _catalog_config_payload,
)
from cosmetic.crawlers.oliveyoung.crawler import load_oliveyoung_config


FIXTURES = Path(__file__).parent / "fixtures"


def _category_html(
    *,
    category_id: str,
    page: int,
    rows_per_page: int,
    total: int,
    products: list[tuple[str, bool]],
) -> bytes:
    cards = []
    for index, (product_id, sold_out) in enumerate(products, start=1):
        marker = '<span class="status_flag soldout">일시품절</span>' if sold_out else ""
        cards.append(
            "<li><div class='prd_info'>"
            f"<a class='prd_thumb' data-ref-goodsno='{product_id}' "
            f"href='/store/goods/getGoodsDetail.do?goodsNo={product_id}'>"
            f"<img src='https://image.oliveyoung.co.kr/{product_id}.jpg'/>{marker}</a>"
            f"<span class='tx_brand'>브랜드{index}</span>"
            f"<p class='tx_name'>상품{product_id}</p>"
            "<p class='prd_price'><span class='tx_org'><span class='tx_num'>20,000</span></span>"
            "<span class='tx_cur'><span class='tx_num'>10,000</span></span></p>"
            "</div></li>"
        )
    return (
        "<html><body>"
        "<form id='initForm'>"
        f"<input name='dispCatNo' value='{category_id}'/>"
        f"<input name='pageIdx' value='{page}'/>"
        f"<input name='rowsPerPage' value='{rows_per_page}'/>"
        "<input name='prdSort' value='01'/></form>"
        f"<p class='cate_info_tx'><span>{total}</span></p>"
        f"<ul class='cate_prd_list'>{''.join(cards)}</ul>"
        "</body></html>"
    ).encode("utf-8")


def _review_page(
    start: int,
    *,
    has_next: bool,
    created_date: str | None = None,
) -> bytes:
    reviews = [
        {
            "reviewId": start + offset,
            "reviewScore": 5,
            "content": f"합성 리뷰 {start + offset}",
            "goodsDto": {},
            "profileDto": {},
            **({"createdDateTime": created_date} if created_date is not None else {}),
        }
        for offset in range(10)
    ]
    data: dict[str, Any] = {
        "goodsReviewList": reviews,
        "hasNext": has_next,
        "nextCursorId": start + 9 if has_next else None,
        "nextCursorScore": None,
        "nextCursorCount": None,
    }
    return json.dumps({"data": data}, ensure_ascii=False).encode("utf-8")


def _temporary_config(tmp_path: Path) -> tuple[Path, dict[tuple[str, int], bytes]]:
    config = yaml.safe_load(OLIVEYOUNG_CONFIG_FILE.read_text(encoding="utf-8"))
    scope = config["catalog_scope"]
    scope["rows_per_page"] = 2
    scope["default_product_batch_limit"] = 1
    scope["max_products"] = 20
    config["endpoints"]["category_listing"]["params"]["rowsPerPage"] = 2
    ids = {key: value["id"] for key, value in scope["categories"].items()}
    pages = {
        (ids["skin_toner"], 1): _category_html(
            category_id=ids["skin_toner"],
            page=1,
            rows_per_page=2,
            total=3,
            products=[("A000000000001", False), ("A000000000002", True)],
        ),
        (ids["skin_toner"], 2): _category_html(
            category_id=ids["skin_toner"],
            page=2,
            rows_per_page=2,
            total=3,
            products=[("A000000000003", True)],
        ),
        (ids["essence_serum_ampoule"], 1): _category_html(
            category_id=ids["essence_serum_ampoule"],
            page=1,
            rows_per_page=2,
            total=2,
            products=[("A000000000002", False), ("A000000000005", False)],
        ),
        (ids["cream"], 1): _category_html(
            category_id=ids["cream"],
            page=1,
            rows_per_page=2,
            total=1,
            products=[("A000000000004", True)],
        ),
        (ids["lotion"], 1): _category_html(
            category_id=ids["lotion"],
            page=1,
            rows_per_page=2,
            total=1,
            products=[("A000000000006", False)],
        ),
    }
    path = tmp_path / "oliveyoung.yaml"
    path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path, pages


class FakeCatalogClient:
    is_offline_test_double = True

    def __init__(
        self,
        pages: dict[tuple[str, int], bytes],
        *,
        fail_on_category_page: tuple[str, int] | None = None,
        review_pages: list[bytes] | None = None,
    ) -> None:
        self.pages = pages
        self.request_count = 0
        self.urls: list[str] = []
        self.closed = False
        self.fail_on_category_page = fail_on_category_page
        self.category_requests: list[tuple[str, int]] = []
        self.review_pages = list(review_pages or [])
        self.review_requests: list[dict[str, Any]] = []
        self.request_headers: list[dict[str, str]] = []
        self.request_records: list[dict[str, Any]] = []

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
        self.request_headers.append(dict(headers or {}))
        params = dict(params or {})
        self.request_records.append(
            {
                "method": method,
                "url": url,
                "params": params,
                "json": dict(json_body or {}),
            }
        )
        if "getMCategoryList.do" in url:
            key = (str(params["dispCatNo"]), int(params["pageIdx"]))
            self.category_requests.append(key)
            if key == self.fail_on_category_page:
                raise RuntimeError("synthetic category interruption")
            content = self.pages[key]
            content_type = "text/html; charset=utf-8"
        elif "getGoodsDetail.do" in url:
            content = (FIXTURES / "oliveyoung_product_sample.html").read_bytes()
            content_type = "text/html; charset=utf-8"
        elif url.endswith("/stats"):
            content = (FIXTURES / "oliveyoung_review_stats_sample.json").read_bytes()
            content_type = "application/json"
        elif url.endswith("/cursor"):
            if not self.review_pages:
                raise AssertionError("unexpected review cursor request")
            self.review_requests.append(dict(json_body or {}))
            content = self.review_pages.pop(0)
            content_type = "application/json"
        elif url.endswith("/goods/api/v1/article"):
            content = (FIXTURES / "oliveyoung_product_article_sample.json").read_bytes()
            content_type = "application/json"
        elif "image.oliveyoung.co.kr" in url:
            content = b"\xff\xd8" + b"offline-catalog-image" * 20
            content_type = "image/jpeg"
        else:
            raise AssertionError(f"unexpected fake request: {method} {url}")
        final_url = f"{url}?{urlencode(params)}" if params else url
        return CapturedResponse(
            request_url=url,
            final_url=final_url,
            method=method,
            request_params=params,
            request_json=dict(json_body) if json_body is not None else None,
            status=200,
            fetched_at=datetime(2026, 8, 10, 10, 0, tzinfo=timezone.utc),
            headers={"content-type": content_type},
            content=content,
            text=content.decode("utf-8", errors="replace"),
        )


class NoRequestClient(FakeCatalogClient):
    def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
        raise AssertionError(f"resume unexpectedly requested {method} {url}")


def _ingredients_detail_html(source_product_id: str) -> bytes:
    """Add Next option data to a detail that already contains ingredients."""

    product = {
        "goodsNumber": source_product_id,
        "goodsName": f"ingredient test {source_product_id}",
        "onlineBrandName": "test brand",
        "salePrice": 20_000,
        "finalPrice": 10_000,
        "liquorFlag": False,
        "options": [{"standardCode": "STD-001", "optionName": "default"}],
    }
    query = {
        "queryKey": ["goods", source_product_id],
        "state": {"data": {"data": product}},
    }
    chunk = "0:" + json.dumps(query, ensure_ascii=False, separators=(",", ":"))
    payload = json.dumps([1, chunk], ensure_ascii=False, separators=(",", ":"))
    base = (FIXTURES / "oliveyoung_product_sample.html").read_text(encoding="utf-8")
    return base.replace(
        "</body>",
        f"<script>self.__next_f.push({payload})</script></body>",
    ).encode("utf-8")


class IngredientsCatalogClient(FakeCatalogClient):
    """Return detail HTML that requires the official article endpoint."""

    def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
        if "getGoodsDetail.do" not in url:
            return super().request(method, url, **kwargs)
        params = dict(kwargs.get("params") or {})
        source_product_id = str(params["goodsNo"])
        content = _ingredients_detail_html(source_product_id)
        self.request_count += 1
        self.urls.append(url)
        self.request_headers.append(dict(kwargs.get("headers") or {}))
        self.request_records.append(
            {
                "method": method,
                "url": url,
                "params": params,
                "json": dict(kwargs.get("json_body") or {}),
            }
        )
        return CapturedResponse(
            request_url=url,
            final_url=f"{url}?{urlencode(params)}",
            method=method,
            request_params=params,
            request_json=None,
            status=200,
            fetched_at=datetime(2026, 8, 10, 10, 0, tzinfo=timezone.utc),
            headers={"content-type": "text/html; charset=utf-8"},
            content=content,
            text=content.decode("utf-8"),
        )


class StatsFailingCatalogClient(FakeCatalogClient):
    def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
        if url.endswith("/stats"):
            self.request_count += 1
            self.urls.append(url)
            raise RuntimeError("synthetic review stats failure")
        return super().request(method, url, **kwargs)


class Review406CatalogClient(FakeCatalogClient):
    def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
        if url.endswith("/stats") or url.endswith("/cursor"):
            self.request_count += 1
            self.urls.append(url)
            self.request_headers.append(dict(kwargs.get("headers") or {}))
            body = b"review endpoint rejected"
            response = CapturedResponse(
                request_url=url,
                final_url=url,
                method=method,
                request_params=dict(kwargs.get("params") or {}),
                request_json=(
                    dict(kwargs["json_body"])
                    if kwargs.get("json_body") is not None
                    else None
                ),
                status=406,
                fetched_at=datetime(2026, 8, 10, 10, 0, tzinfo=timezone.utc),
                headers={"content-type": "text/html"},
                content=body,
                text=body.decode("utf-8"),
            )
            raise HttpStatusError(response)
        return super().request(method, url, **kwargs)


class CapturingNoRequestLiveClient:
    """PoliteHttpClient stand-in that captures runtime bounds and forbids I/O."""

    instances: list[CapturingNoRequestLiveClient] = []

    def __init__(self, config: dict[str, Any], *, allow_network: bool) -> None:
        self.config = config
        self.allow_network = allow_network
        self.request_count = 0
        self.closed = False
        type(self).instances.append(self)

    def close(self) -> None:
        self.closed = True

    def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
        self.request_count += 1
        raise AssertionError(f"H-013 preflight unexpectedly requested {method} {url}")


def _seed_h010_failure(crawler: OliveYoungCatalogCrawler, *, attempts: int = 1) -> None:
    category = crawler.config.catalog_scope.categories["skin_toner"]
    body = "<html><title>Just a moment...</title></html>"
    digest = sha256(body.encode("utf-8")).hexdigest()
    raw = write_raw(
        "oliveyoung",
        RawKind.RANKING,
        f"{ranking_raw_id(category.id, 1)}_http403_{digest[:12]}",
        {
            "url": (
                "https://www.oliveyoung.co.kr/store/display/getMCategoryList.do"
                f"?dispCatNo={category.id}&pageIdx=1&rowsPerPage=2"
            ),
            "method": "GET",
            "params": {
                "query": {
                    "dispCatNo": category.id,
                    "pageIdx": 1,
                    "rowsPerPage": 2,
                }
            },
            "status": 403,
            "fetched_at": "2026-08-10T10:00:00Z",
            "collector": "script",
            "page": 1,
            "payload_sha256": digest,
        },
        body,
        root=crawler.raw_root,
    )
    state = RankingPageState(
        page=1,
        status=StageStatus.PERMANENT_FAILED,
        attempts=attempts,
        raw_paths=[str(raw.path.relative_to(crawler.project_root))],
        last_error="HTTP 403",
    )
    crawler.checkpoint.categories["skin_toner"].pages[1] = state
    crawler._save_checkpoint()


def _seed_review_406_failures(
    crawler: OliveYoungCatalogCrawler,
    product_id: str | None = None,
) -> tuple[str, list[str]]:
    product_id = product_id or crawler.checkpoint.product_order[0]
    body = "review endpoint rejected"
    digest = sha256(body.encode("utf-8")).hexdigest()
    refs: list[str] = []
    specs = (
        (
            "review_stats",
            f"{product_id}_stats",
            "GET",
            crawler._endpoint_url("review_stats").format(product_id=product_id),
            {"query": {}},
        ),
        (
            "reviews",
            product_id,
            "POST",
            crawler._endpoint_url("review_cursor_current"),
            {
                "query": {},
                "json": {
                    "goodsNumber": product_id,
                    "page": 0,
                    "reviewType": "ALL",
                    "size": 10,
                    "sortType": "DATETIME_DESC",
                },
            },
        ),
    )
    product_state = crawler.checkpoint.products[product_id]
    for stage, raw_id, method, url, params in specs:
        raw = write_raw(
            "oliveyoung",
            RawKind.REVIEW,
            f"{raw_id}_http406_{digest[:12]}",
            {
                "url": url,
                "method": method,
                "params": params,
                "status": 406,
                "fetched_at": "2026-08-10T10:00:00Z",
                "collector": "script",
                "page": 1,
                "payload_sha256": digest,
            },
            body,
            root=crawler.raw_root,
        )
        ref = str(raw.path.relative_to(crawler.project_root))
        refs.append(ref)
        setattr(
            product_state,
            stage,
            StageState(
                status=StageStatus.PERMANENT_FAILED,
                attempts=1,
                raw_paths=[ref],
                last_error="HTTP 406",
            ),
        )
    crawler._save_checkpoint()
    return product_id, refs


def test_h010_reopens_only_verified_first_403_once(tmp_path: Path) -> None:
    config_path, pages = _temporary_config(tmp_path)
    client = FakeCatalogClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        _seed_h010_failure(crawler)
        state = crawler.checkpoint.categories["skin_toner"].pages[1]
        assert crawler._reopen_h010_category_403("skin_toner", state) is False
        assert state.status is StageStatus.PERMANENT_FAILED

        crawler.allow_browser_fallback = True
        assert crawler._reopen_h010_category_403("skin_toner", state) is True
        assert state.status is StageStatus.PENDING
        assert state.attempts == 1
        assert state.last_error is None
        assert "h010_visible_browser_retry" in state.warnings

        state.status = StageStatus.PERMANENT_FAILED
        state.attempts = 2
        state.last_error = "HTTP 403"
        assert crawler._reopen_h010_category_403("skin_toner", state) is False
        assert state.status is StageStatus.PERMANENT_FAILED


def test_h010_runtime_transport_is_bounded_and_listing_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, _ = _temporary_config(tmp_path)
    policy = {
        "crawling": {
            "enabled": True,
            "compliance": {"authorization_confirmed": True},
        },
        "sources": {"oliveyoung": {"enabled": True}},
    }
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(yaml.safe_dump(policy), encoding="utf-8")
    captured: dict[str, Any] = {}

    class CapturingClient:
        def __init__(self, config: dict[str, Any], *, allow_network: bool) -> None:
            captured["config"] = config
            captured["allow_network"] = allow_network

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CapturingClient,
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        allow_network=True,
        allow_browser_fallback=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        assert crawler._allow_browser_fallback("category_listing") is True
        assert crawler._allow_browser_fallback("product") is False
        assert crawler._allow_browser_fallback("review_stats") is False

    http_config = captured["config"]
    assert captured["allow_network"] is True
    assert http_config["normal_403_retries_before_browser"] == 0
    assert http_config["browser_fallback"]["max_bootstraps_per_run"] == 1
    assert http_config["browser_fallback"]["endpoint_allowlist"] == [
        "category_listing"
    ]


def test_category_resume_replays_unfinished_page_before_next_page(
    tmp_path: Path,
) -> None:
    config_path, pages = _temporary_config(tmp_path)
    client = FakeCatalogClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        category = crawler.checkpoint.categories["skin_toner"]
        category.pages[1] = RankingPageState(
            page=1,
            status=StageStatus.RETRYABLE_FAILED,
            attempts=1,
            last_error="synthetic checkpoint replace failure",
        )
        category.next_page = 2
        crawler._collect_category("skin_toner")

    skin_id = yaml.safe_load(config_path.read_text(encoding="utf-8"))["catalog_scope"][
        "categories"
    ]["skin_toner"]["id"]
    assert client.category_requests[:2] == [(skin_id, 1), (skin_id, 2)]


def test_catalog_paginates_deduplicates_and_excludes_all_sold_out(
    tmp_path: Path,
) -> None:
    config_path, pages = _temporary_config(tmp_path)
    client = FakeCatalogClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        summary = crawler.run()

    assert summary.categories_completed == 4
    assert summary.category_pages_collected == 5
    assert summary.listing_occurrences == 7
    assert summary.products_discovered == 4
    assert summary.products_excluded_sold_out == 2
    assert summary.products_selected_for_processing == 1
    assert summary.products_completed == 1
    assert summary.products_incomplete == 0
    assert summary.batch_complete is True
    assert summary.network_requests == 7  # five listing pages + detail + stats
    checkpoint = json.loads(
        (tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json").read_text(
            encoding="utf-8"
        )
    )
    assert checkpoint["schema_version"] == "2.0"
    assert checkpoint["product_order"] == [
        "A000000000001",
        "A000000000002",
        "A000000000005",
        "A000000000006",
    ]
    mixed = checkpoint["products"]["A000000000002"]["memberships"]
    assert {row["is_temporarily_sold_out"] for row in mixed} == {False, True}
    assert len(list((tmp_path / "data/raw").rglob("*0001000100130001_1.json"))) == 1
    assert len(list((tmp_path / "data/raw").rglob("*0001000100130001_2.json"))) == 1


def test_catalog_resume_and_cumulative_batch_do_not_refetch_listings(
    tmp_path: Path,
) -> None:
    config_path, pages = _temporary_config(tmp_path)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=FakeCatalogClient(pages),
    ) as crawler:
        crawler.run()

    expanded_client = FakeCatalogClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=2,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=expanded_client,
    ) as crawler:
        summary = crawler.run()

    assert summary.network_requests == 2  # only second product detail + stats
    assert not any("getMCategoryList.do" in url for url in expanded_client.urls)

    no_request = NoRequestClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=2,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=no_request,
    ) as crawler:
        resumed = crawler.run()
    assert resumed.network_requests == 0


def test_catalog_rejects_legacy_checkpoint_without_modifying_it(tmp_path: Path) -> None:
    config_path, pages = _temporary_config(tmp_path)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    checkpoint_path.parent.mkdir(parents=True)
    original = b'{"schema_version":"1.0"}\n'
    checkpoint_path.write_bytes(original)

    with pytest.raises(ValueError, match="schema v2"):
        OliveYoungCatalogCrawler(
            product_batch_limit=1,
            review_limit=0,
            download_images=False,
            config_path=config_path,
            project_root=tmp_path,
            raw_root=tmp_path / "data/raw",
            _test_client=FakeCatalogClient(pages),
        )
    assert checkpoint_path.read_bytes() == original


def test_catalog_resumes_at_the_first_unfinished_category_page(tmp_path: Path) -> None:
    config_path, pages = _temporary_config(tmp_path)
    first_key, second_key = list(pages)[:2]
    interrupted = FakeCatalogClient(pages, fail_on_category_page=second_key)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=interrupted,
    ) as crawler:
        with pytest.raises(RuntimeError, match="synthetic category interruption"):
            crawler.run()

    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    toner = checkpoint["categories"]["skin_toner"]
    assert toner["pages"]["1"]["status"] == "success"
    assert toner["next_page"] == 2

    resumed_client = FakeCatalogClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=resumed_client,
    ) as crawler:
        crawler.run()

    assert first_key not in resumed_client.category_requests
    assert second_key in resumed_client.category_requests


def test_catalog_collects_twenty_recent_reviews_from_two_current_contract_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, pages = _temporary_config(tmp_path)
    real_load_keys = crawler_module.load_jsonl_keys
    review_key_loads: list[tuple[str, ...]] = []

    def counted_load_keys(
        path: Path, key_fields: tuple[str, ...]
    ) -> set[tuple[str, ...]]:
        if path.name == "reviews.jsonl":
            review_key_loads.append(tuple(key_fields))
        return real_load_keys(path, key_fields)

    monkeypatch.setattr(crawler_module, "load_jsonl_keys", counted_load_keys)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["scope"]["max_review_pages_per_product"] = 1
    config["catalog_scope"]["max_review_pages_per_product"] = 2
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    client = FakeCatalogClient(
        pages,
        review_pages=[
            _review_page(1000, has_next=True),
            _review_page(1010, has_next=False),
        ],
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=20,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        summary = crawler.run()

    assert summary.reviews_written == 20
    assert client.review_requests[0] == {
        "goodsNumber": "A000000000001",
        "page": 0,
        "reviewType": "ALL",
        "size": 10,
        "sortType": "DATETIME_DESC",
    }
    assert client.review_requests[1] == {
        "goodsNumber": "A000000000001",
        "reviewType": "ALL",
        "size": 10,
        "sortType": "DATETIME_DESC",
        "cursorId": 1009,
        "cursorScore": None,
        "cursorCount": None,
    }
    rows = [
        json.loads(line)
        for line in (tmp_path / "data/interim/oliveyoung_catalog/reviews.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    assert len(rows) == 20
    assert len({row["source_review_id"] for row in rows}) == 20
    assert {row["request_sort"] for row in rows} == {"DATETIME_DESC"}
    assert review_key_loads == [
        ("source_product_id", "source_review_id"),
        ("source_product_id", "source_review_id", "review_content_sha256"),
    ]


def test_catalog_stops_before_products_when_a_category_page_repeats(
    tmp_path: Path,
) -> None:
    config_path, pages = _temporary_config(tmp_path)
    first_key, second_key = list(pages)[:2]
    repeated_products = [("A000000000001", False), ("A000000000002", True)]
    pages[first_key] = _category_html(
        category_id=first_key[0],
        page=1,
        rows_per_page=2,
        total=4,
        products=repeated_products,
    )
    pages[second_key] = _category_html(
        category_id=second_key[0],
        page=2,
        rows_per_page=2,
        total=4,
        products=repeated_products,
    )
    client = FakeCatalogClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        with pytest.raises(ValueError, match="repeated the same product page signature"):
            crawler.run()

    assert client.category_requests == [first_key, second_key]
    assert not any("getGoodsDetail.do" in url for url in client.urls)


def test_catalog_rejects_partial_product_overlap_between_pages(tmp_path: Path) -> None:
    config_path, pages = _temporary_config(tmp_path)
    first_key, second_key = list(pages)[:2]
    pages[first_key] = _category_html(
        category_id=first_key[0],
        page=1,
        rows_per_page=2,
        total=3,
        products=[("A000000000001", False), ("A000000000002", False)],
    )
    pages[second_key] = _category_html(
        category_id=second_key[0],
        page=2,
        rows_per_page=2,
        total=3,
        products=[("A000000000002", False)],
    )
    client = FakeCatalogClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        with pytest.raises(ValueError, match="repeated across response pages"):
            crawler.run()

    assert client.category_requests == [first_key, second_key]
    assert not any("getGoodsDetail.do" in url for url in client.urls)


def test_catalog_summary_reports_incomplete_persisted_product_stage(tmp_path: Path) -> None:
    config_path, pages = _temporary_config(tmp_path)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=StatsFailingCatalogClient(pages),
    ) as crawler:
        summary = crawler.run()

    assert summary.products_completed == 0
    assert summary.products_incomplete == 1
    assert summary.batch_complete is False
    checkpoint = json.loads(
        (tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json").read_text(
            encoding="utf-8"
        )
    )
    assert checkpoint["products"]["A000000000001"]["review_stats"]["status"] == (
        "retryable_failed"
    )


def test_catalog_config_change_fails_closed_without_mutating_checkpoint(
    tmp_path: Path,
) -> None:
    config_path, pages = _temporary_config(tmp_path)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=FakeCatalogClient(pages),
    ) as crawler:
        crawler.run()

    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    original = checkpoint_path.read_bytes()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["catalog_scope"]["sort_code"] = "02"
    config["endpoints"]["category_listing"]["params"]["prdSort"] = "02"
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        OliveYoungCatalogCrawler(
            product_batch_limit=1,
            review_limit=0,
            download_images=False,
            config_path=config_path,
            project_root=tmp_path,
            raw_root=tmp_path / "data/raw",
            _test_client=FakeCatalogClient(pages),
        )
    assert checkpoint_path.read_bytes() == original


def test_catalog_live_request_is_blocked_while_network_gates_are_false(
    tmp_path: Path,
) -> None:
    config_path, pages = _temporary_config(tmp_path)

    with pytest.raises(PermissionError, match="three policy gates"):
        OliveYoungCatalogCrawler(
            product_batch_limit=1,
            review_limit=0,
            download_images=False,
            allow_network=True,
            config_path=config_path,
            project_root=tmp_path,
            raw_root=tmp_path / "data/raw",
            _test_client=FakeCatalogClient(pages),
        )


def _seed_completed_listings_with_review_406(
    tmp_path: Path,
) -> tuple[Path, dict[tuple[str, int], bytes], str, list[str]]:
    config_path, pages = _temporary_config(tmp_path)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=FakeCatalogClient(pages),
    ) as crawler:
        for category_key in crawler.config.catalog_scope.categories:
            crawler._collect_category(category_key)
        crawler._rebuild_global_product_order()
        product_id, raw_refs = _seed_review_406_failures(crawler)
    return config_path, pages, product_id, raw_refs


def _seed_review_date_warning(
    crawler: OliveYoungCatalogCrawler,
) -> tuple[str, list[str]]:
    product_id = crawler.checkpoint.product_order[0]
    state = crawler.checkpoint.products[product_id].reviews
    old_refs = list(state.raw_paths)
    request_body = {
        "goodsNumber": product_id,
        "page": 0,
        "reviewType": "ALL",
        "size": 10,
        "sortType": "DATETIME_DESC",
    }
    url = crawler._endpoint_url("review_cursor_current")
    context = {
        "sort_type": "DATETIME_DESC",
        "review_type": "ALL",
        "page_size": 10,
    }
    body = _review_page(4000, has_next=True, created_date="2026.08.10").decode(
        "utf-8"
    )
    digest = sha256(body.encode("utf-8")).hexdigest()
    raw = write_raw(
        "oliveyoung",
        RawKind.REVIEW,
        product_id,
        {
            "url": url,
            "method": "POST",
            "params": {"query": {}, "json": request_body, "context": context},
            "status": 200,
            "fetched_at": "2026-08-10T11:21:00Z",
            "collector": "script",
            "page": 1,
            "content_type": "application/json",
            "payload_sha256": digest,
            "request_fingerprint": stable_json_hash(
                {
                    "method": "POST",
                    "url": url,
                    "params": {},
                    "json": request_body,
                    "context": context,
                }
            ),
        },
        body,
        root=crawler.raw_root,
    )
    raw_ref = str(raw.path.relative_to(crawler.project_root))
    state.status = StageStatus.WARNING
    state.attempts = 2
    state.raw_paths = [*old_refs, raw_ref]
    state.last_error = None
    state.page = 2
    state.page_offset = 0
    state.next_cursor_id = 4009
    state.next_cursor_score = None
    state.next_cursor_count = None
    state.has_next = False
    state.collected = 0
    state.warnings = [*(["review_item_invalid"] * 10), "empty_page_with_has_next"]
    state.implementation_version = "oliveyoung-0.2.1"
    crawler._save_checkpoint()
    return product_id, old_refs + [raw_ref]


def test_review_accept_fix_preserves_catalog_fingerprint(tmp_path: Path) -> None:
    fixed_config, _ = _temporary_config(tmp_path)
    fixed = load_oliveyoung_config(fixed_config)
    assert fixed.http["review_headers"]["Accept"] == (
        "application/json, text/plain, */*"
    )

    legacy_value = yaml.safe_load(fixed_config.read_text(encoding="utf-8"))
    legacy_value["http"]["review_headers"]["Accept"] = (
        'application/json, text/plain, "*/*"'
    )
    legacy_config = tmp_path / "legacy-accept.yaml"
    legacy_config.write_text(
        yaml.safe_dump(legacy_value, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    legacy = load_oliveyoung_config(legacy_config)
    assert stable_json_hash(_catalog_config_payload(fixed)) == stable_json_hash(
        _catalog_config_payload(legacy)
    )


def test_review_batch_failure_breaker_is_runtime_only_for_catalog_fingerprint(
    tmp_path: Path,
) -> None:
    config_path, _ = _temporary_config(tmp_path)
    configured = load_oliveyoung_config(config_path)
    value = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    value["review"].pop("batch_max_consecutive_product_failures")
    without_runtime_key = tmp_path / "without-review-runtime-key.yaml"
    without_runtime_key.write_text(
        yaml.safe_dump(value, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    previous = load_oliveyoung_config(without_runtime_key)

    assert stable_json_hash(_catalog_config_payload(configured)) == stable_json_hash(
        _catalog_config_payload(previous)
    )


def test_ingredients_batch_bounds_are_runtime_only_for_catalog_fingerprint(
    tmp_path: Path,
) -> None:
    config_path, _ = _temporary_config(tmp_path)
    configured = load_oliveyoung_config(config_path)
    value = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    scope_exclusion_rules = value["catalog_ingredients"]["scope_exclusion_rules"]
    value["catalog_ingredients"] = {
        "completed_prefix": 1,
        "target_limit": 4,
        "max_products_per_run": 2,
        "max_consecutive_product_failures": 1,
        "h016_detail_retry": {
            "previous_target_limit": 1,
            "target_limit": 3,
            "max_verified_product_403_reopens": 1,
        },
        "h017_article_retry": {
            "previous_target_limit": 3,
            "target_limit": 4,
            "max_verified_article_403_reopens": 1,
        },
        "h018_article_probe": {
            "previous_target_limit": 3,
            "target_limit": 4,
            "minimum_cooldown_seconds": 3600,
            "max_physical_requests": 1,
        },
        "scope_exclusion_rules": scope_exclusion_rules,
    }
    alternate_path = tmp_path / "alternate-ingredients-runtime-bounds.yaml"
    alternate_path.write_text(
        yaml.safe_dump(value, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    alternate = load_oliveyoung_config(alternate_path)

    assert stable_json_hash(_catalog_config_payload(configured)) == stable_json_hash(
        _catalog_config_payload(alternate)
    )


def test_catalog_accepts_only_the_immediately_previous_parser_fingerprint(
    tmp_path: Path,
) -> None:
    config_path, pages = _temporary_config(tmp_path)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=FakeCatalogClient(pages),
    ) as crawler:
        legacy_config = stable_json_hash(
            _catalog_config_payload(
                crawler.config,
                parser_version="oliveyoung-0.2.1",
            )
        )
        legacy_job = crawler.checkpoint.calculate_job_fingerprint(
            job_id=crawler.checkpoint.job_id,
            contract_version=crawler.checkpoint.contract_version,
            scope_fingerprint=crawler.checkpoint.scope_fingerprint,
            config_fingerprint=legacy_config,
        )
        crawler.checkpoint.config_fingerprint = legacy_config
        crawler.checkpoint.job_fingerprint = legacy_job
        crawler._save_checkpoint()

    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=NoRequestClient(pages),
    ) as resumed:
        assert resumed.checkpoint.config_fingerprint == legacy_config
        assert resumed.checkpoint.job_fingerprint == legacy_job


def test_review_date_probe_reparses_verified_200_without_network_and_only_once(
    tmp_path: Path,
) -> None:
    config_path, pages, product_id, _ = _seed_completed_listings_with_review_406(
        tmp_path
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=10,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=FakeCatalogClient(pages),
    ) as seeded:
        product_id, preserved_refs = _seed_review_date_warning(seeded)
        product_before = seeded.checkpoint.products[product_id].model_dump(mode="json")

    no_request = NoRequestClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=10,
        download_images=False,
        reparse_review_date_probe=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=no_request,
    ) as crawler:
        summary = crawler.run()
        state = crawler.checkpoint.products[product_id]
        reviews_path = crawler.paths["interim_reviews"]
        checkpoint_path = crawler.paths["checkpoint"]

    assert no_request.request_count == 0
    assert summary.network_requests == 0
    assert summary.reviews_written == 10
    assert summary.batch_complete is True
    assert state.reviews.status is StageStatus.SUCCESS
    assert state.reviews.attempts == 2
    assert state.reviews.collected == 10
    assert state.reviews.implementation_version == "oliveyoung-0.2.2"
    assert state.reviews.raw_paths == preserved_refs
    for stage_name in ("detail", "article", "review_stats", "image"):
        assert getattr(state, stage_name).model_dump(mode="json") == product_before[
            stage_name
        ]
    rows = [json.loads(line) for line in reviews_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 10
    assert all(row["written_at"] == "2026-08-10T00:00:00" for row in rows)
    assert all(row["parser_version"] == "oliveyoung-0.2.2" for row in rows)

    checkpoint_before = checkpoint_path.read_bytes()
    second = NoRequestClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=10,
        download_images=False,
        reparse_review_date_probe=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=second,
    ) as crawler:
        with pytest.raises(ValueError, match="exact eligible"):
            crawler.run()
    assert second.request_count == 0
    assert checkpoint_path.read_bytes() == checkpoint_before


def test_review_406_probe_reopens_only_first_product_and_sends_exact_headers(
    tmp_path: Path,
) -> None:
    config_path, pages, product_id, old_raw_refs = (
        _seed_completed_listings_with_review_406(tmp_path)
    )
    client = FakeCatalogClient(
        pages,
        review_pages=[_review_page(3000, has_next=True)],
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=10,
        download_images=True,
        retry_review_406_probe=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        untouched = crawler.checkpoint.products[product_id].model_dump(mode="json")
        summary = crawler.run()
        state = crawler.checkpoint.products[product_id]

    assert client.urls == [
        f"https://m.oliveyoung.co.kr/review/api/v2/reviews/{product_id}/stats",
        "https://m.oliveyoung.co.kr/review/api/v2/reviews/cursor",
    ]
    assert client.request_count == 2
    assert client.request_headers == [
        {
            "Accept": "application/json, text/plain, */*",
            "Origin": "https://www.oliveyoung.co.kr",
            "Referer": "https://www.oliveyoung.co.kr/",
            "Content-Type": "application/json",
        },
        {
            "Accept": "application/json, text/plain, */*",
            "Origin": "https://www.oliveyoung.co.kr",
            "Referer": "https://www.oliveyoung.co.kr/",
            "Content-Type": "application/json",
        },
    ]
    assert client.review_requests == [
        {
            "goodsNumber": product_id,
            "page": 0,
            "reviewType": "ALL",
            "size": 10,
            "sortType": "DATETIME_DESC",
        }
    ]
    assert state.review_stats.status is StageStatus.SUCCESS
    assert state.reviews.status is StageStatus.SUCCESS
    assert state.review_stats.attempts == 2
    assert state.reviews.attempts == 2
    assert set(old_raw_refs).issubset(state.review_stats.raw_paths + state.reviews.raw_paths)
    assert state.detail.model_dump(mode="json") == untouched["detail"]
    assert state.article.model_dump(mode="json") == untouched["article"]
    assert state.image.model_dump(mode="json") == untouched["image"]
    assert summary.batch_complete is True


def test_review_406_probe_second_failure_cannot_reopen(
    tmp_path: Path,
) -> None:
    config_path, pages, product_id, old_raw_refs = (
        _seed_completed_listings_with_review_406(tmp_path)
    )
    failing = Review406CatalogClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=10,
        download_images=False,
        retry_review_406_probe=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=failing,
    ) as crawler:
        summary = crawler.run()
        state = crawler.checkpoint.products[product_id]
        assert state.review_stats.attempts == 2
        assert state.reviews.attempts == 2
        assert state.review_stats.status is StageStatus.PERMANENT_FAILED
        assert state.reviews.status is StageStatus.PERMANENT_FAILED
        assert set(old_raw_refs).issubset(
            state.review_stats.raw_paths + state.reviews.raw_paths
        )
    assert failing.request_count == 2
    assert summary.batch_complete is False

    no_request = NoRequestClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=10,
        download_images=False,
        retry_review_406_probe=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=no_request,
    ) as crawler:
        with pytest.raises(ValueError, match="both eligible first-attempt"):
            crawler.run()
    assert no_request.request_count == 0


def test_review_406_batch_reopens_only_review_stages_and_reaches_twenty(
    tmp_path: Path,
) -> None:
    config_path, pages, product_id, old_raw_refs = (
        _seed_completed_listings_with_review_406(tmp_path)
    )
    client = FakeCatalogClient(
        pages,
        review_pages=[
            _review_page(6000, has_next=True),
            _review_page(6010, has_next=False),
        ],
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=20,
        download_images=True,
        retry_review_406_batch=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        before = crawler.checkpoint.products[product_id].model_dump(mode="json")
        summary = crawler.run()
        state = crawler.checkpoint.products[product_id]

    assert client.urls == [
        f"https://m.oliveyoung.co.kr/review/api/v2/reviews/{product_id}/stats",
        "https://m.oliveyoung.co.kr/review/api/v2/reviews/cursor",
        "https://m.oliveyoung.co.kr/review/api/v2/reviews/cursor",
    ]
    assert client.request_count == 3
    assert state.review_stats.status is StageStatus.SUCCESS
    assert state.reviews.status is StageStatus.SUCCESS
    assert state.review_stats.attempts == 2
    assert state.reviews.attempts == 3
    assert state.reviews.collected == 20
    assert set(old_raw_refs).issubset(
        state.review_stats.raw_paths + state.reviews.raw_paths
    )
    for stage_name in ("detail", "article", "image"):
        assert getattr(state, stage_name).model_dump(mode="json") == before[stage_name]
    assert summary.products_completed == 1
    assert summary.products_incomplete == 0
    assert summary.batch_complete is True


def test_review_406_batch_corrupt_evidence_is_atomic_and_sends_no_request(
    tmp_path: Path,
) -> None:
    config_path, pages, product_id, _ = _seed_completed_listings_with_review_406(
        tmp_path
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=20,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=FakeCatalogClient(pages),
    ) as seeded:
        seeded.checkpoint.products[product_id].reviews.raw_paths = []
        seeded._save_checkpoint()
        checkpoint_path = seeded.paths["checkpoint"]
    checkpoint_before = checkpoint_path.read_bytes()

    no_request = NoRequestClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=20,
        download_images=False,
        retry_review_406_batch=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=no_request,
    ) as crawler:
        with pytest.raises(ValueError, match="lacks eligible first-attempt 406"):
            crawler.run()

    assert no_request.request_count == 0
    assert checkpoint_path.read_bytes() == checkpoint_before


def test_review_406_batch_does_not_reopen_second_permanent_failure(
    tmp_path: Path,
) -> None:
    config_path, pages, product_id, _ = _seed_completed_listings_with_review_406(
        tmp_path
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=20,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=FakeCatalogClient(pages),
    ) as seeded:
        seeded.checkpoint.products[product_id].review_stats.attempts = 2
        seeded._save_checkpoint()
        checkpoint_path = seeded.paths["checkpoint"]
    checkpoint_before = checkpoint_path.read_bytes()

    no_request = NoRequestClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=20,
        download_images=False,
        retry_review_406_batch=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=no_request,
    ) as crawler:
        with pytest.raises(ValueError, match="lacks eligible first-attempt 406"):
            crawler.run()

    assert no_request.request_count == 0
    assert checkpoint_path.read_bytes() == checkpoint_before


def test_review_406_batch_continues_verified_first_product_from_ten_to_twenty(
    tmp_path: Path,
) -> None:
    config_path, pages, product_id, _ = _seed_completed_listings_with_review_406(
        tmp_path
    )
    probe_client = FakeCatalogClient(
        pages,
        review_pages=[_review_page(7000, has_next=True)],
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=10,
        download_images=False,
        retry_review_406_probe=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=probe_client,
    ) as probe:
        probe.run()
        stats_attempts = probe.checkpoint.products[product_id].review_stats.attempts

    batch_client = FakeCatalogClient(
        pages,
        review_pages=[_review_page(7010, has_next=False)],
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=20,
        download_images=False,
        retry_review_406_batch=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=batch_client,
    ) as crawler:
        summary = crawler.run()
        state = crawler.checkpoint.products[product_id]

    assert batch_client.urls == [
        "https://m.oliveyoung.co.kr/review/api/v2/reviews/cursor"
    ]
    assert batch_client.review_requests == [
        {
            "goodsNumber": product_id,
            "reviewType": "ALL",
            "size": 10,
            "sortType": "DATETIME_DESC",
            "cursorId": 7009,
            "cursorScore": None,
            "cursorCount": None,
        }
    ]
    assert state.review_stats.attempts == stats_attempts
    assert state.reviews.status is StageStatus.SUCCESS
    assert state.reviews.collected == 20
    assert summary.reviews_written == 10
    assert summary.batch_complete is True


def test_review_406_batch_requires_configured_default_scope(tmp_path: Path) -> None:
    config_path, pages = _temporary_config(tmp_path)
    with pytest.raises(ValueError, match="default product batch limit"):
        OliveYoungCatalogCrawler(
            product_batch_limit=2,
            review_limit=20,
            retry_review_406_batch=True,
            config_path=config_path,
            project_root=tmp_path,
            raw_root=tmp_path / "data/raw",
            _test_client=FakeCatalogClient(pages),
        )
    with pytest.raises(ValueError, match="approved review limit"):
        OliveYoungCatalogCrawler(
            product_batch_limit=1,
            review_limit=10,
            retry_review_406_batch=True,
            config_path=config_path,
            project_root=tmp_path,
            raw_root=tmp_path / "data/raw",
            _test_client=FakeCatalogClient(pages),
        )


def test_review_406_batch_breaks_after_two_stats_failures_without_review_posts(
    tmp_path: Path,
) -> None:
    config_path, pages = _temporary_config(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["catalog_scope"]["default_product_batch_limit"] = 2
    config["review"]["batch_max_consecutive_product_failures"] = 2
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=2,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=FakeCatalogClient(pages),
    ) as seeded:
        for category_key in seeded.config.catalog_scope.categories:
            seeded._collect_category(category_key)
        seeded._rebuild_global_product_order()
        product_ids = seeded.checkpoint.product_order[:2]
        for product_id in product_ids:
            _seed_review_406_failures(seeded, product_id)

    failing = StatsFailingCatalogClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=2,
        review_limit=20,
        download_images=False,
        retry_review_406_batch=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=failing,
    ) as crawler:
        summary = crawler.run()
        states = [crawler.checkpoint.products[product_id] for product_id in product_ids]

    assert failing.request_count == 2
    assert all(url.endswith("/stats") for url in failing.urls)
    assert all(state.review_stats.status is StageStatus.RETRYABLE_FAILED for state in states)
    assert all(state.reviews.status is StageStatus.PENDING for state in states)
    assert summary.products_completed == 0
    assert summary.products_incomplete == 2
    assert summary.batch_complete is False


def _seed_cumulative_expansion(
    tmp_path: Path,
) -> tuple[Path, dict[tuple[str, int], bytes], list[str]]:
    """Create a completed listing and one proven prior product without HTTP reuse."""

    config_path, pages = _temporary_config(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["catalog_expansion"] = {
        "previous_limit": 1,
        "target_limit": 4,
        "max_consecutive_product_failures": 2,
        "max_verified_product_403_reopens": 2,
    }
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=20,
        download_images=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=FakeCatalogClient(pages),
    ) as crawler:
        for category_key in crawler.config.catalog_scope.categories:
            crawler._collect_category(category_key)
        crawler._rebuild_global_product_order()
        product_ids = list(crawler.checkpoint.product_order)
        prior = crawler.checkpoint.products[product_ids[0]]
        prior.detail.status = StageStatus.SUCCESS
        prior.article.status = StageStatus.SUCCESS
        prior.review_stats.status = StageStatus.SUCCESS
        prior.reviews.status = StageStatus.SUCCESS
        prior.reviews.has_next = False
        prior.reviews.collected = 0
        prior.image.status = StageStatus.SUCCESS
        crawler._save_checkpoint()
    return config_path, pages, product_ids


def _enabled_policy(tmp_path: Path) -> Path:
    policy = {
        "crawling": {
            "enabled": True,
            "compliance": {"authorization_confirmed": True},
        },
        "sources": {"oliveyoung": {"enabled": True}},
    }
    path = tmp_path / "policy.yaml"
    path.write_text(
        yaml.safe_dump(policy, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def _seed_h013_product_detail_403s(
    tmp_path: Path,
) -> tuple[Path, Path, dict[tuple[str, int], bytes], list[str]]:
    config_path, pages, product_ids = _seed_cumulative_expansion(tmp_path)
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=20,
        download_images=True,
        expand_cumulative_50=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=FakeCatalogClient(pages),
    ) as crawler:
        for product_id in product_ids[1:3]:
            body = f"<html><title>Just a moment</title><p>{product_id}</p></html>"
            digest = sha256(body.encode("utf-8")).hexdigest()
            request_url = crawler._endpoint_url("product")
            request_fingerprint = stable_json_hash(
                {
                    "method": "GET",
                    "url": request_url,
                    "params": {"goodsNo": product_id},
                    "json": None,
                    "context": {"failed_status": 403},
                }
            )
            raw = write_raw(
                "oliveyoung",
                RawKind.PRODUCT,
                f"{product_id}_http403_{digest[:12]}",
                {
                    "url": f"{request_url}?goodsNo={product_id}",
                    "method": "GET",
                    "params": {
                        "query": {"goodsNo": product_id},
                        "context": {"failed_status": 403},
                    },
                    "status": 403,
                    "fetched_at": "2026-08-10T12:43:12Z",
                    "collector": "script",
                    "page": 1,
                    "payload_sha256": digest,
                    "request_fingerprint": request_fingerprint,
                    "response_headers": {"cf-mitigated": "challenge"},
                },
                body,
                root=crawler.raw_root,
            )
            crawler.checkpoint.products[product_id].detail = StageState(
                status=StageStatus.PERMANENT_FAILED,
                attempts=1,
                raw_paths=[raw.path.relative_to(tmp_path).as_posix()],
                last_error="HTTP 403",
            )
        crawler._save_checkpoint()
    return config_path, _enabled_policy(tmp_path), pages, product_ids


def test_cumulative_50_expansion_processes_only_new_slice_and_resumes(
    tmp_path: Path,
) -> None:
    config_path, pages, product_ids = _seed_cumulative_expansion(tmp_path)
    review_pages = [
        page
        for product_offset in range(3)
        for page in (
            _review_page(1000 + product_offset * 100, has_next=True),
            _review_page(1010 + product_offset * 100, has_next=False),
        )
    ]
    client = FakeCatalogClient(pages, review_pages=review_pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=20,
        download_images=True,
        expand_cumulative_50=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        summary = crawler.run()

    request_evidence = json.dumps(client.request_records, ensure_ascii=False)
    assert client.category_requests == []
    assert product_ids[0] not in request_evidence
    assert all(product_id in request_evidence for product_id in product_ids[1:4])
    assert summary.products_selected_for_processing == 3
    assert summary.products_completed == 3
    assert summary.products_incomplete == 0
    assert summary.batch_complete is True
    assert summary.network_requests == 15

    no_request = NoRequestClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=20,
        download_images=True,
        expand_cumulative_50=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=no_request,
    ) as crawler:
        resumed = crawler.run()
    assert resumed.network_requests == 0
    assert resumed.products_completed == 3
    assert resumed.batch_complete is True


def test_cumulative_50_expansion_preflight_failure_is_checkpoint_noop(
    tmp_path: Path,
) -> None:
    config_path, pages, product_ids = _seed_cumulative_expansion(tmp_path)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["products"][product_ids[0]]["reviews"]["has_next"] = True
    checkpoint_path.write_text(
        json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    before = checkpoint_path.read_bytes()
    client = NoRequestClient(pages)

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=20,
        download_images=True,
        expand_cumulative_50=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        with pytest.raises(ValueError, match="prerequisite product is incomplete"):
            crawler.run()

    assert checkpoint_path.read_bytes() == before


def test_cumulative_50_expansion_stops_after_two_incomplete_products(
    tmp_path: Path,
) -> None:
    config_path, pages, product_ids = _seed_cumulative_expansion(tmp_path)
    failing = StatsFailingCatalogClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=20,
        download_images=True,
        expand_cumulative_50=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=failing,
    ) as crawler:
        summary = crawler.run()
        selected_states = [
            crawler.checkpoint.products[product_id] for product_id in product_ids[1:4]
        ]

    assert failing.category_requests == []
    assert failing.request_count == 4  # detail + failing stats for two products
    assert all(url.endswith("/stats") for url in failing.urls if "/review/" in url)
    assert all(
        state.review_stats.status is StageStatus.RETRYABLE_FAILED
        for state in selected_states[:2]
    )
    assert all(state.reviews.status is StageStatus.PENDING for state in selected_states)
    assert all(state.image.status is StageStatus.PENDING for state in selected_states)
    assert selected_states[2].detail.status is StageStatus.PENDING
    assert summary.products_completed == 0
    assert summary.products_incomplete == 3
    assert summary.batch_complete is False


def test_h013_runtime_browser_is_bounded_to_product_and_reopens_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h013_product_detail_403s(
        tmp_path
    )
    CapturingNoRequestLiveClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CapturingNoRequestLiveClient,
    )

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=20,
        download_images=True,
        allow_network=True,
        allow_browser_fallback=True,
        expand_cumulative_50=True,
        retry_product_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        selected = crawler._prepare_cumulative_50_expansion()
        states = [crawler.checkpoint.products[product_id] for product_id in product_ids]
        assert [item.source_product_id for item in selected[:2]] == product_ids[1:3]
        assert crawler._allow_browser_fallback("product") is True
        assert crawler._allow_browser_fallback("category_listing") is False
        assert crawler._allow_browser_fallback("product_article") is False
        assert crawler._allow_browser_fallback("review_stats") is False
        assert crawler._allow_browser_fallback("image") is False

    client = CapturingNoRequestLiveClient.instances[-1]
    assert client.request_count == 0
    assert client.config["normal_403_retries_before_browser"] == 0
    assert client.config["browser_fallback"]["enabled"] is True
    assert client.config["browser_fallback"]["endpoint_allowlist"] == ["product"]
    assert client.config["browser_fallback"]["max_bootstraps_per_run"] == 1
    for state in states[1:3]:
        assert state.detail.status is StageStatus.PENDING
        assert state.detail.attempts == 1
        assert state.detail.last_error is None
        assert "h013_visible_browser_retry" in state.detail.warnings
        assert state.article == StageState()
        assert state.review_stats == StageState()
        assert state.reviews == StageState()
        assert state.image == StageState()


def test_h013_corrupt_second_evidence_is_atomic_and_sends_no_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h013_product_detail_403s(
        tmp_path
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    second_ref = checkpoint["products"][product_ids[2]]["detail"]["raw_paths"][0]
    raw_path = tmp_path / second_ref
    envelope = json.loads(raw_path.read_text(encoding="utf-8"))
    envelope["_meta"]["url"] = "https://invalid.example/product"
    raw_path.write_text(
        json.dumps(envelope, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    before = checkpoint_path.read_bytes()
    CapturingNoRequestLiveClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CapturingNoRequestLiveClient,
    )

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=20,
        download_images=True,
        allow_network=True,
        allow_browser_fallback=True,
        expand_cumulative_50=True,
        retry_product_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        with pytest.raises(ValueError, match="verified immutable detail 403"):
            crawler.run()

    assert CapturingNoRequestLiveClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == before


def _seed_ingredients_first_batch(
    tmp_path: Path,
) -> tuple[Path, dict[tuple[str, int], bytes], list[str]]:
    config_path, pages = _temporary_config(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    scope_exclusion_rules = config["catalog_ingredients"]["scope_exclusion_rules"]
    config["catalog_ingredients"] = {
        "completed_prefix": 1,
        "target_limit": 4,
        "max_products_per_run": 3,
        "max_consecutive_product_failures": 2,
        "max_verified_product_403_reopens": 1,
        "h016_detail_retry": {
            "previous_target_limit": 1,
            "target_limit": 4,
            "max_verified_product_403_reopens": 1,
        },
        "h017_article_retry": {
            "previous_target_limit": 3,
            "target_limit": 4,
            "max_verified_article_403_reopens": 1,
        },
        "h018_article_probe": {
            "previous_target_limit": 3,
            "target_limit": 4,
            "minimum_cooldown_seconds": 3600,
            "max_physical_requests": 1,
        },
        "scope_exclusion_rules": scope_exclusion_rules,
    }
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=FakeCatalogClient(pages),
    ) as crawler:
        crawler.run()
        product_ids = list(crawler.checkpoint.product_order)
        first = product_ids[0]
        first_state = crawler.checkpoint.products[first]
        if "product_ingredients_raw_missing" not in first_state.detail.warnings:
            first_state.detail.warnings.append("product_ingredients_raw_missing")
        article_body = (
            FIXTURES / "oliveyoung_product_article_sample.json"
        ).read_text(encoding="utf-8")
        article_digest = sha256(article_body.encode("utf-8")).hexdigest()
        article_raw = write_raw(
            "oliveyoung",
            RawKind.PRODUCT,
            f"{first}_article_v2",
            {
                "url": crawler._endpoint_url("product_article"),
                "method": "POST",
                "params": {"context": {"content_origin": "official_product_notice"}},
                "status": 200,
                "fetched_at": "2026-08-10T10:01:00Z",
                "collector": "script",
                "page": 1,
                "payload_sha256": article_digest,
            },
            article_body,
            root=crawler.raw_root,
        )
        article_ref = article_raw.path.relative_to(tmp_path).as_posix()
        parsed_article = crawler_module.parse_product_article_json(
            json.loads(article_body),
            source_product_id=first,
            label_aliases=crawler.config.selectors["product"]["label_aliases"],
        ).items[0]
        article_path = crawler.paths["interim_product_articles"]
        article_path.parent.mkdir(parents=True, exist_ok=True)
        article_path.write_text(
            json.dumps(
                {
                    **parsed_article.model_dump(mode="json"),
                    "raw_ref": article_ref,
                    "payload_sha256": article_digest,
                    "content_origin": "official_product_notice",
                    "parser_version": crawler_module.PARSER_VERSION,
                    "parsed_at": "2026-08-10T10:01:00+00:00",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        first_state.article = StageState(
            status=StageStatus.SUCCESS,
            attempts=1,
            raw_paths=[article_ref],
            collected=1,
            implementation_version="article-v2-charset-verified",
        )
        crawler._save_checkpoint()
    assert len(product_ids) == 4
    return config_path, pages, product_ids


class DetailFailingIngredientsClient(FakeCatalogClient):
    def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
        if "getGoodsDetail.do" in url:
            self.request_count += 1
            self.urls.append(url)
            self.request_records.append(
                {"method": method, "url": url, "params": dict(kwargs.get("params") or {})}
            )
            raise RuntimeError("synthetic detail failure")
        return super().request(method, url, **kwargs)


class Detail403IngredientsClient(FakeCatalogClient):
    def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
        if "getGoodsDetail.do" in url:
            self.request_count += 1
            self.urls.append(url)
            params = dict(kwargs.get("params") or {})
            response = CapturedResponse(
                request_url=url,
                final_url=f"{url}?{urlencode(params)}",
                method=method,
                request_params=params,
                request_json=None,
                status=403,
                fetched_at=datetime(2026, 8, 10, 15, 0, tzinfo=timezone.utc),
                headers={"content-type": "text/html"},
                content=b"synthetic challenge",
                text="synthetic challenge",
            )
            raise HttpStatusError(response)
        return super().request(method, url, **kwargs)


class Article403IngredientsClient(IngredientsCatalogClient):
    def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
        if not url.endswith("/goods/api/v1/article"):
            return super().request(method, url, **kwargs)
        self.request_count += 1
        self.urls.append(url)
        body = b"synthetic article challenge"
        response = CapturedResponse(
            request_url=url,
            final_url=url,
            method=method,
            request_params={},
            request_json=dict(kwargs.get("json_body") or {}),
            status=403,
            fetched_at=datetime(2026, 8, 10, 15, 0, tzinfo=timezone.utc),
            headers={"content-type": "text/html", "cf-mitigated": "challenge"},
            content=body,
            text=body.decode("utf-8"),
        )
        raise HttpStatusError(response)


def test_ingredients_first_skips_prefix_and_never_calls_listing_review_or_image(
    tmp_path: Path,
) -> None:
    config_path, pages, product_ids = _seed_ingredients_first_batch(tmp_path)
    client = IngredientsCatalogClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        ingredients_first=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        summary = crawler.run()

    evidence = json.dumps(client.request_records, ensure_ascii=False)
    assert client.category_requests == []
    assert product_ids[0] not in evidence
    assert all(product_id in evidence for product_id in product_ids[1:])
    assert all(
        "getGoodsDetail.do" in record["url"]
        or record["url"].endswith("/goods/api/v1/article")
        for record in client.request_records
    )
    assert summary.products_selected_for_processing == 3
    assert summary.products_completed == 3
    assert summary.products_incomplete == 0
    assert summary.network_requests == 6
    assert summary.batch_complete is True

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        ingredients_first=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=NoRequestClient(pages),
    ) as crawler:
        resumed = crawler.run()
    assert resumed.network_requests == 0
    assert resumed.products_completed == 3
    assert resumed.batch_complete is True


def test_ingredients_first_breaker_stops_after_two_incomplete_products(
    tmp_path: Path,
) -> None:
    config_path, pages, product_ids = _seed_ingredients_first_batch(tmp_path)
    client = DetailFailingIngredientsClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        ingredients_first=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        summary = crawler.run()
        states = [crawler.checkpoint.products[pid] for pid in product_ids[1:]]

    assert client.request_count == 2
    assert all(state.detail.status is StageStatus.RETRYABLE_FAILED for state in states[:2])
    assert all(state.article.status is StageStatus.PENDING for state in states)
    assert states[2].detail.status is StageStatus.PENDING
    assert all(state.review_stats == StageState() for state in states)
    assert all(state.reviews == StageState() for state in states)
    assert all(state.image == StageState() for state in states)
    assert summary.products_completed == 0
    assert summary.products_incomplete == 3
    assert summary.batch_complete is False


def test_ingredients_first_http403_stops_immediately_without_downstream(
    tmp_path: Path,
) -> None:
    config_path, pages, product_ids = _seed_ingredients_first_batch(tmp_path)
    client = Detail403IngredientsClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        ingredients_first=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        assert crawler._allow_browser_fallback("product") is False
        summary = crawler.run()
        states = [crawler.checkpoint.products[pid] for pid in product_ids[1:]]

    assert client.request_count == 1
    assert states[0].detail.status is StageStatus.PERMANENT_FAILED
    assert states[0].article.status is StageStatus.PENDING
    assert states[1].detail.status is StageStatus.PENDING
    assert summary.products_incomplete == 3
    assert summary.batch_complete is False


def test_ingredients_first_article_http403_stops_after_one_product(
    tmp_path: Path,
) -> None:
    config_path, pages, product_ids = _seed_ingredients_first_batch(tmp_path)
    client = Article403IngredientsClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        ingredients_first=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        summary = crawler.run()
        states = [crawler.checkpoint.products[pid] for pid in product_ids[1:]]

    assert client.request_count == 2
    assert states[0].detail.status in {StageStatus.SUCCESS, StageStatus.WARNING}
    assert states[0].article.status is StageStatus.PERMANENT_FAILED
    assert states[1].detail.status is StageStatus.PENDING
    assert all(state.review_stats == StageState() for state in states)
    assert all(state.reviews == StageState() for state in states)
    assert all(state.image == StageState() for state in states)
    assert summary.products_completed == 0
    assert summary.products_incomplete == 3
    assert summary.batch_complete is False


def test_ingredients_first_cumulative_target_has_exact_slice_count(tmp_path: Path) -> None:
    config_path, pages, product_ids = _seed_ingredients_first_batch(tmp_path)
    client = IngredientsCatalogClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=3,
        review_limit=0,
        download_images=False,
        ingredients_first=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        summary = crawler.run()

    evidence = json.dumps(client.request_records, ensure_ascii=False)
    assert summary.products_selected_for_processing == 2
    assert summary.products_completed == 2
    assert summary.network_requests == 4
    assert product_ids[3] not in evidence
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    persisted = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    assert all(
        persisted["products"][product_id]["article"]["status"]
        == StageStatus.SUCCESS
        for product_id in product_ids[1:3]
    )
    assert (
        persisted["products"][product_ids[3]]["detail"]["status"]
        == StageStatus.PENDING
    )


@pytest.mark.parametrize(
    "corruption",
    ["request_fingerprint", "cf_mitigated"],
)
def test_h013_rejects_corrupt_request_or_cloudflare_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h013_product_detail_403s(
        tmp_path
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    raw_ref = checkpoint["products"][product_ids[2]]["detail"]["raw_paths"][0]
    raw_path = tmp_path / raw_ref
    envelope = json.loads(raw_path.read_text(encoding="utf-8"))
    if corruption == "request_fingerprint":
        envelope["_meta"]["request_fingerprint"] = "0" * 64
    else:
        envelope["_meta"]["response_headers"]["cf-mitigated"] = "not-a-challenge"
    raw_path.write_text(
        json.dumps(envelope, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    before = checkpoint_path.read_bytes()
    CapturingNoRequestLiveClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CapturingNoRequestLiveClient,
    )

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=20,
        download_images=True,
        allow_network=True,
        allow_browser_fallback=True,
        expand_cumulative_50=True,
        retry_product_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        with pytest.raises(ValueError, match="verified immutable detail 403"):
            crawler.run()

    assert CapturingNoRequestLiveClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == before


def test_h013_initial_permanent_failure_requires_exactly_one_raw_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h013_product_detail_403s(
        tmp_path
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    detail = checkpoint["products"][product_ids[1]]["detail"]
    detail["raw_paths"].append(detail["raw_paths"][0])
    checkpoint_path.write_text(
        json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    before = checkpoint_path.read_bytes()
    CapturingNoRequestLiveClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CapturingNoRequestLiveClient,
    )

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=20,
        download_images=True,
        allow_network=True,
        allow_browser_fallback=True,
        expand_cumulative_50=True,
        retry_product_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        with pytest.raises(ValueError, match="exactly one raw path"):
            crawler.run()

    assert CapturingNoRequestLiveClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == before


def test_h013_marked_retryable_detail_is_resume_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h013_product_detail_403s(
        tmp_path
    )
    CapturingNoRequestLiveClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CapturingNoRequestLiveClient,
    )

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=20,
        download_images=True,
        allow_network=True,
        allow_browser_fallback=True,
        expand_cumulative_50=True,
        retry_product_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        crawler._prepare_cumulative_50_expansion()
        state = crawler.checkpoint.products[product_ids[1]].detail
        state.status = StageStatus.RETRYABLE_FAILED
        state.attempts = 2
        state.last_error = "synthetic transport interruption"
        crawler._save_checkpoint()

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=20,
        download_images=True,
        allow_network=True,
        allow_browser_fallback=True,
        expand_cumulative_50=True,
        retry_product_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as resumed:
        selected = resumed._prepare_cumulative_50_expansion()

    assert len(selected) == 3
    assert CapturingNoRequestLiveClient.instances[-1].request_count == 0


def test_h013_second_permanent_failure_cannot_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h013_product_detail_403s(
        tmp_path
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    CapturingNoRequestLiveClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CapturingNoRequestLiveClient,
    )

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=20,
        download_images=True,
        allow_network=True,
        allow_browser_fallback=True,
        expand_cumulative_50=True,
        retry_product_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        crawler._prepare_cumulative_50_expansion()
        state = crawler.checkpoint.products[product_ids[1]].detail
        state.status = StageStatus.PERMANENT_FAILED
        state.attempts = 2
        state.last_error = "HTTP 403"
        crawler._save_checkpoint()

    before = checkpoint_path.read_bytes()
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=20,
        download_images=True,
        allow_network=True,
        allow_browser_fallback=True,
        expand_cumulative_50=True,
        retry_product_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        with pytest.raises(ValueError, match="second permanent detail failure"):
            crawler.run()

    assert CapturingNoRequestLiveClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == before


def _seed_h014_ingredients_detail_403(
    tmp_path: Path,
) -> tuple[Path, Path, dict[tuple[str, int], bytes], list[str]]:
    config_path, pages, product_ids = _seed_ingredients_first_batch(tmp_path)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=NoRequestClient(pages),
    ) as crawler:
        product_id = product_ids[1]
        body = f"<html><title>Just a moment</title><p>{product_id}</p></html>"
        digest = sha256(body.encode("utf-8")).hexdigest()
        request_url = crawler._endpoint_url("product")
        request_fingerprint = stable_json_hash(
            {
                "method": "GET",
                "url": request_url,
                "params": {"goodsNo": product_id},
                "json": None,
                "context": {"failed_status": 403},
            }
        )
        raw = write_raw(
            "oliveyoung",
            RawKind.PRODUCT,
            f"{product_id}_http403_{digest[:12]}",
            {
                "url": f"{request_url}?goodsNo={product_id}",
                "method": "GET",
                "params": {
                    "query": {"goodsNo": product_id},
                    "context": {"failed_status": 403},
                },
                "status": 403,
                "fetched_at": "2026-08-10T16:00:00Z",
                "collector": "script",
                "page": 1,
                "payload_sha256": digest,
                "request_fingerprint": request_fingerprint,
                "response_headers": {"cf-mitigated": "challenge"},
            },
            body,
            root=crawler.raw_root,
        )
        crawler.checkpoint.products[product_id].detail = StageState(
            status=StageStatus.PERMANENT_FAILED,
            attempts=1,
            raw_paths=[raw.path.relative_to(tmp_path).as_posix()],
            last_error="HTTP 403",
        )
        crawler._save_checkpoint()
    return config_path, _enabled_policy(tmp_path), pages, product_ids


class SuccessfulH014LiveClient:
    """Live-client stand-in proving endpoint flags without making any request."""

    instances: list[SuccessfulH014LiveClient] = []
    fail_product_id: str | None = None

    def __init__(self, config: dict[str, Any], *, allow_network: bool) -> None:
        self.config = config
        self.allow_network = allow_network
        self.request_count = 0
        self.closed = False
        self.request_records: list[dict[str, Any]] = []
        type(self).instances.append(self)

    def close(self) -> None:
        self.closed = True

    def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
        params = dict(kwargs.get("params") or {})
        json_body = (
            dict(kwargs["json_body"])
            if kwargs.get("json_body") is not None
            else None
        )
        self.request_count += 1
        self.request_records.append(
            {
                "method": method,
                "url": url,
                "params": params,
                "json": json_body,
                "allow_browser_fallback": kwargs.get("allow_browser_fallback"),
                "plain_403_retries": self.config.get(
                    "normal_403_retries_before_browser"
                ),
            }
        )
        if "getGoodsDetail.do" in url:
            product_id = str(params["goodsNo"])
            if product_id == type(self).fail_product_id:
                raise RuntimeError("synthetic isolated detail interruption")
            content = _ingredients_detail_html(product_id)
            content_type = "text/html; charset=utf-8"
        elif url.endswith("/goods/api/v1/article"):
            content = (
                FIXTURES / "oliveyoung_product_article_sample.json"
            ).read_bytes()
            content_type = "application/json; charset=utf-8"
        else:
            raise AssertionError(f"H-014 requested an out-of-scope endpoint: {url}")
        final_url = f"{url}?{urlencode(params)}" if params else url
        return CapturedResponse(
            request_url=url,
            final_url=final_url,
            method=method,
            request_params=params,
            request_json=json_body,
            status=200,
            fetched_at=datetime(2026, 8, 10, 16, 1, tzinfo=timezone.utc),
            headers={"content-type": content_type},
            content=content,
            text=content.decode("utf-8"),
        )


@pytest.mark.parametrize(
    "corruption",
    ["request_fingerprint", "cf_mitigated", "body_sha256"],
)
def test_h014_corrupt_403_evidence_is_atomic_checkpoint_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h014_ingredients_detail_403(
        tmp_path
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    raw_ref = checkpoint["products"][product_ids[1]]["detail"]["raw_paths"][0]
    raw_path = tmp_path / raw_ref
    envelope = json.loads(raw_path.read_text(encoding="utf-8"))
    if corruption == "request_fingerprint":
        envelope["_meta"]["request_fingerprint"] = "0" * 64
    elif corruption == "cf_mitigated":
        envelope["_meta"]["response_headers"]["cf-mitigated"] = "none"
    else:
        envelope["_body"] += "corrupt"
    raw_path.write_text(
        json.dumps(envelope, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    before = checkpoint_path.read_bytes()
    CapturingNoRequestLiveClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CapturingNoRequestLiveClient,
    )

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        allow_network=True,
        allow_browser_fallback=True,
        ingredients_first=True,
        retry_ingredients_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        with pytest.raises(ValueError, match="verified immutable detail 403"):
            crawler.run()

    assert CapturingNoRequestLiveClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == before


def test_h014_atomic_marker_is_resume_safe_and_warms_exact_product(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h014_ingredients_detail_403(
        tmp_path
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    CapturingNoRequestLiveClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CapturingNoRequestLiveClient,
    )

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        allow_network=True,
        allow_browser_fallback=True,
        ingredients_first=True,
        retry_ingredients_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        selected = crawler._prepare_ingredients_first_batch()
        state = crawler.checkpoint.products[product_ids[1]]
        assert [item.source_product_id for item in selected] == product_ids[1:]
        assert state.detail.status is StageStatus.PENDING
        assert state.detail.attempts == 1
        assert state.detail.last_error is None
        assert state.detail.warnings == ["h014_ingredients_visible_browser_retry"]
        assert state.article == StageState()
        assert state.review_stats == StageState()
        assert state.reviews == StageState()
        assert state.image == StageState()
    marked = checkpoint_path.read_bytes()
    first_client = CapturingNoRequestLiveClient.instances[-1]
    assert first_client.config["normal_403_retries_before_browser"] == 1
    assert first_client.config["browser_fallback"]["endpoint_allowlist"] == [
        "product"
    ]
    assert first_client.config["browser_fallback"]["max_bootstraps_per_run"] == 1
    assert first_client.config["browser_fallback"]["warm_url"].endswith(
        f"getGoodsDetail.do?goodsNo={product_ids[1]}"
    )

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        allow_network=True,
        allow_browser_fallback=True,
        ingredients_first=True,
        retry_ingredients_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as resumed:
        resumed._prepare_ingredients_first_batch()

    assert checkpoint_path.read_bytes() == marked
    assert CapturingNoRequestLiveClient.instances[-1].request_count == 0


def test_h014_same_session_chunks_and_endpoint_retry_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h014_ingredients_detail_403(
        tmp_path
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["catalog_ingredients"]["max_products_per_run"] = 1
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    SuccessfulH014LiveClient.instances.clear()
    SuccessfulH014LiveClient.fail_product_id = None
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        SuccessfulH014LiveClient,
    )

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        allow_network=True,
        allow_browser_fallback=True,
        ingredients_first=True,
        retry_ingredients_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        assert crawler._allow_browser_fallback("product") is True
        assert crawler._allow_browser_fallback("product_article") is False
        assert crawler._allow_browser_fallback("category_listing") is False
        assert crawler._allow_browser_fallback("review_stats") is False
        assert crawler._allow_browser_fallback("image") is False
        summary = crawler.run()
        states = [crawler.checkpoint.products[pid] for pid in product_ids[1:]]

    client = SuccessfulH014LiveClient.instances[-1]
    detail_records = [
        record for record in client.request_records if "getGoodsDetail.do" in record["url"]
    ]
    article_records = [
        record
        for record in client.request_records
        if record["url"].endswith("/goods/api/v1/article")
    ]
    assert client.request_count == 6
    assert len(SuccessfulH014LiveClient.instances) == 1
    assert len(detail_records) == 3
    assert len(article_records) == 3
    assert all(record["allow_browser_fallback"] is True for record in detail_records)
    assert all(record["plain_403_retries"] == 0 for record in detail_records)
    assert all(record["allow_browser_fallback"] is False for record in article_records)
    assert all(record["plain_403_retries"] == 1 for record in article_records)
    assert all(state.review_stats == StageState() for state in states)
    assert all(state.reviews == StageState() for state in states)
    assert all(state.image == StageState() for state in states)
    assert summary.products_completed == 3
    assert summary.products_incomplete == 0
    assert summary.batch_complete is True


def test_h014_chunk_quality_gate_does_not_cross_an_isolated_gap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h014_ingredients_detail_403(
        tmp_path
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["catalog_ingredients"]["max_products_per_run"] = 2
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    SuccessfulH014LiveClient.instances.clear()
    SuccessfulH014LiveClient.fail_product_id = product_ids[2]
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        SuccessfulH014LiveClient,
    )

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        allow_network=True,
        allow_browser_fallback=True,
        ingredients_first=True,
        retry_ingredients_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        summary = crawler.run()
        second = crawler.checkpoint.products[product_ids[2]]
        third = crawler.checkpoint.products[product_ids[3]]

    SuccessfulH014LiveClient.fail_product_id = None
    evidence = json.dumps(
        SuccessfulH014LiveClient.instances[-1].request_records,
        ensure_ascii=False,
    )
    assert second.detail.status is StageStatus.RETRYABLE_FAILED
    assert third.detail.status is StageStatus.PENDING
    assert product_ids[3] not in evidence
    assert summary.products_completed == 1
    assert summary.products_incomplete == 2
    assert summary.batch_complete is False


def test_h014_second_failure_cannot_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h014_ingredients_detail_403(
        tmp_path
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    CapturingNoRequestLiveClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CapturingNoRequestLiveClient,
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        allow_network=True,
        allow_browser_fallback=True,
        ingredients_first=True,
        retry_ingredients_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        crawler._prepare_ingredients_first_batch()
        detail = crawler.checkpoint.products[product_ids[1]].detail
        detail.status = StageStatus.PERMANENT_FAILED
        detail.attempts = 2
        detail.last_error = "HTTP 403"
        crawler._save_checkpoint()

    before = checkpoint_path.read_bytes()
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        allow_network=True,
        allow_browser_fallback=True,
        ingredients_first=True,
        retry_ingredients_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        with pytest.raises(ValueError, match="cannot reopen a second detail failure"):
            crawler.run()

    assert checkpoint_path.read_bytes() == before
    assert CapturingNoRequestLiveClient.instances[-1].request_count == 0


def _seed_h015_ingredients_article_403(
    tmp_path: Path,
) -> tuple[Path, Path, dict[tuple[str, int], bytes], list[str]]:
    config_path, pages, product_ids = _seed_ingredients_first_batch(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["catalog_ingredients"]["max_verified_article_403_reopens"] = 1
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=NoRequestClient(pages),
    ) as crawler:
        product_id = product_ids[1]
        detail_body = _ingredients_detail_html(product_id).decode("utf-8")
        detail_digest = sha256(detail_body.encode("utf-8")).hexdigest()
        detail_url = crawler._endpoint_url("product")
        detail_fingerprint = stable_json_hash(
            {
                "method": "GET",
                "url": detail_url,
                "params": {"goodsNo": product_id},
                "json": None,
                "context": None,
            }
        )
        detail_raw = write_raw(
            "oliveyoung",
            RawKind.PRODUCT,
            product_id,
            {
                "url": f"{detail_url}?goodsNo={product_id}",
                "method": "GET",
                "params": {"query": {"goodsNo": product_id}},
                "status": 200,
                "fetched_at": "2026-08-10T17:00:00Z",
                "collector": "script",
                "page": 1,
                "payload_sha256": detail_digest,
                "request_fingerprint": detail_fingerprint,
            },
            detail_body,
            root=crawler.raw_root,
        )
        request_body = crawler_module.extract_product_article_request(
            detail_body,
            source_product_id=product_id,
        )
        assert request_body is not None
        article_body = (
            f"<html><title>Just a moment</title><p>{product_id}</p></html>"
        )
        article_digest = sha256(article_body.encode("utf-8")).hexdigest()
        article_url = crawler._endpoint_url("product_article")
        article_context = {"failed_status": 403}
        article_fingerprint = stable_json_hash(
            {
                "method": "POST",
                "url": article_url,
                "params": {},
                "json": request_body,
                "context": article_context,
            }
        )
        article_raw = write_raw(
            "oliveyoung",
            RawKind.PRODUCT,
            f"{product_id}_article_v2_http403_{article_digest[:12]}",
            {
                "url": article_url,
                "method": "POST",
                "params": {
                    "query": {},
                    "json": request_body,
                    "context": article_context,
                },
                "status": 403,
                "fetched_at": "2026-08-10T17:00:08Z",
                "collector": "script",
                "page": 1,
                "payload_sha256": article_digest,
                "request_fingerprint": article_fingerprint,
                "response_headers": {"cf-mitigated": "challenge"},
            },
            article_body,
            root=crawler.raw_root,
        )
        product_state = crawler.checkpoint.products[product_id]
        product_state.detail = StageState(
            status=StageStatus.WARNING,
            attempts=1,
            raw_paths=[detail_raw.path.relative_to(tmp_path).as_posix()],
            collected=1,
            warnings=[
                "product_information_missing",
                "product_ingredients_raw_missing",
            ],
            implementation_version=crawler_module.PARSER_VERSION,
        )
        product_state.article = StageState(
            status=StageStatus.PERMANENT_FAILED,
            attempts=1,
            raw_paths=[article_raw.path.relative_to(tmp_path).as_posix()],
            last_error="HTTP 403",
            implementation_version="article-v2-charset-verified",
        )
        crawler._save_checkpoint()
    return config_path, _enabled_policy(tmp_path), pages, product_ids


class SuccessfulH015LiveClient(SuccessfulH014LiveClient):
    instances: list[SuccessfulH015LiveClient] = []

    def __init__(self, config: dict[str, Any], *, allow_network: bool) -> None:
        self.bootstrap_urls: list[str] = []
        super().__init__(config, allow_network=allow_network)

    def bootstrap_browser_session(self, warm_url: str) -> int:
        self.bootstrap_urls.append(warm_url)
        assert self.config["browser_fallback"]["endpoint_allowlist"] == ["product"]
        assert self.config["browser_fallback"]["max_bootstraps_per_run"] == 1
        assert warm_url == self.config["browser_fallback"]["warm_url"]
        return 1

    def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
        response = super().request(method, url, **kwargs)
        self.request_records[-1]["bootstrap_count"] = len(self.bootstrap_urls)
        return response


class CrashingH015BootstrapClient(CapturingNoRequestLiveClient):
    instances: list[CrashingH015BootstrapClient] = []

    def bootstrap_browser_session(self, warm_url: str) -> int:
        self.bootstrap_calls = getattr(self, "bootstrap_calls", 0) + 1
        raise RuntimeError("synthetic crash after bootstrap consumption marker")


class CountingH015NoRequestClient(CapturingNoRequestLiveClient):
    instances: list[CountingH015NoRequestClient] = []

    def __init__(self, config: dict[str, Any], *, allow_network: bool) -> None:
        self.bootstrap_calls = 0
        super().__init__(config, allow_network=allow_network)

    def bootstrap_browser_session(self, warm_url: str) -> int:
        self.bootstrap_calls += 1
        return 1


class Article403H015LiveClient(SuccessfulH015LiveClient):
    instances: list[Article403H015LiveClient] = []

    def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
        if not url.endswith("/goods/api/v1/article"):
            return super().request(method, url, **kwargs)
        json_body = dict(kwargs.get("json_body") or {})
        self.request_count += 1
        self.request_records.append(
            {
                "method": method,
                "url": url,
                "params": {},
                "json": json_body,
                "allow_browser_fallback": kwargs.get("allow_browser_fallback"),
                "plain_403_retries": self.config.get(
                    "normal_403_retries_before_browser"
                ),
                "bootstrap_count": len(self.bootstrap_urls),
            }
        )
        body = b"synthetic second article challenge"
        response = CapturedResponse(
            request_url=url,
            final_url=url,
            method=method,
            request_params={},
            request_json=json_body,
            status=403,
            fetched_at=datetime(2026, 8, 10, 17, 1, tzinfo=timezone.utc),
            headers={"content-type": "text/html", "cf-mitigated": "challenge"},
            content=body,
            text=body.decode("utf-8"),
        )
        raise HttpStatusError(response)


@pytest.mark.parametrize(
    "corruption",
    [
        "request_fingerprint",
        "cf_mitigated",
        "body_sha256",
        "request_json",
        "detail_body_sha256",
    ],
)
def test_h015_corrupt_evidence_is_atomic_checkpoint_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h015_ingredients_article_403(
        tmp_path
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    product = checkpoint["products"][product_ids[1]]
    target_stage = "detail" if corruption == "detail_body_sha256" else "article"
    raw_path = tmp_path / product[target_stage]["raw_paths"][0]
    envelope = json.loads(raw_path.read_text(encoding="utf-8"))
    if corruption == "request_fingerprint":
        envelope["_meta"]["request_fingerprint"] = "0" * 64
    elif corruption == "cf_mitigated":
        envelope["_meta"]["response_headers"]["cf-mitigated"] = "none"
    elif corruption == "request_json":
        envelope["_meta"]["params"]["json"]["goodsNumber"] = "OTHER"
    else:
        envelope["_body"] += "corrupt"
    raw_path.write_text(
        json.dumps(envelope, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    before = checkpoint_path.read_bytes()
    CapturingNoRequestLiveClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CapturingNoRequestLiveClient,
    )

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        allow_network=True,
        allow_browser_fallback=True,
        ingredients_first=True,
        retry_ingredients_article_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        with pytest.raises(ValueError, match="verified immutable"):
            crawler.run()

    assert CapturingNoRequestLiveClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == before


def test_h015_same_session_full_target_chunks_and_endpoint_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h015_ingredients_article_403(
        tmp_path
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["catalog_ingredients"]["max_products_per_run"] = 1
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    SuccessfulH015LiveClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        SuccessfulH015LiveClient,
    )

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        allow_network=True,
        allow_browser_fallback=True,
        ingredients_first=True,
        retry_ingredients_article_403_browser=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as crawler:
        assert crawler._allow_browser_fallback("product") is True
        assert crawler._allow_browser_fallback("product_article") is False
        assert crawler._allow_browser_fallback("category_listing") is False
        assert crawler._allow_browser_fallback("review_stats") is False
        assert crawler._allow_browser_fallback("image") is False
        summary = crawler.run()
        states = [crawler.checkpoint.products[pid] for pid in product_ids[1:]]

    assert len(SuccessfulH015LiveClient.instances) == 1
    client = SuccessfulH015LiveClient.instances[-1]
    assert client.bootstrap_urls == [
        f"https://www.oliveyoung.co.kr/store/goods/getGoodsDetail.do?goodsNo={product_ids[1]}"
    ]
    details = [
        record for record in client.request_records if "getGoodsDetail.do" in record["url"]
    ]
    articles = [
        record
        for record in client.request_records
        if record["url"].endswith("/goods/api/v1/article")
    ]
    assert client.request_count == 5
    assert len(details) == 2
    assert len(articles) == 3
    assert all(record["bootstrap_count"] == 1 for record in client.request_records)
    assert all(record["allow_browser_fallback"] is True for record in details)
    assert all(record["plain_403_retries"] == 1 for record in details)
    assert all(record["allow_browser_fallback"] is False for record in articles)
    assert all(record["plain_403_retries"] == 1 for record in articles)
    assert all(state.review_stats == StageState() for state in states)
    assert all(state.reviews == StageState() for state in states)
    assert all(state.image == StageState() for state in states)
    assert summary.products_completed == 3
    assert summary.products_incomplete == 0
    assert summary.batch_complete is True


def test_h015_consumed_bootstrap_crash_is_fail_closed_on_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, _ = _seed_h015_ingredients_article_403(tmp_path)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    CrashingH015BootstrapClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CrashingH015BootstrapClient,
    )
    kwargs = {
        "product_batch_limit": 4,
        "review_limit": 0,
        "download_images": False,
        "allow_network": True,
        "allow_browser_fallback": True,
        "ingredients_first": True,
        "retry_ingredients_article_403_browser": True,
        "config_path": config_path,
        "policy_config_path": policy_path,
        "project_root": tmp_path,
        "raw_root": tmp_path / "data/raw",
    }
    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        with pytest.raises(RuntimeError, match="synthetic crash"):
            crawler.run()
    assert CrashingH015BootstrapClient.instances[-1].bootstrap_calls == 1
    assert CrashingH015BootstrapClient.instances[-1].request_count == 0
    consumed_checkpoint = checkpoint_path.read_bytes()

    CountingH015NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH015NoRequestClient,
    )
    with OliveYoungCatalogCrawler(**kwargs) as resumed:
        with pytest.raises(ValueError, match="bootstrap was already consumed"):
            resumed.run()
    second_client = CountingH015NoRequestClient.instances[-1]
    assert second_client.bootstrap_calls == 0
    assert second_client.request_count == 0
    assert checkpoint_path.read_bytes() == consumed_checkpoint


def test_h015_second_article_403_cannot_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h015_ingredients_article_403(
        tmp_path
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    Article403H015LiveClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        Article403H015LiveClient,
    )
    kwargs = {
        "product_batch_limit": 4,
        "review_limit": 0,
        "download_images": False,
        "allow_network": True,
        "allow_browser_fallback": True,
        "ingredients_first": True,
        "retry_ingredients_article_403_browser": True,
        "config_path": config_path,
        "policy_config_path": policy_path,
        "project_root": tmp_path,
        "raw_root": tmp_path / "data/raw",
    }
    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        summary = crawler.run()
        article = crawler.checkpoint.products[product_ids[1]].article
        assert article.status is StageStatus.PERMANENT_FAILED
        assert article.attempts == 2
        assert len(article.raw_paths) == 2
        assert summary.batch_complete is False
    failed_checkpoint = checkpoint_path.read_bytes()

    CountingH015NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH015NoRequestClient,
    )
    with OliveYoungCatalogCrawler(**kwargs) as resumed:
        with pytest.raises(ValueError, match="cannot reopen a second article failure"):
            resumed.run()
    assert CountingH015NoRequestClient.instances[-1].bootstrap_calls == 0
    assert CountingH015NoRequestClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == failed_checkpoint


def test_h015_real_a000000144119_evidence_verifies_read_only() -> None:
    detail_path = (
        RAW_DATA_DIR
        / "oliveyoung/20260810/product/A000000144119.json"
    )
    article_path = (
        RAW_DATA_DIR
        / "oliveyoung/20260810/product/"
        / "A000000144119_article_v2_http403_e9c80623ca7c.json"
    )
    if not detail_path.is_file() or not article_path.is_file():
        pytest.skip("local immutable A000000144119 H-015 evidence is unavailable")
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=OLIVEYOUNG_CONFIG_FILE,
        project_root=PROJECT_ROOT,
        raw_root=RAW_DATA_DIR,
        _test_client=NoRequestClient({}),
    ) as crawler:
        detail = StageState(
            status=StageStatus.WARNING,
            attempts=1,
            raw_paths=[detail_path.relative_to(PROJECT_ROOT).as_posix()],
            warnings=[
                "product_information_missing",
                "product_ingredients_raw_missing",
            ],
        )
        article = StageState(
            status=StageStatus.PERMANENT_FAILED,
            attempts=1,
            raw_paths=[article_path.relative_to(PROJECT_ROOT).as_posix()],
            last_error="HTTP 403",
        )
        request_body = crawler._verified_product_detail_200_article_request(
            "A000000144119",
            detail,
        )
        assert request_body is not None
        assert request_body["goodsNumber"] == "A000000144119"
        assert crawler._verified_product_article_403_raw(
            "A000000144119",
            article,
            request_body,
        ) is True


def _seed_h016_ingredients_detail_403(
    tmp_path: Path,
) -> tuple[Path, Path, dict[tuple[str, int], bytes], list[str]]:
    config_path, policy_path, pages, product_ids = _seed_h014_ingredients_detail_403(
        tmp_path
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["catalog_ingredients"]["h016_detail_retry"] = {
        "previous_target_limit": 1,
        "target_limit": 3,
        "max_verified_product_403_reopens": 1,
    }
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return config_path, policy_path, pages, product_ids


def test_h016_real_a000000126470_detail_403_verifies_read_only() -> None:
    raw_path = (
        RAW_DATA_DIR
        / "oliveyoung/20260810/product/A000000126470_http403_5eea654991c5.json"
    )
    if not raw_path.is_file():
        pytest.skip("local immutable A000000126470 H-016 evidence is unavailable")
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=OLIVEYOUNG_CONFIG_FILE,
        project_root=PROJECT_ROOT,
        raw_root=RAW_DATA_DIR,
        _test_client=NoRequestClient({}),
    ) as crawler:
        state = StageState(
            status=StageStatus.PERMANENT_FAILED,
            attempts=1,
            raw_paths=[raw_path.relative_to(PROJECT_ROOT).as_posix()],
            last_error="HTTP 403",
        )

        evidence = crawler._verified_product_detail_403_evidence(
            "A000000126470",
            state,
        )

    assert evidence is not None
    assert evidence[0] == raw_path.relative_to(PROJECT_ROOT).as_posix()
    assert evidence[1] == "5eea654991c5692f49a01a9451ee8144a4eadd52718d584904b958c4d4e81a37"


class SuccessfulH016LiveClient(SuccessfulH015LiveClient):
    instances: list[SuccessfulH016LiveClient] = []
    excluded_product_id: str | None = None
    exclusion_article_body: bytes | None = None

    def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
        request_json = dict(kwargs.get("json_body") or {})
        if not (
            url.endswith("/goods/api/v1/article")
            and request_json.get("goodsNumber") == type(self).excluded_product_id
        ):
            return super().request(method, url, **kwargs)
        body = type(self).exclusion_article_body
        assert body is not None
        self.request_count += 1
        self.request_records.append(
            {
                "method": method,
                "url": url,
                "params": {},
                "json": request_json,
                "allow_browser_fallback": kwargs.get("allow_browser_fallback"),
                "plain_403_retries": self.config.get(
                    "normal_403_retries_before_browser"
                ),
                "bootstrap_count": len(self.bootstrap_urls),
            }
        )
        return CapturedResponse(
            request_url=url,
            final_url=url,
            method=method,
            request_params={},
            request_json=request_json,
            status=200,
            fetched_at=datetime(2026, 8, 11, 9, 0, tzinfo=timezone.utc),
            headers={"content-type": "application/json; charset=utf-8"},
            content=body,
            text=body.decode("utf-8"),
        )


class CrashingH016BootstrapClient(CapturingNoRequestLiveClient):
    instances: list[CrashingH016BootstrapClient] = []

    def __init__(self, config: dict[str, Any], *, allow_network: bool) -> None:
        self.bootstrap_calls = 0
        super().__init__(config, allow_network=allow_network)

    def bootstrap_browser_session(self, warm_url: str) -> int:
        self.bootstrap_calls += 1
        raise RuntimeError("synthetic H-016 crash after consumption")


class CountingH016NoRequestClient(CapturingNoRequestLiveClient):
    instances: list[CountingH016NoRequestClient] = []

    def __init__(self, config: dict[str, Any], *, allow_network: bool) -> None:
        self.bootstrap_calls = 0
        super().__init__(config, allow_network=allow_network)

    def bootstrap_browser_session(self, warm_url: str) -> int:
        self.bootstrap_calls += 1
        return 1


def _h016_live_kwargs(
    tmp_path: Path,
    config_path: Path,
    policy_path: Path,
) -> dict[str, Any]:
    return {
        "product_batch_limit": 3,
        "review_limit": 0,
        "download_images": False,
        "allow_network": True,
        "allow_browser_fallback": True,
        "ingredients_first": True,
        "retry_ingredients_next_detail_403_browser": True,
        "config_path": config_path,
        "policy_config_path": policy_path,
        "project_root": tmp_path,
        "raw_root": tmp_path / "data/raw",
    }


@pytest.mark.parametrize(
    "corruption",
    [
        "request_fingerprint",
        "request_context",
        "page_type",
        "body_sha256",
        "attempts",
        "downstream",
    ],
)
def test_h016_corrupt_raw_or_state_is_atomic_checkpoint_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h016_ingredients_detail_403(
        tmp_path
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    product = checkpoint["products"][product_ids[1]]
    if corruption in {
        "request_fingerprint",
        "request_context",
        "page_type",
        "body_sha256",
    }:
        raw_path = tmp_path / product["detail"]["raw_paths"][0]
        envelope = json.loads(raw_path.read_text(encoding="utf-8"))
        if corruption == "request_fingerprint":
            envelope["_meta"]["request_fingerprint"] = "0" * 64
        elif corruption == "request_context":
            envelope["_meta"]["params"]["context"]["unexpected"] = True
        elif corruption == "page_type":
            envelope["_meta"]["page"] = True
        else:
            envelope["_body"] += "corrupt"
        raw_path.write_text(
            json.dumps(envelope, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    elif corruption == "attempts":
        product["detail"]["attempts"] = 2
        checkpoint_path.write_text(
            json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        product["article"]["attempts"] = 1
        checkpoint_path.write_text(
            json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    before = checkpoint_path.read_bytes()
    CountingH016NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH016NoRequestClient,
    )

    with OliveYoungCatalogCrawler(
        **_h016_live_kwargs(tmp_path, config_path, policy_path)
    ) as crawler:
        with pytest.raises(ValueError, match="H-016"):
            crawler.run()

    client = CountingH016NoRequestClient.instances[-1]
    assert client.request_count == 0
    assert client.bootstrap_calls == 0
    assert checkpoint_path.read_bytes() == before


def test_h016_atomic_reopen_is_idempotent_and_binds_exact_product(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h016_ingredients_detail_403(
        tmp_path
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    CountingH016NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH016NoRequestClient,
    )
    kwargs = _h016_live_kwargs(tmp_path, config_path, policy_path)

    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        selected = crawler._prepare_ingredients_first_batch()
        recovery = crawler.checkpoint.ingredient_detail_browser_recovery
        detail = crawler.checkpoint.products[product_ids[1]].detail
        assert [item.source_product_id for item in selected] == product_ids[1:3]
        assert recovery is not None
        assert recovery.phase == "reopened"
        assert recovery.product_id == product_ids[1]
        assert recovery.catalog_position == 2
        assert detail.status is StageStatus.PENDING
        assert detail.attempts == 1
        assert detail.last_error is None
        assert detail.warnings == ["h016_ingredients_detail_visible_browser_retry"]
        assert crawler.client.config["browser_fallback"]["warm_url"].endswith(
            f"getGoodsDetail.do?goodsNo={product_ids[1]}"
        )
    reopened = checkpoint_path.read_bytes()

    with OliveYoungCatalogCrawler(**kwargs) as resumed:
        resumed._prepare_ingredients_first_batch()

    assert checkpoint_path.read_bytes() == reopened
    assert all(client.request_count == 0 for client in CountingH016NoRequestClient.instances)
    assert all(client.bootstrap_calls == 0 for client in CountingH016NoRequestClient.instances)


def test_h016_consumed_bootstrap_crash_is_fail_closed_on_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, _ = _seed_h016_ingredients_detail_403(tmp_path)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    kwargs = _h016_live_kwargs(tmp_path, config_path, policy_path)
    CrashingH016BootstrapClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CrashingH016BootstrapClient,
    )

    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        with pytest.raises(RuntimeError, match="synthetic H-016 crash"):
            crawler.run()
    first_client = CrashingH016BootstrapClient.instances[-1]
    assert first_client.bootstrap_calls == 1
    assert first_client.request_count == 0
    consumed = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    assert consumed["ingredient_detail_browser_recovery"]["phase"] == (
        "bootstrap_consumed"
    )
    consumed_bytes = checkpoint_path.read_bytes()

    CountingH016NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH016NoRequestClient,
    )
    with OliveYoungCatalogCrawler(**kwargs) as resumed:
        with pytest.raises(ValueError, match="already consumed"):
            resumed.run()
    second_client = CountingH016NoRequestClient.instances[-1]
    assert second_client.bootstrap_calls == 0
    assert second_client.request_count == 0
    assert checkpoint_path.read_bytes() == consumed_bytes


def test_h016_same_session_exact_batch_resolves_exclusion_and_never_touches_next(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h016_ingredients_detail_403(
        tmp_path
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    rules = config["catalog_ingredients"]["scope_exclusion_rules"]
    SuccessfulH016LiveClient.instances.clear()
    SuccessfulH016LiveClient.fail_product_id = None
    SuccessfulH016LiveClient.excluded_product_id = product_ids[2]
    SuccessfulH016LiveClient.exclusion_article_body = json.dumps(
        {
            "data": {
                "articleInfoList": [
                    {
                        "title": rules["medical_device_group_titles"][0],
                        "items": [
                            {
                                "title": "material",
                                "content": (
                                    f"{rules['material_composition_prefixes'][0]} test"
                                ),
                            }
                        ],
                    }
                ]
            }
        },
        ensure_ascii=False,
    ).encode("utf-8")
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        SuccessfulH016LiveClient,
    )
    kwargs = _h016_live_kwargs(tmp_path, config_path, policy_path)

    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        assert crawler._allow_browser_fallback("product") is False
        summary = crawler.run()
        recovery = crawler.checkpoint.ingredient_detail_browser_recovery
        next_state = crawler.checkpoint.products[product_ids[3]]

    assert len(SuccessfulH016LiveClient.instances) == 1
    client = SuccessfulH016LiveClient.instances[-1]
    assert client.bootstrap_urls == [
        "https://www.oliveyoung.co.kr/store/goods/getGoodsDetail.do"
        f"?goodsNo={product_ids[1]}"
    ]
    assert client.request_count == 4
    assert all(record["bootstrap_count"] == 1 for record in client.request_records)
    details = [
        record for record in client.request_records if "getGoodsDetail.do" in record["url"]
    ]
    articles = [
        record
        for record in client.request_records
        if record["url"].endswith("/goods/api/v1/article")
    ]
    assert len(details) == len(articles) == 2
    assert all(record["allow_browser_fallback"] is False for record in details)
    assert all(record["plain_403_retries"] == 0 for record in details)
    assert all(record["allow_browser_fallback"] is False for record in articles)
    assert all(record["plain_403_retries"] == 1 for record in articles)
    assert recovery is not None and recovery.phase == "bootstrap_consumed"
    assert summary.products_completed == 1
    assert summary.products_excluded_non_cosmetic == 1
    assert summary.products_incomplete == 0
    assert summary.batch_complete is True
    assert next_state.detail == StageState()
    assert next_state.article == StageState()
    assert next_state.review_stats == StageState()
    assert next_state.reviews == StageState()
    assert next_state.image == StageState()

    CountingH016NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH016NoRequestClient,
    )
    with OliveYoungCatalogCrawler(**kwargs) as resumed:
        with pytest.raises(ValueError, match="already consumed"):
            resumed.run()
    assert CountingH016NoRequestClient.instances[-1].request_count == 0
    assert CountingH016NoRequestClient.instances[-1].bootstrap_calls == 0


def test_h016_later_quality_failure_stops_before_the_following_product(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h016_ingredients_detail_403(
        tmp_path
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["catalog_ingredients"]["h016_detail_retry"]["target_limit"] = 4
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    SuccessfulH016LiveClient.instances.clear()
    SuccessfulH016LiveClient.excluded_product_id = None
    SuccessfulH016LiveClient.exclusion_article_body = None
    SuccessfulH016LiveClient.fail_product_id = product_ids[2]
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        SuccessfulH016LiveClient,
    )
    kwargs = _h016_live_kwargs(tmp_path, config_path, policy_path)
    kwargs["product_batch_limit"] = 4

    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        summary = crawler.run()
        following = crawler.checkpoint.products[product_ids[3]]

    client = SuccessfulH016LiveClient.instances[-1]
    assert client.request_count == 3
    assert summary.batch_complete is False
    assert following.detail == StageState()
    assert following.article == StageState()
    assert following.review_stats == StageState()
    assert following.reviews == StageState()
    assert following.image == StageState()


def _seed_h017_ingredients_article_403(
    tmp_path: Path,
) -> tuple[Path, Path, dict[tuple[str, int], bytes], list[str]]:
    config_path, policy_path, pages, product_ids = _seed_h015_ingredients_article_403(
        tmp_path
    )
    client = IngredientsCatalogClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        # Production has exactly one unresolved product inside positions
        # 1..1750. Mirror that by completing synthetic position 3 while the
        # verified article 403 remains at position 2.
        item = crawler._catalog_items_from_interim()[2]
        assert crawler._process_ingredients_product(item) is True
    assert client.request_count == 2
    return config_path, policy_path, pages, product_ids


class SuccessfulH017LiveClient(SuccessfulH016LiveClient):
    instances: list[SuccessfulH017LiveClient] = []


class CrashingH017BootstrapClient(CapturingNoRequestLiveClient):
    instances: list[CrashingH017BootstrapClient] = []

    def __init__(self, config: dict[str, Any], *, allow_network: bool) -> None:
        self.bootstrap_calls = 0
        super().__init__(config, allow_network=allow_network)

    def bootstrap_browser_session(self, warm_url: str) -> int:
        self.bootstrap_calls += 1
        raise RuntimeError("synthetic H-017 crash after consumption")


class CountingH017NoRequestClient(CapturingNoRequestLiveClient):
    instances: list[CountingH017NoRequestClient] = []

    def __init__(self, config: dict[str, Any], *, allow_network: bool) -> None:
        self.bootstrap_calls = 0
        super().__init__(config, allow_network=allow_network)

    def bootstrap_browser_session(self, warm_url: str) -> int:
        self.bootstrap_calls += 1
        return 1


class Article403H017LiveClient(SuccessfulH017LiveClient):
    instances: list[Article403H017LiveClient] = []
    failed_product_id: str | None = None

    def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
        request_json = dict(kwargs.get("json_body") or {})
        if not (
            url.endswith("/goods/api/v1/article")
            and request_json.get("goodsNumber") == type(self).failed_product_id
        ):
            return super().request(method, url, **kwargs)
        body = b"synthetic H-017 second article challenge"
        self.request_count += 1
        self.request_records.append(
            {
                "method": method,
                "url": url,
                "params": {},
                "json": request_json,
                "allow_browser_fallback": kwargs.get("allow_browser_fallback"),
                "plain_403_retries": self.config.get(
                    "normal_403_retries_before_browser"
                ),
                "bootstrap_count": len(self.bootstrap_urls),
            }
        )
        response = CapturedResponse(
            request_url=url,
            final_url=url,
            method=method,
            request_params={},
            request_json=request_json,
            status=403,
            fetched_at=datetime(2026, 8, 11, 10, 0, tzinfo=timezone.utc),
            headers={"content-type": "text/html", "cf-mitigated": "challenge"},
            content=body,
            text=body.decode("utf-8"),
        )
        raise HttpStatusError(response)


def _h017_live_kwargs(
    tmp_path: Path,
    config_path: Path,
    policy_path: Path,
) -> dict[str, Any]:
    return {
        "product_batch_limit": 4,
        "review_limit": 0,
        "download_images": False,
        "allow_network": True,
        "allow_browser_fallback": True,
        "ingredients_first": True,
        "retry_ingredients_final_article_403_browser": True,
        "config_path": config_path,
        "policy_config_path": policy_path,
        "project_root": tmp_path,
        "raw_root": tmp_path / "data/raw",
    }


def test_h017_real_a000000210719_detail_and_article_evidence_verify_read_only() -> None:
    detail_path = RAW_DATA_DIR / "oliveyoung/20260811/product/A000000210719.json"
    article_path = (
        RAW_DATA_DIR
        / "oliveyoung/20260811/product/"
        "A000000210719_article_v2_http403_7777ea1e8ce8.json"
    )
    if not detail_path.is_file() or not article_path.is_file():
        pytest.skip("local immutable A000000210719 H-017 evidence is unavailable")
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=OLIVEYOUNG_CONFIG_FILE,
        project_root=PROJECT_ROOT,
        raw_root=RAW_DATA_DIR,
        _test_client=NoRequestClient({}),
    ) as crawler:
        detail = StageState(
            status=StageStatus.WARNING,
            attempts=1,
            raw_paths=[detail_path.relative_to(PROJECT_ROOT).as_posix()],
            warnings=["product_information_missing", "product_ingredients_raw_missing"],
        )
        article = StageState(
            status=StageStatus.PERMANENT_FAILED,
            attempts=1,
            raw_paths=[article_path.relative_to(PROJECT_ROOT).as_posix()],
            last_error="HTTP 403",
            implementation_version="article-v2-charset-verified",
        )
        detail_evidence = crawler._verified_product_detail_200_article_evidence(
            "A000000210719",
            detail,
        )
        assert detail_evidence is not None
        request_body = detail_evidence[0]
        failure_evidence = crawler._verified_product_article_403_evidence(
            "A000000210719",
            article,
            request_body,
        )

    assert request_body["goodsNumber"] == "A000000210719"
    assert detail_evidence[1:] == (
        "data/raw/oliveyoung/20260811/product/A000000210719.json",
        "f8d7249699bf9aea76014516754637932b08c744a46a9a2ca2778cd4a9fb96a1",
        "a761aa763dd705e71990500293aeb8bce15f457d4e07b964b56cdc2893557eed",
    )
    assert stable_json_hash(request_body) == (
        "31fa58c0440678616f61afbd6f57493ad0c5465b450c6d0fe4aaa9c6ba4fb01f"
    )
    assert failure_evidence is not None
    assert failure_evidence == (
        "data/raw/oliveyoung/20260811/product/"
        "A000000210719_article_v2_http403_7777ea1e8ce8.json",
        "7777ea1e8ce8ca33a885b2d5438082f1de5f7b1cdb84baf55b87af8c4af70370",
        "2eb62e0daf399ef1d195db8a422e0ef56e8355a03fffd358d35176932ae2b425",
    )


@pytest.mark.parametrize(
    "corruption",
    [
        "article_request_fingerprint",
        "article_cf",
        "article_body",
        "article_request_json",
        "detail_body",
        "attempts",
        "downstream",
        "tail_detail_retryable_raw",
        "tail_reviews_touched",
        "tail_image_touched",
    ],
)
def test_h017_corrupt_raw_or_state_is_atomic_checkpoint_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h017_ingredients_article_403(
        tmp_path
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    product = checkpoint["products"][product_ids[1]]
    if corruption.startswith("article_") or corruption == "detail_body":
        stage = "detail" if corruption == "detail_body" else "article"
        raw_path = tmp_path / product[stage]["raw_paths"][0]
        envelope = json.loads(raw_path.read_text(encoding="utf-8"))
        if corruption == "article_request_fingerprint":
            envelope["_meta"]["request_fingerprint"] = "0" * 64
        elif corruption == "article_cf":
            envelope["_meta"]["response_headers"]["cf-mitigated"] = "none"
        elif corruption == "article_request_json":
            envelope["_meta"]["params"]["json"]["goodsNumber"] = "OTHER"
        else:
            envelope["_body"] += "corrupt"
        raw_path.write_text(
            json.dumps(envelope, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    elif corruption == "attempts":
        product["article"]["attempts"] = 2
        checkpoint_path.write_text(
            json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    elif corruption == "downstream":
        product["reviews"]["attempts"] = 1
        checkpoint_path.write_text(
            json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        tail = checkpoint["products"][product_ids[3]]
        if corruption == "tail_detail_retryable_raw":
            tail["detail"]["status"] = "retryable_failed"
            tail["detail"]["attempts"] = 1
            tail["detail"]["raw_paths"] = [
                product["detail"]["raw_paths"][0]
            ]
            tail["detail"]["last_error"] = "synthetic prior attempt"
        elif corruption == "tail_reviews_touched":
            tail["reviews"]["attempts"] = 1
        else:
            tail["image"]["collected"] = 1
        checkpoint_path.write_text(
            json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    before = checkpoint_path.read_bytes()
    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )

    with OliveYoungCatalogCrawler(
        **_h017_live_kwargs(tmp_path, config_path, policy_path)
    ) as crawler:
        with pytest.raises(ValueError, match="H-017"):
            crawler.run()

    client = CountingH017NoRequestClient.instances[-1]
    assert client.request_count == 0
    assert client.bootstrap_calls == 0
    assert checkpoint_path.read_bytes() == before


def test_h017_atomic_reopen_uses_only_checkpoint_ledger_and_is_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h017_ingredients_article_403(
        tmp_path
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    kwargs = _h017_live_kwargs(tmp_path, config_path, policy_path)

    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        selected = crawler._prepare_ingredients_first_batch()
        recovery = crawler.checkpoint.ingredient_article_browser_recovery
        article = crawler.checkpoint.products[product_ids[1]].article
        assert [item.source_product_id for item in selected] == [
            product_ids[1],
            product_ids[3],
        ]
        assert recovery is not None
        assert recovery.stage == "article"
        assert recovery.phase == "reopened"
        assert recovery.product_id == product_ids[1]
        assert recovery.catalog_position == 2
        assert article.status is StageStatus.PENDING
        assert article.attempts == 1
        assert article.last_error is None
        assert article.warnings == []
        assert crawler.client.config["browser_fallback"]["warm_url"].endswith(
            f"getGoodsDetail.do?goodsNo={product_ids[1]}"
        )
    reopened = checkpoint_path.read_bytes()

    with OliveYoungCatalogCrawler(**kwargs) as resumed:
        resumed._prepare_ingredients_first_batch()

    assert checkpoint_path.read_bytes() == reopened
    assert all(client.request_count == 0 for client in CountingH017NoRequestClient.instances)
    assert all(client.bootstrap_calls == 0 for client in CountingH017NoRequestClient.instances)


@pytest.mark.parametrize("corruption", ["ledger_deleted", "ledger_hash_changed"])
def test_h017_reopened_ledger_corruption_is_atomic_checkpoint_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    config_path, policy_path, _, _ = _seed_h017_ingredients_article_403(tmp_path)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    kwargs = _h017_live_kwargs(tmp_path, config_path, policy_path)

    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        crawler._prepare_ingredients_first_batch()
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if corruption == "ledger_deleted":
        checkpoint["ingredient_article_browser_recovery"] = None
    else:
        checkpoint["ingredient_article_browser_recovery"][
            "failure_payload_sha256"
        ] = "f" * 64
    checkpoint_path.write_text(
        json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    corrupted_bytes = checkpoint_path.read_bytes()
    CountingH017NoRequestClient.instances.clear()

    with OliveYoungCatalogCrawler(**kwargs) as resumed:
        with pytest.raises(ValueError, match="H-017"):
            resumed.run()

    client = CountingH017NoRequestClient.instances[-1]
    assert client.request_count == 0
    assert client.bootstrap_calls == 0
    assert checkpoint_path.read_bytes() == corrupted_bytes


def test_h017_consumed_bootstrap_crash_is_fail_closed_on_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, _ = _seed_h017_ingredients_article_403(tmp_path)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    kwargs = _h017_live_kwargs(tmp_path, config_path, policy_path)
    CrashingH017BootstrapClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CrashingH017BootstrapClient,
    )

    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        with pytest.raises(RuntimeError, match="synthetic H-017 crash"):
            crawler.run()
    first = CrashingH017BootstrapClient.instances[-1]
    assert first.bootstrap_calls == 1
    assert first.request_count == 0
    consumed_bytes = checkpoint_path.read_bytes()
    consumed = json.loads(consumed_bytes.decode("utf-8"))
    assert consumed["ingredient_article_browser_recovery"]["phase"] == (
        "bootstrap_consumed"
    )

    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    with OliveYoungCatalogCrawler(**kwargs) as resumed:
        with pytest.raises(ValueError, match="already consumed"):
            resumed.run()
    second = CountingH017NoRequestClient.instances[-1]
    assert second.bootstrap_calls == 0
    assert second.request_count == 0
    assert checkpoint_path.read_bytes() == consumed_bytes


def test_h017_same_session_retry_isolation_tail_exclusion_and_reuse_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h017_ingredients_article_403(
        tmp_path
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["catalog_ingredients"]["max_products_per_run"] = 1
    rules = config["catalog_ingredients"]["scope_exclusion_rules"]
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    SuccessfulH017LiveClient.instances.clear()
    SuccessfulH017LiveClient.fail_product_id = None
    SuccessfulH017LiveClient.excluded_product_id = product_ids[3]
    SuccessfulH017LiveClient.exclusion_article_body = json.dumps(
        {
            "data": {
                "articleInfoList": [
                    {
                        "title": rules["medical_device_group_titles"][0],
                        "items": [
                            {
                                "title": "material",
                                "content": (
                                    f"{rules['material_composition_prefixes'][0]} test"
                                ),
                            }
                        ],
                    }
                ]
            }
        },
        ensure_ascii=False,
    ).encode("utf-8")
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        SuccessfulH017LiveClient,
    )
    kwargs = _h017_live_kwargs(tmp_path, config_path, policy_path)

    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        assert crawler._allow_browser_fallback("product") is False
        prior_state = crawler.checkpoint.products[product_ids[2]].model_dump_json()
        summary = crawler.run()
        recovery = crawler.checkpoint.ingredient_article_browser_recovery
        recovered_article = crawler.checkpoint.products[product_ids[1]].article
        assert crawler.checkpoint.products[product_ids[2]].model_dump_json() == prior_state

    client = SuccessfulH017LiveClient.instances[-1]
    assert client.bootstrap_urls == [
        "https://www.oliveyoung.co.kr/store/goods/getGoodsDetail.do"
        f"?goodsNo={product_ids[1]}"
    ]
    assert client.request_count == 3
    assert all(record["bootstrap_count"] == 1 for record in client.request_records)
    recovered_posts = [
        record
        for record in client.request_records
        if record["url"].endswith("/goods/api/v1/article")
        and record["json"].get("goodsNumber") == product_ids[1]
    ]
    tail_details = [
        record
        for record in client.request_records
        if "getGoodsDetail.do" in record["url"]
    ]
    tail_posts = [
        record
        for record in client.request_records
        if record["url"].endswith("/goods/api/v1/article")
        and record["json"].get("goodsNumber") == product_ids[3]
    ]
    assert len(recovered_posts) == len(tail_details) == len(tail_posts) == 1
    assert recovered_posts[0]["plain_403_retries"] == 0
    assert recovered_posts[0]["allow_browser_fallback"] is False
    assert tail_details[0]["plain_403_retries"] == 1
    assert tail_details[0]["allow_browser_fallback"] is False
    assert tail_posts[0]["plain_403_retries"] == 1
    assert tail_posts[0]["allow_browser_fallback"] is False
    assert recovery is not None and recovery.phase == "bootstrap_consumed"
    assert recovered_article.status is StageStatus.SUCCESS
    assert recovered_article.warnings == []
    assert summary.products_selected_for_processing == 2
    assert summary.products_completed == 1
    assert summary.products_excluded_non_cosmetic == 1
    assert summary.products_incomplete == 0
    assert summary.batch_complete is True

    # Parser results are free to replace warnings. The persistent consumed
    # ledger—not a warning marker—must still make a second browser impossible.
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["products"][product_ids[1]]["article"]["warnings"] = [
        "synthetic_parser_result_changed"
    ]
    checkpoint_path.write_text(
        json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    consumed_bytes = checkpoint_path.read_bytes()

    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    with OliveYoungCatalogCrawler(**kwargs) as resumed:
        with pytest.raises(ValueError, match="already consumed"):
            resumed.run()
    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    assert CountingH017NoRequestClient.instances[-1].bootstrap_calls == 0
    assert checkpoint_path.read_bytes() == consumed_bytes


def test_h017_second_article_403_stops_before_tail_and_cannot_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h017_ingredients_article_403(
        tmp_path
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    Article403H017LiveClient.instances.clear()
    Article403H017LiveClient.failed_product_id = product_ids[1]
    Article403H017LiveClient.excluded_product_id = None
    Article403H017LiveClient.exclusion_article_body = None
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        Article403H017LiveClient,
    )
    kwargs = _h017_live_kwargs(tmp_path, config_path, policy_path)

    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        summary = crawler.run()
        failed = crawler.checkpoint.products[product_ids[1]].article
        tail = crawler.checkpoint.products[product_ids[3]]

    client = Article403H017LiveClient.instances[-1]
    assert client.request_count == 1
    assert client.request_records[0]["plain_403_retries"] == 0
    assert client.request_records[0]["allow_browser_fallback"] is False
    assert failed.status is StageStatus.PERMANENT_FAILED
    assert failed.attempts == 2
    assert len(failed.raw_paths) == 2
    assert tail.detail == StageState()
    assert tail.article == StageState()
    assert summary.batch_complete is False
    failed_bytes = checkpoint_path.read_bytes()

    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    with OliveYoungCatalogCrawler(**kwargs) as resumed:
        with pytest.raises(ValueError, match="already consumed"):
            resumed.run()
    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    assert CountingH017NoRequestClient.instances[-1].bootstrap_calls == 0
    assert checkpoint_path.read_bytes() == failed_bytes


def _seed_h018_consumed_h017(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, list[str]]:
    config_path, policy_path, _, product_ids = _seed_h017_ingredients_article_403(
        tmp_path
    )
    CrashingH017BootstrapClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CrashingH017BootstrapClient,
    )
    with OliveYoungCatalogCrawler(
        **_h017_live_kwargs(tmp_path, config_path, policy_path)
    ) as crawler:
        with pytest.raises(RuntimeError, match="synthetic H-017 crash"):
            crawler.run()
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    assert checkpoint["ingredient_article_browser_recovery"]["phase"] == (
        "bootstrap_consumed"
    )
    assert checkpoint["ingredient_article_no_browser_recovery"] is None
    assert checkpoint["products"][product_ids[1]]["article"]["status"] == "pending"
    return config_path, policy_path, product_ids


def _h018_live_kwargs(
    tmp_path: Path,
    config_path: Path,
    policy_path: Path,
) -> dict[str, Any]:
    return {
        "product_batch_limit": 4,
        "review_limit": 0,
        "download_images": False,
        "allow_network": True,
        "ingredients_first": True,
        "retry_ingredients_final_article_403_no_browser": True,
        "config_path": config_path,
        "policy_config_path": policy_path,
        "project_root": tmp_path,
        "raw_root": tmp_path / "data/raw",
    }


def _h018_consumed_at(checkpoint_path: Path) -> datetime:
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    return datetime.fromisoformat(checkpoint["updated_at"])


class SuccessfulH018LiveClient(SuccessfulH017LiveClient):
    instances: list[SuccessfulH018LiveClient] = []

    def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
        response = super().request(method, url, **kwargs)
        self.request_records[-1]["max_attempts"] = self.config.get("max_attempts")
        return response


class StatusH018LiveClient(SuccessfulH018LiveClient):
    instances: list[StatusH018LiveClient] = []
    response_status: int = 429
    sleep_calls: int = 0

    def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
        assert url.endswith("/goods/api/v1/article")
        request_json = dict(kwargs.get("json_body") or {})
        self.request_count += 1
        self.request_records.append(
            {
                "method": method,
                "url": url,
                "json": request_json,
                "allow_browser_fallback": kwargs.get("allow_browser_fallback"),
                "plain_403_retries": self.config.get(
                    "normal_403_retries_before_browser"
                ),
                "max_attempts": self.config.get("max_attempts"),
            }
        )
        status = type(self).response_status
        body = f"synthetic H-018 HTTP {status}".encode()
        response = CapturedResponse(
            request_url=url,
            final_url=url,
            method=method,
            request_params={},
            request_json=request_json,
            status=status,
            fetched_at=datetime(2026, 8, 11, 2, 30, tzinfo=timezone.utc),
            headers={
                "content-type": "text/html",
                **({"cf-mitigated": "challenge"} if status == 403 else {}),
                **({"Retry-After": "120"} if status == 429 else {}),
            },
            content=body,
            text=body.decode(),
        )
        if status == 403:
            raise HttpStatusError(response)
        raise RetryableHttpStatusError(response)


def test_h018_actual_consumed_h017_state_and_cooldown_are_read_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_path = PROJECT_ROOT / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    if not checkpoint_path.is_file():
        pytest.skip("local H-017 checkpoint is unavailable")
    before = checkpoint_path.read_bytes()
    checkpoint = json.loads(before.decode("utf-8"))
    h017 = checkpoint.get("ingredient_article_browser_recovery")
    if (
        not isinstance(h017, dict)
        or h017.get("phase") != "bootstrap_consumed"
        or checkpoint.get("ingredient_article_no_browser_recovery") is not None
    ):
        pytest.skip("local H-017 checkpoint has advanced beyond probe eligibility")
    product_id = h017["product_id"]
    article = checkpoint["products"][product_id]["article"]

    assert checkpoint["product_order"].index(product_id) + 1 == 1719
    assert article["status"] == "pending"
    assert article["attempts"] == 1
    assert len(article["raw_paths"]) == 1
    consumed_at = datetime.fromisoformat(checkpoint["updated_at"])
    assert consumed_at + timedelta(seconds=3600) == datetime.fromisoformat(
        "2026-08-11T02:13:02.236958+00:00"
    )
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog._utc_now",
        lambda: consumed_at + timedelta(seconds=3599),
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=1896,
        review_limit=0,
        download_images=False,
        ingredients_first=True,
        retry_ingredients_final_article_403_no_browser=True,
        config_path=OLIVEYOUNG_CONFIG_FILE,
        project_root=PROJECT_ROOT,
        raw_root=RAW_DATA_DIR,
        _test_client=NoRequestClient({}),
    ) as crawler:
        with pytest.raises(ValueError, match="cooldown has not elapsed"):
            crawler.run()
    assert checkpoint_path.read_bytes() == before


def test_h018_cooldown_early_is_request_zero_and_checkpoint_byte_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _ = _seed_h018_consumed_h017(tmp_path, monkeypatch)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    # The production H-017 checkpoint predates the nullable H-018 field. Prove
    # that its exact source bytes can still be reconstructed after authorization.
    source_checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    source_checkpoint.pop("ingredient_article_no_browser_recovery", None)
    checkpoint_path.write_bytes(
        (json.dumps(source_checkpoint, ensure_ascii=False, indent=2) + "\n").encode(
            "utf-8"
        )
    )
    consumed_at = _h018_consumed_at(checkpoint_path)
    before = checkpoint_path.read_bytes()
    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog._utc_now",
        lambda: consumed_at + timedelta(seconds=3599),
    )

    with OliveYoungCatalogCrawler(
        **_h018_live_kwargs(tmp_path, config_path, policy_path)
    ) as crawler:
        with pytest.raises(ValueError, match="cooldown has not elapsed"):
            crawler.run()

    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == before


@pytest.mark.parametrize(
    "corruption",
    ["h017_hash", "ledger_deleted", "cooldown_timestamps"],
)
def test_h018_authorized_ledger_corruption_is_request_zero_and_byte_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    config_path, policy_path, _ = _seed_h018_consumed_h017(tmp_path, monkeypatch)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    consumed_at = _h018_consumed_at(checkpoint_path)
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog._utc_now",
        lambda: consumed_at + timedelta(seconds=3600),
    )
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    kwargs = _h018_live_kwargs(tmp_path, config_path, policy_path)
    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        selected = crawler._prepare_ingredients_first_batch()
        assert len(selected) == 1
        assert (
            crawler.checkpoint.ingredient_article_no_browser_recovery.phase
            == "authorized"
        )

    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if corruption == "ledger_deleted":
        checkpoint["ingredient_article_no_browser_recovery"] = None
    elif corruption == "h017_hash":
        checkpoint["ingredient_article_no_browser_recovery"][
            "h017_recovery_sha256"
        ] = "f" * 64
    else:
        ledger = checkpoint["ingredient_article_no_browser_recovery"]
        changed_prior = datetime.fromisoformat(
            ledger["prior_checkpoint_updated_at"]
        ) - timedelta(days=1)
        ledger["prior_checkpoint_updated_at"] = changed_prior.isoformat().replace(
            "+00:00",
            "Z",
        )
        ledger["cooldown_not_before"] = (
            changed_prior + timedelta(seconds=3600)
        ).isoformat().replace("+00:00", "Z")
    checkpoint_path.write_text(
        json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    corrupted = checkpoint_path.read_bytes()
    CountingH017NoRequestClient.instances.clear()

    with pytest.raises(ValueError, match="H-018"):
        with OliveYoungCatalogCrawler(**kwargs) as resumed:
            resumed.run()

    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == corrupted


def test_h018_crash_after_atomic_consumption_is_fail_closed_request_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _ = _seed_h018_consumed_h017(tmp_path, monkeypatch)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    consumed_at = _h018_consumed_at(checkpoint_path)
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog._utc_now",
        lambda: consumed_at + timedelta(seconds=3600),
    )
    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    original = OliveYoungCatalogCrawler._process_h018_article_probe

    def crash_before_request(
        self: OliveYoungCatalogCrawler,
        item: Any,
    ) -> bool:
        raise RuntimeError("synthetic H-018 crash after durable consumption")

    monkeypatch.setattr(
        OliveYoungCatalogCrawler,
        "_process_h018_article_probe",
        crash_before_request,
    )
    kwargs = _h018_live_kwargs(tmp_path, config_path, policy_path)
    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        with pytest.raises(RuntimeError, match="after durable consumption"):
            crawler.run()
    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    consumed = checkpoint_path.read_bytes()
    assert json.loads(consumed)["ingredient_article_no_browser_recovery"][
        "phase"
    ] == "probe_consumed"

    monkeypatch.setattr(
        OliveYoungCatalogCrawler,
        "_process_h018_article_probe",
        original,
    )
    CountingH017NoRequestClient.instances.clear()
    with OliveYoungCatalogCrawler(**kwargs) as resumed:
        with pytest.raises(ValueError, match="already consumed"):
            resumed.run()
    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == consumed


def test_h018_authorized_crash_resumes_to_exactly_one_successful_post(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _ = _seed_h018_consumed_h017(tmp_path, monkeypatch)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    source_checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    source_checkpoint.pop("ingredient_article_no_browser_recovery", None)
    checkpoint_path.write_bytes(
        (json.dumps(source_checkpoint, ensure_ascii=False, indent=2) + "\n").encode(
            "utf-8"
        )
    )
    consumed_at = _h018_consumed_at(checkpoint_path)
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog._utc_now",
        lambda: consumed_at + timedelta(seconds=3600),
    )
    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    kwargs = _h018_live_kwargs(tmp_path, config_path, policy_path)
    with OliveYoungCatalogCrawler(**kwargs) as authorized:
        authorized._prepare_ingredients_first_batch()
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    assert checkpoint["ingredient_article_no_browser_recovery"]["phase"] == (
        "authorized"
    )
    assert checkpoint["ingredient_article_no_browser_recovery"][
        "source_checkpoint_h018_field_present"
    ] is False
    assert CountingH017NoRequestClient.instances[-1].request_count == 0

    SuccessfulH018LiveClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        SuccessfulH018LiveClient,
    )
    with OliveYoungCatalogCrawler(**kwargs) as resumed:
        summary = resumed.run()

    assert SuccessfulH018LiveClient.instances[-1].request_count == 1
    assert summary.batch_complete is True


@pytest.mark.parametrize("status", [403, 429, 500])
def test_h018_failure_uses_one_physical_post_and_permanently_stops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
) -> None:
    config_path, policy_path, product_ids = _seed_h018_consumed_h017(
        tmp_path,
        monkeypatch,
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    consumed_at = _h018_consumed_at(checkpoint_path)
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog._utc_now",
        lambda: consumed_at + timedelta(seconds=3600),
    )
    StatusH018LiveClient.instances.clear()
    StatusH018LiveClient.response_status = status
    StatusH018LiveClient.sleep_calls = 0
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        StatusH018LiveClient,
    )

    with OliveYoungCatalogCrawler(
        **_h018_live_kwargs(tmp_path, config_path, policy_path)
    ) as crawler:
        summary = crawler.run()
        recovery = crawler.checkpoint.ingredient_article_no_browser_recovery
        failed = crawler.checkpoint.products[product_ids[1]].article
        tail = crawler.checkpoint.products[product_ids[3]]

    client = StatusH018LiveClient.instances[-1]
    assert client.request_count == 1
    assert client.request_records == [
        {
            "method": "POST",
            "url": "https://www.oliveyoung.co.kr/goods/api/v1/article",
            "json": client.request_records[0]["json"],
            "allow_browser_fallback": False,
            "plain_403_retries": 0,
            "max_attempts": 1,
        }
    ]
    assert StatusH018LiveClient.sleep_calls == 0
    assert recovery is not None and recovery.phase == "probe_consumed"
    assert failed.status is StageStatus.PERMANENT_FAILED
    assert failed.attempts == 2
    assert len(failed.raw_paths) == 2
    assert tail.detail == StageState()
    assert tail.article == StageState()
    assert summary.batch_complete is False


def test_h018_success_uses_one_post_exits_and_globally_blocks_tail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, product_ids = _seed_h018_consumed_h017(
        tmp_path,
        monkeypatch,
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    consumed_at = _h018_consumed_at(checkpoint_path)
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog._utc_now",
        lambda: consumed_at + timedelta(seconds=3600),
    )
    SuccessfulH018LiveClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        SuccessfulH018LiveClient,
    )
    kwargs = _h018_live_kwargs(tmp_path, config_path, policy_path)

    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        summary = crawler.run()
        recovery = crawler.checkpoint.ingredient_article_no_browser_recovery
        article = crawler.checkpoint.products[product_ids[1]].article
        tail = crawler.checkpoint.products[product_ids[3]]

    client = SuccessfulH018LiveClient.instances[-1]
    assert client.request_count == 1
    assert len(client.request_records) == 1
    assert client.request_records[0]["url"].endswith("/goods/api/v1/article")
    assert client.request_records[0]["allow_browser_fallback"] is False
    assert client.request_records[0]["plain_403_retries"] == 0
    assert client.request_records[0]["max_attempts"] == 1
    assert client.bootstrap_urls == []
    assert client.config["normal_403_retries_before_browser"] == 1
    assert client.config["max_attempts"] == 3
    assert recovery is not None and recovery.phase == "probe_succeeded"
    assert article.status is StageStatus.SUCCESS
    assert article.attempts == 2
    assert len(article.raw_paths) == 2
    assert tail.detail == StageState()
    assert tail.article == StageState()
    assert summary.products_selected_for_processing == 1
    assert summary.products_completed == 1
    assert summary.batch_complete is True
    succeeded = checkpoint_path.read_bytes()

    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    normal_kwargs = dict(kwargs)
    normal_kwargs.pop("retry_ingredients_final_article_403_no_browser")
    with OliveYoungCatalogCrawler(**normal_kwargs) as blocked_tail:
        with pytest.raises(ValueError, match="tail requires separate authorization"):
            blocked_tail.run()
    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == succeeded


@pytest.mark.parametrize(
    "mode_kwargs",
    [
        {},
        {
            "allow_browser_fallback": True,
            "retry_ingredients_final_article_403_browser": True,
        },
        {
            "allow_browser_fallback": True,
            "retry_ingredients_next_detail_403_browser": True,
        },
    ],
)
def test_h018_global_gate_blocks_normal_and_old_recovery_routes_request_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode_kwargs: dict[str, Any],
) -> None:
    config_path, policy_path, _ = _seed_h018_consumed_h017(tmp_path, monkeypatch)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    before = checkpoint_path.read_bytes()
    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    kwargs: dict[str, Any] = {
        "product_batch_limit": 4,
        "review_limit": 0,
        "download_images": False,
        "allow_network": True,
        "ingredients_first": True,
        "config_path": config_path,
        "policy_config_path": policy_path,
        "project_root": tmp_path,
        "raw_root": tmp_path / "data/raw",
        **mode_kwargs,
    }

    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        with pytest.raises(ValueError, match="consumed|only H-018"):
            crawler.run()

    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == before


def test_h018_global_gate_blocks_consumed_h017_even_if_source_is_settled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, _, product_ids = _seed_h017_ingredients_article_403(
        tmp_path
    )
    SuccessfulH017LiveClient.instances.clear()
    SuccessfulH017LiveClient.excluded_product_id = None
    SuccessfulH017LiveClient.exclusion_article_body = None
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        SuccessfulH017LiveClient,
    )
    with OliveYoungCatalogCrawler(
        **_h017_live_kwargs(tmp_path, config_path, policy_path)
    ) as recovered:
        recovered.run()
        assert recovered._ingredients_product_is_settled(product_ids[1]) is True
        assert recovered.checkpoint.ingredient_article_no_browser_recovery is None

    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    before = checkpoint_path.read_bytes()
    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        allow_network=True,
        ingredients_first=True,
        config_path=config_path,
        policy_config_path=policy_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
    ) as blocked:
        with pytest.raises(ValueError, match="consumed H-017 blocks"):
            blocked.run()

    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == before


@pytest.mark.parametrize(
    "mode_kwargs",
    [
        {},
        {
            "product_batch_limit": 1,
            "review_limit": 1,
            "retry_review_406_probe": True,
        },
        {
            "product_batch_limit": 1,
            "review_limit": 20,
            "retry_review_406_batch": True,
        },
    ],
)
def test_h018_persistent_gate_blocks_every_noningredient_live_catalog_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode_kwargs: dict[str, Any],
) -> None:
    config_path, policy_path, _ = _seed_h018_consumed_h017(tmp_path, monkeypatch)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    before = checkpoint_path.read_bytes()
    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    kwargs: dict[str, Any] = {
        "product_batch_limit": 4,
        "review_limit": 0,
        "download_images": False,
        "allow_network": True,
        "config_path": config_path,
        "policy_config_path": policy_path,
        "project_root": tmp_path,
        "raw_root": tmp_path / "data/raw",
        **mode_kwargs,
    }

    with OliveYoungCatalogCrawler(**kwargs) as crawler:
        with pytest.raises(ValueError, match="blocks every live catalog route"):
            crawler.run()

    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == before


def _seed_h019_failed_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, list[str]]:
    """Create a compact 1+1 tail with the same two-403 contract as production."""

    config_path, policy_path, product_ids = _seed_h018_consumed_h017(
        tmp_path,
        monkeypatch,
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    consumed_at = _h018_consumed_at(checkpoint_path)
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog._utc_now",
        lambda: consumed_at + timedelta(seconds=3600),
    )
    StatusH018LiveClient.instances.clear()
    StatusH018LiveClient.response_status = 403
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        StatusH018LiveClient,
    )
    with OliveYoungCatalogCrawler(
        **_h018_live_kwargs(tmp_path, config_path, policy_path)
    ) as crawler:
        crawler.run()

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ingredients = config["catalog_ingredients"]
    ingredients["max_products_per_run"] = 1
    ingredients["h017_article_retry"]["previous_target_limit"] = 2
    ingredients["h018_article_probe"]["previous_target_limit"] = 2
    ingredients["h019_skip_tail"] = {
        "previous_target_limit": 2,
        "intermediate_target_limit": 3,
        "target_limit": 4,
        "max_products_per_chunk": 1,
        "expected_tail_product_count": 2,
    }
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    h017 = checkpoint["ingredient_article_browser_recovery"]
    h018 = checkpoint["ingredient_article_no_browser_recovery"]
    h017["previous_target_limit"] = 2
    h018["previous_target_limit"] = 2
    h018["tail_product_count"] = 2
    h018["tail_order_sha256"] = stable_json_hash(product_ids[2:4])
    h018["h017_recovery_sha256"] = stable_json_hash(h017)

    reset_product_id = product_ids[2]
    reset_product = checkpoint["products"][reset_product_id]
    for stage_name in ("detail", "article"):
        for raw_ref in reset_product[stage_name]["raw_paths"]:
            raw_path = tmp_path / raw_ref
            if raw_path.is_file():
                raw_path.unlink()
        reset_product[stage_name] = StageState().model_dump(mode="json")
    storage = config["catalog_storage"]
    for storage_key in ("interim_products", "interim_product_articles"):
        output_path = tmp_path / storage[storage_key]
        if not output_path.is_file():
            continue
        rows = [
            json.loads(line)
            for line in output_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rows = [row for row in rows if row.get("source_product_id") != reset_product_id]
        output_path.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False) + "\n" for row in rows
            ),
            encoding="utf-8",
        )
    checkpoint_path.write_text(
        json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return config_path, policy_path, product_ids


def _h019_live_kwargs(
    tmp_path: Path,
    config_path: Path,
    policy_path: Path,
    *,
    limit: int,
) -> dict[str, Any]:
    return {
        "product_batch_limit": limit,
        "review_limit": 0,
        "download_images": False,
        "allow_network": True,
        "allow_browser_fallback": False,
        "ingredients_first": True,
        "skip_ingredients_blocked_article_continue_tail": True,
        "config_path": config_path,
        "policy_config_path": policy_path,
        "project_root": tmp_path,
        "raw_root": tmp_path / "data/raw",
    }


def test_h019_two_explicit_chunks_never_request_skip_and_complete_actionable_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, product_ids = _seed_h019_failed_probe(
        tmp_path,
        monkeypatch,
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    source = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    skipped_id = source["ingredient_article_no_browser_recovery"]["product_id"]
    skipped_before = source["products"][skipped_id]
    h017_before = source["ingredient_article_browser_recovery"]
    h018_before = source["ingredient_article_no_browser_recovery"]

    SuccessfulH017LiveClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        SuccessfulH017LiveClient,
    )
    with OliveYoungCatalogCrawler(
        **_h019_live_kwargs(
            tmp_path,
            config_path,
            policy_path,
            limit=3,
        )
    ) as first:
        first_summary = first.run()
    first_client = SuccessfulH017LiveClient.instances[-1]
    assert first_client.request_count == 2
    assert first_client.bootstrap_urls == []
    assert all(
        record.get("params", {}).get("goodsNo") != skipped_id
        and (record.get("json") or {}).get("goodsNumber") != skipped_id
        for record in first_client.request_records
    )
    after_first = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    assert after_first["ingredient_tail_skip_continuation"]["phase"] == (
        "first_chunk_succeeded"
    )
    assert after_first["products"][skipped_id] == skipped_before
    assert after_first["ingredient_article_browser_recovery"] == h017_before
    assert after_first["ingredient_article_no_browser_recovery"] == h018_before
    assert after_first["products"][product_ids[3]]["detail"] == (
        StageState().model_dump(mode="json")
    )
    assert first_summary.batch_complete is True
    assert first_summary.actionable_collection_complete is False

    SuccessfulH017LiveClient.instances.clear()
    with OliveYoungCatalogCrawler(
        **_h019_live_kwargs(
            tmp_path,
            config_path,
            policy_path,
            limit=4,
        )
    ) as second:
        second_summary = second.run()
    second_client = SuccessfulH017LiveClient.instances[-1]
    assert second_client.request_count == 2
    assert second_client.bootstrap_urls == []
    assert all(
        record.get("params", {}).get("goodsNo") != skipped_id
        and (record.get("json") or {}).get("goodsNumber") != skipped_id
        for record in second_client.request_records
    )
    completed = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    assert completed["ingredient_tail_skip_continuation"]["phase"] == "tail_succeeded"
    assert completed["products"][skipped_id] == skipped_before
    assert completed["ingredient_scope"] == source["ingredient_scope"]
    assert second_summary.products_user_approved_skipped == 1
    assert second_summary.effective_ingredient_target == 4
    assert second_summary.actionable_ingredient_target == 3
    assert second_summary.actionable_products_completed == 3
    assert second_summary.actionable_collection_complete is True

    completed_bytes = checkpoint_path.read_bytes()
    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    with OliveYoungCatalogCrawler(
        **_h019_live_kwargs(
            tmp_path,
            config_path,
            policy_path,
            limit=4,
        )
    ) as repeated:
        with pytest.raises(ValueError, match="already completed"):
            repeated.run()
    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == completed_bytes


@pytest.mark.parametrize("raw_index", [0, 1])
def test_h019_corrupt_either_403_raw_is_request_zero_and_checkpoint_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_index: int,
) -> None:
    config_path, policy_path, _ = _seed_h019_failed_probe(tmp_path, monkeypatch)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    skipped_id = checkpoint["ingredient_article_no_browser_recovery"]["product_id"]
    raw_ref = checkpoint["products"][skipped_id]["article"]["raw_paths"][raw_index]
    raw_path = tmp_path / raw_ref
    envelope = json.loads(raw_path.read_text(encoding="utf-8"))
    envelope["_body"] += "corrupt"
    raw_path.write_text(
        json.dumps(envelope, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    before = checkpoint_path.read_bytes()
    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    with OliveYoungCatalogCrawler(
        **_h019_live_kwargs(
            tmp_path,
            config_path,
            policy_path,
            limit=3,
        )
    ) as crawler:
        with pytest.raises(ValueError, match="H-019"):
            crawler.run()
    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == before


@pytest.mark.parametrize(
    "corruption",
    ["detail_attempts", "article_version", "duplicate_failure_ref"],
)
def test_h019_corrupt_bound_product_state_is_request_zero_and_checkpoint_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    config_path, policy_path, _ = _seed_h019_failed_probe(tmp_path, monkeypatch)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    skipped_id = checkpoint["ingredient_article_no_browser_recovery"]["product_id"]
    skipped = checkpoint["products"][skipped_id]
    if corruption == "detail_attempts":
        skipped["detail"]["attempts"] = 2
    elif corruption == "article_version":
        skipped["article"]["implementation_version"] = "tampered"
    else:
        skipped["article"]["raw_paths"][1] = skipped["article"]["raw_paths"][0]
    checkpoint_path.write_text(
        json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    before = checkpoint_path.read_bytes()
    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    with OliveYoungCatalogCrawler(
        **_h019_live_kwargs(
            tmp_path,
            config_path,
            policy_path,
            limit=3,
        )
    ) as crawler:
        with pytest.raises(ValueError, match="H-019"):
            crawler.run()
    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == before


def test_h019_final_chunk_cannot_run_first_and_tail_403_stops_immediately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, product_ids = _seed_h019_failed_probe(
        tmp_path,
        monkeypatch,
    )
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    before = checkpoint_path.read_bytes()
    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    with OliveYoungCatalogCrawler(
        **_h019_live_kwargs(
            tmp_path,
            config_path,
            policy_path,
            limit=4,
        )
    ) as premature:
        with pytest.raises(ValueError, match="first 100-product chunk first"):
            premature.run()
    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == before

    Article403H017LiveClient.instances.clear()
    Article403H017LiveClient.failed_product_id = product_ids[2]
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        Article403H017LiveClient,
    )
    with OliveYoungCatalogCrawler(
        **_h019_live_kwargs(
            tmp_path,
            config_path,
            policy_path,
            limit=3,
        )
    ) as crawler:
        summary = crawler.run()
    failed_client = Article403H017LiveClient.instances[-1]
    assert failed_client.request_count == 2
    assert summary.batch_complete is False
    failed = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    assert failed["products"][product_ids[2]]["article"]["status"] == (
        "permanent_failed"
    )
    assert failed["products"][product_ids[3]]["detail"] == (
        StageState().model_dump(mode="json")
    )
    assert failed["ingredient_tail_skip_continuation"]["phase"] == (
        "first_chunk_in_progress"
    )

    failed_bytes = checkpoint_path.read_bytes()
    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    with OliveYoungCatalogCrawler(
        **_h019_live_kwargs(
            tmp_path,
            config_path,
            policy_path,
            limit=3,
        )
    ) as resumed:
        with pytest.raises(ValueError, match="permanent failure|not resumable"):
            resumed.run()
    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() == failed_bytes


def test_h019_resume_commits_tail_only_typed_exclusion_from_saved_raw_request_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, policy_path, product_ids = _seed_h019_failed_probe(
        tmp_path,
        monkeypatch,
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    rules = config["catalog_ingredients"]["scope_exclusion_rules"]
    excluded_id = product_ids[2]
    SuccessfulH016LiveClient.instances.clear()
    SuccessfulH016LiveClient.fail_product_id = None
    SuccessfulH016LiveClient.excluded_product_id = excluded_id
    SuccessfulH016LiveClient.exclusion_article_body = json.dumps(
        {
            "data": {
                "articleInfoList": [
                    {
                        "title": rules["medical_device_group_titles"][0],
                        "items": [
                            {
                                "title": "material",
                                "content": (
                                    f"{rules['material_composition_prefixes'][0]} test"
                                ),
                            }
                        ],
                    }
                ]
            }
        },
        ensure_ascii=False,
    ).encode("utf-8")
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        SuccessfulH016LiveClient,
    )
    kwargs = _h019_live_kwargs(
        tmp_path,
        config_path,
        policy_path,
        limit=3,
    )
    with OliveYoungCatalogCrawler(**kwargs) as interrupted:
        selected = interrupted._prepare_ingredients_first_batch()
        assert [item.source_product_id for item in selected] == [excluded_id]
        state = interrupted.checkpoint.products[excluded_id]
        interrupted._collect_detail(selected[0], state.detail)
        interrupted._collect_article(selected[0], state.article, require_official=True)
        # Simulate the exact crash window before _commit_ingredient_scope_exclusion.
        assert excluded_id not in interrupted.checkpoint.ingredient_scope.exclusions

    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    interrupted_bytes = checkpoint_path.read_bytes()
    CountingH017NoRequestClient.instances.clear()
    monkeypatch.setattr(
        "cosmetic.crawlers.oliveyoung.catalog.PoliteHttpClient",
        CountingH017NoRequestClient,
    )
    with OliveYoungCatalogCrawler(**kwargs) as resumed:
        summary = resumed.run()

    assert CountingH017NoRequestClient.instances[-1].request_count == 0
    assert checkpoint_path.read_bytes() != interrupted_bytes
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    exclusion = checkpoint["ingredient_scope"]["exclusions"][excluded_id]
    assert exclusion["reason"] == "legal_non_cosmetic_medical_device"
    assert checkpoint["ingredient_scope"]["effective_target_count"] == 3
    assert checkpoint["ingredient_tail_skip_continuation"]["phase"] == (
        "first_chunk_succeeded"
    )
    assert summary.batch_complete is True
    assert summary.effective_ingredient_target == 3
    assert summary.actionable_ingredient_target == 2


def _seed_ingredient_scope_exclusions(
    tmp_path: Path,
) -> tuple[Path, dict[tuple[str, int], bytes], list[str]]:
    config_path, pages, product_ids = _seed_ingredients_first_batch(tmp_path)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=NoRequestClient(pages),
    ) as crawler:
        product_url = crawler._endpoint_url("product")
        article_url = crawler._endpoint_url("product_article")

        def save_detail(product_id: str, body: str) -> str:
            fingerprint = stable_json_hash(
                {
                    "method": "GET",
                    "url": product_url,
                    "params": {"goodsNo": product_id},
                    "json": None,
                    "context": None,
                }
            )
            raw = write_raw(
                "oliveyoung",
                RawKind.PRODUCT,
                product_id,
                {
                    "url": f"{product_url}?goodsNo={product_id}",
                    "method": "GET",
                    "params": {
                        "query": {"goodsNo": product_id},
                        "json": None,
                        "context": None,
                    },
                    "status": 200,
                    "fetched_at": "2026-08-10T18:00:00Z",
                    "collector": "script",
                    "page": 1,
                    "payload_sha256": sha256(body.encode("utf-8")).hexdigest(),
                    "request_fingerprint": fingerprint,
                },
                body,
                root=crawler.raw_root,
            )
            return raw.path.relative_to(tmp_path).as_posix()

        def save_article(product_id: str, detail_body: str, body: str) -> str:
            request_body = crawler_module.extract_product_article_request(
                detail_body,
                source_product_id=product_id,
            )
            assert request_body is not None
            context = {"content_origin": "official_product_notice"}
            fingerprint = stable_json_hash(
                {
                    "method": "POST",
                    "url": article_url,
                    "params": {},
                    "json": request_body,
                    "context": context,
                }
            )
            raw = write_raw(
                "oliveyoung",
                RawKind.PRODUCT,
                f"{product_id}_article_v2",
                {
                    "url": article_url,
                    "method": "POST",
                    "params": {
                        "query": {},
                        "json": request_body,
                        "context": context,
                    },
                    "status": 200,
                    "fetched_at": "2026-08-10T18:01:00Z",
                    "collector": "script",
                    "page": 1,
                    "payload_sha256": sha256(body.encode("utf-8")).hexdigest(),
                    "request_fingerprint": fingerprint,
                },
                body,
                root=crawler.raw_root,
            )
            return raw.path.relative_to(tmp_path).as_posix()

        late_id, medical_id, quasi_id = product_ids[1:]
        late_body = (
            "<html><body><strong>상품을 찾을 수 없어요</strong>"
            "<p>주소가 잘못 입력되었거나, 판매종료 또는 중지되어 해당 상품을 찾을 수 없어요.</p>"
            "</body></html>"
        )
        late_ref = save_detail(late_id, late_body)
        crawler.checkpoint.products[late_id].detail = StageState(
            status=StageStatus.WARNING,
            attempts=1,
            raw_paths=[late_ref],
            collected=1,
        )

        for product_id, group_title, items in (
            (
                medical_id,
                "의료 기기",
                [
                    {
                        "title": "제품의 사용목적 및 사용방법",
                        "content": "성분 : 정제수, 베타글루칸\n\n손상된 피부 보호용",
                    }
                ],
            ),
            (
                quasi_id,
                "기타 재화",
                [{"title": "인증·허가", "content": "센테카솔 연고 (의약외품)"}],
            ),
        ):
            detail_body = _ingredients_detail_html(product_id).decode("utf-8")
            detail_ref = save_detail(product_id, detail_body)
            article_body = json.dumps(
                {"data": {"articleInfoList": [{"title": group_title, "items": items}]}},
                ensure_ascii=False,
            )
            article_ref = save_article(product_id, detail_body, article_body)
            product = crawler.checkpoint.products[product_id]
            product.detail = StageState(
                status=StageStatus.WARNING,
                attempts=1,
                raw_paths=[detail_ref],
                collected=1,
            )
            product.article = StageState(
                status=StageStatus.WARNING,
                attempts=1,
                raw_paths=[article_ref],
                collected=1,
                last_error="official_article_required_fields_missing",
            )
        crawler._save_checkpoint()
    return config_path, pages, product_ids


def test_ingredient_scope_migration_skips_three_typed_exclusions_without_requests(
    tmp_path: Path,
) -> None:
    config_path, pages, product_ids = _seed_ingredient_scope_exclusions(tmp_path)
    client = NoRequestClient(pages)

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        ingredients_first=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        downstream_before = {
            product_id: (
                crawler.checkpoint.products[product_id].review_stats.model_dump_json(),
                crawler.checkpoint.products[product_id].reviews.model_dump_json(),
                crawler.checkpoint.products[product_id].image.model_dump_json(),
            )
            for product_id in product_ids[1:]
        }
        summary = crawler.run()
        scope = crawler.checkpoint.ingredient_scope
        assert scope is not None
        assert crawler._first_pending_ingredients_item(
            crawler._catalog_items_from_interim()
        ) is None
        assert {
            exclusion.reason.value for exclusion in scope.exclusions.values()
        } == {
            "late_unavailable",
            "legal_non_cosmetic_medical_device",
            "legal_non_cosmetic_quasi_drug",
        }
        assert scope.exclusions[product_ids[2]].material_composition_raw == (
            "정제수, 베타글루칸"
        )
        assert all(
            downstream_before[product_id]
            == (
                crawler.checkpoint.products[product_id].review_stats.model_dump_json(),
                crawler.checkpoint.products[product_id].reviews.model_dump_json(),
                crawler.checkpoint.products[product_id].image.model_dump_json(),
            )
            for product_id in product_ids[1:]
        )

    assert client.request_count == 0
    assert summary.products_completed == 0
    assert summary.products_excluded_late_unavailable == 1
    assert summary.products_excluded_non_cosmetic == 2
    assert summary.products_incomplete == 0
    assert summary.batch_complete is True


def test_ingredient_scope_corrupt_committed_evidence_is_atomic_noop(
    tmp_path: Path,
) -> None:
    config_path, pages, product_ids = _seed_ingredient_scope_exclusions(tmp_path)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        ingredients_first=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=NoRequestClient(pages),
    ) as crawler:
        crawler._prepare_ingredients_first_batch()

    migrated = checkpoint_path.read_bytes()
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        ingredients_first=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=NoRequestClient(pages),
    ) as crawler:
        crawler._prepare_ingredients_first_batch()
    assert checkpoint_path.read_bytes() == migrated

    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    raw_ref = checkpoint["ingredient_scope"]["exclusions"][product_ids[1]]["raw_ref"]
    raw_path = tmp_path / raw_ref
    envelope = json.loads(raw_path.read_text(encoding="utf-8"))
    envelope["_body"] += "corrupt"
    raw_path.write_text(json.dumps(envelope, ensure_ascii=False), encoding="utf-8")
    before = checkpoint_path.read_bytes()
    client = NoRequestClient(pages)

    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        ingredients_first=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        with pytest.raises(ValueError, match="evidence no longer verifies"):
            crawler._prepare_ingredients_first_batch()

    assert client.request_count == 0
    assert checkpoint_path.read_bytes() == before


def test_offline_ingredient_scope_migration_changes_only_atomic_checkpoint(
    tmp_path: Path,
) -> None:
    config_path, pages, _ = _seed_ingredient_scope_exclusions(tmp_path)
    checkpoint_path = tmp_path / "data/interim/oliveyoung_catalog/checkpoint_v2.json"
    protected_paths = sorted(
        path
        for path in (tmp_path / "data").rglob("*")
        if path.is_file() and path != checkpoint_path
    )
    protected_before = {path: path.read_bytes() for path in protected_paths}
    checkpoint_before = checkpoint_path.read_bytes()
    client = NoRequestClient(pages)

    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        summary = crawler.migrate_ingredient_scope_offline()

    checkpoint_after = checkpoint_path.read_bytes()
    assert client.request_count == 0
    assert checkpoint_after != checkpoint_before
    assert {path: path.read_bytes() for path in protected_paths} == protected_before
    assert summary.products_excluded_late_unavailable == 1
    assert summary.products_excluded_non_cosmetic == 2

    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=NoRequestClient(pages),
    ) as crawler:
        crawler.migrate_ingredient_scope_offline()
    assert checkpoint_path.read_bytes() == checkpoint_after


def test_new_live_like_exclusion_is_settled_in_same_chunk_and_next_chunk_runs(
    tmp_path: Path,
) -> None:
    config_path, pages, product_ids = _seed_ingredients_first_batch(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["catalog_ingredients"]["max_products_per_run"] = 2
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    excluded_id = product_ids[1]
    # Leave two actionable products under the per-run cap while placing an
    # already complete product beside the new exclusion in chunk one.
    prep_client = IngredientsCatalogClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=1,
        review_limit=0,
        download_images=False,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=prep_client,
    ) as crawler:
        item = crawler._catalog_items_from_interim()[2]
        assert crawler._process_ingredients_product(item) is True
    assert prep_client.request_count == 2

    class NewlyExcludedClient(IngredientsCatalogClient):
        def request(self, method: str, url: str, **kwargs: Any) -> CapturedResponse:
            request_json = dict(kwargs.get("json_body") or {})
            if not (
                url.endswith("/goods/api/v1/article")
                and request_json.get("goodsNumber") == excluded_id
            ):
                return super().request(method, url, **kwargs)
            body = json.dumps(
                {
                    "data": {
                        "articleInfoList": [
                            {
                                "title": "의료 기기",
                                "items": [
                                    {
                                        "title": "제품의 사용목적 및 사용방법",
                                        "content": "성분 : 정제수, 베타글루칸\n\n피부 보호용",
                                    }
                                ],
                            }
                        ]
                    }
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self.request_count += 1
            self.urls.append(url)
            self.request_headers.append(dict(kwargs.get("headers") or {}))
            self.request_records.append(
                {
                    "method": method,
                    "url": url,
                    "params": dict(kwargs.get("params") or {}),
                    "json": request_json,
                }
            )
            return CapturedResponse(
                request_url=url,
                final_url=url,
                method=method,
                request_params={},
                request_json=request_json,
                status=200,
                fetched_at=datetime(2026, 8, 10, 19, 0, tzinfo=timezone.utc),
                headers={"content-type": "application/json"},
                content=body,
                text=body.decode("utf-8"),
            )

    client = NewlyExcludedClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        ingredients_first=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=client,
    ) as crawler:
        summary = crawler.run()
        scope = crawler.checkpoint.ingredient_scope
        assert scope is not None
        assert scope.exclusions[excluded_id].reason.value == (
            "legal_non_cosmetic_medical_device"
        )
        # The third selected product lives in the next chunk. Reaching strict
        # article success proves the first chunk was counted as fully resolved.
        assert crawler._ingredients_product_is_complete(product_ids[3]) is True

    assert client.request_count == 4
    assert summary.products_completed == 2
    assert summary.products_excluded_non_cosmetic == 1
    assert summary.products_incomplete == 0
    assert summary.batch_complete is True

    resume_client = NoRequestClient(pages)
    with OliveYoungCatalogCrawler(
        product_batch_limit=4,
        review_limit=0,
        download_images=False,
        ingredients_first=True,
        config_path=config_path,
        project_root=tmp_path,
        raw_root=tmp_path / "data/raw",
        _test_client=resume_client,
    ) as crawler:
        resumed = crawler.run()

    assert resume_client.request_count == 0
    assert resumed.products_completed == 2
    assert resumed.products_excluded_non_cosmetic == 1
    assert resumed.products_incomplete == 0
    assert resumed.batch_complete is True
