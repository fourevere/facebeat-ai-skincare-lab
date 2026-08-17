from __future__ import annotations

import pytest

from cosmetic.common.http import (
    BrowserSession,
    HttpStatusError,
    NetworkDisabledError,
    PoliteHttpClient,
    RetryableHttpStatusError,
    _browser_final_url_matches,
)


class _MojibakeResponse:
    headers = {"content-type": "text/html; charset=utf-8"}
    text = "깨진 문자열을 신뢰하면 안 됨"


def test_declared_charset_decodes_original_response_bytes() -> None:
    expected = "상품정보 제공고시와 전성분"
    decoded = PoliteHttpClient._response_text(_MojibakeResponse(), expected.encode("utf-8"))

    assert decoded == expected


def test_charsetless_korean_json_falls_back_to_cp949() -> None:
    expected = '{"message":"성공","title":"화장품"}'
    response = _MojibakeResponse()
    response.headers = {"content-type": "application/json"}

    decoded = PoliteHttpClient._response_text(response, expected.encode("cp949"))

    assert decoded == expected


class _RecordingSession:
    def __init__(self) -> None:
        self.kwargs: dict | None = None

    def request(self, method: str, url: str, **kwargs: object) -> object:
        self.kwargs = kwargs
        return object()

    def close(self) -> None:
        return None


def test_curl_cffi_post_body_uses_ascii_safe_json_bytes() -> None:
    client = PoliteHttpClient({"headers": {}}, allow_network=False)
    session = _RecordingSession()
    client._session = session
    client.transport_name = "curl_cffi"

    client._request_once(
        "POST",
        "https://example.test/article",
        params=None,
        json_body={"optionName": "기본"},
        headers={"Content-Type": "application/json"},
    )

    assert session.kwargs is not None
    assert session.kwargs["data"] == b'{"optionName":"\\uae30\\ubcf8"}'
    assert "json" not in session.kwargs


class _FakeResponse:
    def __init__(self, status: int) -> None:
        self.status_code = status
        self.url = "https://example.test/article"
        self.headers = {"content-type": "application/json; charset=utf-8"}
        self.content = b'{"ok":true}'
        self.text = self.content.decode("utf-8")


class _QueuedSession:
    def __init__(self, statuses: list[int]) -> None:
        self.statuses = list(statuses)
        self.calls = 0
        self.headers: dict[str, str] = {}

    def request(self, method: str, url: str, **kwargs: object) -> _FakeResponse:
        self.calls += 1
        return _FakeResponse(self.statuses.pop(0))

    def close(self) -> None:
        return None


def _queued_client(statuses: list[int]) -> tuple[PoliteHttpClient, _QueuedSession]:
    client = PoliteHttpClient(
        {
            "headers": {},
            "host_intervals_seconds": {"example.test": 0},
            "jitter_seconds": [0, 0],
            "max_attempts": 3,
            "normal_403_retries_before_browser": 1,
            "browser_fallback": {"enabled": False},
        },
        allow_network=True,
        sleep=lambda _: None,
    )
    client.close()
    session = _QueuedSession(statuses)
    client._session = session
    client.transport_name = "httpx"
    return client, session


def test_first_403_gets_one_plain_retry_before_browser_fallback() -> None:
    client, session = _queued_client([403, 200])

    response = client.request("POST", "https://example.test/article", json_body={"a": 1})

    assert response.status == 200
    assert session.calls == 2


@pytest.mark.parametrize("status", [405, 406])
def test_non_retryable_4xx_is_captured_once(status: int) -> None:
    client, session = _queued_client([status])

    with pytest.raises(HttpStatusError) as captured:
        client.request("GET", "https://example.test/article")

    assert captured.value.response.status == status
    assert session.calls == 1


def test_endpoint_can_disable_browser_fallback_after_plain_403_retry() -> None:
    client, session = _queued_client([403, 403])

    def unexpected_browser(_: str) -> bool:
        raise AssertionError("browser fallback must not run for this endpoint")

    client._try_browser_fallback = unexpected_browser  # type: ignore[method-assign]
    with pytest.raises(HttpStatusError) as captured:
        client.request(
            "POST",
            "https://example.test/article",
            json_body={"a": 1},
            allow_browser_fallback=False,
        )

    assert captured.value.response.status == 403
    assert session.calls == 2


def test_h018_one_attempt_policy_makes_429_one_request_without_sleep() -> None:
    client, session = _queued_client([429])
    sleeps: list[float] = []
    client.config["max_attempts"] = 1
    client.config["normal_403_retries_before_browser"] = 0
    client._sleep = sleeps.append

    with pytest.raises(RetryableHttpStatusError) as captured:
        client.request(
            "POST",
            "https://example.test/article",
            json_body={"goodsNumber": "A000000210719"},
            allow_browser_fallback=False,
        )

    assert captured.value.response.status == 429
    assert session.calls == 1
    assert sleeps == []


def test_browser_fallback_requires_call_level_permission() -> None:
    client, session = _queued_client([403, 403, 200])
    calls: list[str] = []

    def browser(url: str) -> bool:
        calls.append(url)
        return True

    client._try_browser_fallback = browser  # type: ignore[method-assign]
    response = client.request(
        "GET",
        "https://example.test/article",
        allow_browser_fallback=True,
    )

    assert response.status == 200
    assert session.calls == 3
    assert calls == ["https://example.test/article"]


@pytest.mark.parametrize(
    ("final_url", "expected"),
    [
        (
            "https://www.oliveyoung.co.kr/store/goods/getGoodsDetail.do?goodsNo=A1",
            True,
        ),
        (
            "https://www.oliveyoung.co.kr/store/goods/getGoodsDetail.do?goodsNo=A2",
            False,
        ),
        ("https://www.oliveyoung.co.kr/login?goodsNo=A1", False),
        (
            "https://accounts.example/store/goods/getGoodsDetail.do?goodsNo=A1",
            False,
        ),
    ],
)
def test_browser_warmup_final_url_is_bound_to_exact_product(
    final_url: str,
    expected: bool,
) -> None:
    warm_url = (
        "https://www.oliveyoung.co.kr/store/goods/getGoodsDetail.do?goodsNo=A1"
    )

    assert _browser_final_url_matches(warm_url, final_url) is expected


@pytest.mark.parametrize("cookies, expected", [([], 0), ([{"name": "x", "value": "y"}], 1)])
def test_explicit_browser_bootstrap_requires_cookie_evidence_and_is_consumed_once(
    monkeypatch: pytest.MonkeyPatch,
    cookies: list[dict[str, str]],
    expected: int,
) -> None:
    warm_url = (
        "https://www.oliveyoung.co.kr/store/goods/getGoodsDetail.do?goodsNo=A1"
    )
    client = PoliteHttpClient(
        {
            "headers": {},
            "browser_fallback": {
                "enabled": True,
                "warm_url": warm_url,
                "max_bootstraps_per_run": 1,
                "endpoint_allowlist": ["product"],
            },
        },
        allow_network=True,
    )
    calls: list[str] = []
    injected: list[BrowserSession] = []

    def acquire(url: str, _: object) -> BrowserSession:
        calls.append(url)
        return BrowserSession(cookies=cookies, user_agent="test-agent")

    monkeypatch.setattr("cosmetic.common.http.acquire_browser_session", acquire)
    monkeypatch.setattr(client, "_inject_browser_session", injected.append)
    try:
        assert client.bootstrap_browser_session(warm_url) == expected
        assert client.bootstrap_browser_session(warm_url) == 0
    finally:
        client.close()

    assert calls == [warm_url]
    assert len(injected) == expected


def test_public_request_is_network_disabled_by_default() -> None:
    client = PoliteHttpClient({"headers": {}}, allow_network=False)
    session = _RecordingSession()
    client.close()
    client._session = session
    client.transport_name = "httpx"

    with pytest.raises(NetworkDisabledError):
        client.request("GET", "https://example.test/no-network")

    assert session.kwargs is None
