"""Rate-limited HTTP client with an opt-in, user-visible browser fallback.

This module is used only on the Windows collection machine.  It is deliberately
disabled unless the caller passes ``allow_network=True``.  The fallback opens
the user's installed Edge/Chrome so a normal site challenge can complete; it
does not solve CAPTCHAs, rotate proxies, or obtain third-party credentials.
"""

from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
from loguru import logger


class HttpClientError(RuntimeError):
    """A request failed after the configured retry policy."""


class NetworkDisabledError(HttpClientError):
    """Live requests were attempted without an explicit CLI opt-in."""


class HttpStatusError(HttpClientError):
    """A non-retryable HTTP status with its captured response attached."""

    def __init__(self, response: CapturedResponse) -> None:
        self.response = response
        super().__init__(f"HTTP {response.status}")


class RetryableHttpStatusError(HttpStatusError):
    """A captured HTTP status that may be retried under the configured policy."""


@dataclass(frozen=True, slots=True)
class CapturedResponse:
    """Transport-independent response needed by raw storage and parsers."""

    request_url: str
    final_url: str
    method: str
    request_params: dict[str, Any]
    request_json: dict[str, Any] | None
    status: int
    fetched_at: datetime
    headers: dict[str, str]
    content: bytes
    text: str

    def json(self) -> Any:
        """Decode the captured response as JSON without issuing another request."""

        import json

        return json.loads(self.text)


@dataclass(frozen=True, slots=True)
class BrowserSession:
    cookies: list[dict[str, Any]]
    user_agent: str


def _browser_final_url_matches(warm_url: str, final_url: str) -> bool:
    """Reject browser warm-up redirects away from the exact approved endpoint."""

    expected = urlparse(warm_url)
    actual = urlparse(final_url)
    if (
        expected.scheme.casefold() != actual.scheme.casefold()
        or (expected.hostname or "").casefold() != (actual.hostname or "").casefold()
        or expected.port != actual.port
        or expected.path != actual.path
    ):
        return False
    expected_goods = parse_qs(expected.query).get("goodsNo")
    if expected_goods is not None:
        return parse_qs(actual.query).get("goodsNo") == expected_goods
    return True


class PoliteHttpClient:
    """Sequential client with host throttling, retry/backoff and browser cookies."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        allow_network: bool,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = dict(config)
        self.allow_network = allow_network
        self._sleep = sleep
        self._monotonic = monotonic
        self._last_request_at: dict[str, float] = {}
        self._consecutive_failures = 0
        self._cooldown_rounds = 0
        self._browser_bootstraps = 0
        self.request_count = 0
        self.transport_name = "httpx"
        self._session: Any
        try:
            from curl_cffi import requests as cffi_requests

            self._session = cffi_requests.Session()
            self.transport_name = "curl_cffi"
        except ImportError:
            self._session = httpx.Client(follow_redirects=True)
        self._session.headers.update(dict(self.config.get("headers", {})))
        if self.transport_name == "httpx":
            self._session.headers.setdefault(
                "User-Agent", str(self.config.get("fallback_user_agent", ""))
            )

    def close(self) -> None:
        close = getattr(self._session, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> PoliteHttpClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _throttle(self, url: str) -> None:
        host = urlparse(url).netloc.casefold()
        intervals = self.config.get("host_intervals_seconds", {})
        interval = float(
            intervals.get(host, self.config.get("default_interval_seconds", 3.0))
        )
        jitter_range = self.config.get("jitter_seconds", [0.0, 1.0])
        jitter_min, jitter_max = float(jitter_range[0]), float(jitter_range[1])
        last = self._last_request_at.get(host, 0.0)
        wait = last + interval + random.uniform(jitter_min, jitter_max) - self._monotonic()
        if wait > 0:
            self._sleep(wait)
        self._last_request_at[host] = self._monotonic()

    def _request_once(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, Any] | None,
        json_body: Mapping[str, Any] | None,
        headers: Mapping[str, str] | None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "params": dict(params or {}),
            "headers": dict(headers or {}),
            "timeout": float(self.config.get("timeout_seconds", 40)),
        }
        if self.transport_name == "curl_cffi":
            kwargs["impersonate"] = str(self.config.get("browser_impersonation", "chrome"))
            if json_body is not None:
                # curl_cffi versions differ in how ``json=`` encodes non-ASCII
                # mappings.  ASCII-escaped UTF-8 JSON bytes are deterministic
                # and avoid locale/latin-1 failures on Korean option names.
                kwargs["data"] = json.dumps(
                    dict(json_body),
                    ensure_ascii=True,
                    separators=(",", ":"),
                ).encode("ascii")
        elif json_body is not None:
            kwargs["json"] = dict(json_body)
        try:
            return self._session.request(method, url, **kwargs)
        except Exception as exc:
            # curl_cffi exposes different exception classes across releases;
            # normalize errors at this narrow transport boundary.
            raise HttpClientError(f"transport error: {type(exc).__name__}: {exc}") from exc

    @staticmethod
    def _response_text(response: Any, content: bytes) -> str:
        """Decode bytes from the declared charset before trusting client guesses.

        ``curl_cffi`` can expose a mojibake ``response.text`` even when the
        response explicitly says UTF-8.  Raw snapshots must be derived from the
        received bytes and declared charset so Korean source text is not lost.
        """

        headers = getattr(response, "headers", {})
        content_type = str(
            headers.get("content-type", headers.get("Content-Type", ""))
        )
        match = re.search(r"charset\s*=\s*['\"]?([^;\s'\"]+)", content_type, re.I)
        candidates = [match.group(1)] if match else []
        if "json" in content_type.casefold() or "html" in content_type.casefold():
            candidates.append("utf-8")
            # Keep a conservative legacy Korean fallback, but only after the
            # declared charset and UTF-8 both fail strict decoding.
            candidates.extend(("cp949", "euc-kr"))
        for charset in dict.fromkeys(candidates):
            try:
                return content.decode(charset, errors="strict")
            except (LookupError, UnicodeDecodeError):
                continue
        try:
            return str(response.text)
        except Exception:
            return content.decode("utf-8", errors="replace")

    def _capture(
        self,
        response: Any,
        *,
        method: str,
        url: str,
        params: Mapping[str, Any] | None,
        json_body: Mapping[str, Any] | None,
    ) -> CapturedResponse:
        content = bytes(response.content)
        return CapturedResponse(
            request_url=url,
            final_url=str(response.url),
            method=method,
            request_params=dict(params or {}),
            request_json=dict(json_body) if json_body is not None else None,
            status=int(response.status_code),
            fetched_at=datetime.now(timezone.utc),
            headers={str(key): str(value) for key, value in response.headers.items()},
            content=content,
            text=self._response_text(response, content),
        )

    def _inject_browser_session(self, session: BrowserSession) -> None:
        for cookie in session.cookies:
            name = str(cookie.get("name") or "")
            value = str(cookie.get("value") or "")
            if not name:
                continue
            kwargs: dict[str, str] = {}
            if cookie.get("domain"):
                kwargs["domain"] = str(cookie["domain"]).lstrip(".")
            if cookie.get("path"):
                kwargs["path"] = str(cookie["path"])
            try:
                self._session.cookies.set(name, value, **kwargs)
            except TypeError:
                self._session.cookies.set(name, value)
        if session.user_agent:
            self._session.headers["User-Agent"] = session.user_agent

    def _try_browser_fallback(self, url: str) -> bool:
        fallback = self.config.get("browser_fallback", {})
        if not fallback or not bool(fallback.get("enabled", False)):
            return False
        maximum = int(fallback.get("max_bootstraps_per_run", 0))
        if self._browser_bootstraps >= maximum:
            return False
        self._browser_bootstraps += 1
        try:
            warm_url = str(fallback.get("warm_url") or url)
            session = acquire_browser_session(warm_url, fallback)
        except Exception as exc:
            logger.warning("브라우저 세션 확보 실패: {}", str(exc)[:160])
            return False
        if session is None:
            return False
        self._inject_browser_session(session)
        return True

    def bootstrap_browser_session(self, warm_url: str) -> int:
        """Acquire cookies from one exact, configured visible product page.

        This explicit entry point is used only by bounded H-015/H-016 recovery:
        the already-saved product detail is the source of the article POST, so
        issuing another ordinary product request merely to trigger the browser
        fallback would create unrelated transport evidence.  The configured
        bootstrap counter and :func:`acquire_browser_session` final-URL check
        still apply, and no clicks, CAPTCHA handling, login, or proxy behavior
        is added here.
        """

        if not self.allow_network:
            raise NetworkDisabledError("live collection requires --allow-network")
        fallback = self.config.get("browser_fallback", {})
        if not isinstance(fallback, Mapping) or not bool(fallback.get("enabled", False)):
            return 0
        if list(fallback.get("endpoint_allowlist", [])) != ["product"]:
            raise ValueError("explicit browser bootstrap is restricted to the product endpoint")
        configured_url = str(fallback.get("warm_url") or "")
        if not configured_url or not _browser_final_url_matches(configured_url, warm_url):
            raise ValueError("browser bootstrap URL does not match the configured endpoint")
        maximum = int(fallback.get("max_bootstraps_per_run", 0))
        if self._browser_bootstraps >= maximum:
            return 0
        self._browser_bootstraps += 1
        try:
            session = acquire_browser_session(warm_url, fallback)
        except Exception as exc:
            logger.warning("visible browser session acquisition failed: {}", type(exc).__name__)
            return 0
        cookie_count = (
            sum(bool(str(cookie.get("name") or "")) for cookie in session.cookies)
            if session is not None
            else 0
        )
        if session is None or cookie_count < 1:
            logger.warning("visible browser returned no cookie evidence")
            return 0
        self._inject_browser_session(session)
        return cookie_count

    def request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        allow_browser_fallback: bool = True,
    ) -> CapturedResponse:
        """Perform one logical request under the configured retry policy."""

        if not self.allow_network:
            raise NetworkDisabledError("live collection requires --allow-network")
        normalized_method = method.upper()
        if normalized_method not in {"GET", "POST"}:
            raise ValueError("only GET and POST are supported")
        max_attempts = int(self.config.get("max_attempts", 3))
        last_error: Exception | None = None
        plain_403_retries = 0
        attempt = 0
        while attempt < max_attempts:
            attempt += 1
            self._throttle(url)
            self.request_count += 1
            try:
                response = self._request_once(
                    normalized_method,
                    url,
                    params=params,
                    json_body=json_body,
                    headers=headers,
                )
                status = int(response.status_code)
                captured = self._capture(
                    response,
                    method=normalized_method,
                    url=url,
                    params=params,
                    json_body=json_body,
                )
                if status == 429:
                    retry_after = str(response.headers.get("Retry-After", ""))
                    if retry_after.replace(".", "", 1).isdigit():
                        wait = float(retry_after)
                    else:
                        wait = float(self.config.get("rate_limit_base_seconds", 15)) * attempt
                    wait = min(
                        wait + random.uniform(0.0, 3.0),
                        float(self.config.get("max_rate_limit_wait_seconds", 120)),
                    )
                    last_error = RetryableHttpStatusError(captured)
                    if attempt < max_attempts:
                        logger.warning(
                            "HTTP 429: {:.1f}초 후 재시도 ({}/{})",
                            wait,
                            attempt,
                            max_attempts,
                        )
                        self._sleep(wait)
                    raise last_error
                if status == 403:
                    plain_403_limit = int(
                        self.config.get("normal_403_retries_before_browser", 0)
                    )
                    if plain_403_retries < plain_403_limit:
                        plain_403_retries += 1
                        raise RetryableHttpStatusError(captured)
                    if allow_browser_fallback and self._try_browser_fallback(url):
                        last_error = RetryableHttpStatusError(captured)
                        if attempt >= max_attempts:
                            # A cookie bootstrap is useful only if one actual
                            # cookie-bearing request remains in the budget.
                            max_attempts += 1
                        continue
                    raise HttpStatusError(captured)
                if status in {500, 502, 503, 504}:
                    raise RetryableHttpStatusError(captured)
                if status >= 400:
                    raise HttpStatusError(captured)
                self._consecutive_failures = 0
                self._cooldown_rounds = 0
                return captured
            except RetryableHttpStatusError as exc:
                last_error = exc
                if attempt < max_attempts and exc.response.status != 429:
                    wait = float(self.config.get("backoff_base_seconds", 2.0)) ** (attempt - 1)
                    wait += random.uniform(0.0, 1.0)
                    logger.warning(
                        "요청 실패 {} {} ({}/{}): {} — {:.1f}초 후 재시도",
                        normalized_method,
                        url,
                        attempt,
                        max_attempts,
                        str(exc)[:160],
                        wait,
                    )
                    self._sleep(wait)
            except HttpStatusError:
                # Repeating a permanent 4xx only adds load.  The caller archives
                # the attached response in its failure quarantine.
                raise
            except (HttpClientError, httpx.HTTPError, OSError) as exc:
                last_error = exc
                if attempt < max_attempts:
                    wait = float(self.config.get("backoff_base_seconds", 2.0)) ** (attempt - 1)
                    wait += random.uniform(0.0, 1.0)
                    logger.warning(
                        "요청 실패 {} {} ({}/{}): {} — {:.1f}초 후 재시도",
                        normalized_method,
                        url,
                        attempt,
                        max_attempts,
                        str(exc)[:160],
                        wait,
                    )
                    self._sleep(wait)
        self._consecutive_failures += 1
        cooldown = self.config.get("cooldown", {})
        if self._consecutive_failures >= int(cooldown.get("consecutive_failures", 10)):
            self._cooldown_rounds += 1
            if self._cooldown_rounds <= int(cooldown.get("max_rounds", 3)):
                wait = float(cooldown.get("seconds", 180))
                logger.warning("연속 실패로 {:.0f}초 냉각", wait)
                self._sleep(wait)
                self._consecutive_failures = 0
        if isinstance(last_error, HttpClientError):
            raise last_error
        raise HttpClientError(
            f"{normalized_method} {url} failed after {max_attempts} attempts: {last_error}"
        )


def acquire_browser_session(
    warm_url: str,
    config: Mapping[str, Any],
) -> BrowserSession | None:
    """Open installed Edge/Chrome visibly and return its cookies plus user agent."""

    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise HttpClientError(
            "Playwright is not installed; install requirements-crawl.txt"
        ) from exc

    timeout_seconds = int(config.get("navigation_timeout_seconds", 60))
    markers = [str(value).casefold() for value in config.get("challenge_title_markers", [])]
    with sync_playwright() as playwright:
        browser = None
        for channel in config.get("channels", ["msedge", "chrome"]):
            try:
                browser = playwright.chromium.launch(
                    channel=str(channel),
                    headless=bool(config.get("headless", False)),
                    args=["--disable-blink-features=AutomationControlled"],
                )
                break
            except Exception as exc:
                logger.warning("{} 브라우저 실행 실패: {}", channel, str(exc)[:120])
        if browser is None:
            return None
        try:
            context = browser.new_context(
                locale=str(config.get("locale", "ko-KR")),
                timezone_id=str(config.get("timezone", "Asia/Seoul")),
                viewport=dict(config.get("viewport", {"width": 1400, "height": 900})),
            )
            page = context.new_page()
            navigation = page.goto(
                warm_url,
                wait_until="domcontentloaded",
                timeout=timeout_seconds * 1000,
            )
            if navigation is None or not 200 <= navigation.status < 400:
                logger.warning(
                    "브라우저 warm-up 비정상 응답: {}",
                    navigation.status if navigation is not None else "no-response",
                )
                return None
            challenge_cleared = False
            for _ in range(timeout_seconds):
                title = (page.title() or "").casefold()
                if title and not any(marker in title for marker in markers):
                    challenge_cleared = True
                    break
                page.wait_for_timeout(1000)
            if not challenge_cleared:
                return None
            if not _browser_final_url_matches(warm_url, page.url):
                logger.warning("browser warm-up redirected outside the approved endpoint")
                return None
            cookies = context.cookies()
            user_agent = str(page.evaluate("navigator.userAgent"))
            return BrowserSession(cookies=cookies, user_agent=user_agent)
        finally:
            browser.close()
