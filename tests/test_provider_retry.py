"""Tests for the shared provider HTTP retry policy (mira.providers.retry)."""

from __future__ import annotations

import asyncio
import contextlib
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest
from tenacity import wait_fixed

from mira.providers.retry import parse_retry_after, request_with_retry, retry_rate_limited

FIXED_NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


class _Harness:
    """Drive one decorated request against scripted responses.

    ``scripts`` are consumed in order; the last script repeats once the queue
    is exhausted so an unexpected extra send still surfaces as a wrong status
    instead of an IndexError.
    """

    def __init__(
        self,
        *,
        now: object | None = None,
        fallback: object | None = None,
        sleep: object | None = None,
        elapsed: object | None = None,
        transport_errors: bool = False,
    ) -> None:
        self.scripts: list[tuple[int, dict[str, str]]] = []
        self.sends: list[httpx.Request] = []
        self.delays: list[float] = []
        self._now = now
        self._fallback = fallback
        self._sleep = sleep if sleep is not None else self._record_sleep
        self._elapsed = elapsed
        self._transport_errors = transport_errors
        self.raise_in_send: Exception | None = None

    async def _record_sleep(self, seconds: float) -> None:
        self.delays.append(seconds)

    async def _handler(self, request: httpx.Request) -> httpx.Response:
        self.sends.append(request)
        if self.raise_in_send is not None:
            raise self.raise_in_send
        index = min(len(self.sends) - 1, len(self.scripts) - 1)
        status, headers = self.scripts[index]
        return httpx.Response(status, headers=headers, request=request)

    async def run(self, method: str = "GET", url: str = "https://example.test/") -> httpx.Response:
        transport = httpx.MockTransport(self._handler)
        client = httpx.AsyncClient(transport=transport)

        @retry_rate_limited(
            sleep=self._sleep,
            now=self._now,
            fallback=self._fallback,
            elapsed=self._elapsed,
            transport_errors=self._transport_errors,
        )
        async def _do() -> httpx.Response:
            return await client.request(method, url)

        try:
            return await _do()
        finally:
            await client.aclose()


def _rate_limited(header: str | None = None) -> tuple[int, dict[str, str]]:
    headers = {} if header is None else {"Retry-After": header}
    return 429, headers


async def test_get_429_then_200() -> None:
    h = _Harness()
    h.scripts = [_rate_limited("2"), (200, {})]

    result = await h.run()

    assert result.status_code == 200
    assert len(h.sends) == 2
    assert h.delays == [2]


async def test_head_retries() -> None:
    h = _Harness()
    h.scripts = [_rate_limited("1"), (200, {})]

    result = await h.run(method="HEAD")

    assert result.status_code == 200
    assert [r.method for r in h.sends] == ["HEAD", "HEAD"]
    assert h.delays == [1]


@pytest.mark.parametrize("usegmt", [True, False], ids=["gmt", "numeric-offset"])
async def test_retry_after_http_date(usegmt: bool) -> None:
    h = _Harness(now=lambda: FIXED_NOW)
    target = format_datetime(FIXED_NOW + timedelta(seconds=5), usegmt=usegmt)
    h.scripts = [_rate_limited(target), (200, {})]

    await h.run()

    assert h.delays == [5]


def test_http_date_parsing_does_not_use_strptime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Locale independence: parsing must not go through locale-aware strptime."""
    import mira.providers.retry as retry_mod

    class _DatetimeWithoutStrptime:
        @staticmethod
        def strptime(*args: object, **kwargs: object) -> None:
            raise AssertionError("strptime must not be used for HTTP dates")

    monkeypatch.setattr(retry_mod, "datetime", _DatetimeWithoutStrptime)
    assert parse_retry_after("Thu, 01 Jan 2026 12:00:05 GMT", now=FIXED_NOW) == 5


@pytest.mark.parametrize(
    ("label", "value"),
    [
        ("imf-fixdate", "Thu, 01 Jan 2026 12:00:05 GMT"),
        ("numeric-offset", "Thu, 01 Jan 2026 12:00:05 +0000"),
        ("rfc-850", "Thursday, 01-Jan-26 12:00:05 GMT"),
        ("asctime", "Thu Jan  1 12:00:05 2026"),
    ],
)
def test_supported_http_date_formats_are_honored(label: str, value: str) -> None:
    assert parse_retry_after(value, now=FIXED_NOW) == 5, label


def test_http_date_parsing_is_locale_independent() -> None:
    import locale

    previous = locale.setlocale(locale.LC_TIME)
    try:
        locale.setlocale(locale.LC_TIME, "fr_FR.UTF-8")
    except locale.Error:
        pytest.skip("fr_FR.UTF-8 locale is not available")
    try:
        assert parse_retry_after("Thu, 01 Jan 2026 12:00:05 GMT", now=FIXED_NOW) == 5
    finally:
        locale.setlocale(locale.LC_TIME, previous)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (format_datetime(FIXED_NOW - timedelta(seconds=5)), 0),
        ("0", 0),
    ],
)
async def test_past_date_and_zero(header: str, expected: float) -> None:
    h = _Harness(now=lambda: FIXED_NOW)
    h.scripts = [_rate_limited(header), (200, {})]

    await h.run()

    assert h.delays == [expected]


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "   ",
        "garbage",
        "-1",
        "nan",
        "inf",
        "Sun, 01 Jan 10000 00:00:00 GMT",
        "1_000",
        "Fri, 02 Jan 2026 12:00:00 GMT trailing",
    ],
    ids=[
        "missing",
        "empty",
        "spaces",
        "garbage",
        "negative",
        "nan",
        "inf",
        "bad-date",
        "numeric-separator",
        "trailing-token",
    ],
)
async def test_invalid_retry_after_uses_fallback(header: str | None) -> None:
    h = _Harness(fallback=wait_fixed(1))
    h.scripts = [_rate_limited(header), (200, {})]

    await h.run()

    assert h.delays == [1]


async def test_exhaustion_returns_last_response() -> None:
    h = _Harness()
    h.scripts = [
        (429, {"Retry-After": "0", "X-Attempt": "1"}),
        (429, {"Retry-After": "0", "X-Attempt": "2"}),
        (429, {"Retry-After": "0", "X-Attempt": "3"}),
    ]

    result = await h.run()

    assert result.status_code == 429
    assert result.headers["X-Attempt"] == "3"
    assert len(h.sends) == 3
    assert h.delays == [0, 0]


async def test_request_less_response_does_not_crash_retry_predicate() -> None:
    """A 429 without an attached request must fall through, not raise."""

    class _Client:
        def __init__(self) -> None:
            self.calls = 0

        async def request(self, method: str, url: str) -> httpx.Response:
            self.calls += 1
            return httpx.Response(429, headers={"Retry-After": "0"})

    client = _Client()
    result = await request_with_retry(client, "GET", "https://example.test/")  # type: ignore[arg-type]

    assert result.status_code == 429
    assert client.calls == 1


async def test_over_budget_does_not_sleep_or_retry() -> None:
    h = _Harness()
    h.scripts = [_rate_limited("31")]

    result = await h.run()

    assert result.status_code == 429
    assert len(h.sends) == 1
    assert h.delays == []


async def test_elapsed_plus_delay_exceeds_budget() -> None:
    state = {"elapsed": 0.0}
    h = _Harness(elapsed=lambda rs: state["elapsed"])

    async def _sleep(seconds: float) -> None:
        h.delays.append(seconds)
        state["elapsed"] += seconds

    h._sleep = _sleep  # type: ignore[assignment]
    h.scripts = [_rate_limited("29"), _rate_limited("2")]

    result = await h.run()

    assert result.status_code == 429
    assert len(h.sends) == 2
    assert h.delays == [29]


async def test_slow_request_elapsed_stops_before_sleep() -> None:
    state = {"elapsed": 0.0}
    h = _Harness(elapsed=lambda rs: state["elapsed"])

    async def _slow_handler(request: httpx.Request) -> httpx.Response:
        h.sends.append(request)
        state["elapsed"] += 29.0
        return httpx.Response(429, headers={"Retry-After": "2"}, request=request)

    h._handler = _slow_handler  # type: ignore[method-assign]

    result = await h.run()

    assert result.status_code == 429
    assert len(h.sends) == 1
    assert h.delays == []


async def test_numeric_overflow_stops_instead_of_falling_back() -> None:
    h = _Harness()
    h.scripts = [(429, {"Retry-After": "9" * 400})]

    result = await h.run()

    assert result.status_code == 429
    assert len(h.sends) == 1
    assert h.delays == []


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
async def test_write_methods_not_replayed(method: str) -> None:
    h = _Harness()
    h.scripts = [_rate_limited("0")]

    result = await h.run(method=method)

    assert result.status_code == 429
    assert len(h.sends) == 1


@pytest.mark.parametrize("status", [200, 403, 404, 406, 422, 500, 503])
async def test_other_statuses_not_retried(status: int) -> None:
    h = _Harness()
    h.scripts = [(status, {})]

    result = await h.run()

    assert result.status_code == status
    assert len(h.sends) == 1


async def test_transport_error_unchanged() -> None:
    h = _Harness()
    h.raise_in_send = httpx.ConnectError("boom")

    with pytest.raises(httpx.ConnectError):
        await h.run()

    assert len(h.sends) == 1
    assert h.delays == []


async def test_transport_errors_retried_when_enabled() -> None:
    h = _Harness(transport_errors=True)
    h.scripts = [(200, {})]
    h.raise_in_send = httpx.ConnectError("boom")
    calls = {"n": 0}

    async def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        h.sends.append(request)
        if calls["n"] == 1:
            raise httpx.ConnectError("transient")
        return httpx.Response(200, request=request)

    h._handler = _handler  # type: ignore[method-assign]

    result = await h.run()

    assert result.status_code == 200
    assert len(h.sends) == 2
    assert len(h.delays) == 1


async def test_transport_exhaustion_reraises_last_error() -> None:
    h = _Harness(transport_errors=True)
    h.raise_in_send = httpx.ConnectError("always fails")

    with pytest.raises(httpx.ConnectError):
        await h.run()

    assert len(h.sends) == 3


async def test_mixed_rate_limit_and_transport_share_one_budget() -> None:
    h = _Harness(transport_errors=True, fallback=wait_fixed(0))

    async def _handler(request: httpx.Request) -> httpx.Response:
        h.sends.append(request)
        if len(h.sends) == 1:
            raise httpx.ConnectError("transient")
        return httpx.Response(429, headers={"Retry-After": "0"}, request=request)

    h._handler = _handler  # type: ignore[method-assign]

    result = await h.run()

    assert result.status_code == 429
    assert len(h.sends) == 3
    assert h.delays == [0, 0]


async def test_redirected_post_is_not_replayed() -> None:
    methods: list[str] = []

    async def _handler(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if request.method == "POST":
            return httpx.Response(
                303,
                headers={"Location": "https://example.test/redirected"},
                request=request,
            )
        return httpx.Response(429, headers={"Retry-After": "0"}, request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        result = await request_with_retry(
            client, "POST", "https://example.test/", follow_redirects=True
        )
    finally:
        await client.aclose()

    assert result.status_code == 429
    assert methods.count("POST") == 1
    assert methods.count("GET") == 1


async def test_cancellation_propagates() -> None:
    gate = asyncio.Event()

    blocked_send = _Harness()
    blocked_send.scripts = [_rate_limited("0")]
    blocked_send.raise_in_send = asyncio.CancelledError()

    blocked_sleep = _Harness()
    blocked_sleep.scripts = [_rate_limited("5"), (200, {})]

    async def _blocking_sleep(seconds: float) -> None:
        blocked_sleep.delays.append(seconds)
        await gate.wait()

    blocked_sleep._sleep = _blocking_sleep  # type: ignore[assignment]

    with pytest.raises(asyncio.CancelledError):
        await blocked_send.run()

    task = asyncio.create_task(blocked_sleep.run())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert blocked_sleep.delays == [5]


async def test_retry_state_is_per_invocation() -> None:
    """Two concurrent calls through one decorated wrapper stay isolated."""
    gate = asyncio.Event()
    entered_sleep = asyncio.Event()
    sends: list[str] = []
    delays: list[float] = []
    counts: dict[str, int] = {}
    state = {"slow_active": False}

    async def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        sends.append(path)
        counts[path] = counts.get(path, 0) + 1
        if path == "/slow" and counts[path] == 1:
            state["slow_active"] = True
            return httpx.Response(429, headers={"Retry-After": "5"}, request=request)
        return httpx.Response(200, request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))

    async def _sleep(seconds: float) -> None:
        delays.append(seconds)
        entered_sleep.set()
        if state["slow_active"]:
            await gate.wait()

    @retry_rate_limited(sleep=_sleep)
    async def _do(method: str, url: str) -> httpx.Response:
        return await client.request(method, url)

    slow_task: asyncio.Task[httpx.Response] | None = None
    try:
        slow_task = asyncio.create_task(_do("GET", "https://example.test/slow"))
        await asyncio.wait_for(entered_sleep.wait(), timeout=5)

        fast_result = await asyncio.wait_for(_do("GET", "https://example.test/fast"), timeout=5)
        assert fast_result.status_code == 200
        assert slow_task.done() is False

        gate.set()
        slow_result = await asyncio.wait_for(slow_task, timeout=5)
        assert slow_result.status_code == 200
        assert sends == ["/slow", "/fast", "/slow"]
        assert delays == [5]
    finally:
        if slow_task is not None and not slow_task.done():
            slow_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await slow_task
        await client.aclose()


def test_parse_retry_after_rejects_unbounded_values() -> None:
    now = FIXED_NOW
    assert parse_retry_after("-0.5", now=now) is None
    assert parse_retry_after("Infinity", now=now) is None
    # Numeric overflow is a valid (unbounded) server instruction: stop.
    assert parse_retry_after("1e400", now=now) == float("inf")
    assert parse_retry_after("9" * 400, now=now) == float("inf")
