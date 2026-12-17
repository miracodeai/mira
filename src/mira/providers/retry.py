"""Bounded HTTP retry policy shared by code-hosting providers.

This module intentionally owns no client, pool, or cooldown. Providers keep
their existing ``httpx.AsyncClient`` scopes and call :func:`request_with_retry`
for individual reads; the decorator here only decides whether a single GET or
HEAD response may be sent again.

Exhaustion and budget exhaustion return the final response instead of raising,
so provider-specific status handling, error translation, and best-effort
fallbacks stay exactly where they were.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, ParamSpec, TypeVar, cast

import httpx
from tenacity import (
    RetryCallState,
    retry,
    retry_any,
    retry_if_exception_type,
    retry_if_result,
)
from tenacity.retry import retry_base
from tenacity.stop import stop_base
from tenacity.wait import wait_base, wait_random_exponential

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
RETRY_BUDGET_SECONDS = 30.0
_FALLBACK_MAX_SECONDS = 4.0
_SAFE_METHODS = frozenset({"GET", "HEAD"})
_RETRYABLE_TRANSPORT = (httpx.TransportError, ConnectionError, TimeoutError)

# HTTP delta-seconds or an HTTP-date. The numeric pattern rejects Python-only
# forms ("1_000"), and the date patterns reject trailing junk, which the email
# parser would otherwise ignore. The patterns match shape only; decoding is
# locale-independent via email.utils.parsedate_to_datetime.
_NUMERIC_DELAY = re.compile(r"^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_HTTP_DATE_PATTERNS = (
    re.compile(r"^[A-Za-z]{3}, \d{2} [A-Za-z]{3} \d{4} \d{2}:\d{2}:\d{2} GMT$"),
    re.compile(r"^[A-Za-z]{3}, \d{2} [A-Za-z]{3} \d{4} \d{2}:\d{2}:\d{2} [+-]\d{4}$"),
    re.compile(r"^[A-Za-z]+, \d{2}-[A-Za-z]{3}-\d{2} \d{2}:\d{2}:\d{2} GMT$"),
    re.compile(r"^[A-Za-z]+, \d{2}-[A-Za-z]{3}-\d{2} \d{2}:\d{2}:\d{2} [+-]\d{4}$"),
    re.compile(r"^[A-Za-z]{3} [A-Za-z]{3} [ \d]\d \d{2}:\d{2}:\d{2} \d{4}$"),
)

P = ParamSpec("P")
R = TypeVar("R")


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _parse_http_date(text: str) -> datetime | None:
    if not any(pattern.match(text) for pattern in _HTTP_DATE_PATTERNS):
        return None
    try:
        target = parsedate_to_datetime(text)
    except (TypeError, ValueError, OverflowError):
        return None
    if target is None:
        return None
    if target.tzinfo is None:
        target = target.replace(tzinfo=UTC)
    return target


def parse_retry_after(value: str | None, *, now: datetime) -> float | None:
    """Parse an HTTP ``Retry-After`` header into a nonnegative delay.

    Accepts either a non-negative number of seconds or a standard HTTP-date.
    Returns ``None`` when the value is absent, malformed, or negative, so the
    caller can fall back to its normal backoff. A numeric value that overflows
    float is returned as ``inf``: it is a valid, unbounded server instruction,
    and the budget stop treats it as "do not retry".
    """
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None

    if _NUMERIC_DELAY.match(text):
        seconds = float(text)
        if math.isnan(seconds):
            return None
        if math.isinf(seconds):
            return float("inf")
        return seconds

    target = _parse_http_date(text)
    if target is None:
        return None
    try:
        remaining = (target - now).total_seconds()
    except (TypeError, OverflowError):
        return None
    return max(0.0, remaining)


def _last_result(retry_state: RetryCallState) -> Any | None:
    outcome = retry_state.outcome
    if outcome is None or outcome.failed:
        return None
    return outcome.result()


def _header(result: object, name: str) -> str | None:
    headers = getattr(result, "headers", None)
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if getter is not None:
        value = getter(name)
        if value is not None:
            return value
    # Plain mapping fallbacks (some transports/tests are not HTTPX headers).
    keys = getattr(headers, "keys", None)
    if keys is None:
        return None
    wanted = name.lower()
    for key in keys():
        if str(key).lower() == wanted:
            return headers[key]
    return None


def _is_rate_limited_read(result: object) -> bool:
    """True only for a rate-limited read; writes are never replayed."""
    if getattr(result, "status_code", None) != 429:
        return False
    try:
        request = result.request  # type: ignore[attr-defined]
    except (AttributeError, RuntimeError):
        # HTTPX raises RuntimeError when no request is attached.
        return False
    return str(getattr(request, "method", "")).upper() in _SAFE_METHODS


def _final_response(retry_state: RetryCallState) -> httpx.Response:
    """Return the last response instead of leaking a Tenacity ``RetryError``."""
    outcome = retry_state.outcome
    if outcome is None:
        raise RuntimeError("retry finished without an outcome")
    if outcome.failed:
        exception = outcome.exception()
        if exception is not None:
            raise exception
        raise RuntimeError("retry finished with an unknown failure")
    response = outcome.result()
    if response is None:
        raise RuntimeError("retry finished without a response")
    return cast(httpx.Response, response)


class RetryAfterWait(wait_base):
    """Tenacity wait strategy that prefers an HTTP ``Retry-After`` value.

    ``fallback`` supplies the delay when the header is missing or unusable;
    it defaults to a short randomized exponential backoff.
    """

    def __init__(
        self,
        *,
        fallback: wait_base | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._fallback = (
            fallback
            if fallback is not None
            else wait_random_exponential(multiplier=1, max=_FALLBACK_MAX_SECONDS)
        )
        self._now = now or _utcnow
        super().__init__()

    def compute(self, retry_state: RetryCallState) -> float:
        result = _last_result(retry_state)
        header = _header(result, "retry-after")
        if header is not None:
            delay = parse_retry_after(header, now=self._now())
            if delay is not None:
                return delay
        return float(self._fallback(retry_state))

    def __call__(self, retry_state: RetryCallState) -> float:
        # Tenacity calls `stop` before `wait` on 8.2 and after it on 9.x. Cache
        # the single computed delay on the per-invocation state so both use the
        # same value (important when the fallback is randomized).
        cached = getattr(retry_state, "proposed_sleep", None)
        if isinstance(cached, tuple) and cached[0] == retry_state.attempt_number:
            return float(cached[1])
        delay = self.compute(retry_state)
        with contextlib.suppress(AttributeError):
            setattr(retry_state, "proposed_sleep", (retry_state.attempt_number, delay))  # noqa: B010
        return delay


class _RetryBudgetStop(stop_base):
    """Stop after ``max_attempts`` or once the elapsed scheduling budget is spent.

    The proposed delay comes from ``RetryAfterWait``, which caches one value per
    attempt on ``retry_state`` so ``stop`` and ``wait`` never disagree (the
    fallback is randomized). Using monotonic elapsed time rather than only
    accumulated sleeps keeps a slow request from overrunning the budget.
    """

    def __init__(
        self,
        *,
        max_attempts: int,
        budget_seconds: float,
        wait: RetryAfterWait,
        elapsed: Callable[[RetryCallState], float] | None = None,
    ) -> None:
        self._max_attempts = max_attempts
        self._budget_seconds = budget_seconds
        self._wait = wait
        self._elapsed = elapsed
        super().__init__()

    def _elapsed_seconds(self, retry_state: RetryCallState) -> float:
        if self._elapsed is not None:
            return float(self._elapsed(retry_state))
        value = retry_state.seconds_since_start
        return 0.0 if value is None else float(value)

    def __call__(self, retry_state: RetryCallState) -> bool:
        if retry_state.attempt_number >= self._max_attempts:
            return True
        # `wait` caches the delay on `retry_state`; this reads that same value.
        proposed = self._wait(retry_state)
        return self._elapsed_seconds(retry_state) + proposed > self._budget_seconds


def retry_rate_limited(
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    now: Callable[[], datetime] | None = None,
    fallback: wait_base | None = None,
    elapsed: Callable[[RetryCallState], float] | None = None,
    transport_errors: bool = False,
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Build an async decorator retrying bounded rate-limited reads.

    With ``transport_errors=True`` transient transport failures are retried
    under the same attempt cap and scheduling budget, so nested transport and
    rate-limit retries cannot multiply.

    ``elapsed`` overrides how much wall time has passed since the invocation
    began; production uses Tenacity's monotonic ``seconds_since_start``. It
    exists so tests can simulate slow requests without real waiting.
    """

    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        wait = RetryAfterWait(fallback=fallback, now=now)
        retry_predicate: retry_base
        if transport_errors:
            retry_predicate = retry_any(
                retry_if_result(_is_rate_limited_read),
                retry_if_exception_type(_RETRYABLE_TRANSPORT),
            )
        else:
            retry_predicate = retry_if_result(_is_rate_limited_read)
        wrapped = retry(
            sleep=sleep,
            stop=_RetryBudgetStop(
                max_attempts=MAX_ATTEMPTS,
                budget_seconds=RETRY_BUDGET_SECONDS,
                wait=wait,
                elapsed=elapsed,
            ),
            wait=wait,
            retry=retry_predicate,
            retry_error_callback=_final_response,
        )(fn)
        return cast(Callable[P, Awaitable[R]], wrapped)

    return decorator


@retry_rate_limited()
async def _request_read_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    **kwargs: Any,
) -> httpx.Response:
    return await client.request(method, url, **kwargs)


@retry_rate_limited(transport_errors=True)
async def _request_read_with_transport_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    **kwargs: Any,
) -> httpx.Response:
    return await client.request(method, url, **kwargs)


async def request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    transport_errors: bool = False,
    **kwargs: Any,
) -> httpx.Response:
    """Send one HTTPX request with a bounded, per-request retry policy.

    Non-read methods bypass the retry decorator entirely: a redirect that
    changes the method (POST -> GET) would otherwise make the response look
    like a rate-limited read and replay the original write. With
    ``transport_errors=True`` transient transport failures share the same
    attempt cap and budget as rate limiting, so callers must not wrap the call
    in another retry decorator.

    This helper deliberately performs no authentication, status validation,
    body parsing, or exception translation; callers keep their own contracts.
    """
    if method.upper() not in _SAFE_METHODS:
        return await client.request(method, url, **kwargs)
    if transport_errors:
        return await _request_read_with_transport_retry(client, method, url, **kwargs)
    return await _request_read_with_retry(client, method, url, **kwargs)
