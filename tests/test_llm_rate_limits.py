"""429 handling and the per-account concurrency cap for HTTP providers."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from mira.config import LLMConfig
from mira.exceptions import QuotaExhaustedError, RateLimitedError
from mira.llm.base import MAX_RETRY_AFTER_SECONDS, _retriable, _RetryWait
from mira.llm.provider import LLMProvider

_OK = {"choices": [{"message": {"content": "ok"}}], "usage": {}}
_RATE = '{"error":{"code":"1302","message":"Rate limit reached for requests"}}'
_QUOTA = '{"error":{"code":"1310","message":"Weekly/Monthly Limit Exhausted."}}'


def _resp(status: int, text: str = "", headers: dict | None = None) -> httpx.Response:
    return httpx.Response(status, text=text, headers=headers or {})


def _patch_transport(monkeypatch, respond) -> None:
    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client_class(transport=httpx.MockTransport(respond), **kw),
    )


def _config(**kw) -> LLMConfig:
    base = {"model": "m", "api_key_env": "", "retry_min_wait": 0, "retry_max_wait": 0}
    return LLMConfig(**{**base, **kw})


class TestClassify429:
    def test_rate_limit_is_retriable_with_retry_after(self):
        with pytest.raises(RateLimitedError) as info:
            LLMProvider._handle_error(_resp(429, _RATE, {"Retry-After": "7"}))
        assert info.value.details["retry_after"] == 7.0
        assert info.value.details["status"] == 429
        assert _retriable(info.value)

    def test_quota_exhausted_is_not_retried(self):
        with pytest.raises(QuotaExhaustedError) as info:
            LLMProvider._handle_error(_resp(429, _QUOTA))
        assert info.value.details["status"] == 429
        assert not _retriable(info.value)

    def test_openai_insufficient_quota(self):
        with pytest.raises(QuotaExhaustedError):
            LLMProvider._handle_error(_resp(429, '{"error":{"code":"insufficient_quota"}}'))

    def test_rate_limit_exhausted_is_a_retriable_rate_limit(self):
        # some providers word a transient burst 429 this way
        body = '{"error":{"message":"Rate limit exhausted, retry shortly"}}'
        with pytest.raises(RateLimitedError) as info:
            LLMProvider._handle_error(_resp(429, body))
        assert _retriable(info.value)

    def test_limit_reasons_follow_the_same_split(self):
        from mira.core.engine import (
            QUOTA_EXHAUSTED_REASON,
            RATE_LIMITED_REASON,
            _llm_limit_reason,
        )

        assert _llm_limit_reason(["429: Rate limit exhausted"]) == RATE_LIMITED_REASON
        assert _llm_limit_reason(["429: Weekly/Monthly Limit Exhausted."]) == QUOTA_EXHAUSTED_REASON
        assert _llm_limit_reason(["failed on: # avoid the rate limit here"]) is None


class TestRetryWait:
    class _State:
        def __init__(self, exc: BaseException, attempt: int = 1) -> None:
            self.attempt_number = attempt
            self.outcome = type("O", (), {"exception": lambda _self: exc})()

    def test_honours_retry_after(self):
        exc = RateLimitedError("rate_limited", status=429, body="", retry_after=9.0)
        assert _RetryWait(1, 30)(self._State(exc)) == 9.0

    def test_caps_retry_after(self):
        exc = RateLimitedError("rate_limited", status=429, body="", retry_after=9999.0)
        assert _RetryWait(1, 30)(self._State(exc)) == MAX_RETRY_AFTER_SECONDS

    def test_jittered_backoff_within_bounds(self):
        exc = RateLimitedError("rate_limited", status=429, body="", retry_after=None)
        waits = {_RetryWait(1, 30)(self._State(exc, attempt=3)) for _ in range(20)}
        assert all(1 <= w <= 30 for w in waits)
        assert len(waits) > 1


class TestProviderRetries:
    @pytest.mark.asyncio
    async def test_rate_limit_then_success(self, monkeypatch):
        calls = []

        def respond(request):
            calls.append(1)
            return _resp(429, _RATE) if len(calls) == 1 else httpx.Response(200, json=_OK)

        _patch_transport(monkeypatch, respond)
        out = await LLMProvider(_config(max_retries=3)).complete(
            [{"role": "user", "content": "hi"}], json_mode=False
        )
        assert out == "ok"
        assert len(calls) == 2

    @pytest.mark.asyncio
    async def test_quota_exhausted_tries_once(self, monkeypatch):
        calls = []

        def respond(request):
            calls.append(1)
            return _resp(429, _QUOTA)

        _patch_transport(monkeypatch, respond)
        with pytest.raises(Exception) as info:
            await LLMProvider(_config(max_retries=3)).complete(
                [{"role": "user", "content": "hi"}], json_mode=False
            )
        assert len(calls) == 1
        assert "quota" in str(info.value).lower()


class TestConcurrencyCap:
    @pytest.mark.asyncio
    async def test_caps_in_flight_requests_per_account(self, monkeypatch):
        in_flight = 0
        peak = 0

        async def respond(request):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.02)
            in_flight -= 1
            return httpx.Response(200, json=_OK)

        _patch_transport(monkeypatch, respond)
        cfg = _config(max_concurrency=2, base_url="https://cap.example/v1")
        providers = [LLMProvider(cfg) for _ in range(6)]  # rebuilt per request in prod
        await asyncio.gather(
            *[p.complete([{"role": "user", "content": "hi"}], json_mode=False) for p in providers]
        )
        assert peak == 2

    @pytest.mark.asyncio
    async def test_each_base_url_has_its_own_cap(self, monkeypatch):
        in_flight: dict[str, int] = {}
        peak: dict[str, int] = {}

        async def respond(request):
            host = request.url.host
            in_flight[host] = in_flight.get(host, 0) + 1
            peak[host] = max(peak.get(host, 0), in_flight[host])
            await asyncio.sleep(0.02)
            in_flight[host] -= 1
            return httpx.Response(200, json=_OK)

        _patch_transport(monkeypatch, respond)
        a = _config(max_concurrency=2, base_url="https://cap-a.example/v1")
        b = _config(max_concurrency=2, base_url="https://cap-b.example/v1")
        providers = [LLMProvider(a) for _ in range(4)] + [LLMProvider(b) for _ in range(4)]
        await asyncio.gather(
            *[p.complete([{"role": "user", "content": "hi"}], json_mode=False) for p in providers]
        )
        assert peak == {"cap-a.example": 2, "cap-b.example": 2}

    @pytest.mark.asyncio
    async def test_no_cap_when_unset(self, monkeypatch):
        in_flight = 0
        peak = 0

        async def respond(request):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.02)
            in_flight -= 1
            return httpx.Response(200, json=_OK)

        _patch_transport(monkeypatch, respond)
        cfg = _config(max_concurrency=None, base_url="https://nocap.example/v1")
        providers = [LLMProvider(cfg) for _ in range(5)]
        await asyncio.gather(
            *[p.complete([{"role": "user", "content": "hi"}], json_mode=False) for p in providers]
        )
        assert peak == 5


def test_repo_overlay_cannot_change_the_cap():
    from mira.config import _strip_deployment_only_llm_settings

    overlay = {"llm": {"model": "m2", "max_concurrency": None}}
    assert _strip_deployment_only_llm_settings(overlay)["llm"] == {"model": "m2"}


def test_json_bodies_are_valid():
    json.loads(_RATE)
    json.loads(_QUOTA)
