"""Deployment-wide admission, including independent worker processes."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from mira.config import LLMConfig, MiraConfig
from mira.core.engine import ReviewEngine
from mira.index.indexer import _summarize_batch
from mira.llm import concurrency, create_llm
from mira.llm.concurrency import request_slot


@pytest.fixture(autouse=True)
def local_backend(monkeypatch, tmp_path):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))


@pytest.fixture
def postgres(monkeypatch):
    url = os.environ.get("MIRA_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("MIRA_TEST_POSTGRES_URL must name a disposable test database")
    monkeypatch.setenv("DATABASE_URL", url)


@pytest.fixture(params=["local", "postgres"])
def backend(request):
    if request.param == "postgres":
        request.getfixturevalue("postgres")


# Report the actual admission decision instead of relying on a sleep or
# assuming a subprocess has started by a particular deadline.
_WORKER = """
import asyncio
import sys
from mira.llm import concurrency

async def wait():
    concurrency._wait_for_slot = poll
    print("waiting", flush=True)
    await asyncio.to_thread(sys.stdin.readline)

poll = concurrency._wait_for_slot

async def main():
    concurrency._wait_for_slot = wait
    async with concurrency.request_slot(1):
        print("acquired", flush=True)
        await asyncio.to_thread(sys.stdin.readline)

asyncio.run(main())
"""


@asynccontextmanager
async def _paused_worker():
    worker = await asyncio.create_subprocess_exec(
        sys.executable, "-c", _WORKER, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
    )
    try:
        assert await worker.stdout.readline() == b"waiting\n"
        yield worker
    finally:
        if worker.returncode is None:
            with suppress(ProcessLookupError):
                worker.kill()
            await worker.wait()


async def test_workers_share_capacity_and_recover_after_crash(backend):
    async with asyncio.timeout(10), AsyncExitStack() as stack:
        async with request_slot(1):
            worker = await stack.enter_async_context(_paused_worker())
        worker.stdin.write(b"retry\n")
        assert await worker.stdout.readline() == b"acquired\n"
        worker.kill()
        await worker.wait()
        async with request_slot(1):
            pass


async def test_postgres_cancel_during_lock_query_closes_session(monkeypatch):
    psycopg = pytest.importorskip("psycopg")
    monkeypatch.setenv("DATABASE_URL", "postgresql://unused.invalid/test")
    querying = asyncio.Event()
    session = AsyncMock()
    session.__aenter__.return_value = session
    monkeypatch.setattr(psycopg.AsyncConnection, "connect", AsyncMock(return_value=session))

    async def execute(sql, params):
        assert "pg_try_advisory_lock" in sql
        querying.set()
        await asyncio.Event().wait()

    async def acquire():
        async with request_slot(1):
            pytest.fail("A cancelled query must not admit a request")

    session.execute.side_effect = execute
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        task = group.create_task(acquire())
        await querying.wait()
        task.cancel()
    session.__aexit__.assert_awaited_once()


async def test_postgres_paused_waiter_does_not_block_another_worker(postgres, monkeypatch, waiting):
    monkeypatch.setenv("PGOPTIONS", "-c statement_timeout=500")

    async def acquire():
        async with request_slot(1):
            pass

    async with asyncio.timeout(10), AsyncExitStack() as stack:
        async with asyncio.TaskGroup() as group, request_slot(1):
            worker = await stack.enter_async_context(_paused_worker())
            # The child has polled a full budget and won't retry until signalled.
            group.create_task(acquire())
            await waiting.wait()
            # The contender must now finish while the child is still paused.
        worker.stdin.write(b"retry\n")
        assert await worker.stdout.readline() == b"acquired\n"


@pytest.fixture
def waiting(monkeypatch):
    event = asyncio.Event()
    poll = concurrency._wait_for_slot

    async def signal_wait():
        event.set()
        await poll()

    monkeypatch.setattr(concurrency, "_wait_for_slot", signal_wait)
    return event


async def test_cancelled_waiter_yields_to_next_request(backend, waiting):
    async def acquire():
        async with request_slot(2):
            pass

    async with asyncio.timeout(10):
        async with request_slot(2), request_slot(2):
            first = asyncio.create_task(acquire())
            await waiting.wait()
            second = asyncio.create_task(acquire())
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        await second
        async with request_slot(2), request_slot(2):
            pass


def _provider(model="review", limit=1, **kwargs):
    return create_llm(
        LLMConfig(model=model, api_key_env="", max_concurrent_requests=limit, **kwargs)
    )


async def test_reviews_walkthroughs_security_and_index_share_budget(
    monkeypatch, sample_diff_text, waiting, backend
):
    release = asyncio.Event()
    calls = []
    active = peak = 0

    async def post(client, url, *, headers, json):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        try:
            if "tools" in json:
                name = json["tools"][0]["function"]["name"]
                calls.append((json["model"], name))
                function = {"name": name, "arguments": '{"summary":"OK","comments":[]}'}
                message = {"tool_calls": [{"function": function}]}
            else:
                calls.append((json["model"], "index"))
                message = {"content": '[{"path":"file.py"}]'}
            await release.wait()
            return httpx.Response(200, json={"choices": [{"message": message}]})
        finally:
            active -= 1

    monkeypatch.setattr(httpx.AsyncClient, "post", post)

    def review(name):
        config = MiraConfig()
        config.llm.max_concurrent_requests = 2
        config.review.max_concurrent_chunks = 1
        engine = ReviewEngine(config, _provider(name, 2), security_llm=_provider("security", 2))
        return engine.review_diff(sample_diff_text)

    async with asyncio.timeout(10):
        jobs = asyncio.gather(
            review("first"),
            review("second"),
            _summarize_batch([("file.py", "x = 1")], _provider("index", 2), asyncio.Semaphore(8)),
        )
        await waiting.wait()
        assert active == 2
        release.set()
        first, second, indexed = await jobs

    assert peak == 2
    assert indexed and first.walkthrough and second.walkthrough
    for name in ("first", "second"):
        assert (name, "submit_walkthrough") in calls
        assert (name, "submit_review") in calls
    assert calls.count(("security", "submit_review")) == 2
    assert ("index", "index") in calls


@pytest.mark.parametrize("style", ["chat", "responses"])
@pytest.mark.parametrize("cancel", [True, False])
async def test_slot_held_through_response_body(monkeypatch, waiting, style, cancel):
    reading = asyncio.Event()
    finish = asyncio.Event()
    closed = asyncio.Event()

    async def body():
        try:
            yield b"{"
            reading.set()
            await finish.wait()
            yield b'"choices":[{"message":{"content":"ok"}}],"output_text":"ok"}'
        finally:
            closed.set()

    async def send(transport, request):
        return httpx.Response(200, content=body())

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    async with asyncio.timeout(5):
        task = asyncio.create_task(_provider(api_style=style).complete([]))
        await reading.wait()
        waiter = asyncio.create_task(_provider(api_style=style).complete([]))
        await waiting.wait()
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            finish.set()
            assert await task == "ok"
        assert closed.is_set()
        finish.set()
        assert await waiter == "ok"


async def test_backoff_allows_another_call_then_retry_reacquires(monkeypatch):
    calls = []

    async def post(client, url, *, headers, json):
        calls.append(json["model"])
        if len(calls) == 1:
            return httpx.Response(429)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    provider = _provider(max_retries=2)

    async def backoff(delay):
        assert await _provider("index").complete([]) == "ok"

    provider._call_llm.retry.sleep = backoff
    async with asyncio.timeout(5):
        assert await provider.complete([]) == "ok"
    assert calls == ["review", "index", "review"]


@pytest.mark.parametrize("error", [httpx.ReadTimeout("timeout"), RuntimeError("failure")])
async def test_failure_releases_capacity_for_fallback(monkeypatch, error):
    post = AsyncMock(
        side_effect=[error, httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})]
    )
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    async with asyncio.timeout(5):
        assert await _provider(max_retries=1, fallback_model="backup").complete([]) == "ok"
    assert [call.kwargs["json"]["model"] for call in post.await_args_list] == ["review", "backup"]


async def test_disabled_needs_no_coordinator(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://unused.invalid")
    async with request_slot(None), request_slot(None):
        pass


async def test_bedrock_cancellation_drains_thread_before_release(monkeypatch, waiting):
    boto3 = pytest.importorskip("boto3")
    session = MagicMock()
    monkeypatch.setattr(boto3, "Session", lambda **kwargs: session)
    started = asyncio.Event()
    finish = threading.Event()
    loop = asyncio.get_running_loop()

    def converse(**kwargs):
        loop.call_soon_threadsafe(started.set)
        finish.wait(timeout=10)
        return {}

    session.client.return_value.converse.side_effect = converse
    provider = _provider(provider="bedrock")
    assert session.client.call_args.kwargs["config"].retries == {"total_max_attempts": 1}

    async def contender():
        async with request_slot(1):
            assert finish.is_set()

    async with asyncio.timeout(5):
        task = asyncio.create_task(provider.complete([], json_mode=False))
        try:
            await started.wait()
            task.cancel()
            other = asyncio.create_task(contender())
            await waiting.wait()
        finally:
            finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await other


async def test_codex_cancellation_releases_after_cleanup(monkeypatch, waiting):
    provider = _provider(provider="codex-cli")
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def run(prompt):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    async def contender():
        async with request_slot(1):
            assert cleaned.is_set()

    monkeypatch.setattr(provider, "_run_once", run)
    async with asyncio.timeout(5):
        task = asyncio.create_task(provider.complete([]))
        await started.wait()
        other = asyncio.create_task(contender())
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await other
