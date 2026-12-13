"""Deployment-wide admission, including independent worker processes."""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import suppress

import pytest

from mira.llm import concurrency
from mira.llm.concurrency import request_slot


@pytest.fixture(autouse=True)
def local_backend(monkeypatch, tmp_path):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))


@pytest.fixture(params=["local", "postgres"])
def backend(request, monkeypatch):
    if request.param == "postgres":
        url = os.environ.get("MIRA_TEST_POSTGRES_URL")
        if not url:
            pytest.skip("MIRA_TEST_POSTGRES_URL must name a disposable test database")
        monkeypatch.setenv("DATABASE_URL", url)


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


async def test_workers_share_capacity_and_recover_after_crash(backend):
    worker = await asyncio.create_subprocess_exec(
        sys.executable, "-c", _WORKER, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
    )
    try:
        async with asyncio.timeout(10):
            async with request_slot(1):
                assert await worker.stdout.readline() == b"waiting\n"
            worker.stdin.write(b"retry\n")
            assert await worker.stdout.readline() == b"acquired\n"
            worker.kill()
            await worker.wait()
            async with request_slot(1):
                pass
    finally:
        if worker.returncode is None:
            with suppress(ProcessLookupError):
                worker.kill()
            await worker.wait()


async def test_cancelled_waiter_yields_to_next_request(backend, monkeypatch):
    waiting = asyncio.Event()
    poll = concurrency._wait_for_slot

    async def signal_wait():
        waiting.set()
        await poll()

    monkeypatch.setattr(concurrency, "_wait_for_slot", signal_wait)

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
