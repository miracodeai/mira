"""Tests for cancellable indexing."""

from __future__ import annotations

import asyncio
import threading

import pytest

from mira.index.indexer import IndexingCancelled
from mira.index.limiter import IndexingRequestLimiter
from mira.index.status import IndexingTracker


class TestIndexingTracker:
    def test_request_cancel_on_active_job(self):
        t = IndexingTracker()
        t.start("acme/web")
        assert t.request_cancel("acme/web") is True
        assert t.is_cancel_requested("acme/web") is True

    def test_request_cancel_no_job(self):
        t = IndexingTracker()
        assert t.request_cancel("acme/web") is False

    def test_request_cancel_completed_job_noop(self):
        t = IndexingTracker()
        t.start("acme/web")
        t.complete("acme/web", 10)
        assert t.request_cancel("acme/web") is False

    def test_cancel_transitions_status(self):
        t = IndexingTracker()
        t.start("acme/web")
        t.request_cancel("acme/web")
        t.cancel("acme/web", 5)
        jobs = t.get_all()
        assert len(jobs) == 1
        assert jobs[0].status == "cancelled"
        assert jobs[0].files_done == 5

    def test_cancelled_job_is_not_active(self):
        t = IndexingTracker()
        t.start("acme/web")
        t.cancel("acme/web", 0)
        assert t.get_active() == []

    def test_is_cancel_requested_default_false(self):
        t = IndexingTracker()
        t.start("acme/web")
        assert t.is_cancel_requested("acme/web") is False


class TestIndexingCancelledException:
    def test_carries_partial_count(self):
        exc = IndexingCancelled(42)
        assert exc.files_indexed == 42
        assert "42" in str(exc)


@pytest.mark.asyncio
async def test_index_repo_raises_on_cancel(tmp_path, monkeypatch):
    """index_repo raises IndexingCancelled when cancel_check returns True."""
    from unittest.mock import AsyncMock

    from mira.config import MiraConfig
    from mira.index import indexer as idx_mod
    from mira.index.indexer import index_repo
    from mira.index.store import IndexStore

    # Stub out the network-dependent helpers.
    # Larger than the trivial-file threshold so each file routes through the
    # LLM batch path (where the cancel check fires). A trivial file would
    # bypass the loop and skip the cancellation point.
    _content_pad = "# pad line\n" * 80
    _files = ["a.py", "b.py", "c.py", "d.py"]

    class _FakeFetcher:
        async def default_branch(self, owner, repo):
            return "main"

        async def repo_tree(self, owner, repo, branch):
            return list(_files)

        async def file_content(self, owner, repo, path, ref, semaphore=None):
            return f"# contents of {path}\n{_content_pad}"

        async def repo_tarball(self, owner, repo, ref, max_file_size=1_048_576, **kwargs):
            return {p: f"# contents of {p}\n{_content_pad}" for p in _files}

    async def fake_summarize_batch(batch, llm, sem):
        return [
            (path, content, {"summary": "x", "symbols": [], "imports": []})
            for path, content in batch
        ]

    async def fake_summarize_dirs(store, llm, sem):
        return None

    monkeypatch.setattr(idx_mod, "_summarize_batch", fake_summarize_batch)
    monkeypatch.setattr(idx_mod, "_summarize_directories", fake_summarize_dirs)
    # Force batch size of 1 so we can cancel between files deterministically.
    monkeypatch.setattr(idx_mod, "_BATCH_SIZE", 1)

    store = IndexStore(str(tmp_path / "t.db"))

    calls = {"count": 0}

    def cancel_after_first() -> bool:
        calls["count"] += 1
        return calls["count"] > 1  # allow first batch, cancel before second

    config = MiraConfig()
    llm = AsyncMock()

    with pytest.raises(IndexingCancelled) as excinfo:
        await index_repo(
            owner="a",
            repo="b",
            config=config,
            store=store,
            llm=llm,
            full=False,
            branch="main",
            cancel_check=cancel_after_first,
            fetcher=_FakeFetcher(),
        )

    # First batch processed (1 file) before cancel kicked in.
    assert excinfo.value.files_indexed == 1
    store.close()


async def _wait_until(predicate, attempts: int = 1000) -> None:
    for _ in range(attempts):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition was not met")


def _waiter_count(limiter: IndexingRequestLimiter) -> int:
    with limiter._lock:
        return len(limiter._waiters)


async def _acquire_once(limiter: IndexingRequestLimiter) -> bool:
    async with limiter.slot():
        return True


@pytest.mark.asyncio
async def test_limiter_releases_permit_when_active_request_cancelled():
    limiter = IndexingRequestLimiter(limit=1)
    entered = asyncio.Event()

    async def active_request():
        async with limiter.slot():
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(active_request())
    await asyncio.wait_for(entered.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # The cancelled holder must release its permit for the next batch/slot.
    assert await asyncio.wait_for(_acquire_once(limiter), 1) is True
    assert await asyncio.wait_for(_acquire_once(limiter), 1) is True


@pytest.mark.asyncio
async def test_limiter_removes_cancelled_queued_waiter_without_leaking():
    limiter = IndexingRequestLimiter(limit=1)
    holder_entered = asyncio.Event()
    release_holder = asyncio.Event()

    async def holder():
        async with limiter.slot():
            holder_entered.set()
            await release_holder.wait()

    holder_task = asyncio.create_task(holder())
    await asyncio.wait_for(holder_entered.wait(), 1)

    cancelled_entered = asyncio.Event()

    async def cancelled_waiter():
        async with limiter.slot():
            cancelled_entered.set()

    cancelled_task = asyncio.create_task(cancelled_waiter())
    await _wait_until(lambda: _waiter_count(limiter) == 1)
    cancelled_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled_task
    assert cancelled_entered.is_set() is False

    next_entered = asyncio.Event()

    async def next_waiter():
        async with limiter.slot():
            next_entered.set()

    next_task = asyncio.create_task(next_waiter())
    try:
        await _wait_until(lambda: _waiter_count(limiter) == 1)
        release_holder.set()
        await asyncio.wait_for(holder_task, 1)
        await asyncio.wait_for(next_task, 1)
        assert next_entered.is_set() is True
        assert await asyncio.wait_for(_acquire_once(limiter), 1) is True
    finally:
        release_holder.set()
        for task in (holder_task, next_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(holder_task, next_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_limiter_post_grant_cancellation_restores_capacity_without_invalid_state():
    limiter = IndexingRequestLimiter(limit=1)
    queued = threading.Event()
    grant_captured = threading.Event()
    cancel_requested = threading.Event()
    acquired_next = threading.Event()
    captured: list[tuple[object, tuple[object, ...], dict[str, object]]] = []
    errors: list[BaseException] = []

    def second_loop_main() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        real_call_soon_threadsafe = loop.call_soon_threadsafe

        def intercept(callback, *args, **kwargs):
            if getattr(callback, "__name__", "") == "_deliver_grant":
                captured.append((callback, args, kwargs))
                grant_captured.set()
                return None
            return real_call_soon_threadsafe(callback, *args, **kwargs)

        loop.call_soon_threadsafe = intercept

        async def waiter():
            async with limiter.slot():
                pass

        async def runner():
            task = asyncio.create_task(waiter())
            await _wait_until(lambda: _waiter_count(limiter) == 1)
            queued.set()
            assert await asyncio.to_thread(cancel_requested.wait, 5)
            # Cancel after the permit handoff was granted to this loop's waiter
            # but before its _deliver_grant callback has consumed the grant.
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert len(captured) == 1
            callback, args, kwargs = captured[0]
            # Delayed delivery must be a safe no-op on the already-cancelled waiter.
            callback(*args, **kwargs)
            async with asyncio.timeout(1):
                async with limiter.slot():
                    acquired_next.set()

        try:
            loop.run_until_complete(runner())
        except BaseException as exc:
            errors.append(exc)
        finally:
            loop.close()

    thread = threading.Thread(target=second_loop_main, daemon=True)
    try:
        async with limiter.slot():
            thread.start()
            assert await asyncio.to_thread(queued.wait, 5)
        assert grant_captured.wait(1)
        cancel_requested.set()
        await asyncio.to_thread(thread.join, 5)
    finally:
        cancel_requested.set()
        queued.set()
        if thread.ident is not None and thread.is_alive():
            await asyncio.to_thread(thread.join, 5)

    assert errors == []
    assert acquired_next.is_set() is True
    assert len(captured) == 1


@pytest.mark.asyncio
async def test_limiter_lowering_limit_blocks_admission_until_active_below_limit():
    limiter = IndexingRequestLimiter(limit=3)
    entered = [asyncio.Event() for _ in range(3)]
    releases = [asyncio.Event() for _ in range(3)]

    async def holder(index: int):
        async with limiter.slot():
            entered[index].set()
            await releases[index].wait()

    holders = [asyncio.create_task(holder(i)) for i in range(3)]
    waiter_task: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(
            asyncio.gather(*(event.wait() for event in entered)),
            1,
        )
        waiter_entered = asyncio.Event()

        async def waiter():
            async with limiter.slot():
                waiter_entered.set()

        waiter_task = asyncio.create_task(waiter())
        await _wait_until(lambda: _waiter_count(limiter) == 1)

        limiter.configure(1)

        # active 3 -> 2, still >= limit 1: waiter is not admitted.
        releases[0].set()
        await asyncio.wait_for(holders[0], 1)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert waiter_entered.is_set() is False
        assert waiter_task.done() is False

        # active 2 -> 1, still >= limit 1: waiter remains queued.
        releases[1].set()
        await asyncio.wait_for(holders[1], 1)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert waiter_entered.is_set() is False
        assert waiter_task.done() is False

        # active 1 -> 0, now below limit 1: waiter is admitted.
        releases[2].set()
        await asyncio.wait_for(holders[2], 1)
        await asyncio.wait_for(waiter_task, 1)
        assert waiter_entered.is_set() is True
    finally:
        for event in releases:
            event.set()
        tasks = [*holders]
        if waiter_task is not None:
            tasks.append(waiter_task)
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_limiter_wakes_waiter_on_other_event_loop_without_holding_lock():
    limiter = IndexingRequestLimiter(limit=1)
    queued = threading.Event()
    acquired = threading.Event()
    calls: list[dict[str, object]] = []
    errors: list[BaseException] = []
    loop_ids: dict[str, int] = {}

    def second_loop_main() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop_ids["second_loop"] = id(loop)
        loop_ids["second_thread"] = threading.get_ident()
        real_call_soon_threadsafe = loop.call_soon_threadsafe

        def tracked(callback, *args, **kwargs):
            calls.append(
                {
                    "callback": getattr(callback, "__name__", type(callback).__name__),
                    "lock_locked": limiter._lock.locked(),
                    "target_loop": id(loop),
                }
            )
            return real_call_soon_threadsafe(callback, *args, **kwargs)

        loop.call_soon_threadsafe = tracked

        async def waiter():
            async with limiter.slot():
                loop_ids["acquired_loop"] = id(asyncio.get_running_loop())
                loop_ids["acquired_thread"] = threading.get_ident()
                acquired.set()

        async def runner():
            task = asyncio.create_task(waiter())
            await _wait_until(lambda: _waiter_count(limiter) == 1)
            queued.set()
            await asyncio.wait_for(task, 5)

        try:
            loop.run_until_complete(runner())
        except BaseException as exc:
            errors.append(exc)
        finally:
            loop.close()

    thread = threading.Thread(target=second_loop_main, daemon=True)
    try:
        async with limiter.slot():
            thread.start()
            assert await asyncio.to_thread(queued.wait, 5)
        await asyncio.to_thread(thread.join, 5)
    finally:
        queued.set()
        if thread.ident is not None and thread.is_alive():
            await asyncio.to_thread(thread.join, 5)

    assert errors == []
    assert acquired.is_set() is True
    assert loop_ids["acquired_loop"] == loop_ids["second_loop"]
    assert loop_ids["acquired_thread"] == loop_ids["second_thread"]
    grant_calls = [call for call in calls if call["callback"] == "_deliver_grant"]
    assert len(grant_calls) == 1
    assert grant_calls[0]["lock_locked"] is False
    assert grant_calls[0]["target_loop"] == loop_ids["second_loop"]
