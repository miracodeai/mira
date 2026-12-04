"""Concurrency regressions for pushes received while an older review is active.

All providers, engines and outbound delivery are fakes. The bounded properties
vary duplicate bursts and delivery order; they never run a model or contact GitHub.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from mira.config import MiraConfig
from mira.core.review_status import ReviewTracker
from mira.models import KeyIssue, PRInfo, ReviewResult
from mira.platforms import handlers


class Forge:
    def __init__(self):
        self.head = "a" * 40
        self.read_started = asyncio.Event()
        self.release_read = asyncio.Event()
        self.pause_first_read = False
        self.reads = 0

    async def get_pr_info(self, _url):
        snapshot = self.head
        self.reads += 1
        if self.pause_first_read and self.reads == 1:
            self.read_started.set()
            await self.release_read.wait()
        return SimpleNamespace(head_sha=snapshot)


class Engine:
    def __init__(self, forge):
        self.forge = forge
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.heads = []
        self.stats = SimpleNamespace(active=0, max_active=0)
        self._review_only_paths = None

    @property
    def max_active(self):
        return self.stats.max_active

    async def review_pr(self, _url):
        self._pr_info = SimpleNamespace(head_sha=self.forge.head)
        self.heads.append(self._pr_info.head_sha)
        self.stats.active += 1
        self.stats.max_active = max(self.stats.max_active, self.stats.active)
        try:
            if len(self.heads) == 1:
                self.started.set()
                await self.release.wait()
            return ReviewResult(
                summary="fake review",
                key_issues=[KeyIssue("issue", "fake.py", 1)] * len(self.heads),
            )
        finally:
            self.stats.active -= 1


@pytest.fixture
def review_case(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
    from mira import outbound_webhooks
    from mira.dashboard import api

    forge = Forge()
    engine = Engine(forge)
    engines = []

    def engine_factory(**kwargs):
        run = engine if not engines else Engine(forge)
        run.clients = [kwargs.get(role) for role in ("llm", "indexing_llm", "security_llm")]
        for name in ("started", "release", "heads", "stats"):
            setattr(run, name, getattr(engine, name))
        engines.append(run)
        return run

    tracker = ReviewTracker()
    monkeypatch.setattr(handlers, "review_tracker", tracker)
    monkeypatch.setattr(handlers, "load_config", MiraConfig)
    monkeypatch.setattr(handlers, "create_llm", MagicMock(side_effect=lambda _cfg: object()))
    monkeypatch.setattr(handlers, "ReviewEngine", engine_factory)
    db = MagicMock()
    db.get_repo.return_value = SimpleNamespace(status="ready")
    monkeypatch.setattr(api, "_app_db", db)
    monkeypatch.setattr(outbound_webhooks, "dispatch_event", AsyncMock())

    async def request(title="current event"):
        await asyncio.wait_for(
            handlers.run_pr_review(
                forge,
                "example",
                "project",
                7,
                "https://github.com/example/project/pull/7",
                False,
                "mira",
                pr_title=title,
            ),
            5,
        )

    return SimpleNamespace(
        forge=forge,
        engine=engine,
        engines=engines,
        tracker=tracker,
        request=request,
        dispatch=outbound_webhooks.dispatch_event,
    )


@pytest.mark.parametrize("burst_size", range(1, 33))
async def test_push_burst_retains_latest_head_without_duplicate_workers(review_case, burst_size):
    case = review_case
    worker = asyncio.create_task(case.request())
    await asyncio.wait_for(case.engine.started.wait(), 2)
    case.forge.head = "c" * 40
    # Even delayed old events cannot replace the authoritative forge head.
    for i in range(burst_size):
        await case.request(title="delayed old event" if i % 2 else "latest event")
    case.engine.release.set()
    await asyncio.wait_for(worker, 2)
    assert case.engine.heads == ["a" * 40, "c" * 40]
    assert case.engine.max_active == 1
    assert case.engine._review_only_paths is None
    assert len(case.engines) == 2 and case.engines[0] is not case.engines[1]
    assert all(
        a is not b for a, b in zip(case.engines[0].clients, case.engines[1].clients, strict=True)
    )
    assert not case.tracker.get_active()


@pytest.mark.parametrize("burst_size", [1, 2, 8, 32])
async def test_duplicate_events_for_same_head_do_not_pay_for_another_review(
    review_case, burst_size
):
    case = review_case
    worker = asyncio.create_task(case.request())
    await asyncio.wait_for(case.engine.started.wait(), 2)
    for _ in range(burst_size):
        await case.request()
    case.engine.release.set()
    await asyncio.wait_for(worker, 2)
    assert case.engine.heads == ["a" * 40]
    assert case.engine.max_active == 1


@pytest.mark.parametrize("next_head", ["a" * 40, "b" * 40])
async def test_event_during_final_head_read_invalidates_the_read_atomically(review_case, next_head):
    case = review_case
    case.forge.pause_first_read = True
    case.engine.release.set()
    worker = asyncio.create_task(case.request())
    await asyncio.wait_for(case.forge.read_started.wait(), 2)
    case.forge.head = next_head
    await case.request(title="arrived while head response was in flight")
    case.forge.release_read.set()
    await asyncio.wait_for(worker, 2)
    expected = ["a" * 40] if next_head == "a" * 40 else ["a" * 40, next_head]
    assert case.engine.heads == expected
    assert case.forge.reads >= 2
    assert not case.tracker.get_active()


async def test_cancelled_worker_releases_claim_for_a_later_delivery(review_case):
    case = review_case
    worker = asyncio.create_task(case.request())
    await asyncio.wait_for(case.engine.started.wait(), 2)
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker
    assert not case.tracker.get_active()
    case.engine.release.set()
    await case.request()
    assert len(case.engine.heads) == 2


async def test_failed_fresh_head_read_does_not_claim_review_is_current(review_case):
    case = review_case
    case.engine.release.set()
    case.forge.get_pr_info = AsyncMock(side_effect=RuntimeError("forge unavailable"))
    with pytest.raises(RuntimeError, match="forge unavailable"):
        await case.request()
    assert case.tracker.get_all()[0].status == "failed"
    assert not case.tracker.get_active()


async def test_forge_outage_releases_pending_review_for_explicit_redelivery(review_case):
    case = review_case
    original = case.forge.get_pr_info
    worker = asyncio.create_task(case.request())
    await asyncio.wait_for(case.engine.started.wait(), 2)
    case.forge.head = "b" * 40
    await case.request()
    case.forge.get_pr_info = AsyncMock(side_effect=RuntimeError("forge unavailable"))
    case.engine.release.set()
    with pytest.raises(RuntimeError, match="forge unavailable"):
        await asyncio.wait_for(worker, 2)
    assert case.engine.heads == ["a" * 40]
    assert case.tracker.get_all()[0].status == "failed"
    assert not case.tracker.get_active()
    # No persistent retry queue is claimed: a later delivery recovers the head.
    case.forge.get_pr_info = original
    await case.request()
    assert case.engine.heads == ["a" * 40, "b" * 40]


async def test_pending_new_head_is_reviewed_even_when_old_review_raises(review_case, monkeypatch):
    case = review_case
    original = case.engine.review_pr

    async def old_failure(url):
        await original(url)
        raise RuntimeError("old snapshot failed")

    monkeypatch.setattr(case.engine, "review_pr", old_failure)
    worker = asyncio.create_task(case.request())
    await asyncio.wait_for(case.engine.started.wait(), 2)
    case.forge.head = "b" * 40
    await case.request()
    case.engine.release.set()
    await asyncio.wait_for(worker, 2)
    assert case.engine.heads == ["a" * 40, "b" * 40]
    assert not case.tracker.get_active()


async def test_same_failed_head_is_not_automatically_retried(review_case, monkeypatch):
    case = review_case
    original = case.engine.review_pr

    async def failure(url):
        await original(url)
        raise RuntimeError("same snapshot failed")

    monkeypatch.setattr(case.engine, "review_pr", failure)
    worker = asyncio.create_task(case.request())
    await asyncio.wait_for(case.engine.started.wait(), 2)
    await case.request()
    case.engine.release.set()
    with pytest.raises(RuntimeError, match="same snapshot failed"):
        await asyncio.wait_for(worker, 2)
    assert case.engine.heads == ["a" * 40]
    assert not case.tracker.get_active()


@pytest.mark.parametrize("burst_size", [1, 8])
async def test_new_delivery_invalidates_stale_head_read_after_failure(
    review_case, monkeypatch, burst_size
):
    case = review_case
    original = case.engine.review_pr

    async def failure(url):
        await original(url)
        raise RuntimeError("old snapshot failed")

    monkeypatch.setattr(case.engine, "review_pr", failure)
    case.forge.pause_first_read = True
    worker = asyncio.create_task(case.request())
    await asyncio.wait_for(case.engine.started.wait(), 2)
    await case.request(title="duplicate of failed snapshot")
    case.engine.release.set()
    await asyncio.wait_for(case.forge.read_started.wait(), 2)
    case.forge.head = "b" * 40
    for _ in range(burst_size):
        await case.request(title="new head while failed snapshot response is in flight")
    case.forge.release_read.set()
    await asyncio.wait_for(worker, 2)
    assert case.engine.heads == ["a" * 40, "b" * 40]
    assert case.forge.reads >= 2
    assert not case.tracker.get_active()


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("snapshot", [None, ""])
async def test_pending_delivery_survives_missing_initial_snapshot(
    review_case, monkeypatch, failed, snapshot
):
    case = review_case
    original = case.engine.review_pr

    async def missing_snapshot(url):
        result = await original(url)
        case.engine._pr_info = None if snapshot is None else SimpleNamespace(head_sha=snapshot)
        if failed:
            raise RuntimeError("initial metadata unavailable")
        return result

    monkeypatch.setattr(case.engine, "review_pr", missing_snapshot)
    worker = asyncio.create_task(case.request())
    await asyncio.wait_for(case.engine.started.wait(), 2)
    case.forge.head = "b" * 40
    await case.request(title="push while initial metadata was unavailable")
    case.engine.release.set()
    await asyncio.wait_for(worker, 2)
    assert case.engine.heads == ["a" * 40, "b" * 40]
    assert not case.tracker.get_active()


async def test_missing_snapshot_failure_without_new_delivery_is_not_retried(
    review_case, monkeypatch
):
    case = review_case

    async def failure(_url):
        raise RuntimeError("initial metadata unavailable")

    monkeypatch.setattr(case.engine, "review_pr", AsyncMock(side_effect=failure))
    with pytest.raises(RuntimeError, match="initial metadata unavailable"):
        await case.request()
    case.engine.review_pr.assert_awaited_once()
    assert not case.tracker.get_active()


async def test_setup_failure_releases_claim(review_case, monkeypatch):
    monkeypatch.setattr(handlers, "create_llm", MagicMock(side_effect=RuntimeError("bad setup")))
    with pytest.raises(RuntimeError, match="bad setup"):
        await review_case.request()
    assert not review_case.tracker.get_active()


async def test_completion_delivery_cannot_fail_a_newer_worker(review_case):
    case = review_case
    case.engine.release.set()

    async def broken_delivery(*_args):
        assert case.tracker.try_start("example/project", 7, "new worker", "")
        raise RuntimeError("outbound delivery failed")

    case.dispatch.side_effect = broken_delivery
    with pytest.raises(RuntimeError, match="outbound delivery failed"):
        await case.request()
    assert len(case.tracker.get_active()) == 1


async def test_completion_event_binds_final_head_and_final_result(review_case):
    case = review_case
    worker = asyncio.create_task(case.request())
    await asyncio.wait_for(case.engine.started.wait(), 2)
    case.forge.head = "b" * 40
    await case.request()
    case.engine.release.set()
    await asyncio.wait_for(worker, 2)
    case.dispatch.assert_awaited_once()
    data = case.dispatch.await_args.args[1]
    assert data["head_sha"] == "b" * 40
    assert data["repo"] == "example/project"
    assert data["number"] == 7
    assert data["comments"] == 0
    assert data["key_issues"] == 2


@pytest.mark.parametrize("selection_head", [None, "", "a" * 40, "b" * 40])
@pytest.mark.parametrize("only_paths", [None, set(), {"old.py"}])
async def test_real_engine_binds_review_rest_selection_to_fetched_snapshot(
    selection_head, only_paths
):
    from mira.core.engine import ReviewEngine

    info = PRInfo(
        "t", "", "main", "branch", "https://github.com/o/r/pull/1", 1, "o", "r", head_sha="b" * 40
    )
    provider = SimpleNamespace(get_pr_info=AsyncMock(return_value=info))
    engine = ReviewEngine(config=MiraConfig(), llm=MagicMock(), provider=provider)
    engine._review_only_paths = only_paths
    engine._review_only_paths_head = selection_head
    engine._start_check = AsyncMock(return_value=None)
    engine._finish_check = AsyncMock()
    engine._review_pr = AsyncMock(return_value=ReviewResult())
    await asyncio.wait_for(engine.review_pr(info.url), 5)
    assert engine._review_only_paths == (only_paths if selection_head == info.head_sha else None)


async def test_new_real_engine_cannot_reuse_old_source_after_context_failure(monkeypatch, tmp_path):
    from mira.core import engine as engine_mod
    from mira.core.engine import ReviewEngine
    from mira.index.store import FileSummary, IndexStore

    monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
    # Keep this real-engine fixture independent of pytest's import mode.
    provider = MagicMock()
    provider.get_pr_info = AsyncMock(
        return_value=PRInfo(
            "t", "", "main", "f", "https://github.com/test/repo/pull/1", 1, "test", "repo"
        )
    )
    provider.get_pr_diff = AsyncMock(
        return_value="""diff --git a/src/a.py b/src/a.py
--- a/src/a.py
+++ b/src/a.py
@@ -1 +1 @@
-old
+new
"""
    )
    provider.get_repo_tree = AsyncMock(return_value=["src/a.py", "src/b.py"])
    provider.get_unresolved_bot_threads = AsyncMock(return_value=[])
    provider.find_bot_comment = AsyncMock(return_value=None)
    provider.post_comment = AsyncMock()
    provider.update_comment = AsyncMock()
    provider.resolve_outdated_review_threads = AsyncMock(return_value=0)
    provider.post_review = AsyncMock(return_value=[])
    info = provider.get_pr_info.return_value
    a, b = "a" * 40, "b" * 40
    provider.get_pr_info.side_effect = [replace(info, head_sha=s) for s in (a, b, b, b)]
    store = IndexStore.open("test", "repo")
    store.upsert_summary(
        FileSummary(path="src/a.py", language="python", summary="a", content_hash="h")
    )
    store.close()
    config = MiraConfig()
    config.review.agentic_tools = config.review.code_context = True
    config.review.security_pass = config.review.self_critique = config.review.walkthrough = False
    llm = MagicMock()
    llm.review = AsyncMock(return_value="{}")
    llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
    llm.complete_with_tools = AsyncMock(return_value="{}")
    llm.count_tokens.return_value = 100
    llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    async def context(**kwargs):
        if kwargs["source_fetcher"]._ref == b:
            raise RuntimeError("context unavailable for B")
        return ""

    monkeypatch.setattr(engine_mod, "build_code_context", context)
    engines = []

    def factory():
        engine = ReviewEngine(config=config, llm=llm, provider=provider)
        engines.append(engine)
        return engine

    tracker = ReviewTracker()
    monkeypatch.setattr(handlers, "review_tracker", tracker)
    assert tracker.try_start("test/repo", 1, "", "")
    _, head = await asyncio.wait_for(
        handlers._review_latest_heads(factory, provider, "test/repo", 1, info.url), 15
    )
    assert head == b
    assert len(engines) == 2
    assert engines[0]._agentic_source_fetcher._ref == a
    assert engines[1]._agentic_source_fetcher is None
    assert engines[1]._agentic_repo_tree == []
    assert engines[1]._jit_needed is False
    assert engines[1]._index_was_empty is False


@pytest.mark.parametrize("deliveries", [2, 4, 16, 32])
def test_concurrent_delivery_claim_has_exactly_one_owner(deliveries):
    tracker = ReviewTracker()
    barrier = Barrier(deliveries, timeout=5)

    def claim(_):
        barrier.wait()
        return tracker.try_start("o/r", 1, "", "", coalesce=True)

    with ThreadPoolExecutor(max_workers=deliveries) as pool:
        claims = list(pool.map(claim, range(deliveries)))
    assert sum(claims) == 1
    assert tracker.request_version("o/r", 1) == deliveries - 1
    assert len(tracker.get_active()) == 1
