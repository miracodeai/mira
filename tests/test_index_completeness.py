"""Index status reflects durable completion and keeps partial work retryable."""

import asyncio
import json
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from starlette.requests import Request

from mira.config import LLMConfig, MiraConfig
from mira.dashboard import api
from mira.dashboard.db import AppDatabase
from mira.dashboard.routers.repos import get_repo_detail, trigger_index
from mira.index.status import IndexingTracker
from mira.index.store import FileSummary, IndexStore
from mira.platforms.index_handlers import reconcile_repo_index_statuses


@pytest.fixture(params=["sqlite", "postgres"])
def registry(request, tmp_path, monkeypatch):
    monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
    if request.param == "postgres":
        url = request.getfixturevalue("postgres_url")
        monkeypatch.setenv("DATABASE_URL", url)
    else:
        url = str(tmp_path / "app.db")
        monkeypatch.delenv("DATABASE_URL", raising=False)
    with closing(AppDatabase(url, admin_password="synthetic")) as db:
        monkeypatch.setattr(api, "_app_db", db)
        db.register_repo("example", "app")
        yield db


@pytest.mark.parametrize("outcome", ["interrupted", "interrupted-empty", "finished", "legacy"])
def test_startup_uses_durable_index_completion(registry, outcome):
    registry.set_repo_status("example", "app", "indexing")
    with closing(IndexStore.open("example", "app")) as store:
        if outcome != "legacy":
            run = store.claim_index_run()
        if outcome != "interrupted-empty":
            store.upsert_summary(FileSummary("a.py", "python", "saved before restart"))
        if outcome == "finished":
            store.finish_index_run(run)

    reconcile_repo_index_statuses()

    repo = registry.get_repo("example", "app")
    assert repo.status == ("ready" if outcome == "finished" else "incomplete")
    assert repo.files_indexed == int(outcome != "interrupted-empty")
    assert repo.last_indexed_at == 0
    with closing(IndexStore.open("example", "app")) as store:
        assert store.claim_index_run().needs_reconciliation == (outcome != "finished")


@pytest.mark.parametrize("retry", ["manual", "push"])
async def test_manual_rebuild_reports_incomplete_and_recovers(registry, monkeypatch, retry):
    paths = ["a.py", "b.py"]
    files = dict.fromkeys(paths, "# fixture\n" * 100)
    fetcher = SimpleNamespace(
        default_branch=AsyncMock(return_value="main"),
        repo_tree=AsyncMock(return_value=paths),
        repo_tarball=AsyncMock(return_value=files),
    )
    model = SimpleNamespace(
        config=LLMConfig(model="synthetic"),
        complete=AsyncMock(
            side_effect=[
                json.dumps({"files": [{"path": "a.py", "summary": "Saved first."}]}),
                json.dumps({"files": [{"path": "b.py", "summary": "Saved on retry."}]}),
                '{"directories":[{"path":"(root)","summary":"Both files."}]}',
            ]
        ),
    )
    dispatch = AsyncMock()
    tracker = IndexingTracker()
    monkeypatch.setenv("GITHUB_TOKEN", "synthetic")
    monkeypatch.setattr("mira.platforms.fetch.make_fetcher", lambda *args: fetcher)
    monkeypatch.setattr("mira.llm.create_llm", lambda cfg: model)
    monkeypatch.setattr("mira.config.load_config", MiraConfig)
    monkeypatch.setattr("mira.index.indexer._queue_vulnerability_scan", lambda *args: None)
    monkeypatch.setattr("mira.outbound_webhooks.dispatch_event", dispatch)
    monkeypatch.setattr("mira.index.status.tracker", tracker)
    request = Request({"type": "http", "state": {"user": SimpleNamespace(is_admin=True)}})

    async def run(*, full):
        before = asyncio.all_tasks()
        ack = await trigger_index("example", "app", request, full=full)
        assert ack == {"status": "indexing", "full": full}
        await asyncio.gather(*(asyncio.all_tasks() - before))

    await run(full=True)

    saved = registry.get_repo("example", "app")
    assert saved.status == "incomplete"
    assert get_repo_detail("example", "app").index_status == "incomplete"
    assert saved.files_indexed == 1
    assert saved.last_indexed_at == 0
    assert tracker.get_all()[0].status == "failed"
    dispatch.assert_not_called()
    with closing(IndexStore.open("example", "app")) as store:
        first = store.get_summary("a.py")
        assert first.summary == "Saved first."
        assert store.get_summary("b.py") is None

    if retry == "manual":
        await run(full=False)
    else:
        from mira.platforms.github import webhook

        monkeypatch.setattr(webhook, "_record_push_commits", lambda payload: None)
        monkeypatch.setattr(webhook, "make_fetcher", lambda *args: fetcher)
        monkeypatch.setattr("mira.platforms.index_handlers.load_config", MiraConfig)
        monkeypatch.setattr("mira.platforms.index_handlers.create_llm", lambda cfg: model)
        auth = SimpleNamespace(get_installation_token=AsyncMock(return_value="synthetic"))
        await webhook.handle_push_index(
            {
                "repository": {"owner": {"login": "example"}, "name": "app"},
                "commits": [{"modified": ["a.py"]}],
            },
            auth,
            bot_name="mira",
        )

    recovered = registry.get_repo("example", "app")
    assert (recovered.status, recovered.files_indexed) == ("ready", 2)
    assert recovered.last_indexed_at > 0
    if retry == "manual":
        assert tracker.get_all()[0].status == "completed"
        dispatch.assert_awaited_once()
    else:
        dispatch.assert_not_called()
    retry_prompt = model.complete.await_args_list[1].args[0][0]["content"]
    assert "### b.py\n" in retry_prompt
    assert "### a.py\n" not in retry_prompt
    with closing(IndexStore.open("example", "app")) as store:
        assert store.get_summary("a.py") == first
        assert store.get_summary("b.py").summary == "Saved on retry."
        assert not store.claim_index_run().needs_reconciliation


async def test_server_startup_reconciles_without_github_app(registry, monkeypatch):
    from mira.platforms.server import create_app

    registry.register_repo("example", "gitlab-repo", platform="gitlab")
    registry.set_repo_status("example", "gitlab-repo", "indexing", platform="gitlab")
    with closing(IndexStore.open("example", "gitlab-repo", platform="gitlab")) as store:
        store.claim_index_run()
        store.upsert_summary(FileSummary("a.py", "python", "saved before restart"))

    monkeypatch.setattr("mira.security.poller.run_forever", AsyncMock())
    app = create_app()
    async with app.router.lifespan_context(app):
        repo = registry.get_repo("example", "gitlab-repo", platform="gitlab")
        assert (repo.status, repo.files_indexed) == ("incomplete", 1)
