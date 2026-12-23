"""index.llm_concurrency must bound concurrent summarization batches.

Subscription and self-hosted endpoints with low concurrency limits need to
throttle indexing; the previous hard-coded value (8) caused sustained 429
backoff loops on such endpoints during full-index runs.
"""

import asyncio
import json

import pytest
from pydantic import ValidationError

from mira.config import IndexConfig, LLMConfig, MiraConfig
from mira.index import indexer as idx_mod
from mira.index.indexer import index_diff
from mira.index.limiter import indexing_request_limiter
from mira.index.store import IndexStore


def test_default_is_eight():
    cfg = IndexConfig()
    assert cfg.llm_concurrency == 8


def test_default_process_wide_request_limit_is_four():
    assert IndexConfig().max_concurrent_requests == 4


def test_accepts_low_concurrency_for_throttled_endpoints():
    assert IndexConfig(llm_concurrency=1).llm_concurrency == 1
    assert IndexConfig(llm_concurrency=2).llm_concurrency == 2


@pytest.mark.parametrize("value", [0, -1, 33])
def test_rejects_out_of_bounds(value):
    with pytest.raises(ValidationError):
        IndexConfig(llm_concurrency=value)


@pytest.mark.parametrize("value", [0, -1, 33])
def test_rejects_out_of_bounds_process_wide_request_limit(value):
    with pytest.raises(ValidationError):
        IndexConfig(max_concurrent_requests=value)


def _nontrivial_source(path: str) -> str:
    """Return indexable content above the trivial-file threshold but below solo-batch size."""
    lines = [f'"""Synthetic module {path}."""']
    lines.extend(f"value_{i} = {i}" for i in range(60))
    return "\n".join(lines) + "\n"


class _Fetcher:
    def __init__(self, files: dict[str, str]) -> None:
        self._files = files

    async def default_branch(self, owner, repo):
        return "main"

    async def repo_tree(self, owner, repo, branch):
        return list(self._files)

    async def file_content(self, owner, repo, path, ref, semaphore=None):
        return self._files.get(path)

    async def repo_tarball(self, owner, repo, ref, max_file_size=1_048_576, **kwargs):
        return dict(self._files)


class _YieldingLLM:
    def __init__(self, paths: list[str], yields: int = 6) -> None:
        self.config = LLMConfig(model="synthetic-offline-model")
        self._paths = list(paths)
        self._yields = yields
        self.active = 0
        self.peak = 0
        self.calls = 0

    async def complete(self, messages, **kwargs):
        self.calls += 1
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            for _ in range(self._yields):
                await asyncio.sleep(0)
            return json.dumps(
                {
                    "files": [
                        {
                            "path": path,
                            "language": "python",
                            "summary": f"summary for {path}",
                            "symbols": [],
                            "imports": [],
                        }
                        for path in self._paths
                    ]
                }
            )
        finally:
            self.active -= 1


def _stub_directory_and_polling(monkeypatch):
    async def _noop_summarize_directories_selective(*args, **kwargs):
        return None

    monkeypatch.setattr(
        idx_mod, "_summarize_directories_selective", _noop_summarize_directories_selective
    )
    monkeypatch.setattr(idx_mod, "_queue_vulnerability_scan", lambda *args, **kwargs: None)
    monkeypatch.setattr(idx_mod, "_BATCH_SIZE", 1)


@pytest.mark.asyncio
async def test_overlapping_index_diff_runs_share_process_wide_limit(tmp_path, monkeypatch):
    _stub_directory_and_polling(monkeypatch)
    files_a = {f"pkg_a/file{i}.py": _nontrivial_source(f"pkg_a/file{i}.py") for i in range(8)}
    files_b = {f"pkg_b/file{i}.py": _nontrivial_source(f"pkg_b/file{i}.py") for i in range(8)}
    llm = _YieldingLLM([*files_a, *files_b])
    store_a = IndexStore(str(tmp_path / "a.db"))
    store_b = IndexStore(str(tmp_path / "b.db"))
    config = MiraConfig(index=IndexConfig(max_concurrent_requests=4))

    async def run(repo: str, store: IndexStore, files: dict[str, str]) -> int:
        return await index_diff(
            owner="acme",
            repo=repo,
            config=config,
            store=store,
            llm=llm,
            changed_paths=list(files),
            branch="main",
            fetcher=_Fetcher(files),
        )

    try:
        counts = await asyncio.wait_for(
            asyncio.gather(
                run("alpha", store_a, files_a),
                run("beta", store_b, files_b),
            ),
            5,
        )
        assert counts == [8, 8]
        assert llm.calls == 16
        assert llm.peak == 4
        assert llm.active == 0
        for store, files in ((store_a, files_a), (store_b, files_b)):
            for path in files:
                summary = store.get_summary(path)
                assert summary is not None
                assert summary.summary == f"summary for {path}"
    finally:
        store_a.close()
        store_b.close()
        indexing_request_limiter.configure(4)


@pytest.mark.asyncio
async def test_repository_concurrency_further_restricts_process_wide_limit(tmp_path, monkeypatch):
    _stub_directory_and_polling(monkeypatch)
    files = {f"pkg/file{i}.py": _nontrivial_source(f"pkg/file{i}.py") for i in range(8)}
    llm = _YieldingLLM(list(files))
    store = IndexStore(str(tmp_path / "index.db"))
    # Process-wide cap is 4, but the repository's llm_concurrency=2 narrows its runs further.
    config = MiraConfig(index=IndexConfig(max_concurrent_requests=4, llm_concurrency=2))

    try:
        count = await asyncio.wait_for(
            index_diff(
                owner="acme",
                repo="alpha",
                config=config,
                store=store,
                llm=llm,
                changed_paths=list(files),
                branch="main",
                fetcher=_Fetcher(files),
            ),
            5,
        )
        assert count == 8
        assert llm.calls == 8
        assert llm.peak == 2
        assert llm.active == 0
        for path in files:
            summary = store.get_summary(path)
            assert summary is not None
            assert summary.summary == f"summary for {path}"
    finally:
        store.close()
        indexing_request_limiter.configure(4)
