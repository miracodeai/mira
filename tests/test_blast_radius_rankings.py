"""The repo page's blast-radius panel and badge rank every file of a repo.

They must do it with the store's single ranking query, not one caller lookup
per symbol: on a repo with ~100k symbols the per-symbol loop ran for most of
an hour per page view and starved every other read on the shared connection.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from mira.dashboard import api
from mira.dashboard.db import AppDatabase, User
from mira.dashboard.routers import repos
from mira.index.store import IndexStore
from tests.dependency_ranking_cases import ranking_summaries


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[IndexStore]:
    monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
    db = AppDatabase(url="", admin_password="admin")
    monkeypatch.setattr(api, "_app_db", db)
    db.register_repo("acme", "web", installation_id=1)

    s = IndexStore(str(tmp_path / "web.db"))
    s.upsert_batch(ranking_summaries())

    def per_symbol_lookup(*_args: object) -> None:
        raise AssertionError("ranking must not look up callers symbol by symbol")

    monkeypatch.setattr(s, "get_call_graph", per_symbol_lookup)

    @contextmanager
    def open_store(owner: str, repo: str) -> Iterator[IndexStore]:
        yield s

    @contextmanager
    def open_relationships() -> Iterator[SimpleNamespace]:
        yield SimpleNamespace(resolve_edges=list)

    monkeypatch.setattr(repos, "_open_store", open_store)
    monkeypatch.setattr(repos, "_open_relationships", open_relationships)
    yield s
    s.close()
    db.close()


def test_blast_radius_without_paths_ranks_files_by_dependents(store: IndexStore) -> None:
    response = repos.get_blast_radius("acme", "web")

    assert [
        (entry.path, entry.summary, entry.affected_symbols, entry.depth)
        for entry in response.internal
    ] == [
        ("core.py", "Core. — 3 dependents", ["helper", "run"], 1),
        ("a.py", "A. — 1 dependent", ["a1"], 1),
        ("d.py", "D. — 1 dependent", ["d1"], 1),
    ]


def test_blast_badge_ranks_files_by_dependents(store: IndexStore) -> None:
    viewer = SimpleNamespace(state=SimpleNamespace(user=User(id=2, username="bob", is_admin=False)))

    svg = repos.get_blast_radius_svg("acme", "web", viewer).body.decode()  # type: ignore[arg-type]

    assert "core.py" in svg
    assert "a.py" in svg
    assert "d.py" in svg
    assert "b.py" not in svg
