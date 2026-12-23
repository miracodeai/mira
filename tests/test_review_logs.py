"""The admin-only review-logs route and what it keeps out of its answers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from mira.config import LLMConfig
from mira.dashboard import api
from mira.dashboard.db import AppDatabase
from mira.dashboard.routers.repos import list_review_logs
from mira.index.store import IndexStore
from mira.models import ChunkFailure, ReviewResult
from mira.review_logs import stored_outcome
from mira.review_outcome import DeliveryStatus, ReviewOutcome


def _request(is_admin: bool) -> SimpleNamespace:
    return SimpleNamespace(state=SimpleNamespace(user=SimpleNamespace(is_admin=is_admin)))


def test_review_logs_filter_failures_and_require_admin(tmp_path, monkeypatch):
    monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    db = AppDatabase(url="", admin_password="admin")
    db.register_repo("acme", "web")
    monkeypatch.setattr(api, "_app_db", db)
    failed = ReviewOutcome(0, 0, 0, 0, 0, DeliveryStatus.NOT_ATTEMPTED, "failed")
    complete = ReviewOutcome(0, 0, 0, 0, 0, DeliveryStatus.COMPLETE, "complete")
    failure = ChunkFailure(
        chunk_index=0,
        paths=["a.py"],
        reason="structured output failed",
        hops=3,
        diagnostics=["hop_cap", "submit_1:missing_tool_call"],
        excerpt="SECRET response",
    )
    result = ReviewResult(
        total_chunks=1, failed_chunks=[failure], audit=[{"prompt": "SECRET prompt"}]
    )
    raw = stored_outcome(failed, result, LLMConfig(model="local"))
    assert "SECRET" not in raw
    assert ReviewOutcome.from_json(raw) == failed
    store = IndexStore.open("acme", "web")
    try:
        # A new failure, one stored before diagnostics existed, and a success.
        for i, data in enumerate((raw, failed.to_json(), complete.to_json()), start=1):
            store.record_review(i, "PR", "", 0, 0, 0, created_at=i, outcome_json=data)
    finally:
        store.close()

    old, new = list_review_logs("acme", "web", _request(True))
    assert (old.pr_number, old.diagnostics) == (2, None)
    [logged] = new.diagnostics.failures
    assert (logged.chunk, logged.paths, logged.hops) == (1, ["a.py"], 3)
    assert logged.diagnostics == ["hop_cap", "submit_1:missing_tool_call"]
    assert list_review_logs("acme", "web", _request(True), pr_number=1) == [new]
    latest = list_review_logs("acme", "web", _request(True), failures_only=False, limit=2)
    assert [log.pr_number for log in latest] == [3, 2]
    with pytest.raises(HTTPException) as denied:
        list_review_logs("acme", "web", _request(False))
    assert denied.value.status_code == 403
