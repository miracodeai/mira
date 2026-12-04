"""A later zero-new-finding review must not erase still-open owned feedback.

The a8d -> c11 replay models MFI PR249: its warning was posted by an earlier
review, retargeted by GitHub to the current code, then omitted from the later
inline list. All hosting/model/storage operations are fakes; filtering and the
summary short-circuit use production functions.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from mira.config import MiraConfig
from mira.core import engine as engine_mod
from mira.core.engine import ReviewEngine
from mira.core.noise_filter import drop_already_posted
from mira.core.passes import regenerate_summary
from mira.models import (
    BotThreadRecord,
    PRInfo,
    ReviewComment,
    ReviewResult,
    Severity,
    UnresolvedThread,
    WalkthroughConfidenceScore,
    WalkthroughResult,
)

OLD_HEAD = "a8d1e83a58c31e64826768ad285729b88e0c531d"
NEW_HEAD = "c11e02e4c1151696c47b00174e87fa0e920a1c28"
PATH = "workers/app/src/jobs/integrationRelease.ts"
TITLE = "Failed claim page aborts later notices"
BODY = f"**Bug**  \n⚠️ Warning\n\n**{TITLE}**\n\nLater opted-in shops never get a notice."
DIFF = (
    f"diff --git a/{PATH} b/{PATH}\n--- a/{PATH}\n+++ b/{PATH}\n@@ -225 +225 @@\n-old\n+current\n"
)


def thread(index: int, *, resolved: bool = False, outdated: bool = False) -> BotThreadRecord:
    return BotThreadRecord(
        thread_id=f"thread-{index}",
        path=PATH,
        line=225,
        body=BODY,
        is_resolved=resolved,
        is_outdated=outdated,
    )


@pytest.fixture
def replay(monkeypatch):
    state = SimpleNamespace(head=OLD_HEAD, last_sha="", threads=[], calls=0, posted=[])
    provider = MagicMock()
    info = PRInfo(
        title="Integration release notices",
        description="",
        base_branch="main",
        head_branch="feature",
        url="https://github.com/example/project/pull/249",
        number=249,
        owner="example",
        repo="project",
        head_sha=OLD_HEAD,
    )
    provider.get_pr_info = AsyncMock(side_effect=lambda _url: replace(info, head_sha=state.head))
    provider.get_pr_diff = AsyncMock(return_value=DIFF)
    provider.get_compare_diff = AsyncMock(return_value=DIFF)
    provider.get_all_bot_threads = AsyncMock(side_effect=lambda *_: state.threads)
    provider.find_bot_comment = AsyncMock(return_value=None)
    provider.post_comment = AsyncMock(return_value=1)
    provider.update_comment = AsyncMock()
    provider.start_check_run = AsyncMock(return_value=0)
    provider.finish_check_run = AsyncMock()

    async def post_review(pr_info, result, **_kwargs):
        state.posted.append(
            (pr_info.head_sha, len(result.comments), result.summary, result.formal_review_score)
        )
        return [1] * len(result.comments)

    provider.post_review = AsyncMock(side_effect=post_review)
    db = MagicMock()
    db.get_repo.return_value = None
    db.get_last_reviewed_sha.side_effect = lambda *_args, **_kwargs: state.last_sha

    def save_head(_owner, _repo, _pr, sha, **_kwargs):
        state.last_sha = sha

    db.set_last_reviewed_sha.side_effect = save_head
    db.get_pr_review_progress.return_value = None
    monkeypatch.setattr("mira.dashboard.api._app_db", db)
    monkeypatch.setattr(engine_mod.IndexStore, "open", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr("mira.graphify_impact.has_repo", lambda _repo: False)

    async def resolved_context(*_args, **_kwargs):
        active = [t for t in state.threads if not t.is_resolved and not t.is_outdated]
        unresolved = [UnresolvedThread(t.thread_id, t.path, t.line, t.body) for t in active]
        return len(state.threads), 0, unresolved, []

    monkeypatch.setattr(engine_mod, "resolve_verified_threads", resolved_context)
    llm = AsyncMock()
    config = MiraConfig()
    config.review.overlap.enabled = False
    config.review.pr_summary = "disable"
    config.review.blast_radius = False
    engine = ReviewEngine(config=config, llm=llm, provider=provider, bot_name="mira")

    async def reviewed(_self, _diff_text, **kwargs):
        state.calls += 1
        candidate = ReviewComment(
            path=PATH,
            line=225,
            end_line=None,
            severity=Severity.WARNING,
            category="bug",
            title=TITLE,
            body="Later opted-in shops never get a notice.",
            confidence=0.95,
        )
        # First review posts it. The second round either deduplicates the same
        # draft against the surviving thread, or has no new draft at all.
        drafted = [candidate] if state.calls == 1 or kwargs.get("existing_comments") else []
        comments = drop_already_posted(drafted, kwargs.get("existing_comments") or [])
        if comments:
            summary = "The notice pager can starve later shops."
        else:
            summary = await regenerate_summary(llm, [], [], "", "", fallback="")
        if not config.review.include_summary:
            summary = ""
        return ReviewResult(
            comments=comments,
            summary=summary,
            reviewed_files=1,
            reviewed_paths=[PATH],
            total_paths=[PATH],
            walkthrough=WalkthroughResult(
                summary="Review of the current push.",
                confidence_score=WalkthroughConfidenceScore(
                    score=4, label="Review", reason="Current review"
                ),
            ),
        )

    monkeypatch.setattr(ReviewEngine, "_review_diff_internal", reviewed)
    return SimpleNamespace(state=state, provider=provider, engine=engine, llm=llm, config=config)


async def test_two_review_retarget_and_dedup_preserve_unresolved_summary(replay):
    case = replay
    first = await case.engine.review_pr("https://github.com/example/project/pull/249")
    assert first.comments and case.state.posted[0][0] == OLD_HEAD
    case.state.head = NEW_HEAD
    case.state.threads = [thread(0)]
    second = await case.engine.review_pr("https://github.com/example/project/pull/249")
    assert second.comments == []
    assert [posted[:2] for posted in case.state.posted] == [(OLD_HEAD, 1), (NEW_HEAD, 0)]
    assert "No issues found" not in case.state.posted[-1][2]
    assert case.state.posted[-1][2] == (
        "No new findings in this review. 1 earlier review thread remains unresolved."
    )
    assert first.formal_review_score == second.formal_review_score == 4
    case.llm.complete.assert_not_awaited()
    case.provider.get_all_bot_threads.assert_awaited_with(case.engine._pr_info, None)


@pytest.mark.parametrize(
    "active,resolved,outdated",
    [(0, 0, 0), (1, 0, 0), (2, 1, 1), (4, 2, 3), (0, 1, 0), (0, 0, 1), (0, 3, 4)],
)
async def test_only_surviving_current_threads_change_zero_new_summary(
    replay, active, resolved, outdated
):
    case = replay
    case.state.head = NEW_HEAD
    case.state.calls = 1
    case.state.threads = (
        [thread(i) for i in range(active)]
        + [thread(100 + i, resolved=True) for i in range(resolved)]
        + [thread(200 + i, outdated=True) for i in range(outdated)]
    )
    result = await case.engine.review_pr("https://github.com/example/project/pull/249")
    assert result.comments == []
    if active:
        assert "No issues found" not in result.summary
        assert f"{active} earlier review " in result.summary
        assert result.summary.endswith("unresolved.")
    else:
        assert result.summary == "No issues found."
    expected_score = 3 if active >= 3 else 4 if active else 5
    assert result.formal_review_score == expected_score
    assert case.state.posted[-1][1] == 0


async def test_summary_disabled_remains_disabled_with_open_feedback(replay):
    case = replay
    case.config.review.include_summary = False
    case.state.head = NEW_HEAD
    case.state.calls = 1
    case.state.threads = [thread(0)]
    result = await case.engine.review_pr("https://github.com/example/project/pull/249")
    assert result.comments == [] and result.summary == ""
    assert result.formal_review_score == 4
