"""Tests for review engine."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mira.config import MiraConfig
from mira.core import engine as engine_mod
from mira.core.diff_parser import parse_diff
from mira.core.engine import (
    ReviewEngine,
    _clamp_confidence_to_findings,
    _diff_line_map,
    _drop_orphan_key_issues,
    _drop_unanchorable_comments,
    _restrict_diff_to_paths,
    _security_relevant_files,
)
from mira.core.threads import _extract_sections
from mira.exceptions import ProviderError
from mira.llm.provider import LLMProvider
from mira.models import (
    WALKTHROUGH_MARKER,
    FileChangeType,
    FileDiff,
    KeyIssue,
    PRInfo,
    ReviewChunk,
    ReviewComment,
    ReviewResult,
    Severity,
    UnresolvedThread,
    WalkthroughConfidenceScore,
    WalkthroughResult,
)


def _empty_filediff(path: str) -> FileDiff:
    return FileDiff(
        path=path,
        change_type=FileChangeType.MODIFIED,
        language="",
        added_lines=0,
        deleted_lines=0,
        hunks=[],
    )


class TestSecurityFileFilter:
    """The security pass narrows its input so the LLM isn't drowned in non-code files."""

    def test_drops_migrations_specs_styles_lockfiles(self):
        files = [
            _empty_filediff("app/controllers/embed_controller.rb"),
            _empty_filediff("app/assets/javascripts/embed.js"),
            _empty_filediff("db/migrate/20131217174004_create_topic_embeds.rb"),
            _empty_filediff("spec/controllers/embed_controller_spec.rb"),
            _empty_filediff("app/assets/stylesheets/embed.css.scss"),
            _empty_filediff("Gemfile.lock"),
            _empty_filediff("CHANGELOG.md"),
        ]
        keep = [k.path for k in _security_relevant_files(files)]
        assert "app/controllers/embed_controller.rb" in keep
        assert "app/assets/javascripts/embed.js" in keep
        # Migrations are no longer stripped — DDL can contain security-relevant logic.
        assert "db/migrate/20131217174004_create_topic_embeds.rb" in keep
        assert all("spec/" not in p for p in keep)
        assert all(not p.endswith(".scss") for p in keep)
        assert all(not p.endswith(".lock") for p in keep)
        assert all(not p.endswith(".md") for p in keep)

    def test_drops_test_files_by_suffix(self):
        files = [
            _empty_filediff("src/auth.go"),
            _empty_filediff("src/auth_test.go"),
            _empty_filediff("src/auth.test.ts"),
            _empty_filediff("src/login.spec.tsx"),
        ]
        keep = [k.path for k in _security_relevant_files(files)]
        assert keep == ["src/auth.go"]

    def test_keeps_app_code_unchanged(self):
        files = [
            _empty_filediff("src/middleware.py"),
            _empty_filediff("api/views.py"),
            _empty_filediff("frontend/login.tsx"),
        ]
        keep = [k.path for k in _security_relevant_files(files)]
        assert keep == ["src/middleware.py", "api/views.py", "frontend/login.tsx"]


_WALKTHROUGH_LLM_RESPONSE = json.dumps(
    {
        "summary": "PR walkthrough summary.",
        "change_groups": [
            {
                "label": "Core",
                "files": [
                    {"path": "src/utils.py", "change_type": "added", "description": "New utils"},
                ],
            },
        ],
        "sequence_diagram": None,
    }
)


@pytest.fixture
def mock_llm(sample_llm_response_text: str) -> LLMProvider:
    llm = MagicMock(spec=LLMProvider)
    # No tool calls: the agentic loop exits and the forced review runs.
    llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
    # Tool-calling methods used by engine
    llm.walkthrough = AsyncMock(return_value=_WALKTHROUGH_LLM_RESPONSE)
    llm.review = AsyncMock(return_value=sample_llm_response_text)

    async def _tool_call(messages, tools, temperature=None, force_tool=None):
        tool = force_tool or tools[0]["function"]["name"]
        if tool == "submit_review":
            # Security and dependency passes: a clean, empty submission, so
            # they complete instead of being recorded as failed passes.
            return (
                '{"comments": [], "key_issues": [], "summary": "", '
                '"metadata": {"reviewed_files": 0}}'
            )
        # Self-critique and anything else stay unscripted: the engine keeps
        # the drafted comments when the critic call fails.
        raise RuntimeError(f"{tool} is not scripted in this fixture")

    llm.complete_with_tools = AsyncMock(side_effect=_tool_call)
    # Legacy JSON-mode method used by verify_fixes, summarization
    llm.complete = AsyncMock(return_value=sample_llm_response_text)
    llm.count_tokens = MagicMock(return_value=100)
    llm.usage = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
    return llm


@pytest.fixture
def mock_provider(sample_diff_text: str) -> AsyncMock:
    provider = AsyncMock()
    provider.get_pr_info.return_value = PRInfo(
        title="Test PR",
        description="Test description",
        base_branch="main",
        head_branch="feature",
        url="https://github.com/test/repo/pull/1",
        number=1,
        owner="test",
        repo="repo",
    )
    provider.get_pr_diff.return_value = sample_diff_text
    provider.post_review = AsyncMock()
    provider.post_comment = AsyncMock()
    provider.find_bot_comment = AsyncMock(return_value=None)
    provider.update_comment = AsyncMock()
    provider.get_unresolved_bot_threads = AsyncMock(return_value=[])
    return provider


class TestReviewEngine:
    @pytest.mark.asyncio
    async def test_review_diff(self, mock_llm: LLMProvider, sample_diff_text: str):
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm)
        result = await engine.review_diff(sample_diff_text)

        assert result.reviewed_files > 0
        assert result.summary != ""
        # walkthrough + review via tool calling
        mock_llm.walkthrough.assert_called_once()
        mock_llm.review.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_walkthrough_does_not_run_review_passes(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock, sample_diff_text: str
    ):
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)

        result = await engine.generate_walkthrough(
            parse_diff(sample_diff_text).files,
            pr_title="Test PR",
            pr_description="Describe the existing changes",
        )

        assert result is not None
        assert result.summary == "PR walkthrough summary."
        mock_llm.walkthrough.assert_awaited_once()
        mock_llm.review.assert_not_awaited()
        mock_llm.complete_agentic.assert_not_awaited()
        mock_llm.complete_with_tools.assert_not_awaited()
        mock_llm.complete.assert_not_awaited()
        mock_provider.post_review.assert_not_awaited()
        mock_provider.post_comment.assert_not_awaited()
        mock_provider.update_comment.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("walkthrough_ok", [True, False])
    async def test_zero_finding_review_publishes_pinned_score(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock, walkthrough_ok: bool
    ):
        head = "a" * 40
        walkthrough = json.loads(_WALKTHROUGH_LLM_RESPONSE)
        walkthrough["confidence_score"] = {"score": 4, "label": "Safe", "reason": "Small change"}
        mock_llm.walkthrough.return_value = json.dumps(walkthrough)
        mock_provider.get_all_bot_threads.return_value = []
        mock_provider.get_pr_info.return_value.head_sha = head
        mock_llm.review.return_value = '{"comments": [], "summary": "No findings"}'
        if not walkthrough_ok:
            mock_llm.walkthrough.side_effect = RuntimeError("model unavailable")
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)

        result = await engine.review_pr("https://github.com/test/repo/pull/1")

        mock_provider.post_review.assert_awaited_once()
        assert mock_provider.post_review.await_args.args[0].head_sha == head
        assert mock_provider.post_review.await_args.args[1] is result
        assert result.comments == []
        expected = "5" if walkthrough_ok else "none"
        assert result.score_block(head).endswith(f"<!-- mira-score sha={head} score={expected} -->")
        bodies = [call.args[1] for call in mock_provider.post_comment.await_args_list]
        bodies.extend(call.args[2] for call in mock_provider.update_comment.await_args_list)
        in_progress = [body for body in bodies if "Code review in progress" in body]
        assert all("<!-- mira-score " not in body for body in in_progress)
        assert all("Confidence:" not in body for body in in_progress)
        if walkthrough_ok:
            assert any(body.endswith(result.score_block(head)) for body in bodies)

    @pytest.mark.asyncio
    async def test_score_publication_error_preserves_completed_review(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock, tmp_path, monkeypatch
    ):
        from mira.dashboard.db import AppDatabase
        from mira.index.store import IndexStore

        monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
        monkeypatch.delenv("DATABASE_URL", raising=False)
        info = mock_provider.get_pr_info.return_value
        info.head_sha = "a" * 40
        mock_provider.start_check_run.return_value = 17
        error = ProviderError("GitHub unavailable")
        mock_provider.post_review.side_effect = [error, []]
        result = ReviewResult(
            reviewed_files=1,
            reviewed_paths=["src/utils.py"],
            total_paths=["src/utils.py"],
            walkthrough=WalkthroughResult(
                summary="Existing review",
                confidence_score=WalkthroughConfidenceScore(4, "Safe", "Small change"),
            ),
        )
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        engine._review_diff_internal = AsyncMock(return_value=result)

        with closing(AppDatabase(str(tmp_path / "app.db"), admin_password="test")) as app_db:
            monkeypatch.setattr("mira.dashboard.api._app_db", app_db)
            with pytest.raises(ProviderError) as raised:
                await engine.review_pr(info.url)

            assert raised.value is error
            progress = app_db.get_pr_review_progress(info.owner, info.repo, info.number)
            assert progress is not None
            assert progress.reviewed_paths == ["src/utils.py"]
            assert progress.skipped_paths == []
            assert app_db.get_last_reviewed_sha(info.owner, info.repo, info.number) == info.head_sha

        with closing(IndexStore.open(info.owner, info.repo)) as store:
            (event,) = store.list_review_events_for_pr(info.number)
            assert event.files_reviewed == 1
            assert event.comments_posted == 0
        mock_provider.post_review.assert_awaited_once_with(info, result, bot_name=engine.bot_name)
        assert result.formal_review_score == 5
        mock_provider.finish_check_run.assert_awaited_once()
        check = mock_provider.finish_check_run.await_args
        assert check.args == (info, 17, "failure")
        assert check.kwargs["title"] == "Code Review Publication Failed"

    @pytest.mark.asyncio
    async def test_inline_publication_error_preserves_the_completed_score(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock, sample_diff_text: str
    ):
        info = mock_provider.get_pr_info.return_value
        info.head_sha = "a" * 40
        mock_provider.start_check_run.return_value = 17
        cause = ConnectionError("GitHub disconnected")
        error = ProviderError("GitHub unavailable")
        error.__cause__ = cause
        mock_provider.post_review.side_effect = [error, []]
        file = parse_diff(sample_diff_text).files[0]
        finding = ReviewComment(
            path=file.path,
            line=file.hunks[0].target_start,
            end_line=None,
            severity=Severity.WARNING,
            category="bug",
            title="Test finding",
            body="Describe the finding.",
            confidence=0.9,
        )
        result = ReviewResult(
            comments=[finding],
            reviewed_files=1,
            reviewed_paths=[file.path],
            total_paths=[file.path],
            walkthrough=WalkthroughResult(
                summary="Review completed",
                confidence_score=WalkthroughConfidenceScore(4, "Safe", "Small change"),
            ),
        )
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        engine._review_diff_internal = AsyncMock(return_value=result)

        with pytest.raises(ProviderError) as raised:
            await engine.review_pr(info.url)

        assert raised.value is error
        assert raised.value.__cause__ is cause
        mock_provider.post_review.assert_awaited_once_with(info, result, bot_name=engine.bot_name)
        assert result.comments == [finding]
        assert result.formal_review_score == 4
        assert mock_provider.post_comment.await_args.args[1].endswith(
            result.score_block(info.head_sha)
        )
        mock_provider.finish_check_run.assert_awaited_once()
        check = mock_provider.finish_check_run.await_args
        assert check.args == (info, 17, "failure")
        assert check.kwargs["title"] == "Code Review Publication Failed"

    @pytest.mark.asyncio
    async def test_cancelled_review_does_not_publish_a_failed_score(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        import asyncio

        mock_provider.get_pr_info.return_value.head_sha = "a" * 40
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        engine._review_pr = AsyncMock(side_effect=asyncio.CancelledError())

        with pytest.raises(asyncio.CancelledError):
            await engine.review_pr("https://github.com/test/repo/pull/1")

        mock_provider.post_review.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_review_pr(self, mock_llm: LLMProvider, mock_provider: AsyncMock):
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        await engine.review_pr("https://github.com/test/repo/pull/1")

        mock_provider.get_pr_info.assert_called_once()
        mock_provider.get_pr_diff.assert_called_once()
        # Should post review since there are comments
        mock_provider.post_review.assert_called_once()

    @pytest.mark.asyncio
    async def test_walkthrough_retries_corrupted_response(
        self, mock_provider: AsyncMock, sample_diff_text: str
    ):
        """A corrupted walkthrough LLM response (invalid JSON tool-call args)
        is retried up to 3 times instead of dropping the walkthrough."""
        llm = MagicMock(spec=LLMProvider)
        # No tool calls: the agentic loop exits and the forced review runs.
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        responses = [
            "NOT VALID JSON {{{",  # corrupted tool-call arguments
            '{"summary": "ok", "change_groups": []}',
        ]
        llm.walkthrough = AsyncMock(side_effect=responses)
        llm.review = AsyncMock(
            return_value=json.dumps(
                {"comments": [], "summary": "ok", "metadata": {"reviewed_files": 1}}
            )
        )
        llm.complete = AsyncMock(return_value="{}")
        llm.count_tokens = MagicMock(return_value=100)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        engine = ReviewEngine(config=MiraConfig(), llm=llm, provider=mock_provider)
        result = await engine.review_diff(sample_diff_text)

        assert llm.walkthrough.await_count == 2
        assert result.walkthrough is not None
        assert result.walkthrough.summary == "ok"

    @pytest.mark.asyncio
    async def test_walkthrough_gives_up_after_max_attempts(
        self, mock_provider: AsyncMock, sample_diff_text: str
    ):
        """All 3 walkthrough attempts failing leaves walkthrough=None but the
        review itself still completes."""
        llm = MagicMock(spec=LLMProvider)
        # No tool calls: the agentic loop exits and the forced review runs.
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.walkthrough = AsyncMock(return_value="NOT VALID JSON {{{")
        llm.review = AsyncMock(
            return_value=json.dumps(
                {"comments": [], "summary": "ok", "metadata": {"reviewed_files": 1}}
            )
        )
        llm.complete = AsyncMock(return_value="{}")
        llm.count_tokens = MagicMock(return_value=100)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        engine = ReviewEngine(config=MiraConfig(), llm=llm, provider=mock_provider)
        result = await engine.review_diff(sample_diff_text)

        assert llm.walkthrough.await_count == 3
        assert result.walkthrough is None
        assert result.reviewed_files > 0

    @pytest.mark.asyncio
    async def test_no_post_when_no_comments(self, mock_provider: AsyncMock):
        llm = MagicMock(spec=LLMProvider)
        # No tool calls: the agentic loop exits and the forced review runs.
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        no_comments = json.dumps(
            {
                "comments": [],
                "summary": "All good!",
                "metadata": {"reviewed_files": 1},
            }
        )
        llm.review = AsyncMock(return_value=no_comments)
        llm.walkthrough = AsyncMock(return_value=_WALKTHROUGH_LLM_RESPONSE)
        llm.complete = AsyncMock(return_value=no_comments)
        llm.count_tokens = MagicMock(return_value=100)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        engine = ReviewEngine(config=MiraConfig(), llm=llm, provider=mock_provider)
        await engine.review_pr("https://github.com/test/repo/pull/1")

        mock_provider.post_review.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_diff(self, mock_llm: LLMProvider):
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm)
        result = await engine.review_diff("")
        assert result.reviewed_files == 0
        mock_llm.review.assert_not_called()

    @pytest.mark.asyncio
    async def test_audit_records_drafted_counts(self, mock_llm: LLMProvider, sample_diff_text: str):
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm)
        result = await engine.review_diff(sample_diff_text)
        drafted = [e for e in result.audit if e.get("stage") == "drafted"]
        assert drafted, "expected per-chunk drafted entries in the audit trail"
        assert any(e["chunk"] == "security" for e in drafted)

    @pytest.mark.asyncio
    async def test_review_pr_without_provider_raises(self, mock_llm: LLMProvider):
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm)
        with pytest.raises(RuntimeError, match="provider is required"):
            await engine.review_pr("https://github.com/test/repo/pull/1")

    @pytest.mark.asyncio
    async def test_noise_filtering_applied(self, sample_diff_text: str):
        """Verify that noise filtering reduces comments."""
        llm = MagicMock(spec=LLMProvider)
        # No tool calls: the agentic loop exits and the forced review runs.
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.count_tokens = MagicMock(return_value=100)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        # Return many low-confidence comments
        low_confidence_response = json.dumps(
            {
                "comments": [
                    {
                        "path": "src/utils.py",
                        "line": i,
                        "severity": "nitpick",
                        "category": "style",
                        "title": f"Style issue {i}",
                        "body": "Minor style concern",
                        "confidence": 0.3,
                    }
                    for i in range(1, 11)
                ],
                "summary": "Many minor issues",
                "metadata": {"reviewed_files": 1},
            }
        )
        llm.review = AsyncMock(return_value=low_confidence_response)
        llm.walkthrough = AsyncMock(return_value=_WALKTHROUGH_LLM_RESPONSE)
        llm.complete = AsyncMock(return_value=low_confidence_response)

        config = MiraConfig()
        engine = ReviewEngine(config=config, llm=llm)
        result = await engine.review_diff(sample_diff_text)

        # All comments have confidence 0.3 < default threshold 0.7
        assert len(result.comments) == 0

    @pytest.mark.asyncio
    async def test_diff_files_passed_to_convert(self, mock_llm: LLMProvider, sample_diff_text: str):
        """Fix 1: convert_to_review_comments receives diff_files for existing_code validation."""
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm)

        with patch(
            "mira.core.engine.convert_to_review_comments",
            wraps=__import__(
                "mira.llm.response_parser", fromlist=["convert_to_review_comments"]
            ).convert_to_review_comments,
        ) as mock_convert:
            await engine.review_diff(sample_diff_text)
            assert mock_convert.call_count >= 1
            # Verify diff_files kwarg was passed (not None)
            _, kwargs = mock_convert.call_args
            assert "diff_files" in kwargs
            assert kwargs["diff_files"] is not None
            assert len(kwargs["diff_files"]) > 0

    @pytest.mark.asyncio
    async def test_chunk_parse_error_continues(self, sample_diff_text: str):
        """Fix 2: A ResponseParseError in one chunk doesn't discard other chunks."""
        good_response = json.dumps(
            {
                "comments": [
                    {
                        "path": "src/utils.py",
                        "line": 9,
                        "severity": "warning",
                        "category": "security",
                        "title": "Shell injection",
                        "body": "Using shell=True is dangerous.",
                        "confidence": 0.95,
                    }
                ],
                "summary": "Found issues.",
                "metadata": {"reviewed_files": 1},
            }
        )

        review_call_count = 0

        async def _review_side_effect(messages):
            nonlocal review_call_count
            review_call_count += 1
            if review_call_count == 1:
                return good_response  # first review chunk
            # Subsequent calls return garbage that will fail parsing
            return "NOT VALID JSON {{{"

        llm = MagicMock(spec=LLMProvider)

        # No tool calls: the agentic loop exits and the forced review runs.

        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.count_tokens = MagicMock(return_value=50)
        llm.walkthrough = AsyncMock(
            return_value=json.dumps({"summary": "walkthrough", "change_groups": []})
        )
        llm.review = AsyncMock(side_effect=_review_side_effect)
        llm.complete = AsyncMock(return_value=good_response)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        # Force two chunks by setting a very low token limit
        config = MiraConfig()
        config.llm.max_context_tokens = 100
        config.filter.confidence_threshold = 0.0

        engine = ReviewEngine(config=config, llm=llm)
        result = await engine.review_diff(sample_diff_text)

        # Should still have comments from the successful chunk
        assert result.reviewed_files > 0
        # The pipeline completed without raising

    @pytest.mark.asyncio
    async def test_max_diff_size_truncates(self, mock_llm: LLMProvider, sample_diff_text: str):
        """Fix 4: Diffs exceeding max_diff_size are truncated."""
        config = MiraConfig()
        config.review.max_diff_size = 50  # Very small limit

        engine = ReviewEngine(config=config, llm=mock_llm)
        # Should not raise — truncation is graceful
        result = await engine.review_diff(sample_diff_text)
        # With a 50-char truncation the diff likely has no parseable files
        assert result is not None

    @pytest.mark.asyncio
    async def test_max_diff_size_skips_low_priority_files(self, mock_llm: LLMProvider):
        """When the diff exceeds the size cap, low-priority files get skipped
        (not silently truncated mid-hunk) and recorded in result.skipped_paths
        so the walkthrough banner can surface them."""
        # Build two files with substantial hunks so the per-hunk size matters.
        # Use a low priority + high priority pair so we can verify priority
        # determines who gets dropped.
        big_hunk = "+" + "x" * 500 + "\n"
        sensitive = (
            "diff --git a/src/auth/jwt.py b/src/auth/jwt.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n+++ b/src/auth/jwt.py\n"
            "@@ -0,0 +1,1 @@\n" + big_hunk
        )
        readme = (
            "diff --git a/notes.txt b/notes.txt\n"
            "new file mode 100644\n"
            "--- /dev/null\n+++ b/notes.txt\n"
            "@@ -0,0 +1,1 @@\n" + big_hunk
        )
        big_diff = sensitive + readme

        config = MiraConfig()
        # Cap small enough that only one file fits.
        config.review.max_diff_size = 600
        config.filter.confidence_threshold = 0.0

        engine = ReviewEngine(config=config, llm=mock_llm)
        result = await engine.review_diff(big_diff)

        # The auth file is sensitive → priority-ranked first → reviewed.
        # The notes file is low-priority → skipped.
        assert result.reviewed_files == 1
        assert "src/auth/jwt.py" in result.reviewed_paths
        assert "notes.txt" in result.skipped_paths

    @pytest.mark.asyncio
    async def test_include_summary_false(self, mock_llm: LLMProvider, sample_diff_text: str):
        """Fix 4: When include_summary is False, summary is empty."""
        config = MiraConfig()
        config.review.include_summary = False

        engine = ReviewEngine(config=config, llm=mock_llm)
        result = await engine.review_diff(sample_diff_text)
        assert result.summary == ""

    @pytest.mark.asyncio
    async def test_include_summary_true_default(self, mock_llm: LLMProvider, sample_diff_text: str):
        """Fix 4: Default include_summary=True produces a non-empty summary."""
        config = MiraConfig()
        assert config.review.include_summary is True

        engine = ReviewEngine(config=config, llm=mock_llm)
        result = await engine.review_diff(sample_diff_text)
        assert result.summary != ""

    @pytest.mark.asyncio
    async def test_walkthrough_enabled(self, mock_llm: LLMProvider, sample_diff_text: str):
        """Walkthrough is generated when enabled (default)."""
        config = MiraConfig()
        assert config.review.walkthrough is True

        engine = ReviewEngine(config=config, llm=mock_llm)
        result = await engine.review_diff(sample_diff_text)
        assert result.walkthrough is not None
        assert isinstance(result.walkthrough, WalkthroughResult)
        assert result.walkthrough.summary != ""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("enabled", [False, True])
    @pytest.mark.parametrize("retry", [False, True])
    @pytest.mark.parametrize("mode", ["diff", "pr"])
    async def test_walkthrough_diagram_setting_is_enforced(
        self, mock_llm, mock_provider, sample_diff_text, enabled, retry, mode
    ):
        response = json.loads(_WALKTHROUGH_LLM_RESPONSE)
        response["sequence_diagram"] = 'graph LR\n  a["Input"] --> b["Output"]'
        raw = json.dumps(response)
        mock_llm.walkthrough.side_effect = ["{}", raw] if retry else [raw]
        mock_provider.get_all_bot_threads.return_value = []
        mock_provider.find_bot_comment.return_value = 42
        config = MiraConfig()
        config.review.walkthrough_sequence_diagram = enabled
        config.review.security_pass = False
        config.review.self_critique = False
        config.review.include_summary = False
        config.review.code_context = False
        config.review.overlap.enabled = False
        engine = ReviewEngine(config=config, llm=mock_llm, provider=mock_provider)

        result = (
            await engine.review_diff(sample_diff_text)
            if mode == "diff"
            else await engine.review_pr("https://github.com/test/repo/pull/1")
        )

        assert result.walkthrough is not None
        assert result.walkthrough.summary == response["summary"]
        assert result.walkthrough.sequence_diagram == (
            response["sequence_diagram"] if enabled else None
        )
        assert ("```mermaid" in result.walkthrough.to_markdown()) is enabled
        assert mock_llm.walkthrough.await_count == (2 if retry else 1)
        if mode == "pr":
            bodies = [call.args[2] for call in mock_provider.update_comment.call_args_list]
            progress = [body for body in bodies if "Code review in progress" in body]
            assert progress
            assert all(("```mermaid" in body) is enabled for body in progress)
            assert "Code review in progress" not in bodies[-1]
            assert ("```mermaid" in bodies[-1]) is enabled

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_response", ["{}", '{"summary":"Changes.</invoke>"}'])
    async def test_walkthrough_retries_invalid_content(
        self, mock_llm: LLMProvider, sample_diff_text: str, bad_response: str
    ):
        mock_llm.walkthrough.side_effect = [bad_response, _WALKTHROUGH_LLM_RESPONSE]
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm)

        result = await engine.review_diff(sample_diff_text)

        assert result.walkthrough is not None
        assert result.walkthrough.summary == "PR walkthrough summary."
        assert mock_llm.walkthrough.await_count == 2
        retry_messages = mock_llm.walkthrough.call_args.args[0]
        assert retry_messages[-1]["role"] == "user"
        # The correction names the problem and the mandatory fields.
        assert "non-empty `summary`" in retry_messages[-1]["content"]
        assert "`confidence_score`" in retry_messages[-1]["content"]
        assert result.reviewed_files > 0

    @pytest.mark.asyncio
    async def test_walkthrough_gets_two_corrective_retries(
        self, mock_llm: LLMProvider, sample_diff_text: str
    ):
        """A model that drops the summary twice in a row still gets a third chance."""
        mock_llm.walkthrough.side_effect = [
            "{}",
            '{"change_groups": []}',
            _WALKTHROUGH_LLM_RESPONSE,
        ]
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm)

        result = await engine.review_diff(sample_diff_text)

        assert result.walkthrough is not None
        assert mock_llm.walkthrough.await_count == 3

    @pytest.mark.asyncio
    async def test_invalid_walkthrough_finalizes_placeholder_with_notice(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        mock_llm.walkthrough.return_value = "{}"
        mock_provider.find_bot_comment.return_value = 42
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)

        result = await engine.review_pr("https://github.com/owner/repo/pull/42")

        # First call plus two corrective retries, then the review goes on without it.
        assert mock_llm.walkthrough.await_count == 3
        assert result.walkthrough is None
        assert result.reviewed_files > 0
        bodies = [c.args[2] for c in mock_provider.update_comment.call_args_list]
        assert any("Walkthrough was not generated." in body for body in bodies)
        assert not any("files reviewed" in body for body in bodies)

    @pytest.mark.asyncio
    async def test_walkthrough_disabled(self, sample_llm_response_text: str, sample_diff_text: str):
        """Walkthrough is skipped when disabled."""
        llm = MagicMock(spec=LLMProvider)
        # No tool calls: the agentic loop exits and the forced review runs.
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.review = AsyncMock(return_value=sample_llm_response_text)
        llm.walkthrough = AsyncMock(return_value=_WALKTHROUGH_LLM_RESPONSE)
        llm.complete = AsyncMock(return_value=sample_llm_response_text)
        llm.count_tokens = MagicMock(return_value=100)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        config = MiraConfig()
        config.review.walkthrough = False

        engine = ReviewEngine(config=config, llm=llm)
        result = await engine.review_diff(sample_diff_text)
        assert result.walkthrough is None
        # No walkthrough call
        llm.walkthrough.assert_not_called()

    @pytest.mark.asyncio
    async def test_walkthrough_failure_continues(
        self, sample_llm_response_text: str, sample_diff_text: str
    ):
        """Walkthrough failure does not block the review."""
        llm = MagicMock(spec=LLMProvider)
        # No tool calls: the agentic loop exits and the forced review runs.
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.walkthrough = AsyncMock(side_effect=RuntimeError("LLM exploded"))
        llm.review = AsyncMock(return_value=sample_llm_response_text)
        llm.complete = AsyncMock(return_value=sample_llm_response_text)
        llm.count_tokens = MagicMock(return_value=100)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        config = MiraConfig()
        engine = ReviewEngine(config=config, llm=llm)
        result = await engine.review_diff(sample_diff_text)

        # Walkthrough failed but review still succeeded
        assert result.walkthrough is None
        assert result.reviewed_files > 0

    @pytest.mark.asyncio
    async def test_walkthrough_posted_before_review(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """Walkthrough placeholder + update happen before inline review posts."""
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        await engine.review_pr("https://github.com/test/repo/pull/1")

        # Placeholder post + final walkthrough post (find_bot_comment mocked to None)
        assert mock_provider.post_comment.call_count >= 1
        mock_provider.post_review.assert_called_once()

    def _comment(self, severity: Severity) -> ReviewComment:
        return ReviewComment(
            path="x.py",
            line=1,
            end_line=None,
            severity=severity,
            category="other",
            title="t",
            body="b",
            confidence=0.9,
        )

    def test_clamp_blocker_forces_score_two(self):
        wt = WalkthroughResult(
            confidence_score=WalkthroughConfidenceScore(
                score=5,
                label="Safe",
                reason="looks fine",
            ),
        )
        _clamp_confidence_to_findings(wt, [self._comment(Severity.BLOCKER)])
        assert wt.confidence_score.score == 2
        assert wt.confidence_score.label == "Do not merge"
        assert "1 blocker" in wt.confidence_score.reason

    def test_clamp_many_warnings_forces_score_three(self):
        wt = WalkthroughResult(
            confidence_score=WalkthroughConfidenceScore(
                score=5,
                label="Safe",
                reason="looks fine",
            ),
        )
        _clamp_confidence_to_findings(
            wt,
            [self._comment(Severity.WARNING) for _ in range(3)],
        )
        assert wt.confidence_score.score == 3
        assert wt.confidence_score.label == "Needs review"

    def test_clamp_does_not_raise_score(self):
        wt = WalkthroughResult(
            confidence_score=WalkthroughConfidenceScore(
                score=1,
                label="Major concerns",
                reason="existing",
            ),
        )
        _clamp_confidence_to_findings(wt, [])
        # No findings and LLM already scored low → leave as-is.
        assert wt.confidence_score.score == 1
        assert wt.confidence_score.label == "Major concerns"

    def test_clamp_no_comments_says_no_issues(self):
        wt = WalkthroughResult(
            confidence_score=WalkthroughConfidenceScore(
                score=4,
                label="Safe with minor fixes",
                reason="well tested",
            ),
        )
        _clamp_confidence_to_findings(wt, [])
        # Nothing survived filtering/self-critique: recompute from what posted.
        assert wt.confidence_score.label == "No issues to flag"
        assert wt.confidence_score.score == 5
        assert wt.confidence_score.reason == "No issues found in the reviewed changes."

    def test_clamp_comments_keep_llm_label(self):
        wt = WalkthroughResult(
            confidence_score=WalkthroughConfidenceScore(
                score=4,
                label="Safe with minor fixes",
                reason="r",
            ),
        )
        _clamp_confidence_to_findings(wt, [self._comment(Severity.SUGGESTION)])
        assert wt.confidence_score.label == "Safe with minor fixes"

    def test_clamp_blocker_beats_warnings(self):
        wt = WalkthroughResult(
            confidence_score=WalkthroughConfidenceScore(
                score=4,
                label="Safe with fixes",
                reason="r",
            ),
        )
        comments = [
            self._comment(Severity.BLOCKER),
            self._comment(Severity.WARNING),
            self._comment(Severity.WARNING),
            self._comment(Severity.WARNING),
        ]
        _clamp_confidence_to_findings(wt, comments)
        # Blocker rule wins — score should be 2, not 3.
        assert wt.confidence_score.score == 2
        assert "1 blocker" in wt.confidence_score.reason

    def test_clamp_no_op_when_findings_match(self):
        wt = WalkthroughResult(
            confidence_score=WalkthroughConfidenceScore(
                score=2,
                label="Major concerns",
                reason="original",
            ),
        )
        _clamp_confidence_to_findings(wt, [self._comment(Severity.BLOCKER)])
        # Already ≤ 2 → don't overwrite the LLM's more detailed reason.
        assert wt.confidence_score.score == 2
        assert wt.confidence_score.reason == "original"

    def test_clamp_no_confidence_score_noop(self):
        wt = WalkthroughResult(confidence_score=None)
        # Should not crash.
        _clamp_confidence_to_findings(wt, [self._comment(Severity.BLOCKER)])
        assert wt.confidence_score is None

    def test_clamp_failed_review_never_says_no_issues(self):
        wt = WalkthroughResult(
            confidence_score=WalkthroughConfidenceScore(score=5, label="Safe", reason="r"),
        )
        _clamp_confidence_to_findings(wt, [], failed_chunks=1, total_chunks=1)
        # Nothing posted because the only chunk failed: that is not a clean PR.
        assert wt.confidence_score.score == 3
        assert wt.confidence_score.label == "Review incomplete"
        assert "could not complete" in wt.confidence_score.reason
        assert "review-rest" in wt.confidence_score.reason

    def test_clamp_partial_failure_caps_score_and_counts_chunks(self):
        wt = WalkthroughResult(
            confidence_score=WalkthroughConfidenceScore(score=5, label="Safe", reason="r"),
        )
        _clamp_confidence_to_findings(
            wt, [self._comment(Severity.SUGGESTION)], failed_chunks=1, total_chunks=3
        )
        assert wt.confidence_score.score == 3
        assert wt.confidence_score.label == "Review incomplete"
        assert "1 of 3 review chunks failed" in wt.confidence_score.reason

    def test_clamp_security_failure_marks_incomplete(self):
        wt = WalkthroughResult(
            confidence_score=WalkthroughConfidenceScore(score=4, label="Safe", reason="r"),
        )
        _clamp_confidence_to_findings(wt, [], security_failed=True)
        assert wt.confidence_score.score == 3
        assert wt.confidence_score.label == "Review incomplete"
        assert "security pass" in wt.confidence_score.reason

    def test_clamp_blocker_beats_failed_chunks(self):
        wt = WalkthroughResult(
            confidence_score=WalkthroughConfidenceScore(score=5, label="Safe", reason="r"),
        )
        _clamp_confidence_to_findings(
            wt, [self._comment(Severity.BLOCKER)], failed_chunks=1, total_chunks=2
        )
        # A known blocker is the stronger statement about the PR.
        assert wt.confidence_score.score == 2
        assert wt.confidence_score.label == "Do not merge"

    def test_clamp_failed_chunks_leave_low_scores_alone(self):
        wt = WalkthroughResult(
            confidence_score=WalkthroughConfidenceScore(
                score=2, label="Major concerns", reason="original"
            ),
        )
        _clamp_confidence_to_findings(wt, [], failed_chunks=1, total_chunks=1)
        # The LLM's design-level concerns live in its reason; keep them.
        assert wt.confidence_score.score == 2
        assert wt.confidence_score.label == "Major concerns"
        assert wt.confidence_score.reason == "original"

    @pytest.mark.asyncio
    async def test_streaming_walkthrough_three_stages(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """End-to-end streaming flow: placeholder → in-progress walkthrough
        → final walkthrough + inline review, in that order."""
        # Simulate GitHub: first lookup returns None (no existing comment),
        # subsequent lookups return the newly-created placeholder ID.
        mock_provider.find_bot_comment = AsyncMock(side_effect=[None, 7, 7, 7, 7])

        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        await engine.review_pr("https://github.com/test/repo/pull/1")

        # 1. One placeholder post.
        mock_provider.post_comment.assert_called_once()
        placeholder_body = mock_provider.post_comment.call_args[0][1]
        assert "Reviewing this PR" in placeholder_body
        assert "<!-- mira-walkthrough -->" in placeholder_body

        # 2. In-progress walkthrough update (the one triggered by the callback)
        #    and 3. final walkthrough update with stats.
        update_bodies = [c[0][2] for c in mock_provider.update_comment.call_args_list]
        assert len(update_bodies) >= 2

        # One of the updates must have "Code review in progress" (in-progress mode)
        in_progress_update = next(
            (b for b in update_bodies if "Code review in progress" in b),
            None,
        )
        assert in_progress_update is not None, "expected an in-progress walkthrough update"
        # The final update must contain stats (review comments count).
        final_update = update_bodies[-1]
        assert "Code review in progress" not in final_update
        assert "PR walkthrough summary" in final_update

        # 4. Inline comments post fires once, at the end.
        mock_provider.post_review.assert_called_once()

    @pytest.mark.asyncio
    async def test_walkthrough_upserts_existing_comment(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """Existing walkthrough comment is edited in place for both the
        placeholder and the final walkthrough — no new comment created."""
        mock_provider.find_bot_comment = AsyncMock(return_value=42)

        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        await engine.review_pr("https://github.com/test/repo/pull/1")

        # Placeholder update + final walkthrough update = 2 edits on comment 42
        assert mock_provider.update_comment.call_count >= 2
        for call in mock_provider.update_comment.call_args_list:
            assert call[0][1] == 42
        mock_provider.post_comment.assert_not_called()

    @pytest.mark.asyncio
    async def test_walkthrough_creates_when_no_existing(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """When no walkthrough comment exists, the placeholder creates one and
        the final walkthrough updates it in place."""
        # Simulate realistic behaviour: initial lookup returns None, a subsequent
        # lookup (after placeholder post) finds the newly-created comment by ID.
        mock_provider.find_bot_comment = AsyncMock(side_effect=[None, 99, 99])

        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        await engine.review_pr("https://github.com/test/repo/pull/1")

        # Exactly one new comment (the placeholder); rest are updates.
        mock_provider.post_comment.assert_called_once()
        assert mock_provider.update_comment.call_count >= 1

    @pytest.mark.asyncio
    async def test_placeholder_finalized_when_walkthrough_post_fails(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """If the final walkthrough can't be posted (e.g. the host rejects the
        body), the placeholder is replaced with a short note rather than left on
        an in-progress state, and the review still completes."""
        mock_provider.find_bot_comment = AsyncMock(return_value=7)
        bodies: list[str] = []

        async def update(pr_info, comment_id, body):  # noqa: ANN001, ANN202
            bodies.append(body)
            if "PR walkthrough summary" in body:
                raise UnicodeEncodeError("utf-8", "\ud83d", 0, 1, "surrogates not allowed")

        mock_provider.update_comment = AsyncMock(side_effect=update)

        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        await engine.review_pr("https://github.com/test/repo/pull/1")

        assert any("PR walkthrough summary" in b for b in bodies), "final walkthrough was tried"
        final = bodies[-1]
        assert "<!-- mira-walkthrough -->" in final
        assert "walkthrough could not be posted" in final
        assert "Reviewing this PR" not in final
        assert "Code review in progress" not in final
        mock_provider.post_review.assert_called_once()

    @pytest.mark.asyncio
    async def test_placeholder_finalized_when_all_files_excluded(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """A diff whose files are all excluded still finalizes the placeholder
        instead of leaving it stuck on 'Reviewing this PR…' (#162)."""
        mock_provider.get_pr_diff.return_value = (
            "diff --git a/poetry.lock b/poetry.lock\n"
            "--- a/poetry.lock\n"
            "+++ b/poetry.lock\n"
            "@@ -1,1 +1,2 @@\n"
            " line\n"
            "+new\n"
        )
        mock_provider.find_bot_comment = AsyncMock(side_effect=[None, 7])

        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        result = await engine.review_pr("https://github.com/test/repo/pull/1")

        assert result.walkthrough is None
        update_bodies = [c[0][2] for c in mock_provider.update_comment.call_args_list]
        assert any("All files matched exclusion rules" in b for b in update_bodies)
        assert not any("Reviewing this PR" in b for b in update_bodies)

    @pytest.mark.asyncio
    async def test_docs_only_pr_posts_nothing(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """A docs-only PR gets no placeholder, walkthrough, review or score."""
        mock_provider.get_pr_diff.return_value = (
            "diff --git a/docs/runbook.md b/docs/runbook.md\n"
            "--- a/docs/runbook.md\n"
            "+++ b/docs/runbook.md\n"
            "@@ -1,1 +1,2 @@\n"
            " line\n"
            "+new\n"
            "diff --git a/README.md b/README.md\n"
            "--- a/README.md\n"
            "+++ b/README.md\n"
            "@@ -1,1 +1,2 @@\n"
            " line\n"
            "+new\n"
        )

        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        result = await engine.review_pr("https://github.com/test/repo/pull/1")

        assert result.skipped_reason == "Docs-only change"
        assert result.score_block("a" * 40).endswith("score=none -->")
        mock_provider.post_comment.assert_not_called()
        mock_provider.update_comment.assert_not_called()
        mock_provider.post_review.assert_not_called()
        mock_llm.complete.assert_not_called()

    @pytest.mark.asyncio
    async def test_agent_file_pr_is_still_reviewed(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """AGENTS.md is agent instructions, not docs: the PR is not skipped."""
        mock_provider.get_pr_diff.return_value = (
            "diff --git a/AGENTS.md b/AGENTS.md\n"
            "--- a/AGENTS.md\n"
            "+++ b/AGENTS.md\n"
            "@@ -1,1 +1,2 @@\n"
            " line\n"
            "+new\n"
        )

        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        result = await engine.review_pr("https://github.com/test/repo/pull/1")

        assert result.skipped_reason != "Docs-only change"

    @pytest.mark.asyncio
    async def test_walkthrough_upsert_failure_does_not_block_review(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """If find_bot_comment raises, the review still completes."""
        mock_provider.find_bot_comment = AsyncMock(side_effect=RuntimeError("API error"))

        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        result = await engine.review_pr("https://github.com/test/repo/pull/1")

        # Review still completed
        mock_provider.post_review.assert_called_once()
        assert result.reviewed_files > 0

    @pytest.mark.asyncio
    async def test_walkthrough_posted_with_summary(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """Final walkthrough markdown contains the summary."""
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        await engine.review_pr("https://github.com/test/repo/pull/1")

        # Collect every comment body sent to GitHub, across posts and updates.
        bodies = [c[0][1] for c in mock_provider.post_comment.call_args_list]
        bodies.extend(c[0][2] for c in mock_provider.update_comment.call_args_list)
        combined = "\n".join(bodies)
        assert "## Mira PR Walkthrough" in combined
        assert "PR walkthrough summary." in combined

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "graph_state", ["indexed", "missing", "unreadable", "invalid_registry"]
    )
    async def test_walkthrough_omits_review_stats_when_no_comments(
        self, mock_provider: AsyncMock, tmp_path, monkeypatch, graph_state
    ):
        """A successful review publishes available graph impact even with no inline findings."""
        from mira import graphify_impact

        graph = tmp_path / "graph.json"
        graph.write_text(
            json.dumps(
                {
                    "nodes": [
                        {"id": "changed", "source_file": "src/utils.py", "community": 1},
                        {"id": "caller", "source_file": "src/caller.py", "community": 2},
                    ],
                    "links": [{"source": "caller", "target": "changed"}],
                }
            )
            if graph_state != "unreadable"
            else "{"
        )
        registry = tmp_path / "registry.json"
        registry.write_text(
            json.dumps(
                ["/repo"]
                if graph_state == "invalid_registry"
                else (
                    {"/repo": {"graph": str(graph), "repo_slug": "test/repo"}}
                    if graph_state != "missing"
                    else {}
                )
            )
        )
        monkeypatch.setattr(graphify_impact, "REGISTRY", registry)
        monkeypatch.setattr(graphify_impact, "_graph_cache", {})
        no_comments_response = json.dumps(
            {
                "comments": [],
                "summary": "All good!",
                "metadata": {"reviewed_files": 1},
            }
        )
        llm = MagicMock(spec=LLMProvider)
        # No tool calls: the agentic loop exits and the forced review runs.
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.walkthrough = AsyncMock(return_value=_WALKTHROUGH_LLM_RESPONSE)
        llm.review = AsyncMock(return_value=no_comments_response)
        llm.complete_with_tools = AsyncMock(return_value=no_comments_response)
        llm.complete = AsyncMock(return_value=no_comments_response)
        llm.count_tokens = MagicMock(return_value=100)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        engine = ReviewEngine(config=MiraConfig(), llm=llm, provider=mock_provider)
        await engine.review_pr("https://github.com/test/repo/pull/1")

        # Walkthrough was posted (placeholder + final) but without review stats
        bodies = [c[0][1] for c in mock_provider.post_comment.call_args_list]
        bodies.extend(c[0][2] for c in mock_provider.update_comment.call_args_list)
        combined = "\n".join(bodies)
        assert "### Review Status" not in combined
        assert "PR walkthrough summary." in combined
        assert ("**Graphify impact:**" in combined) == (graph_state == "indexed")
        if graph_state == "indexed":
            assert "2 graph nodes in 2 communities across 2 files" in combined
        mock_provider.post_review.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_brute_force_resolve_of_outdated_threads(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """Outdated threads are NOT blindly resolved — only LLM-verified ones are."""
        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        await engine.review_pr("https://github.com/test/repo/pull/1")

        mock_provider.resolve_outdated_review_threads.assert_not_called()

    @pytest.mark.asyncio
    async def test_parallel_chunks_share_base_existing(self, sample_diff_text: str):
        """All parallel chunks receive the same base existing_comments (no cross-chunk injection)."""
        chunk_response = json.dumps(
            {
                "comments": [
                    {
                        "path": "src/utils.py",
                        "line": 9,
                        "severity": "warning",
                        "category": "security",
                        "title": "Shell injection risk",
                        "body": "Avoid shell=True.",
                        "confidence": 0.95,
                    }
                ],
                "summary": "Issues found.",
                "metadata": {"reviewed_files": 1},
            }
        )

        llm = MagicMock(spec=LLMProvider)

        # No tool calls: the agentic loop exits and the forced review runs.

        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.count_tokens = MagicMock(return_value=50)
        llm.walkthrough = AsyncMock(return_value=_WALKTHROUGH_LLM_RESPONSE)
        llm.review = AsyncMock(return_value=chunk_response)
        llm.complete = AsyncMock(return_value=chunk_response)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        config = MiraConfig()
        config.llm.max_context_tokens = 100  # Force multiple chunks
        config.filter.confidence_threshold = 0.0

        engine = ReviewEngine(config=config, llm=llm)

        with patch(
            "mira.core.engine.build_review_prompt",
            wraps=__import__(
                "mira.llm.prompts.review", fromlist=["build_review_prompt"]
            ).build_review_prompt,
        ) as mock_build:
            await engine.review_diff(sample_diff_text)

            # Need at least 2 review chunks
            assert mock_build.call_count >= 2, (
                f"Expected >=2 chunk calls, got {mock_build.call_count}"
            )

            # All chunks should get the same existing_comments (None — no real threads)
            for i, call in enumerate(mock_build.call_args_list):
                _, kwargs = call
                assert kwargs.get("existing_comments") is None, (
                    f"Chunk {i + 1} should not receive synthetic cross-chunk comments"
                )

    @pytest.mark.asyncio
    async def test_review_failure_updates_placeholder_comment(
        self,
        mock_provider: AsyncMock,
        sample_diff_text: str,
    ):
        """When _review_diff_internal raises, the placeholder comment is updated
        with a failure message before the exception propagates."""
        llm = MagicMock(spec=LLMProvider)
        # No tool calls: the agentic loop exits and the forced review runs.
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.count_tokens = MagicMock(return_value=50)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        # Provider returns a valid placeholder ID so the update path can fire
        # First call returns None (no existing comment), second returns the new ID
        mock_provider.find_bot_comment = AsyncMock(side_effect=[None, 42])
        mock_provider.post_comment = AsyncMock(return_value=42)
        mock_provider.update_comment = AsyncMock()

        pr_info = PRInfo(
            title="Test PR",
            description="",
            base_branch="main",
            head_branch="feature",
            url="https://github.com/test/repo/pull/1",
            number=1,
            owner="test",
            repo="repo",
            head_sha="a" * 40,
        )
        mock_provider.get_pr_info.return_value = pr_info
        mock_provider.get_pr_diff.return_value = sample_diff_text

        engine = ReviewEngine(config=MiraConfig(), llm=llm, provider=mock_provider)

        # Patch _review_diff_internal to raise directly — bypasses all internal
        # exception swallowing, tests the outer handler in review_pr.
        engine._review_diff_internal = AsyncMock(side_effect=ValueError("LLM broke"))

        with pytest.raises(ValueError, match="LLM broke"):
            await engine.review_pr("https://github.com/test/repo/pull/1")

        # The original exception must propagate
        # But before it did, the placeholder should have been updated
        mock_provider.update_comment.assert_called_once()
        call_args = mock_provider.update_comment.call_args
        assert call_args[0][1] == 42, "must update the placeholder comment by ID"
        body = call_args[0][2]
        assert WALKTHROUGH_MARKER in body
        assert "Code review" in body
        assert "ValueError" in body

        assert body.endswith("<!-- mira-score sha=" + "a" * 40 + " score=none -->")
        assert "Confidence: n/a" in body
        mock_provider.post_review.assert_awaited_once()
        failed_result = mock_provider.post_review.await_args.args[1]
        assert failed_result.formal_review_score is None
        assert failed_result.comments == []

    @pytest.mark.asyncio
    async def test_review_failure_re_renders_walkthrough_without_in_progress(
        self,
        mock_provider: AsyncMock,
        sample_diff_text: str,
    ):
        """When the walkthrough already landed in-progress, a subsequent
        review failure must re-render it without the in-progress banner and
        append the failure notice — not wipe it, not leave it stuck."""
        llm = MagicMock(spec=LLMProvider)
        # No tool calls: the agentic loop exits and the forced review runs.
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.count_tokens = MagicMock(return_value=50)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        mock_provider.find_bot_comment = AsyncMock(side_effect=[None, 42])
        mock_provider.post_comment = AsyncMock(return_value=42)
        mock_provider.update_comment = AsyncMock()

        pr_info = PRInfo(
            title="Test PR",
            description="",
            base_branch="main",
            head_branch="feature",
            url="https://github.com/test/repo/pull/1",
            number=1,
            owner="test",
            repo="repo",
        )
        mock_provider.get_pr_info.return_value = pr_info
        mock_provider.get_pr_diff.return_value = sample_diff_text

        engine = ReviewEngine(config=MiraConfig(), llm=llm, provider=mock_provider)

        async def _raise_after_walkthrough(*args, **kwargs):
            cb = kwargs.get("on_walkthrough_ready")
            wt = WalkthroughResult(summary="Walkthrough summary")
            if cb is not None:
                await cb(wt)
            raise ValueError("LLM broke")

        engine._review_diff_internal = AsyncMock(side_effect=_raise_after_walkthrough)

        with pytest.raises(ValueError, match="LLM broke"):
            await engine.review_pr("https://github.com/test/repo/pull/1")

        # update_comment called twice: once for in-progress, once for failure
        assert mock_provider.update_comment.call_count == 2
        # First call: in-progress banner present
        first_body = mock_provider.update_comment.call_args_list[0][0][2]
        assert "in progress" in first_body.lower()
        # Second call: no in-progress banner, walkthrough content preserved,
        # failure notice appended
        second_body = mock_provider.update_comment.call_args_list[1][0][2]
        assert "in progress" not in second_body.lower()
        assert "Walkthrough summary" in second_body
        assert "<details>" in second_body
        assert "Review failed" in second_body
        assert "ValueError" in second_body


class TestCheckRunLifecycle:
    """`review_pr` starts a check run on the head commit and completes it
    with success/failure (neutral when the walkthrough is missing)."""

    def _engine(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock, *, dry_run: bool = False
    ) -> ReviewEngine:
        return ReviewEngine(
            config=MiraConfig(),
            llm=mock_llm,
            provider=mock_provider,
            dry_run=dry_run,
        )

    @pytest.mark.asyncio
    async def test_review_pr_starts_and_completes_check_run(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        pr_info = await mock_provider.get_pr_info("https://github.com/test/repo/pull/1")
        mock_provider.get_pr_info.return_value = replace(pr_info, head_sha="deadbeef")
        mock_provider.get_all_bot_threads = AsyncMock(return_value=[])
        mock_provider.start_check_run = AsyncMock(return_value=42)

        engine = self._engine(mock_llm, mock_provider)
        await engine.review_pr("https://github.com/test/repo/pull/1")

        mock_provider.start_check_run.assert_awaited_once()
        start_kwargs = mock_provider.start_check_run.await_args.kwargs
        assert start_kwargs["details_url"] == pr_info.url
        assert "In Progress" in start_kwargs["title"]
        mock_provider.finish_check_run.assert_awaited_once()
        finish = mock_provider.finish_check_run.await_args
        assert finish.args[1] == 42
        assert finish.args[2] == "success"
        # The expandable DETAILS section carries the review stats.
        details = finish.kwargs["details"]
        assert "2 files reviewed" in details
        assert "3 comments" in details
        # 1 fixture blocker (eval) + the secrets scanner blocking the
        # hard-coded API key in the fixture diff, leaving 1 warning.
        assert "2 blockers" in details
        assert "1 warning" in details

    @pytest.mark.asyncio
    async def test_review_pr_completes_check_run_with_failure_on_error(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        pr_info = await mock_provider.get_pr_info("https://github.com/test/repo/pull/1")
        mock_provider.get_pr_info.return_value = replace(pr_info, head_sha="deadbeef")
        mock_provider.get_pr_diff.side_effect = RuntimeError("boom")
        mock_provider.start_check_run = AsyncMock(return_value=42)

        engine = self._engine(mock_llm, mock_provider)
        with pytest.raises(RuntimeError, match="boom"):
            await engine.review_pr("https://github.com/test/repo/pull/1")

        mock_provider.finish_check_run.assert_awaited_once()
        finish = mock_provider.finish_check_run.await_args
        assert finish.args[1] == 42
        assert finish.args[2] == "failure"
        # No result on a failed review → nothing to show in DETAILS.
        assert finish.kwargs["details"] == ""

    @pytest.mark.asyncio
    async def test_review_pr_dry_run_skips_check_runs(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        pr_info = await mock_provider.get_pr_info("https://github.com/test/repo/pull/1")
        mock_provider.get_pr_info.return_value = replace(pr_info, head_sha="deadbeef")
        mock_provider.post_review = AsyncMock()

        engine = self._engine(mock_llm, mock_provider, dry_run=True)
        await engine.review_pr("https://github.com/test/repo/pull/1")

        mock_provider.start_check_run.assert_not_awaited()
        mock_provider.finish_check_run.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_review_pr_completes_check_run_neutral_without_walkthrough(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """A completed review whose walkthrough is missing → neutral, not failure."""
        pr_info = await mock_provider.get_pr_info("https://github.com/test/repo/pull/1")
        mock_provider.get_pr_info.return_value = replace(pr_info, head_sha="deadbeef")
        mock_provider.get_all_bot_threads = AsyncMock(return_value=[])
        mock_provider.start_check_run = AsyncMock(return_value=42)
        mock_llm.walkthrough = AsyncMock(side_effect=RuntimeError("walkthrough down"))

        engine = self._engine(mock_llm, mock_provider)
        result = await engine.review_pr("https://github.com/test/repo/pull/1")

        assert result is not None
        mock_provider.finish_check_run.assert_awaited_once()
        assert mock_provider.finish_check_run.await_args.args[2] == "neutral"

    @pytest.mark.asyncio
    async def test_review_pr_disabled_walkthrough_not_neutral(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """A disabled (not failed) missing walkthrough is a plain success."""
        pr_info = await mock_provider.get_pr_info("https://github.com/test/repo/pull/1")
        mock_provider.get_pr_info.return_value = replace(pr_info, head_sha="deadbeef")
        mock_provider.get_all_bot_threads = AsyncMock(return_value=[])
        mock_provider.start_check_run = AsyncMock(return_value=42)
        mock_llm.walkthrough = AsyncMock(side_effect=RuntimeError("irrelevant"))

        config = MiraConfig()
        config.review.walkthrough = False
        engine = ReviewEngine(config=config, llm=mock_llm, provider=mock_provider)
        result = await engine.review_pr("https://github.com/test/repo/pull/1")

        assert result is not None
        mock_provider.finish_check_run.assert_awaited_once()
        assert mock_provider.finish_check_run.await_args.args[2] == "success"

    @staticmethod
    def _plain_engine(mock_llm: LLMProvider, mock_provider: AsyncMock) -> ReviewEngine:
        """Single-shot review path: the scripted mock LLM has no tool loop."""
        config = MiraConfig()
        config.review.agentic_tools = False
        config.review.code_context = False
        return ReviewEngine(config=config, llm=mock_llm, provider=mock_provider)

    @pytest.mark.asyncio
    async def test_review_pr_fetches_source_at_the_head_commit(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock, tmp_path, monkeypatch
    ):
        """A fork's head branch does not exist in the base repository and a
        merged PR's branch is usually deleted, so the tree and file reads must
        use the head commit, which is reachable for any PR."""
        monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path / "indexes"))
        pr_info = await mock_provider.get_pr_info("https://github.com/test/repo/pull/1")
        mock_provider.get_pr_info.return_value = replace(pr_info, head_sha="deadbeef")
        mock_provider.get_all_bot_threads = AsyncMock(return_value=[])
        mock_provider.get_repo_tree = AsyncMock(return_value=["src/utils.py"])
        mock_provider.get_file_content = AsyncMock(return_value="")

        config = MiraConfig()
        config.review.agentic_tools = False
        engine = ReviewEngine(config=config, llm=mock_llm, provider=mock_provider)
        await engine.review_pr("https://github.com/test/repo/pull/1")

        mock_provider.get_repo_tree.assert_awaited()
        assert mock_provider.get_repo_tree.await_args.args[1] == "deadbeef"
        for call in mock_provider.get_file_content.await_args_list:
            assert call.args[2] == "deadbeef"

    @pytest.mark.asyncio
    async def test_review_pr_check_run_fails_when_every_chunk_fails(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """The only chunk's submission could not be parsed while the walkthrough
        posted fine: the check must not conclude "Complete"."""
        pr_info = await mock_provider.get_pr_info("https://github.com/test/repo/pull/1")
        mock_provider.get_pr_info.return_value = replace(pr_info, head_sha="deadbeef")
        mock_provider.get_all_bot_threads = AsyncMock(return_value=[])
        mock_provider.start_check_run = AsyncMock(return_value=42)
        mock_llm.review = AsyncMock(return_value="I looked at the diff and it seems fine.")

        engine = self._plain_engine(mock_llm, mock_provider)
        result = await engine.review_pr("https://github.com/test/repo/pull/1")

        assert result.failed_chunks
        assert len(result.failed_chunks) == result.total_chunks
        assert result.walkthrough is not None
        finish = mock_provider.finish_check_run.await_args
        assert finish.args[2] == "failure"
        assert finish.kwargs["title"] == "Code Review Failed"
        assert "failed" in finish.kwargs["details"]

    @pytest.mark.asyncio
    async def test_review_pr_check_run_incomplete_when_one_chunk_fails(
        self,
        mock_llm: LLMProvider,
        mock_provider: AsyncMock,
        sample_llm_response_text: str,
        monkeypatch,
    ):
        """One of two chunks failed: neutral with an "Incomplete" title, not success."""
        monkeypatch.setattr(
            engine_mod,
            "chunk_files",
            lambda files, max_tokens, provider=None: [
                ReviewChunk(files=[f], token_estimate=100) for f in files
            ],
        )
        pr_info = await mock_provider.get_pr_info("https://github.com/test/repo/pull/1")
        mock_provider.get_pr_info.return_value = replace(pr_info, head_sha="deadbeef")
        mock_provider.get_all_bot_threads = AsyncMock(return_value=[])
        mock_provider.start_check_run = AsyncMock(return_value=42)
        mock_llm.review = AsyncMock(side_effect=[sample_llm_response_text, "not a review"])

        engine = self._plain_engine(mock_llm, mock_provider)
        result = await engine.review_pr("https://github.com/test/repo/pull/1")

        assert result.total_chunks == 2
        assert len(result.failed_chunks) == 1
        finish = mock_provider.finish_check_run.await_args
        assert finish.args[2] == "neutral"
        assert finish.kwargs["title"] == "Code Review Incomplete"
        assert "1 of 2 chunks failed" in finish.kwargs["details"]

    @pytest.mark.asyncio
    async def test_failed_review_tells_the_user_how_to_retry(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """Commands are only picked up when the comment mentions the bot, so
        every retry hint names it: the check run, the verdict and the notice."""
        pr_info = await mock_provider.get_pr_info("https://github.com/test/repo/pull/1")
        mock_provider.get_pr_info.return_value = replace(pr_info, head_sha="deadbeef")
        mock_provider.get_all_bot_threads = AsyncMock(return_value=[])
        mock_provider.start_check_run = AsyncMock(return_value=42)
        mock_provider.find_bot_comment = AsyncMock(side_effect=[None] + [7] * 8)
        mock_llm.review = AsyncMock(return_value="prose, not a tool call")
        mock_llm.walkthrough = AsyncMock(
            return_value=json.dumps(
                {
                    "summary": "PR walkthrough summary.",
                    "change_groups": [],
                    "confidence_score": {"score": 5, "label": "Safe to merge", "reason": "ok"},
                }
            )
        )

        config = MiraConfig()
        config.review.agentic_tools = False
        config.review.code_context = False
        engine = ReviewEngine(
            config=config, llm=mock_llm, provider=mock_provider, bot_name="review-bot[bot]"
        )
        await engine.review_pr("https://github.com/test/repo/pull/1")

        hint = "`@review-bot review-rest`"
        assert hint in mock_provider.finish_check_run.await_args.kwargs["summary"]
        final = mock_provider.update_comment.call_args_list[-1][0][2]
        assert final.count(hint) >= 2  # the verdict reason and the failure notice
        assert "Comment `review-rest`" not in final

    @pytest.mark.asyncio
    async def test_review_pr_failed_review_verdict_is_not_clean(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """A review whose every chunk failed must not post a 5/5 "No issues to flag"."""
        mock_provider.find_bot_comment = AsyncMock(side_effect=[None] + [7] * 8)
        mock_llm.review = AsyncMock(return_value="prose, not a tool call")
        # The model rated the PR before the chunk review ran, as it does in
        # production; the clamp has to overrule that optimism.
        mock_llm.walkthrough = AsyncMock(
            return_value=json.dumps(
                {
                    "summary": "PR walkthrough summary.",
                    "change_groups": [],
                    "confidence_score": {"score": 5, "label": "Safe to merge", "reason": "ok"},
                }
            )
        )

        engine = self._plain_engine(mock_llm, mock_provider)
        await engine.review_pr("https://github.com/test/repo/pull/1")

        bodies = [c[0][2] for c in mock_provider.update_comment.call_args_list]
        assert bodies, "expected the walkthrough placeholder to be updated"
        final = bodies[-1]
        assert "Review incomplete" in final
        assert "No issues to flag" not in final

    @pytest.mark.asyncio
    async def test_review_pr_empty_diff_skip_not_neutral(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """A walkthrough-enabled review skipped on an empty diff is a plain
        success — no generation was ever attempted."""
        pr_info = await mock_provider.get_pr_info("https://github.com/test/repo/pull/1")
        mock_provider.get_pr_info.return_value = replace(pr_info, head_sha="deadbeef")
        mock_provider.get_all_bot_threads = AsyncMock(return_value=[])
        mock_provider.get_pr_diff.return_value = ""
        mock_provider.start_check_run = AsyncMock(return_value=42)

        engine = self._engine(mock_llm, mock_provider)
        result = await engine.review_pr("https://github.com/test/repo/pull/1")

        assert result is not None
        assert result.skipped_reason is not None
        assert result.walkthrough is None
        mock_provider.finish_check_run.assert_awaited_once()
        assert mock_provider.finish_check_run.await_args.args[2] == "success"

    @pytest.mark.asyncio
    async def test_review_pr_all_files_filtered_skip_not_neutral(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """A walkthrough-enabled review where every file is excluded by the
        filters is a plain success — no generation was ever attempted."""
        pr_info = await mock_provider.get_pr_info("https://github.com/test/repo/pull/1")
        mock_provider.get_pr_info.return_value = replace(pr_info, head_sha="deadbeef")
        mock_provider.get_all_bot_threads = AsyncMock(return_value=[])
        mock_provider.get_pr_diff.return_value = (
            "diff --git a/poetry.lock b/poetry.lock\n"
            "--- a/poetry.lock\n"
            "+++ b/poetry.lock\n"
            "@@ -1,1 +1,2 @@\n"
            " line\n"
            "+new\n"
        )
        mock_provider.start_check_run = AsyncMock(return_value=42)

        engine = self._engine(mock_llm, mock_provider)
        result = await engine.review_pr("https://github.com/test/repo/pull/1")

        assert result is not None
        assert result.skipped_reason is not None
        assert result.walkthrough is None
        mock_provider.finish_check_run.assert_awaited_once()
        assert mock_provider.finish_check_run.await_args.args[2] == "success"

    @pytest.mark.asyncio
    async def test_check_run_provider_errors_never_fail_the_review(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """Provider exceptions in start/finish are logged, not raised."""
        pr_info = await mock_provider.get_pr_info("https://github.com/test/repo/pull/1")
        mock_provider.get_pr_info.return_value = replace(pr_info, head_sha="deadbeef")
        mock_provider.get_all_bot_threads = AsyncMock(return_value=[])

        # Failed start: review still succeeds; nothing to finish afterwards.
        mock_provider.start_check_run = AsyncMock(side_effect=ProviderError("start boom"))
        mock_provider.finish_check_run = AsyncMock()
        engine = self._engine(mock_llm, mock_provider)
        assert await engine.review_pr("https://github.com/test/repo/pull/1") is not None
        mock_provider.start_check_run.assert_awaited_once()
        mock_provider.finish_check_run.assert_not_awaited()

        # Failed finish: review still succeeds.
        mock_provider.reset_mock()
        mock_provider.start_check_run = AsyncMock(return_value=42)
        mock_provider.finish_check_run = AsyncMock(side_effect=ProviderError("finish boom"))
        assert await engine.review_pr("https://github.com/test/repo/pull/1") is not None
        mock_provider.finish_check_run.assert_awaited_once()


class TestDryRun:
    """Tests for dry-run mode — full pipeline without write operations."""

    @pytest.mark.asyncio
    async def test_dry_run_skips_writes_but_runs_reads_and_llm(
        self,
        sample_llm_response_text: str,
    ):
        """Dry-run exercises the full pipeline (reads + LLM) but never posts to GitHub."""
        threads = [
            UnresolvedThread(thread_id="T1", path="src/app.py", line=10, body="Hardcoded secret"),
        ]

        verify_response = json.dumps({"results": [{"id": "T1", "fixed": True}]})

        provider = AsyncMock()
        provider.get_pr_info.return_value = PRInfo(
            title="Test PR",
            description="Test description",
            base_branch="main",
            head_branch="feature",
            url="https://github.com/test/repo/pull/1",
            number=1,
            owner="test",
            repo="repo",
        )
        provider.get_pr_diff.return_value = (
            "diff --git a/src/utils.py b/src/utils.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/src/utils.py\n"
            "@@ -0,0 +1,3 @@\n"
            "+import os\n+x = 1\n+y = 2\n"
        )
        provider.get_unresolved_bot_threads = AsyncMock(return_value=threads)
        provider.get_file_content = AsyncMock(return_value="import os\nx = 1\ny = 2\n")
        provider.resolve_threads = AsyncMock(return_value=1)
        provider.post_review = AsyncMock()
        provider.post_comment = AsyncMock()
        provider.update_comment = AsyncMock()
        provider.find_bot_comment = AsyncMock(return_value=None)

        llm = MagicMock(spec=LLMProvider)

        # No tool calls: the agentic loop exits and the forced review runs.

        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.count_tokens = MagicMock(return_value=100)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        llm.complete = AsyncMock(return_value=verify_response)
        llm.walkthrough = AsyncMock(
            return_value=json.dumps({"summary": "walkthrough", "change_groups": []})
        )
        llm.review = AsyncMock(return_value=sample_llm_response_text)
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})

        engine = ReviewEngine(
            config=MiraConfig(), llm=llm, provider=provider, bot_name="mira", dry_run=True
        )
        result = await engine.review_pr("https://github.com/test/repo/pull/1")

        # Read operations should be called
        provider.get_pr_info.assert_awaited_once()
        provider.get_pr_diff.assert_awaited_once()
        provider.get_unresolved_bot_threads.assert_awaited_once()
        provider.get_file_content.assert_awaited()

        # LLM should be called (verify-fixes via complete, walkthrough + review)
        assert llm.complete.call_count >= 1

        # Write operations should NOT be called
        provider.resolve_threads.assert_not_called()
        provider.post_review.assert_not_called()
        provider.post_comment.assert_not_called()
        provider.update_comment.assert_not_called()

        # Result should still be populated
        assert result is not None


class TestExtractSections:
    """Tests for the _extract_sections helper."""

    def test_single_thread_extracts_window(self):
        lines = [f"line{i}" for i in range(200)]
        thread = UnresolvedThread(thread_id="T1", path="f.py", line=100, body="issue")
        result = _extract_sections(lines, [thread], context_lines=5)
        # Should contain lines around line 100 (0-indexed: 99)
        assert "line95" in result
        assert "line104" in result

    def test_overlapping_windows_merged(self):
        lines = [f"line{i}" for i in range(200)]
        t1 = UnresolvedThread(thread_id="T1", path="f.py", line=50, body="a")
        t2 = UnresolvedThread(thread_id="T2", path="f.py", line=55, body="b")
        result = _extract_sections(lines, [t1, t2], context_lines=10)
        # Windows overlap, so no "..." separator
        assert "..." not in result

    def test_distant_windows_separated(self):
        lines = [f"line{i}" for i in range(500)]
        t1 = UnresolvedThread(thread_id="T1", path="f.py", line=10, body="a")
        t2 = UnresolvedThread(thread_id="T2", path="f.py", line=400, body="b")
        result = _extract_sections(lines, [t1, t2], context_lines=5)
        assert "..." in result

    def test_edge_clamps_to_file_bounds(self):
        lines = [f"line{i}" for i in range(20)]
        thread = UnresolvedThread(thread_id="T1", path="f.py", line=1, body="issue")
        result = _extract_sections(lines, [thread], context_lines=50)
        # Should not crash, should contain first line
        assert "line0" in result


class TestThreadResolution:
    """Tests for the _resolve_verified_threads flow."""

    @pytest.fixture
    def threads(self) -> list[UnresolvedThread]:
        return [
            UnresolvedThread(thread_id="T1", path="src/app.py", line=10, body="Hardcoded secret"),
            UnresolvedThread(thread_id="T2", path="src/app.py", line=25, body="Missing null check"),
        ]

    @pytest.fixture
    def provider_with_threads(
        self, sample_diff_text: str, threads: list[UnresolvedThread]
    ) -> AsyncMock:
        provider = AsyncMock()
        provider.get_pr_info.return_value = PRInfo(
            title="Test PR",
            description="Test description",
            base_branch="main",
            head_branch="feature",
            url="https://github.com/test/repo/pull/1",
            number=1,
            owner="test",
            repo="repo",
        )
        provider.get_pr_diff.return_value = sample_diff_text
        provider.post_review = AsyncMock()
        provider.post_comment = AsyncMock()
        provider.find_bot_comment = AsyncMock(return_value=None)
        provider.update_comment = AsyncMock()
        provider.get_unresolved_bot_threads = AsyncMock(return_value=threads)
        provider.get_file_content = AsyncMock(return_value="line1\n" * 30)
        provider.resolve_threads = AsyncMock(return_value=1)
        return provider

    @pytest.mark.asyncio
    async def test_full_flow(
        self,
        sample_llm_response_text: str,
        provider_with_threads: AsyncMock,
        threads: list[UnresolvedThread],
    ):
        """Fetches threads -> gets file content -> calls LLM -> resolves verified threads."""
        verify_response = json.dumps(
            {"results": [{"id": "T1", "fixed": True}, {"id": "T2", "fixed": False}]}
        )

        llm = MagicMock(spec=LLMProvider)
        llm.count_tokens = MagicMock(return_value=100)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        llm.complete = AsyncMock(return_value=verify_response)
        llm.walkthrough = AsyncMock(
            return_value=json.dumps({"summary": "walkthrough", "change_groups": []})
        )
        llm.review = AsyncMock(return_value=sample_llm_response_text)
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})

        engine = ReviewEngine(
            config=MiraConfig(), llm=llm, provider=provider_with_threads, bot_name="mira"
        )
        await engine.review_pr("https://github.com/test/repo/pull/1")

        provider_with_threads.get_unresolved_bot_threads.assert_awaited_once()
        provider_with_threads.get_file_content.assert_awaited()
        # Only T1 was fixed
        provider_with_threads.resolve_threads.assert_awaited_once()
        resolved_ids = provider_with_threads.resolve_threads.call_args[0][1]
        assert resolved_ids == ["T1"]

    @pytest.mark.asyncio
    async def test_auto_resolve_disabled_skips_resolution(
        self,
        sample_llm_response_text: str,
        provider_with_threads: AsyncMock,
    ):
        """With auto_resolve_conversations off, no threads are fetched or resolved."""
        llm = MagicMock(spec=LLMProvider)
        llm.count_tokens = MagicMock(return_value=100)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        llm.complete = AsyncMock(return_value=json.dumps({"results": []}))
        llm.walkthrough = AsyncMock(
            return_value=json.dumps({"summary": "walkthrough", "change_groups": []})
        )
        llm.review = AsyncMock(return_value=sample_llm_response_text)
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        # The agentic loop forces submit_review through complete_with_tools.
        # An unstubbed spec method returns a mock, the review fails, and
        # post_review is never called. Return the same canned review the
        # non-agentic path uses.
        llm.complete_with_tools = AsyncMock(return_value=sample_llm_response_text)

        config = MiraConfig()
        config.review.auto_resolve_conversations = False
        engine = ReviewEngine(
            config=config, llm=llm, provider=provider_with_threads, bot_name="mira"
        )
        result = await engine.review_pr("https://github.com/test/repo/pull/1")

        # The verified-fix resolution path is short-circuited entirely.
        provider_with_threads.get_unresolved_bot_threads.assert_not_awaited()
        provider_with_threads.resolve_threads.assert_not_awaited()
        assert result.thread_decisions == []
        # Review itself still completed.
        provider_with_threads.post_review.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_full_flow_passes_full_file_for_small_files(
        self,
        sample_llm_response_text: str,
        provider_with_threads: AsyncMock,
    ):
        """Small files (<= 500 lines) pass full content to verify-fixes prompt."""
        small_content = "line\n" * 100  # 100 lines — well under threshold
        provider_with_threads.get_file_content = AsyncMock(return_value=small_content)

        verify_response = json.dumps({"results": []})
        llm = MagicMock(spec=LLMProvider)
        llm.count_tokens = MagicMock(return_value=100)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        llm.complete = AsyncMock(return_value=verify_response)
        llm.walkthrough = AsyncMock(
            return_value=json.dumps({"summary": "walkthrough", "change_groups": []})
        )
        llm.review = AsyncMock(return_value=sample_llm_response_text)
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})

        engine = ReviewEngine(
            config=MiraConfig(), llm=llm, provider=provider_with_threads, bot_name="mira"
        )
        await engine.review_pr("https://github.com/test/repo/pull/1")

        # Verify the LLM was called with line-numbered file content in the prompt
        verify_call = llm.complete.call_args_list[0]
        prompt_content = verify_call[0][0][1]["content"]
        # Content should be line-numbered (e.g. "  1| line")
        assert "1| line" in prompt_content
        assert "100| line" in prompt_content

    @pytest.mark.asyncio
    async def test_unresolved_threads_passed_to_review(
        self,
        sample_llm_response_text: str,
        provider_with_threads: AsyncMock,
        threads: list[UnresolvedThread],
    ):
        """Unresolved threads are passed as existing_comments to the review prompt."""
        # T1 fixed, T2 not fixed — T2 should be passed to review
        verify_response = json.dumps(
            {"results": [{"id": "T1", "fixed": True}, {"id": "T2", "fixed": False}]}
        )

        llm = MagicMock(spec=LLMProvider)
        llm.count_tokens = MagicMock(return_value=100)
        llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        llm.complete = AsyncMock(return_value=verify_response)
        llm.walkthrough = AsyncMock(
            return_value=json.dumps({"summary": "walkthrough", "change_groups": []})
        )
        llm.review = AsyncMock(return_value=sample_llm_response_text)
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})

        engine = ReviewEngine(
            config=MiraConfig(), llm=llm, provider=provider_with_threads, bot_name="mira"
        )

        with patch(
            "mira.core.engine.build_review_prompt",
            wraps=__import__(
                "mira.llm.prompts.review", fromlist=["build_review_prompt"]
            ).build_review_prompt,
        ) as mock_build:
            await engine.review_pr("https://github.com/test/repo/pull/1")

            # build_review_prompt should have been called with existing_comments
            assert mock_build.call_count >= 1
            # Check the first chunk call — should include the unresolved T2 thread
            _, first_kwargs = mock_build.call_args_list[0]
            assert "existing_comments" in first_kwargs
            existing = first_kwargs["existing_comments"]
            assert len(existing) == 1
            assert existing[0].thread_id == "T2"

    @pytest.mark.asyncio
    async def test_skips_when_no_unresolved_threads(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """No LLM call or resolve when no unresolved threads exist."""
        mock_provider.get_unresolved_bot_threads = AsyncMock(return_value=[])

        engine = ReviewEngine(
            config=MiraConfig(), llm=mock_llm, provider=mock_provider, bot_name="mira"
        )
        await engine.review_pr("https://github.com/test/repo/pull/1")

        mock_provider.get_unresolved_bot_threads.assert_awaited_once()
        mock_provider.resolve_threads.assert_not_called()

    @pytest.mark.asyncio
    async def test_continues_review_when_resolution_raises(
        self, mock_llm: LLMProvider, mock_provider: AsyncMock
    ):
        """Review continues even if thread resolution fails."""
        mock_provider.get_unresolved_bot_threads = AsyncMock(
            side_effect=RuntimeError("GraphQL exploded")
        )

        engine = ReviewEngine(
            config=MiraConfig(), llm=mock_llm, provider=mock_provider, bot_name="mira"
        )
        result = await engine.review_pr("https://github.com/test/repo/pull/1")

        # Review should still complete
        assert result is not None
        mock_provider.get_pr_diff.assert_awaited_once()


class TestShortThreadDescription:
    """Helper that extracts a one-line summary from a bot review-comment body
    for use as 'already addressed' context in follow-up rounds."""

    def test_extracts_bold_title(self):
        from mira.core.threads import short_thread_description as _short_thread_description

        body = "🐛 **Bug**\n⚠️ Warning\n\n**Resource leak in handler**\n\nLong body text."
        assert _short_thread_description(body) == "Resource leak in handler"

    def test_skips_badge_lines(self):
        from mira.core.threads import short_thread_description as _short_thread_description

        body = "⚠️ **Error Handling**\n💡 Suggestion\n\n**Catches every exception too broadly**"
        assert "Catches every exception" in _short_thread_description(body)

    def test_falls_back_to_first_line(self):
        from mira.core.threads import short_thread_description as _short_thread_description

        body = "Plain text comment without a bold title.\nMore detail follows."
        assert _short_thread_description(body) == "Plain text comment without a bold title."

    def test_truncates_long_descriptions(self):
        from mira.core.threads import short_thread_description as _short_thread_description

        body = "**" + ("very long title " * 20) + "**"
        assert len(_short_thread_description(body)) <= 160

    def test_empty_returns_empty(self):
        from mira.core.threads import short_thread_description as _short_thread_description

        assert _short_thread_description("") == ""
        assert _short_thread_description("   \n  \n") == ""


class TestRoundDetectionWiring:
    """review_pr should detect round number from existing bot threads and
    pass it through, plus collect resolved threads as context."""

    @pytest.mark.asyncio
    async def test_review_pr_detects_round_2_when_threads_exist(self, monkeypatch):
        """If the bot has already left threads on the PR, review_round=2."""
        from unittest.mock import AsyncMock, MagicMock

        from mira.core.engine import ReviewEngine
        from mira.models import BotThreadRecord, PRInfo

        mock_provider = MagicMock()
        mock_provider.get_pr_info = AsyncMock(
            return_value=PRInfo(
                title="t",
                description="",
                base_branch="main",
                head_branch="f",
                url="https://github.com/o/r/pull/1",
                number=1,
                owner="o",
                repo="r",
            )
        )
        mock_provider.get_pr_diff = AsyncMock(return_value="")
        mock_provider.get_unresolved_bot_threads = AsyncMock(return_value=[])
        mock_provider.get_all_bot_threads = AsyncMock(
            return_value=[
                BotThreadRecord(
                    thread_id="t1",
                    path="a.py",
                    line=10,
                    body="**Already-fixed concern**",
                    is_resolved=True,
                ),
            ]
        )
        mock_provider.find_bot_comment = AsyncMock(return_value=None)
        mock_provider.post_comment = AsyncMock()
        mock_provider.update_comment = AsyncMock()
        mock_provider.resolve_outdated_review_threads = AsyncMock(return_value=0)
        mock_provider.start_check_run = AsyncMock(return_value=0)
        mock_provider.finish_check_run = AsyncMock()

        captured: dict = {}

        async def fake_internal(self, diff_text, **kwargs):
            captured["review_round"] = kwargs.get("review_round")
            captured["resolved_threads"] = kwargs.get("resolved_threads")
            from mira.models import ReviewResult

            return ReviewResult(comments=[], summary="")

        monkeypatch.setattr(ReviewEngine, "_review_diff_internal", fake_internal)

        engine = ReviewEngine(
            config=MiraConfig(),
            llm=AsyncMock(),
            provider=mock_provider,
            bot_name="mira",
        )
        await engine.review_pr("https://github.com/o/r/pull/1")

        assert captured["review_round"] == 2
        assert captured["resolved_threads"] is not None
        assert len(captured["resolved_threads"]) == 1
        assert captured["resolved_threads"][0]["path"] == "a.py"
        assert captured["resolved_threads"][0]["line"] == 10
        assert "Already-fixed concern" in captured["resolved_threads"][0]["description"]

    @pytest.mark.asyncio
    async def test_review_rest_stays_round_1_despite_threads(self, monkeypatch):
        """review-rest reviews never-seen files, so it stays round 1 (full
        thresholds) even though the first pass left threads behind."""
        from unittest.mock import AsyncMock, MagicMock

        from mira.core.engine import ReviewEngine
        from mira.models import BotThreadRecord, PRInfo

        mock_provider = MagicMock()
        mock_provider.get_pr_info = AsyncMock(
            return_value=PRInfo(
                title="t",
                description="",
                base_branch="main",
                head_branch="f",
                url="https://github.com/o/r/pull/1",
                number=1,
                owner="o",
                repo="r",
            )
        )
        mock_provider.get_pr_diff = AsyncMock(return_value="")
        mock_provider.get_unresolved_bot_threads = AsyncMock(return_value=[])
        mock_provider.get_all_bot_threads = AsyncMock(
            return_value=[
                BotThreadRecord(thread_id="t1", path="a.py", line=10, body="x", is_resolved=False),
            ]
        )
        mock_provider.find_bot_comment = AsyncMock(return_value=None)
        mock_provider.post_comment = AsyncMock()
        mock_provider.update_comment = AsyncMock()
        mock_provider.resolve_outdated_review_threads = AsyncMock(return_value=0)
        mock_provider.start_check_run = AsyncMock(return_value=0)
        mock_provider.finish_check_run = AsyncMock()

        captured: dict = {}

        async def fake_internal(self, diff_text, **kwargs):
            captured["review_round"] = kwargs.get("review_round")
            from mira.models import ReviewResult

            return ReviewResult(comments=[], summary="")

        monkeypatch.setattr(ReviewEngine, "_review_diff_internal", fake_internal)

        engine = ReviewEngine(
            config=MiraConfig(),
            llm=AsyncMock(),
            provider=mock_provider,
            bot_name="mira",
        )
        engine._review_only_paths = {"src/skipped.py"}
        mock_provider.get_pr_info.return_value.head_sha = "b" * 40
        engine._review_only_paths_head = mock_provider.get_pr_info.return_value.head_sha
        mock_provider.post_review = AsyncMock(return_value=[])
        await engine.review_pr("https://github.com/o/r/pull/1")

        assert captured["review_round"] == 1

    @pytest.mark.asyncio
    async def test_review_pr_round_1_when_no_prior_threads(self, monkeypatch):
        """First review on a PR — no bot threads yet, round=1."""
        from unittest.mock import AsyncMock, MagicMock

        from mira.core.engine import ReviewEngine
        from mira.models import PRInfo

        mock_provider = MagicMock()
        mock_provider.get_pr_info = AsyncMock(
            return_value=PRInfo(
                title="t",
                description="",
                base_branch="main",
                head_branch="f",
                url="https://github.com/o/r/pull/1",
                number=1,
                owner="o",
                repo="r",
            )
        )
        mock_provider.get_pr_diff = AsyncMock(return_value="")
        mock_provider.get_unresolved_bot_threads = AsyncMock(return_value=[])
        mock_provider.get_all_bot_threads = AsyncMock(return_value=[])
        mock_provider.find_bot_comment = AsyncMock(return_value=None)
        mock_provider.post_comment = AsyncMock()
        mock_provider.update_comment = AsyncMock()
        mock_provider.resolve_outdated_review_threads = AsyncMock(return_value=0)
        mock_provider.start_check_run = AsyncMock(return_value=0)
        mock_provider.finish_check_run = AsyncMock()

        captured: dict = {}

        async def fake_internal(self, diff_text, **kwargs):
            captured["review_round"] = kwargs.get("review_round")
            from mira.models import ReviewResult

            return ReviewResult(comments=[], summary="")

        monkeypatch.setattr(ReviewEngine, "_review_diff_internal", fake_internal)

        engine = ReviewEngine(
            config=MiraConfig(),
            llm=AsyncMock(),
            provider=mock_provider,
            bot_name="mira",
        )
        await engine.review_pr("https://github.com/o/r/pull/1")

        assert captured["review_round"] == 1


class TestIncrementalDiff:
    """Round 2+ should review only commits pushed since the last review."""

    def _make_thread(self, **kw):
        from mira.models import BotThreadRecord

        defaults = {"thread_id": "t", "path": "a.py", "line": 1, "body": "x", "is_resolved": False}
        defaults.update(kw)
        return BotThreadRecord(**defaults)

    def _provider_with_threads_and_compare(self, threads, full_diff="FULL", incremental="INCR"):
        from mira.models import PRInfo

        mock_provider = MagicMock()
        mock_provider.get_pr_info = AsyncMock(
            return_value=PRInfo(
                title="t",
                description="",
                base_branch="main",
                head_branch="f",
                url="https://github.com/o/r/pull/1",
                number=1,
                owner="o",
                repo="r",
                head_sha="HEAD_SHA",
            )
        )
        mock_provider.get_pr_diff = AsyncMock(return_value=full_diff)
        mock_provider.get_compare_diff = AsyncMock(return_value=incremental)
        mock_provider.get_unresolved_bot_threads = AsyncMock(return_value=[])
        mock_provider.get_all_bot_threads = AsyncMock(return_value=threads)
        mock_provider.find_bot_comment = AsyncMock(return_value=None)
        mock_provider.post_comment = AsyncMock()
        mock_provider.update_comment = AsyncMock()
        mock_provider.resolve_outdated_review_threads = AsyncMock(return_value=0)
        mock_provider.start_check_run = AsyncMock(return_value=0)
        mock_provider.finish_check_run = AsyncMock()
        return mock_provider

    @pytest.mark.asyncio
    async def test_round_2_uses_incremental_when_sha_stored(self, monkeypatch):
        """If a last_reviewed_sha exists for this PR, fetch and use the
        incremental diff (last_sha..head_sha) instead of the full PR diff."""
        from mira.core.engine import ReviewEngine

        mock_provider = self._provider_with_threads_and_compare(
            threads=[self._make_thread()],
        )

        mock_db = MagicMock()
        mock_db.get_last_reviewed_sha = MagicMock(return_value="OLD_SHA")
        mock_db.get_repo = MagicMock(return_value=None)
        mock_db.set_last_reviewed_sha = MagicMock()
        monkeypatch.setattr("mira.dashboard.api._app_db", mock_db)

        captured: dict = {}

        async def fake_internal(self, diff_text, **kwargs):
            captured["diff_text"] = diff_text
            from mira.models import ReviewResult

            return ReviewResult(comments=[], summary="")

        monkeypatch.setattr(ReviewEngine, "_review_diff_internal", fake_internal)

        engine = ReviewEngine(
            config=MiraConfig(),
            llm=AsyncMock(),
            provider=mock_provider,
            bot_name="mira",
        )
        await engine.review_pr("https://github.com/o/r/pull/1")

        # Compare API was called with the right SHAs and result was used.
        mock_provider.get_compare_diff.assert_awaited_once()
        args = mock_provider.get_compare_diff.call_args
        assert args.args[1] == "OLD_SHA"
        assert args.args[2] == "HEAD_SHA"
        assert captured["diff_text"] == "INCR"

    @pytest.mark.asyncio
    async def test_round_2_falls_back_to_full_diff_when_no_sha(self, monkeypatch):
        """Missing last_reviewed_sha → no incremental fetch, full diff used.
        Backward compat for PRs that existed before the feature shipped."""
        from mira.core.engine import ReviewEngine

        mock_provider = self._provider_with_threads_and_compare(
            threads=[self._make_thread()],
        )

        mock_db = MagicMock()
        mock_db.get_last_reviewed_sha = MagicMock(return_value="")
        mock_db.get_repo = MagicMock(return_value=None)
        mock_db.set_last_reviewed_sha = MagicMock()
        monkeypatch.setattr("mira.dashboard.api._app_db", mock_db)

        captured: dict = {}

        async def fake_internal(self, diff_text, **kwargs):
            captured["diff_text"] = diff_text
            from mira.models import ReviewResult

            return ReviewResult(comments=[], summary="")

        monkeypatch.setattr(ReviewEngine, "_review_diff_internal", fake_internal)

        engine = ReviewEngine(
            config=MiraConfig(),
            llm=AsyncMock(),
            provider=mock_provider,
            bot_name="mira",
        )
        await engine.review_pr("https://github.com/o/r/pull/1")

        mock_provider.get_compare_diff.assert_not_called()
        assert captured["diff_text"] == "FULL"

    @pytest.mark.asyncio
    async def test_round_1_does_not_use_compare(self, monkeypatch):
        """Round 1 must always do a full review — no incremental."""
        from mira.core.engine import ReviewEngine

        mock_provider = self._provider_with_threads_and_compare(threads=[])

        mock_db = MagicMock()
        mock_db.get_last_reviewed_sha = MagicMock(return_value="OLD_SHA")
        mock_db.get_repo = MagicMock(return_value=None)
        mock_db.set_last_reviewed_sha = MagicMock()
        monkeypatch.setattr("mira.dashboard.api._app_db", mock_db)

        async def fake_internal(self, diff_text, **kwargs):
            from mira.models import ReviewResult

            return ReviewResult(comments=[], summary="")

        monkeypatch.setattr(ReviewEngine, "_review_diff_internal", fake_internal)

        engine = ReviewEngine(
            config=MiraConfig(),
            llm=AsyncMock(),
            provider=mock_provider,
            bot_name="mira",
        )
        await engine.review_pr("https://github.com/o/r/pull/1")

        mock_provider.get_compare_diff.assert_not_called()

    @pytest.mark.asyncio
    async def test_records_head_sha_after_review(self, monkeypatch):
        """After a successful review, the current head SHA is anchored so
        round 2 has a base for the incremental diff."""
        from mira.core.engine import ReviewEngine

        mock_provider = self._provider_with_threads_and_compare(threads=[])

        mock_db = MagicMock()
        mock_db.get_last_reviewed_sha = MagicMock(return_value="")
        mock_db.get_repo = MagicMock(return_value=None)
        mock_db.set_last_reviewed_sha = MagicMock()
        monkeypatch.setattr("mira.dashboard.api._app_db", mock_db)

        async def fake_internal(self, diff_text, **kwargs):
            from mira.models import ReviewResult

            return ReviewResult(comments=[], summary="")

        monkeypatch.setattr(ReviewEngine, "_review_diff_internal", fake_internal)

        engine = ReviewEngine(
            config=MiraConfig(),
            llm=AsyncMock(),
            provider=mock_provider,
            bot_name="mira",
        )
        await engine.review_pr("https://github.com/o/r/pull/1")

        mock_db.set_last_reviewed_sha.assert_called_once_with(
            "o", "r", 1, "HEAD_SHA", platform="github"
        )


class TestSelfCritique:
    """Second-pass critique drops confidently-wrong findings before posting."""

    def _make_comment(self, **kw):
        defaults = {
            "path": "src/x.py",
            "line": 10,
            "end_line": None,
            "severity": Severity.WARNING,
            "category": "bug",
            "title": "Test issue",
            "body": "Body text",
            "confidence": 0.85,
            "existing_code": "def foo(): pass",
        }
        defaults.update(kw)
        return ReviewComment(**defaults)

    @pytest.mark.asyncio
    async def test_critique_drops_unkept_comments(self, monkeypatch):
        """LLM returns keep=false for one of two; that one gets dropped."""
        from unittest.mock import AsyncMock

        comments = [
            self._make_comment(line=10, title="Real bug"),
            self._make_comment(line=20, title="False positive"),
        ]

        # Mock the critic to drop comment index 1 (the false positive).
        verdict_response = json.dumps(
            {
                "verdicts": [
                    {"index": 0, "keep": True, "reason": "valid"},
                    {"index": 1, "keep": False, "reason": "speculation"},
                ]
            }
        )

        # self_critique instantiates its own critic LLM via load_config(),
        # so patch complete_with_tools on the provider class globally.
        from mira.llm import provider as provider_mod

        async def fake_complete_with_tools(self, messages, tools, temperature=None):
            return verdict_response

        monkeypatch.setattr(
            provider_mod.LLMProvider, "complete_with_tools", fake_complete_with_tools
        )

        from mira.core.passes import self_critique

        llm = AsyncMock()
        kept = await self_critique(llm, comments)

        assert len(kept) == 1
        assert kept[0].title == "Real bug"

    @pytest.mark.asyncio
    async def test_critique_keeps_all_when_llm_fails(self, monkeypatch):
        """LLM call failure must NOT silently drop comments — keep them all."""
        from unittest.mock import AsyncMock

        comments = [self._make_comment(line=10), self._make_comment(line=20, title="Two")]

        from mira.llm import provider as provider_mod

        async def fake_complete_with_tools(self, messages, tools, temperature=None):
            raise RuntimeError("LLM down")

        monkeypatch.setattr(
            provider_mod.LLMProvider, "complete_with_tools", fake_complete_with_tools
        )

        from mira.core.passes import self_critique

        llm = AsyncMock()
        kept = await self_critique(llm, comments)

        # All originals retained on critic failure (fail-open, not fail-closed).
        assert len(kept) == 2

    @pytest.mark.asyncio
    async def test_critique_empty_input_returns_empty(self):
        """Critic should not call the LLM if there are no comments to verify."""
        from unittest.mock import AsyncMock

        from mira.core.passes import self_critique

        kept = await self_critique(AsyncMock(), [])
        assert kept == []


class TestSecurityReviewPass:
    """Dedicated security pass returns comments tagged category=security."""

    @pytest.mark.asyncio
    async def test_returns_empty_when_no_files(self):
        from mira.core.passes import security_review_pass

        out = await security_review_pass(AsyncMock(), [], [], "title")
        assert out == []

    @pytest.mark.asyncio
    async def test_runs_llm_and_parses_comments(self, sample_diff_text):
        """Happy path: LLM returns a security finding, we get a ReviewComment."""
        from mira.core.diff_parser import parse_diff

        files = parse_diff(sample_diff_text).files
        # Pick a verbatim line from the diff so the existing_code citation
        # validates — the parser drops comments whose citation isn't in the
        # diff (anti-hallucination check).
        cited_line = None
        for h in files[0].hunks:
            for raw in h.content.splitlines():
                if raw.startswith("+") and not raw.startswith("+++"):
                    cited_line = raw[1:]
                    break
            if cited_line:
                break
        assert cited_line, "fixture must contain at least one added line"
        canned = json.dumps(
            {
                "comments": [
                    {
                        "path": files[0].path,
                        "line": 1,
                        "severity": "blocker",
                        "category": "bug",  # LLM forgot — engine should fix to security
                        "title": "SQL injection",
                        "body": "Concatenating user input into a query.",
                        "confidence": 0.9,
                        "existing_code": cited_line,
                    }
                ],
                "summary": "",
                "metadata": {"reviewed_files": 1},
            }
        )
        from mira.core.passes import security_review_pass

        llm = MagicMock(spec=LLMProvider)

        # No tool calls: the agentic loop exits and the forced review runs.

        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.complete_with_tools = AsyncMock(return_value=canned)

        out = await security_review_pass(llm, files, files, "title")
        assert len(out) == 1
        # Engine forces category=security regardless of what the LLM returned.
        assert out[0].category == "security"
        assert out[0].title == "SQL injection"

    @pytest.mark.asyncio
    async def test_returns_empty_on_llm_failure(self, sample_diff_text):
        """LLM error must not crash — return empty so main review proceeds."""
        from mira.core.diff_parser import parse_diff
        from mira.core.passes import security_review_pass

        files = parse_diff(sample_diff_text).files
        llm = MagicMock(spec=LLMProvider)
        # No tool calls: the agentic loop exits and the forced review runs.
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.complete_with_tools = AsyncMock(side_effect=RuntimeError("LLM down"))

        out = await security_review_pass(llm, files, files, "title")
        assert out == []

    @pytest.mark.asyncio
    async def test_uses_security_llm_not_main_llm(self, sample_diff_text):
        """When security_llm is passed, it is called — not the main llm."""
        from mira.core.diff_parser import parse_diff
        from mira.core.passes import security_review_pass

        files = parse_diff(sample_diff_text).files
        cited_line = None
        for h in files[0].hunks:
            for raw in h.content.splitlines():
                if raw.startswith("+") and not raw.startswith("+++"):
                    cited_line = raw[1:]
                    break
            if cited_line:
                break

        canned = json.dumps(
            {
                "comments": [
                    {
                        "path": files[0].path,
                        "line": 1,
                        "severity": "blocker",
                        "category": "security",
                        "title": "XSS",
                        "body": "Reflected XSS.",
                        "confidence": 0.9,
                        "existing_code": cited_line,
                    }
                ],
                "summary": "",
                "metadata": {"reviewed_files": 1},
            }
        )

        security_llm_mock = MagicMock(spec=LLMProvider)
        security_llm_mock.complete_with_tools = AsyncMock(return_value=canned)
        security_llm_mock.count_tokens = MagicMock(return_value=100)

        main_llm_mock = MagicMock(spec=LLMProvider)
        main_llm_mock.complete_with_tools = AsyncMock(
            side_effect=RuntimeError("should not be called")
        )

        out = await security_review_pass(
            main_llm_mock, files, files, "title", security_llm=security_llm_mock
        )
        assert len(out) == 1
        security_llm_mock.complete_with_tools.assert_called_once()
        main_llm_mock.complete_with_tools.assert_not_called()

    @pytest.mark.asyncio
    async def test_chunking_splits_large_diff(self):
        """With small budget, security pass splits files into chunks."""
        from mira.core.passes import security_review_pass

        # Create enough files to trigger chunking with a tiny budget
        files = []
        for i in range(5):
            hunk_content = f"+{'x' * 500}\n" * 10  # ~125 tokens per file
            files.append(
                FileDiff(
                    path=f"src/file{i}.py",
                    change_type=FileChangeType.MODIFIED,
                    language="python",
                    added_lines=10,
                    deleted_lines=0,
                    hunks=[SimpleNamespace(target_start=1, content=hunk_content)],
                )
            )

        canned = json.dumps({"comments": [], "summary": "", "metadata": {"reviewed_files": 1}})

        llm = MagicMock(spec=LLMProvider)

        # No tool calls: the agentic loop exits and the forced review runs.

        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.complete_with_tools = AsyncMock(return_value=canned)
        llm.count_tokens = MagicMock(return_value=100)

        with patch("mira.core.passes.load_config") as mock_cfg:
            cfg = MiraConfig()
            cfg.llm.max_context_tokens = 500  # tiny budget forces chunking
            mock_cfg.return_value = cfg

            out = await security_review_pass(llm, files, files, "title")
            assert out == []
            # Should have been called more than once (multiple chunks)
            assert llm.complete_with_tools.call_count >= 2


class TestDependencyReviewPass:
    """Dependency pass flags duplicate deps and tags them category=dependency."""

    _MANIFEST_DIFF = """diff --git a/package.json b/package.json
index 1111111..2222222 100644
--- a/package.json
+++ b/package.json
@@ -1,6 +1,7 @@
 {
   "dependencies": {
     "react-table": "^7.8.0",
+    "@tanstack/react-table": "^8.10.0",
     "react": "^18.0.0"
   }
 }
"""

    @pytest.mark.asyncio
    async def test_returns_empty_when_no_manifest_files(self):
        """No manifest changed → short-circuit before any LLM call."""
        from mira.core.passes import dependency_review_pass

        llm = MagicMock(spec=LLMProvider)

        # No tool calls: the agentic loop exits and the forced review runs.

        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.complete_with_tools = AsyncMock()

        out = await dependency_review_pass(llm, [], ["react-table"], "title")
        assert out == []
        llm.complete_with_tools.assert_not_called()

    @pytest.mark.asyncio
    async def test_runs_llm_and_tags_dependency(self):
        """Happy path: LLM flags the new table lib; category forced to dependency."""
        from mira.core.diff_parser import parse_diff
        from mira.core.passes import dependency_review_pass

        files = parse_diff(self._MANIFEST_DIFF).files
        canned = json.dumps(
            {
                "comments": [
                    {
                        "path": "package.json",
                        "line": 4,
                        "severity": "suggestion",
                        "category": "maintainability",  # LLM forgot — forced to dependency
                        "title": "Duplicate table library",
                        "body": "react-table already covers this; consolidate.",
                        "confidence": 0.85,
                        "existing_code": '    "@tanstack/react-table": "^8.10.0",',
                    }
                ],
                "summary": "",
                "metadata": {"reviewed_files": 1},
            }
        )
        llm = MagicMock(spec=LLMProvider)
        # No tool calls: the agentic loop exits and the forced review runs.
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.complete_with_tools = AsyncMock(return_value=canned)

        out = await dependency_review_pass(llm, files, ["react-table", "react"], "title")
        assert len(out) == 1
        assert out[0].category == "dependency"
        assert out[0].title == "Duplicate table library"

    @pytest.mark.asyncio
    async def test_returns_empty_on_llm_failure(self):
        """LLM error must not crash — return empty so main review proceeds."""
        from mira.core.diff_parser import parse_diff
        from mira.core.passes import dependency_review_pass

        files = parse_diff(self._MANIFEST_DIFF).files
        llm = MagicMock(spec=LLMProvider)
        # No tool calls: the agentic loop exits and the forced review runs.
        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.complete_with_tools = AsyncMock(side_effect=RuntimeError("LLM down"))

        out = await dependency_review_pass(llm, files, ["react-table"], "title")
        assert out == []


class TestManifestFileSelection:
    """`_manifest_files` keeps changed manifests, drops lockfiles and deletions."""

    def _file(self, path, change_type):
        return SimpleNamespace(path=path, change_type=change_type)

    def test_selects_manifests_excludes_lockfiles_and_deletes(self):
        from mira.core.engine import _manifest_files
        from mira.models import FileChangeType

        files = [
            self._file("package.json", FileChangeType.MODIFIED),
            self._file("pyproject.toml", FileChangeType.ADDED),
            self._file("package-lock.json", FileChangeType.MODIFIED),  # lockfile → drop
            self._file("go.mod", FileChangeType.DELETED),  # deleted → drop
            self._file("src/app.py", FileChangeType.MODIFIED),  # not a manifest → drop
        ]
        kept = {f.path for f in _manifest_files(files)}
        assert kept == {"package.json", "pyproject.toml"}

    @pytest.mark.asyncio
    async def test_culled_manifest_still_reaches_dependency_pass(self, monkeypatch):
        """A manifest dropped by the size cull must still reach the dependency pass.

        The engine picks dependency candidates from the *pre-cull* file list on
        purpose: a big dependency bump can blow past max_file_size, and that's
        exactly the PR where a duplicate-dep warning matters most. Regression
        guard against selecting manifests off the post-cull `filtered` list.
        """
        from mira.config import MiraConfig
        from mira.core import engine as engine_mod
        from mira.core.engine import ReviewEngine

        seen: dict = {}

        async def fake_dep_pass(llm, manifest_files, existing_packages=None, pr_title="", **kw):
            seen["paths"] = [f.path for f in manifest_files]
            return []

        async def fake_sec_pass(*a, **kw):
            return []

        monkeypatch.setattr(engine_mod, "dependency_review_pass", fake_dep_pass)
        monkeypatch.setattr(engine_mod, "security_review_pass", fake_sec_pass)
        # No chunks → no main-review LLM calls; we only care about pass wiring.
        monkeypatch.setattr(engine_mod, "chunk_files", lambda *a, **kw: [])

        bump = "\n".join(f'+    "pkg-{i}": "^1.0.0",' for i in range(200))
        diff = (
            "diff --git a/package.json b/package.json\n"
            "index 1111111..2222222 100644\n"
            "--- a/package.json\n"
            "+++ b/package.json\n"
            "@@ -1,2 +1,202 @@\n"
            " {\n"
            f"{bump}\n"
            " }\n"
            "diff --git a/src/app.py b/src/app.py\n"
            "index 3333333..4444444 100644\n"
            "--- a/src/app.py\n"
            "+++ b/src/app.py\n"
            "@@ -1,2 +1,3 @@\n"
            " import os\n"
            "+x = 1\n"
            " y = 2\n"
        )

        config = MiraConfig()
        config.review.walkthrough = False
        config.review.self_critique = False
        config.review.security_pass = False
        config.review.dependency_overlap = True
        # Small enough that the 200-line package.json diff is culled, but the
        # tiny source file survives (so we don't hit the no-files early return).
        config.review.max_file_size = 200

        engine = ReviewEngine(config=config, llm=AsyncMock(), provider=None)
        result = await engine._review_diff_internal(diff)

        assert result.reviewed_paths == ["src/app.py"], "manifest should be culled"
        assert seen.get("paths") == ["package.json"], "pass must still see the manifest"


class TestRegenerateSummary:
    """Summary prose must describe only issues that were actually filed."""

    def _comment(self, **kw):
        defaults = {
            "path": "src/x.py",
            "line": 10,
            "end_line": None,
            "severity": Severity.WARNING,
            "category": "bug",
            "title": "t",
            "body": "b",
            "confidence": 0.9,
        }
        defaults.update(kw)
        return ReviewComment(**defaults)

    @pytest.mark.asyncio
    async def test_returns_no_issues_when_nothing_filed(self):
        """Empty inputs short-circuit before any LLM call."""
        from mira.core.passes import regenerate_summary

        out = await regenerate_summary(AsyncMock(), [], [], "title", "desc", fallback="x")
        assert out == "No issues found."

    @pytest.mark.asyncio
    async def test_uses_cheap_llm_output(self, monkeypatch):
        """Successful regen returns the cheap LLM's prose, stripped."""
        from mira.core.passes import regenerate_summary
        from mira.llm import provider as provider_mod

        async def fake_complete(self, messages, json_mode=True, temperature=None, max_tokens=None):
            return "  Fresh summary based on filed issues only.  "

        monkeypatch.setattr(provider_mod.LLMProvider, "complete", fake_complete)

        out = await regenerate_summary(
            AsyncMock(), [self._comment()], [], "title", "desc", fallback="old summary"
        )
        assert out == "Fresh summary based on filed issues only."

    @pytest.mark.asyncio
    async def test_falls_back_on_llm_failure(self, monkeypatch):
        """LLM error must not crash the review — use the original summary."""
        from mira.core.passes import regenerate_summary
        from mira.llm import provider as provider_mod

        async def fake_complete(self, messages, json_mode=True, temperature=None, max_tokens=None):
            raise RuntimeError("LLM down")

        monkeypatch.setattr(provider_mod.LLMProvider, "complete", fake_complete)

        out = await regenerate_summary(
            AsyncMock(), [self._comment()], [], "t", "d", fallback="original prose"
        )
        assert out == "original prose"

    @pytest.mark.asyncio
    async def test_falls_back_when_llm_returns_empty(self, monkeypatch):
        """Empty LLM output → use fallback so summary is never blank."""
        from mira.core.passes import regenerate_summary
        from mira.llm import provider as provider_mod

        async def fake_complete(self, messages, json_mode=True, temperature=None, max_tokens=None):
            return "   "

        monkeypatch.setattr(provider_mod.LLMProvider, "complete", fake_complete)

        out = await regenerate_summary(
            AsyncMock(), [self._comment()], [], "t", "d", fallback="fallback"
        )
        assert out == "fallback"

    @pytest.mark.asyncio
    async def test_caps_generated_summary_and_output_tokens(self, monkeypatch):
        """Runaway model output is bounded before it can reach a provider."""
        from mira.core.passes import regenerate_summary
        from mira.llm import provider as provider_mod

        async def fake_complete(self, messages, json_mode=True, temperature=None, max_tokens=None):
            assert max_tokens == 512
            return "word " * 1_000

        monkeypatch.setattr(provider_mod.LLMProvider, "complete", fake_complete)

        out = await regenerate_summary(
            AsyncMock(), [self._comment()], [], "t", "d", fallback="fallback"
        )

        assert len(out) <= 2_000
        assert out.endswith("… [summary truncated]")

    @pytest.mark.asyncio
    async def test_caps_fallback_after_llm_failure(self, monkeypatch):
        """The fallback path has the same hard character limit."""
        from mira.core.passes import regenerate_summary
        from mira.llm import provider as provider_mod

        async def fake_complete(self, messages, json_mode=True, temperature=None, max_tokens=None):
            raise RuntimeError("LLM down")

        monkeypatch.setattr(provider_mod.LLMProvider, "complete", fake_complete)

        out = await regenerate_summary(
            AsyncMock(), [self._comment()], [], "t", "d", fallback="fallback " * 1_000
        )

        assert len(out) <= 2_000
        assert out.endswith("… [summary truncated]")


class TestDropOrphanKeyIssues:
    """Key Issues table must stay in sync with surviving inline comments."""

    def _comment(self, path="src/x.py", line=10, end_line=None):
        return ReviewComment(
            path=path,
            line=line,
            end_line=end_line,
            severity=Severity.WARNING,
            category="bug",
            title="t",
            body="b",
            confidence=0.9,
        )

    def test_drops_orphan_when_inline_filtered_out(self):
        # Inline comment for line 1037 was dropped; its key_issue must go too.
        comments = [self._comment(line=700)]
        key_issues = [
            KeyIssue(issue="kept", path="src/x.py", line=700),
            KeyIssue(issue="orphan", path="src/x.py", line=1037),
        ]
        kept = _drop_orphan_key_issues(key_issues, comments)
        assert [k.line for k in kept] == [700]

    def test_keeps_when_line_within_comment_range(self):
        # Multi-line comment covers lines 50-55; key_issue at 53 is kept.
        comments = [self._comment(line=50, end_line=55)]
        key_issues = [KeyIssue(issue="mid-range", path="src/x.py", line=53)]
        assert _drop_orphan_key_issues(key_issues, comments) == key_issues

    def test_keeps_within_line_tolerance(self):
        # LLM filed inline at 296 but key_issue at 290 — same finding, off
        # by a few lines. Should still be kept.
        comments = [self._comment(line=296)]
        key_issues = [KeyIssue(issue="off by 6", path="src/x.py", line=290)]
        assert _drop_orphan_key_issues(key_issues, comments) == []
        # Within ±3 should match.
        assert _drop_orphan_key_issues(
            [KeyIssue(issue="off by 3", path="src/x.py", line=293)],
            comments,
        ) == [KeyIssue(issue="off by 3", path="src/x.py", line=293)]

    def test_path_mismatch_drops_key_issue(self):
        # Same line, different path — must not match.
        comments = [self._comment(path="src/a.py", line=10)]
        key_issues = [KeyIssue(issue="other file", path="src/b.py", line=10)]
        assert _drop_orphan_key_issues(key_issues, comments) == []

    def test_empty_comments_drops_all(self):
        # If self-critique drops every comment, no key_issues should survive.
        key_issues = [KeyIssue(issue="x", path="src/x.py", line=1)]
        assert _drop_orphan_key_issues(key_issues, []) == []

    def test_empty_key_issues_returns_empty(self):
        comments = [self._comment(line=10)]
        assert _drop_orphan_key_issues([], comments) == []


class TestGlobalRules:
    """Global rules must come from the shared app DB (issue #123), not a
    throwaway SQLite AppDatabase() that ignores DATABASE_URL."""

    def _capture_build(self):
        from mira.llm.prompts.review import build_review_prompt

        return patch("mira.core.engine.build_review_prompt", wraps=build_review_prompt)

    @pytest.mark.asyncio
    async def test_global_rules_read_from_shared_app_db(
        self, mock_llm, mock_provider, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))

        mock_db = MagicMock()
        mock_db.get_global_rules_text.return_value = ["Security: Never log tokens"]
        mock_db.get_last_reviewed_sha.return_value = ""
        mock_db.get_repo.return_value = None
        monkeypatch.setattr("mira.dashboard.api._app_db", mock_db)

        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        with self._capture_build() as mock_build:
            await engine.review_pr("https://github.com/test/repo/pull/1")

        _, kwargs = mock_build.call_args_list[0]
        assert kwargs["custom_rules"][0] == {
            "title": "Security",
            "content": "Never log tokens",
        }
        # No throwaway AppDatabase() → no stray SQLite file in the index dir.
        assert not (tmp_path / "_app.db").exists()

    @pytest.mark.asyncio
    async def test_no_app_db_degrades_cleanly(self, mock_llm, mock_provider, monkeypatch, tmp_path):
        monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
        monkeypatch.setattr("mira.dashboard.api._app_db", None)

        engine = ReviewEngine(config=MiraConfig(), llm=mock_llm, provider=mock_provider)
        with self._capture_build() as mock_build:
            await engine.review_pr("https://github.com/test/repo/pull/1")

        _, kwargs = mock_build.call_args_list[0]
        assert not kwargs["custom_rules"]
        assert not (tmp_path / "_app.db").exists()


_TWO_FILE_DIFF = """\
diff --git a/src/a.py b/src/a.py
index 0000001..0000002 100644
--- a/src/a.py
+++ b/src/a.py
@@ -10,2 +10,3 @@ def f():
 context
-old
+new
+more
diff --git a/src/b.py b/src/b.py
index 0000003..0000004 100644
--- a/src/b.py
+++ b/src/b.py
@@ -1,2 +1,2 @@
-x = 1
+x = 2
 y = 3
"""


class TestDiffLineMap:
    def test_maps_new_side_hunk_ranges(self):
        line_map = _diff_line_map(_TWO_FILE_DIFF)
        assert line_map["src/a.py"] == {10, 11, 12}
        assert line_map["src/b.py"] == {1, 2}

    def test_garbage_diff_yields_empty_map(self):
        assert _diff_line_map("not a diff") == {}


class TestDropUnanchorableComments:
    """Comments outside the PR's base diff would 422 on GitHub — drop pre-post."""

    def _comment(self, path="src/a.py", line=11, end_line=None):
        return ReviewComment(
            path=path,
            line=line,
            end_line=end_line,
            severity=Severity.WARNING,
            category="bug",
            title="t",
            body="b",
            confidence=0.9,
        )

    def test_keeps_comment_inside_hunk(self):
        line_map = _diff_line_map(_TWO_FILE_DIFF)
        kept, dropped = _drop_unanchorable_comments([self._comment(line=11)], line_map)
        assert len(kept) == 1 and dropped == []

    def test_drops_comment_outside_hunk(self):
        # Line 955 of a mainline file the PR never touched — the PR #90 case.
        line_map = _diff_line_map(_TWO_FILE_DIFF)
        comments = [self._comment(path="src/mira/index/pg_store.py", line=955)]
        kept, dropped = _drop_unanchorable_comments(comments, line_map)
        assert kept == [] and len(dropped) == 1

    def test_drops_when_line_in_diff_file_but_outside_hunks(self):
        line_map = _diff_line_map(_TWO_FILE_DIFF)
        kept, dropped = _drop_unanchorable_comments([self._comment(line=500)], line_map)
        assert kept == [] and len(dropped) == 1

    def test_multiline_comment_needs_both_ends_in_diff(self):
        line_map = _diff_line_map(_TWO_FILE_DIFF)
        kept, dropped = _drop_unanchorable_comments([self._comment(line=11, end_line=40)], line_map)
        assert kept == [] and len(dropped) == 1


class TestRestrictDiffToPaths:
    """Round-2 merge commits pull main's changes into the compare diff —
    review only the PR's own files."""

    def test_keeps_only_named_paths(self):
        out = _restrict_diff_to_paths(_TWO_FILE_DIFF, {"src/b.py"})
        assert "src/b.py" in out
        assert "src/a.py" not in out
        assert out.startswith("diff --git a/src/b.py")

    def test_all_paths_kept_verbatim(self):
        assert _restrict_diff_to_paths(_TWO_FILE_DIFF, {"src/a.py", "src/b.py"}) == _TWO_FILE_DIFF

    def test_no_matching_paths_yields_empty(self):
        assert _restrict_diff_to_paths(_TWO_FILE_DIFF, {"other.py"}).strip() == ""

    def test_restricted_diff_still_parses(self):
        out = _restrict_diff_to_paths(_TWO_FILE_DIFF, {"src/a.py"})
        patch_set = parse_diff(out)
        assert [f.path for f in patch_set.files] == ["src/a.py"]


class TestAgenticToolsOnIndexedRepos:
    """Agentic tools should be available on indexed repos when enabled."""

    def _make_provider(self) -> MagicMock:
        from mira.models import PRInfo

        mock_provider = MagicMock()
        mock_provider.get_pr_info = AsyncMock(
            return_value=PRInfo(
                title="t",
                description="",
                base_branch="main",
                head_branch="f",
                url="https://github.com/test/repo/pull/1",
                number=1,
                owner="test",
                repo="repo",
            )
        )
        mock_provider.get_pr_diff = AsyncMock(return_value=_TWO_FILE_DIFF)
        mock_provider.get_repo_tree = AsyncMock(return_value=["src/a.py", "src/b.py"])
        mock_provider.get_unresolved_bot_threads = AsyncMock(return_value=[])
        mock_provider.find_bot_comment = AsyncMock(return_value=None)
        mock_provider.post_comment = AsyncMock()
        mock_provider.update_comment = AsyncMock()
        mock_provider.resolve_outdated_review_threads = AsyncMock(return_value=0)
        return mock_provider

    @pytest.mark.asyncio
    async def test_fetcher_set_on_indexed_repo_with_agentic_tools(self, monkeypatch, tmp_path):
        """When agentic_tools=True and index has data, _agentic_source_fetcher
        is set so the reviewer can use read_file/grep_repo."""
        from unittest.mock import MagicMock

        from mira.config import MiraConfig
        from mira.core.engine import ReviewEngine
        from mira.index.store import FileSummary, IndexStore

        monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))

        store = IndexStore.open("test", "repo")
        store.upsert_summary(
            FileSummary(path="src/a.py", language="python", summary="Module a", content_hash="h")
        )
        store.close()

        config = MiraConfig()
        config.review.agentic_tools = True
        config.review.code_context = True
        config.review.security_pass = False
        config.review.self_critique = False

        mock_llm = MagicMock()
        mock_llm.review = AsyncMock(return_value="{}")
        mock_llm.count_tokens = MagicMock(return_value=100)
        mock_llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        engine = ReviewEngine(config=config, llm=mock_llm, provider=self._make_provider())
        await engine.review_pr("https://github.com/test/repo/pull/1")

        assert engine._agentic_source_fetcher is not None

    @pytest.mark.asyncio
    async def test_fetcher_not_set_when_agentic_tools_disabled(self, monkeypatch, tmp_path):
        """When agentic_tools=False, _agentic_source_fetcher stays None even
        on indexed repos."""
        from unittest.mock import MagicMock

        from mira.config import MiraConfig
        from mira.core.engine import ReviewEngine
        from mira.index.store import FileSummary, IndexStore

        monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))

        store = IndexStore.open("test", "repo")
        store.upsert_summary(
            FileSummary(path="src/a.py", language="python", summary="Module a", content_hash="h")
        )
        store.close()

        config = MiraConfig()
        config.review.agentic_tools = False
        config.review.code_context = True
        config.review.security_pass = False
        config.review.self_critique = False

        mock_llm = MagicMock()
        mock_llm.review = AsyncMock(return_value="{}")
        mock_llm.count_tokens = MagicMock(return_value=100)
        mock_llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        engine = ReviewEngine(config=config, llm=mock_llm, provider=self._make_provider())
        await engine.review_pr("https://github.com/test/repo/pull/1")

        assert engine._agentic_source_fetcher is None


class TestAgenticSecurityPass(TestAgenticToolsOnIndexedRepos):
    """Security pass runs the agentic loop when enabled; one-shot when it bails."""

    _SECURITY_FILE_DIFF = FileDiff(
        path="src/auth.py",
        change_type=FileChangeType.MODIFIED,
        language="python",
        added_lines=3,
        deleted_lines=0,
        hunks=[
            SimpleNamespace(
                target_start=1,
                target_length=4,
                content=" x = 0\n+y = 1\n+if y == SECRET:\n+    login()\n",
            )
        ],
    )

    _SECURITY_CANNED = json.dumps(
        {
            "comments": [
                {
                    "path": "src/auth.py",
                    "line": 2,
                    "severity": "blocker",
                    "category": "security",
                    "title": "Hardcoded secret",
                    "body": "Do not hardcode the auth token.",
                    "confidence": 0.9,
                }
            ],
            "summary": "s",
            "metadata": {"reviewed_files": 1},
        }
    )

    async def _engine_with_index(self, monkeypatch, tmp_path, **config_overrides):
        from mira.config import MiraConfig
        from mira.core.engine import ReviewEngine
        from mira.index.store import FileSummary, IndexStore

        monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))

        store = IndexStore.open("test", "repo")
        store.upsert_summary(
            FileSummary(path="src/a.py", language="python", summary="Module a", content_hash="h")
        )
        store.close()

        config = MiraConfig()
        config.review.agentic_tools = True
        config.review.code_context = True
        config.review.self_critique = False
        for key, value in config_overrides.items():
            setattr(config.review, key, value)

        mock_llm = MagicMock()
        mock_llm.review = AsyncMock(return_value="{}")
        mock_llm.count_tokens = MagicMock(return_value=100)
        mock_llm.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        engine = ReviewEngine(config=config, llm=mock_llm, provider=self._make_provider())
        await engine.review_pr("https://github.com/test/repo/pull/1")
        return engine

    @pytest.mark.asyncio
    async def test_security_agentic_factory_built(self, monkeypatch, tmp_path):
        """security_agentic on (default) + live fetcher → pass gets a factory
        that yields per-chunk AgenticToolExecutor instances."""
        from mira.core import engine as engine_mod
        from mira.llm.agentic_tools import AgenticToolExecutor

        seen: dict = {}

        async def fake_sec_pass(llm, files, narrowed, pr_title="", **kw):
            seen.update(kw)
            return []

        monkeypatch.setattr(engine_mod, "security_review_pass", fake_sec_pass)

        engine = await self._engine_with_index(
            monkeypatch, tmp_path, security_pass=True, security_agentic=True
        )

        assert engine._agentic_source_fetcher is not None
        factory = seen["agentic_executor_factory"]
        assert callable(factory)

        exec1, exec2 = factory(), factory()
        assert isinstance(exec1, AgenticToolExecutor)
        assert isinstance(exec2, AgenticToolExecutor)
        assert exec1 is not exec2, "factory must yield a fresh executor per chunk"
        assert exec1.source_fetcher is engine._agentic_source_fetcher
        assert exec1.repo_tree == list(engine._agentic_repo_tree)
        assert seen["security_llm"] is engine.security_llm

    @pytest.mark.asyncio
    async def test_security_agentic_off_no_factory(self, monkeypatch, tmp_path):
        """security_agentic=False → factory stays None even with a live fetcher."""
        from mira.core import engine as engine_mod

        seen: dict = {}

        async def fake_sec_pass(llm, files, narrowed, pr_title="", **kw):
            seen.update(kw)
            return []

        monkeypatch.setattr(engine_mod, "security_review_pass", fake_sec_pass)

        engine = await self._engine_with_index(
            monkeypatch, tmp_path, security_pass=True, security_agentic=False
        )

        assert engine._agentic_source_fetcher is not None
        assert seen["agentic_executor_factory"] is None

    @pytest.mark.asyncio
    async def test_agentic_loop_used_when_factory_given(self, monkeypatch):
        """With a factory, the agentic loop runs on the security tier and the
        one-shot fallback is never attempted."""
        from mira.core.passes import security_review_pass

        loop_mock = AsyncMock(return_value=self._SECURITY_CANNED)
        monkeypatch.setattr("mira.core.passes.agentic_review_loop", loop_mock)

        sec_llm = MagicMock(spec=LLMProvider)
        sec_llm.count_tokens = MagicMock(return_value=100)
        sec_llm.complete_with_tools = AsyncMock(
            side_effect=AssertionError("one-shot fallback must not run when the loop submits")
        )
        main_llm = MagicMock(spec=LLMProvider)
        main_llm.complete_with_tools = AsyncMock(
            side_effect=AssertionError("one-shot fallback must not run when the loop submits")
        )

        with patch("mira.core.passes.load_config") as mock_cfg:
            mock_cfg.return_value = MiraConfig()
            out = await security_review_pass(
                main_llm,
                [self._SECURITY_FILE_DIFF],
                [self._SECURITY_FILE_DIFF],
                "title",
                security_llm=sec_llm,
                agentic_executor_factory=lambda: MagicMock(),
            )

        loop_mock.assert_awaited_once()
        provider = loop_mock.call_args[0][0]
        assert provider is sec_llm, "loop must run on the security-tier provider"
        main_llm.complete_with_tools.assert_not_called()
        assert out
        assert all(c.source_pass == "security" and c.category == "security" for c in out)

    @pytest.mark.asyncio
    async def test_loop_bails_falls_back_to_one_shot(self, monkeypatch):
        """Loop bails (returns "") → one-shot security-tier call is the floor
        and its comments still come back tagged security."""
        from mira.core.passes import security_review_pass

        loop_mock = AsyncMock(return_value="")
        monkeypatch.setattr("mira.core.passes.agentic_review_loop", loop_mock)

        llm = MagicMock(spec=LLMProvider)

        # No tool calls: the agentic loop exits and the forced review runs.

        llm.complete_agentic = AsyncMock(return_value={"content": "", "tool_calls": []})
        llm.count_tokens = MagicMock(return_value=100)
        llm.complete_with_tools = AsyncMock(return_value=self._SECURITY_CANNED)

        with patch("mira.core.passes.load_config") as mock_cfg:
            mock_cfg.return_value = MiraConfig()
            out = await security_review_pass(
                llm,
                [self._SECURITY_FILE_DIFF],
                [self._SECURITY_FILE_DIFF],
                "title",
                security_llm=llm,
                agentic_executor_factory=lambda: MagicMock(),
            )

        loop_mock.assert_awaited_once()
        llm.complete_with_tools.assert_called_once()
        assert len(out) == 1
        assert out[0].source_pass == "security"
        assert out[0].category == "security"

    @pytest.mark.asyncio
    async def test_loop_raises_falls_back_to_one_shot(self, monkeypatch):
        """If the loop ever raises (executor bug, uncaught tool error), the
        exception must be contained and the one-shot retry path must still
        run — the pass must never propagate into the main review."""
        from mira.core.passes import security_review_pass

        loop_mock = AsyncMock(side_effect=RuntimeError("executor blew up"))
        monkeypatch.setattr("mira.core.passes.agentic_review_loop", loop_mock)

        sec_llm = MagicMock(spec=LLMProvider)
        sec_llm.count_tokens = MagicMock(return_value=100)
        sec_llm.complete_with_tools = AsyncMock(side_effect=RuntimeError("security tier down"))
        main_llm = MagicMock(spec=LLMProvider)
        main_llm.complete_with_tools = AsyncMock(return_value=self._SECURITY_CANNED)

        with patch("mira.core.passes.load_config") as mock_cfg:
            mock_cfg.return_value = MiraConfig()
            # Must return, not raise — and land on the fallback-LLM retry.
            out = await security_review_pass(
                main_llm,
                [self._SECURITY_FILE_DIFF],
                [self._SECURITY_FILE_DIFF],
                "title",
                security_llm=sec_llm,
                agentic_executor_factory=lambda: MagicMock(),
            )

        loop_mock.assert_awaited_once()
        sec_llm.complete_with_tools.assert_called_once()
        main_llm.complete_with_tools.assert_called_once()
        assert len(out) == 1
        assert out[0].source_pass == "security"


class TestIncrementalWalkthroughScope:
    """Round 2 reviews the latest push, but the walkthrough describes the whole PR.

    Regression for miracodeai/mira#434: the second review of a 25-file PR
    rewrote the walkthrough with a summary of the 5-file fix push, a fresh
    5/5 and "5 files reviewed", with nothing to say why.
    """

    _FULL = (
        "diff --git a/a.py b/a.py\n"
        "--- a/a.py\n"
        "+++ b/a.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
        "diff --git a/b.py b/b.py\n"
        "--- a/b.py\n"
        "+++ b/b.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )
    _INCREMENTAL = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-new\n+newer\n"
    # A round-1 comment as the bot posts it: category, severity badge, title.
    _OPEN_THREAD_BODY = (
        "**Configuration**  \n⚠️ Warning\n\n**Patterns are never stripped**\n\nDetails."
    )

    def _provider(self, threads):
        from mira.models import PRInfo

        provider = MagicMock()
        provider.get_pr_info = AsyncMock(
            return_value=PRInfo(
                title="t",
                description="",
                base_branch="main",
                head_branch="f",
                url="https://github.com/o/r/pull/1",
                number=1,
                owner="o",
                repo="r",
                head_sha="7f017290aa05",
            )
        )
        provider.get_pr_diff = AsyncMock(return_value=self._FULL)
        provider.get_compare_diff = AsyncMock(return_value=self._INCREMENTAL)
        provider.get_unresolved_bot_threads = AsyncMock(return_value=[])
        provider.get_all_bot_threads = AsyncMock(return_value=threads)
        provider.find_bot_comment = AsyncMock(return_value=None)
        provider.post_comment = AsyncMock()
        provider.update_comment = AsyncMock()
        provider.resolve_outdated_review_threads = AsyncMock(return_value=0)
        provider.start_check_run = AsyncMock(return_value=0)
        provider.finish_check_run = AsyncMock()
        return provider

    def _engine(self, provider, monkeypatch, last_sha, captured):
        from mira.models import ReviewResult, WalkthroughResult

        mock_db = MagicMock()
        mock_db.get_last_reviewed_sha = MagicMock(return_value=last_sha)
        mock_db.get_repo = MagicMock(return_value=None)
        mock_db.set_last_reviewed_sha = MagicMock()
        monkeypatch.setattr("mira.dashboard.api._app_db", mock_db)

        async def fake_internal(self, diff_text, **kwargs):
            captured["diff_text"] = diff_text
            captured["walkthrough_diff_text"] = kwargs.get("walkthrough_diff_text")
            return ReviewResult(
                summary="",
                reviewed_files=1,
                reviewed_paths=["a.py"],
                walkthrough=WalkthroughResult(
                    summary="Whole-PR summary.",
                    confidence_score=WalkthroughConfidenceScore(
                        score=5, label="Safe", reason="fine"
                    ),
                ),
            )

        monkeypatch.setattr(ReviewEngine, "_review_diff_internal", fake_internal)
        config = MiraConfig()
        config.review.overlap.enabled = False
        return ReviewEngine(config=config, llm=AsyncMock(), provider=provider, bot_name="mira")

    @pytest.mark.asyncio
    async def test_round_2_reviews_push_but_describes_whole_pr(self, monkeypatch):
        from mira.models import BotThreadRecord

        open_thread = BotThreadRecord(
            thread_id="t", path="b.py", line=1, body=self._OPEN_THREAD_BODY, is_resolved=False
        )
        provider = self._provider([open_thread])
        captured: dict = {}
        engine = self._engine(provider, monkeypatch, "134545e90f1c", captured)

        result = await engine.review_pr("https://github.com/o/r/pull/1")

        # The push is what gets reviewed; the whole PR is what gets described.
        assert captured["diff_text"] == self._INCREMENTAL
        assert captured["walkthrough_diff_text"] == self._FULL
        assert result.incremental_since == "134545e90f1c"
        assert result.pr_file_count == 2

        posted = [c.args[1] for c in provider.post_comment.call_args_list if "in PR" in c.args[1]]
        assert len(posted) == 1, provider.post_comment.call_args_list
        markdown = posted[0]
        assert "Incremental" not in markdown
        assert "*2 files in PR · 1 reviewed in this push · 1 unresolved thread*" in markdown

        # The warning left open from round 1 holds the score and is listed.
        assert result.walkthrough.confidence_score.score == 4
        assert result.walkthrough.confidence_score.label == "Earlier findings still open"
        assert "<b>Confidence: 4/5</b>" in markdown
        assert (
            "- `b.py:1` — Still open from an earlier review: Patterns are never stripped"
            in markdown
        )
        # The review's own key issues are not rewritten for the review summary.
        assert result.key_issues == []

        details = provider.finish_check_run.call_args.kwargs["details"]
        assert details == "2 files in PR · 1 reviewed in this push"

    @pytest.mark.asyncio
    async def test_round_1_describes_the_reviewed_diff(self, monkeypatch):
        provider = self._provider([])
        captured: dict = {}
        engine = self._engine(provider, monkeypatch, "", captured)

        result = await engine.review_pr("https://github.com/o/r/pull/1")

        assert captured["diff_text"] == self._FULL
        assert captured["walkthrough_diff_text"] is None
        assert result.incremental_since == ""
        assert result.walkthrough.confidence_score.score == 5
        posted = [
            c.args[1] for c in provider.post_comment.call_args_list if "reviewed" in c.args[1]
        ]
        assert len(posted) == 1
        assert "*1 file reviewed*" in posted[0]
        assert "in PR" not in posted[0]

    def test_full_review_check_details_unchanged(self):
        from mira.models import ReviewResult

        assert ReviewEngine._check_details(ReviewResult(reviewed_files=25)) == "25 files reviewed"

    def test_incremental_check_details_count_new_comments(self):
        from mira.models import ReviewResult

        comment = ReviewComment(
            path="a.py",
            line=1,
            end_line=None,
            severity=Severity.WARNING,
            category="other",
            title="t",
            body="b",
            confidence=0.9,
        )
        details = ReviewEngine._check_details(
            ReviewResult(
                reviewed_files=5, comments=[comment], incremental_since="abc", pr_file_count=25
            )
        )
        assert details.startswith("25 files in PR · 5 reviewed in this push · 1 new comment")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("resolved", "outdated", "score"),
        [(False, False, 2), (True, False, 5), (False, True, 5)],
        ids=["open-blocker", "resolved-blocker", "outdated-blocker"],
    )
    async def test_review_rest_preserves_open_blockers_in_the_formal_score(
        self, monkeypatch, tmp_path, mock_llm, resolved, outdated, score
    ):
        from mira.providers.github import GitHubProvider

        monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
        monkeypatch.delenv("DATABASE_URL", raising=False)
        app_db = MagicMock()
        app_db.get_repo.return_value = None
        app_db.get_pr_review_progress.return_value = None
        app_db.get_last_reviewed_sha.return_value = "a" * 40
        monkeypatch.setattr("mira.dashboard.api._app_db", app_db)

        github = GitHubProvider(token="test")
        github._graphql_request = AsyncMock(
            return_value={
                "viewer": {"login": "mira-pm[bot]"},
                "repository": {
                    "pullRequest": {
                        "reviewThreads": {
                            "pageInfo": {"hasNextPage": False},
                            "nodes": [
                                {
                                    "id": "t",
                                    "isResolved": resolved,
                                    "isOutdated": outdated,
                                    "comments": {
                                        "nodes": [
                                            {
                                                "path": "a.py",
                                                "line": 1,
                                                "body": "**Correctness**  \n🛑 Blocker\n\n**Earlier issue**",
                                                "author": {"login": "mira-pm"},
                                            }
                                        ]
                                    },
                                }
                            ],
                        }
                    }
                },
            }
        )
        provider = self._provider([])
        provider.get_all_bot_threads.side_effect = github.get_all_bot_threads
        provider.post_review = AsyncMock(return_value=[])
        pr_info = provider.get_pr_info.return_value
        pr_info.head_sha = "b" * 40
        mock_llm.review.return_value = '{"comments": [], "summary": "No new findings"}'
        walkthrough = json.loads(_WALKTHROUGH_LLM_RESPONSE)
        walkthrough["confidence_score"] = {"score": 5, "label": "Safe", "reason": "Clean"}
        mock_llm.walkthrough.return_value = json.dumps(walkthrough)

        config = MiraConfig()
        config.review.overlap.enabled = False
        config.review.agentic_tools = False
        config.review.code_context = False
        engine = ReviewEngine(config=config, llm=mock_llm, provider=provider, bot_name="mira")
        engine._review_only_paths = {"b.py"}
        engine._review_only_paths_head = pr_info.head_sha

        result = await engine.review_pr(pr_info.url)

        assert result.reviewed_paths == ["b.py"]
        assert result.comments == []
        assert result.formal_review_score == score
        provider.get_all_bot_threads.assert_awaited_once_with(pr_info, None)
        provider.get_compare_diff.assert_not_awaited()
        provider.post_review.assert_awaited_once_with(pr_info, result, bot_name="mira")
        posted = provider.post_comment.await_args.args[1]
        assert posted.endswith(result.score_block(pr_info.head_sha))
        assert "Still open from an earlier review:" not in posted
        assert "unresolved thread" not in posted

    @pytest.mark.asyncio
    async def test_outdated_open_thread_is_ignored(self, monkeypatch):
        """An unresolved thread whose code has since changed does not hold the score."""
        from mira.models import BotThreadRecord

        outdated = BotThreadRecord(
            thread_id="t",
            path="b.py",
            line=1,
            body=self._OPEN_THREAD_BODY,
            is_resolved=False,
            is_outdated=True,
        )
        provider = self._provider([outdated])
        captured: dict = {}
        engine = self._engine(provider, monkeypatch, "134545e90f1c", captured)

        result = await engine.review_pr("https://github.com/o/r/pull/1")

        assert captured["walkthrough_diff_text"] == self._FULL  # still round 2
        assert result.walkthrough.confidence_score.score == 5
        posted = [c.args[1] for c in provider.post_comment.call_args_list if "in PR" in c.args[1]]
        assert len(posted) == 1
        assert "*2 files in PR \u00b7 1 reviewed in this push*" in posted[0]
        assert "Still open" not in posted[0]


class TestClampWithOpenThreads:
    """Unresolved threads from earlier rounds count in the whole-PR verdict."""

    def _wt(self, score=5, label="Safe", reason="fine"):
        return WalkthroughResult(
            confidence_score=WalkthroughConfidenceScore(score=score, label=label, reason=reason)
        )

    def _thread(self, badge, path="x.py", line=1):
        from mira.models import BotThreadRecord

        return BotThreadRecord(
            thread_id="t",
            path=path,
            line=line,
            body=f"**Note**\n{badge}\n\n**Title here**\n\nbody",
            is_resolved=False,
        )

    def _comment(self, severity):
        return ReviewComment(
            path="x.py",
            line=1,
            end_line=None,
            severity=severity,
            category="other",
            title="t",
            body="b",
            confidence=0.9,
        )

    def test_open_blocker_forces_two(self):
        wt = self._wt()
        _clamp_confidence_to_findings(
            wt, [], open_threads=[self._thread("\U0001f6d1 Blocker — must fix before merge")]
        )
        assert wt.confidence_score.score == 2
        assert wt.confidence_score.label == "Do not merge"
        assert "1 blocker" in wt.confidence_score.reason
        assert "1 still open from an earlier review" in wt.confidence_score.reason

    def test_open_warning_caps_at_four_when_nothing_new(self):
        wt = self._wt()
        _clamp_confidence_to_findings(wt, [], open_threads=[self._thread("⚠️ Warning")])
        assert wt.confidence_score.score == 4
        assert wt.confidence_score.label == "Earlier findings still open"
        assert "1 warning from an earlier review is still open" in wt.confidence_score.reason

    def test_open_warnings_add_to_new_ones(self):
        wt = self._wt()
        _clamp_confidence_to_findings(
            wt,
            [self._comment(Severity.WARNING), self._comment(Severity.WARNING)],
            open_threads=[self._thread("⚠️ Warning")],
        )
        assert wt.confidence_score.score == 3
        assert wt.confidence_score.label == "Needs review"
        assert "3 warnings" in wt.confidence_score.reason
        assert "1 still open from an earlier review" in wt.confidence_score.reason

    def test_open_nitpick_and_suggestion_do_not_move_score(self):
        wt = self._wt()
        _clamp_confidence_to_findings(
            wt,
            [],
            open_threads=[
                self._thread("\U0001f4ac Nitpick"),
                self._thread("\U0001f4a1 Suggestion", line=2),
            ],
        )
        assert wt.confidence_score.score == 5
        assert wt.confidence_score.label == "No issues to flag"

    def test_unreadable_badge_is_ignored(self):
        from mira.models import BotThreadRecord

        wt = self._wt()
        hand_written = BotThreadRecord(
            thread_id="t", path="x.py", line=1, body="hand-written note", is_resolved=False
        )
        _clamp_confidence_to_findings(wt, [], open_threads=[hand_written])
        assert wt.confidence_score.score == 5

    def test_low_score_left_alone(self):
        wt = self._wt(score=2, label="Major concerns", reason="original")
        _clamp_confidence_to_findings(wt, [], open_threads=[self._thread("⚠️ Warning")])
        assert wt.confidence_score.score == 2
        assert wt.confidence_score.label == "Major concerns"
        assert wt.confidence_score.reason == "original"

    def test_outdated_thread_is_ignored(self):
        from mira.models import BotThreadRecord

        wt = self._wt()
        outdated = BotThreadRecord(
            thread_id="t",
            path="x.py",
            line=1,
            body="**Note**\n\U0001f6d1 Blocker \u2014 must fix before merge\n\n**Title**\n\nbody",
            is_resolved=False,
            is_outdated=True,
        )
        _clamp_confidence_to_findings(wt, [], open_threads=[outdated])
        assert wt.confidence_score.score == 5
        assert wt.confidence_score.label == "No issues to flag"


class TestOpenThreadKeyIssues:
    def _thread(self, path, line, title="Old finding"):
        from mira.models import BotThreadRecord

        return BotThreadRecord(
            thread_id="t",
            path=path,
            line=line,
            body=f"**Note**\n⚠️ Warning\n\n**{title}**\n\nbody",
            is_resolved=False,
        )

    def test_appends_open_threads_after_this_rounds_issues(self):
        from mira.core.engine import _with_open_thread_issues

        mine = [KeyIssue(issue="New", path="a.py", line=3)]
        merged = _with_open_thread_issues(mine, [self._thread("b.py", 7)])
        assert merged == [
            mine[0],
            KeyIssue(issue="Still open from an earlier review: Old finding", path="b.py", line=7),
        ]
        assert mine == [KeyIssue(issue="New", path="a.py", line=3)]

    def test_skips_threads_already_named_at_that_place(self):
        from mira.core.engine import _with_open_thread_issues

        mine = [KeyIssue(issue="New", path="b.py", line=7)]
        assert _with_open_thread_issues(mine, [self._thread("b.py", 7)]) == mine

    def test_untitled_thread_points_at_the_thread(self):
        from mira.core.engine import _with_open_thread_issues
        from mira.models import BotThreadRecord

        bare = BotThreadRecord(thread_id="t", path="c.py", line=2, body="", is_resolved=False)
        merged = _with_open_thread_issues([], [bare])
        assert merged == [
            KeyIssue(
                issue="Still open from an earlier review: see the open thread", path="c.py", line=2
            )
        ]

    def test_outdated_thread_is_skipped(self):
        from mira.core.engine import _with_open_thread_issues
        from mira.models import BotThreadRecord

        outdated = BotThreadRecord(
            thread_id="t",
            path="b.py",
            line=7,
            body="**Note**\n\u26a0\ufe0f Warning\n\n**Old finding**\n\nbody",
            is_resolved=False,
            is_outdated=True,
        )
        assert _with_open_thread_issues([], [outdated]) == []


class TestLlmLimitReason:
    def test_quota_beats_rate(self):
        from mira.core.engine import (
            QUOTA_EXHAUSTED_REASON,
            _llm_limit_reason,
        )
        from mira.exceptions import QuotaExhaustedError, RateLimitedError

        errs = [
            RateLimitedError("rate_limited", status=429, body=""),
            QuotaExhaustedError("quota_exhausted", status=429, body=""),
        ]
        assert _llm_limit_reason(errs) == QUOTA_EXHAUSTED_REASON

    def test_wrapped_and_string_errors(self):
        from mira.core.engine import RATE_LIMITED_REASON, _llm_limit_reason
        from mira.exceptions import LLMError, RateLimitedError

        try:
            try:
                raise RateLimitedError("rate_limited", status=429, body="")
            except RateLimitedError as inner:
                raise LLMError("tool_call_failed", model="m", error=inner) from inner
        except LLMError as outer:
            assert _llm_limit_reason([outer]) == RATE_LIMITED_REASON
        assert _llm_limit_reason(["LLMError: LLM API error 429: {...}"]) == RATE_LIMITED_REASON
        assert _llm_limit_reason(["parse failed at line 1310"]) is None
        assert _llm_limit_reason([ValueError("boom")]) is None


class TestInferCommentPath:
    def test_single_file(self):
        from mira.core.engine import _infer_comment_path

        files = [FileDiff(path="a.py", change_type=FileChangeType.MODIFIED, hunks=[])]
        assert _infer_comment_path({}, files) == "a.py"

    def test_unique_existing_code_match(self):
        from mira.core.engine import _infer_comment_path
        from mira.models import HunkInfo

        files = [
            FileDiff(
                path="a.py",
                change_type=FileChangeType.MODIFIED,
                hunks=[HunkInfo(1, 1, 1, 1, "+x = compute()")],
            ),
            FileDiff(
                path="b.py",
                change_type=FileChangeType.MODIFIED,
                hunks=[HunkInfo(1, 1, 1, 1, "+y = 2")],
            ),
        ]
        assert _infer_comment_path({"existing_code": "x = compute()"}, files) == "a.py"
        assert _infer_comment_path({"existing_code": "nope"}, files) is None
        assert _infer_comment_path({}, files) is None
