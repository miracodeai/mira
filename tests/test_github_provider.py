"""Tests for GitHub provider."""

from __future__ import annotations

import base64
import importlib
import os
import time
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from github import GithubException

from mira.core.diff_parser import parse_diff
from mira.exceptions import ProviderError
from mira.models import FileChangeType, PRInfo, ReviewComment, ReviewResult, Severity
from mira.providers import github as gh_provider
from mira.providers.github import (
    _CATEGORY_DISPLAY,
    GitHubProvider,
    _async_constant,
    _format_comment_body,
    _normalize_permission,
    parse_pr_url,
)


class TestParsePRUrl:
    def test_full_url(self):
        owner, repo, number = parse_pr_url("https://github.com/octocat/hello/pull/42")
        assert owner == "octocat"
        assert repo == "hello"
        assert number == 42

    def test_shorthand(self):
        owner, repo, number = parse_pr_url("octocat/hello#42")
        assert owner == "octocat"
        assert repo == "hello"
        assert number == 42

    def test_full_url_with_trailing_slash(self):
        # The regex won't match trailing slash, but the number extraction works
        owner, repo, number = parse_pr_url("https://github.com/owner/repo/pull/123")
        assert owner == "owner"
        assert repo == "repo"
        assert number == 123

    def test_invalid_url(self):
        with pytest.raises(ProviderError, match="Cannot parse PR URL"):
            parse_pr_url("not a valid url")

    def test_empty_string(self):
        with pytest.raises(ProviderError):
            parse_pr_url("")

    def test_http_url(self):
        owner, repo, number = parse_pr_url("http://github.com/owner/repo/pull/1")
        assert owner == "owner"
        assert repo == "repo"
        assert number == 1


class TestGitHubProvider:
    def test_requires_token(self):
        with pytest.raises(ProviderError, match="token is required"):
            GitHubProvider(token="")


class TestGetRepoPermission:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("raw", "normalized"),
        [
            ("admin", "write"),
            ("maintain", "write"),
            ("push", "write"),
            ("write", "write"),
            ("triage", "read"),
            ("pull", "read"),
            ("read", "read"),
            ("none", "none"),
            ("unexpected", None),
        ],
    )
    async def test_normalizes_permission_levels(self, raw, normalized):
        assert _normalize_permission(raw) == normalized

    @pytest.mark.asyncio
    async def test_fetches_collaborator_permission(self):
        provider = GitHubProvider("token")
        repo = MagicMock()
        repo.get_collaborator_permission.return_value = "admin"
        provider._make_client = MagicMock(
            return_value=MagicMock(get_repo=MagicMock(return_value=repo))
        )

        assert await provider.get_repo_permission("o", "r", "alice") == "write"
        repo.get_collaborator_permission.assert_called_once_with("alice")

    @pytest.mark.asyncio
    async def test_missing_collaborator_is_none(self):
        provider = GitHubProvider("token")
        repo = MagicMock()
        repo.get_collaborator_permission.side_effect = GithubException(404, {}, {})
        provider._make_client = MagicMock(
            return_value=MagicMock(get_repo=MagicMock(return_value=repo))
        )

        assert await provider.get_repo_permission("o", "r", "alice") == "none"


def _make_pr_info() -> PRInfo:
    return PRInfo(
        title="Test",
        description="desc",
        base_branch="main",
        head_branch="feat",
        url="https://github.com/o/r/pull/1",
        number=1,
        owner="o",
        repo="r",
    )


class TestGitHubRetry:
    """Fix 5: Retry behaviour for GitHub API calls."""

    @pytest.mark.asyncio
    async def test_get_pr_info_retries_on_transient_error(self):
        """get_pr_info retries and succeeds on the second attempt."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        call_count = 0
        mock_pr = MagicMock()
        mock_pr.title = "PR"
        mock_pr.body = "desc"
        mock_pr.base.ref = "main"
        mock_pr.head.ref = "feat"
        mock_pr.html_url = "https://github.com/o/r/pull/1"
        mock_pr.number = 1

        mock_repo = MagicMock()

        def _get_pull(n):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ConnectionError("transient")
            return mock_pr

        mock_repo.get_pull = _get_pull

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("mira.providers.github.Github", return_value=mock_gh):
            result = await provider.get_pr_info("https://github.com/o/r/pull/1")
        assert result.title == "PR"
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_get_pr_info_exhausts_retries(self):
        """get_pr_info raises ProviderError after all retries fail."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        mock_repo = MagicMock()
        mock_repo.get_pull.side_effect = ConnectionError("always fails")

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with (
            patch("mira.providers.github.Github", return_value=mock_gh),
            pytest.raises(ProviderError, match="Failed to fetch PR info"),
        ):
            await provider.get_pr_info("https://github.com/o/r/pull/1")

        assert mock_repo.get_pull.call_count == 3

    @pytest.mark.asyncio
    async def test_get_pr_diff_retries_on_transient_error(self):
        """get_pr_diff retries transient HTTP errors."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        call_count = 0
        pr_info = _make_pr_info()

        async def _mock_request(self, method, url, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise httpx.ConnectError("transient")
            return httpx.Response(
                200,
                text="diff content",
                request=httpx.Request("GET", url),
            )

        with patch.object(httpx.AsyncClient, "request", _mock_request):
            result = await provider.get_pr_diff(pr_info)

        assert result == "diff content"
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_get_pr_diff_exhausts_retries(self):
        """get_pr_diff raises ProviderError after all retries fail."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        pr_info = _make_pr_info()

        call_count = 0

        async def _mock_request(self, method, url, **kwargs):
            nonlocal call_count
            call_count += 1
            raise httpx.ConnectError("always fails")

        with (
            patch.object(httpx.AsyncClient, "request", _mock_request),
            pytest.raises(ProviderError, match="Failed to fetch PR diff"),
        ):
            await provider.get_pr_diff(pr_info)

        assert call_count == 3

    @pytest.mark.asyncio
    async def test_post_review_retries_on_transient_error(self):
        """post_review retries and succeeds on the second attempt."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        pr_info = _make_pr_info()
        result = ReviewResult(
            comments=[
                ReviewComment(
                    path="a.py",
                    line=1,
                    end_line=None,
                    severity=Severity.WARNING,
                    category="bug",
                    title="Issue",
                    body="desc",
                    confidence=0.9,
                )
            ],
            summary="Found issues",
        )

        call_count = 0
        mock_commit = MagicMock()
        mock_pr = MagicMock()
        mock_pr.get_commits.return_value = [mock_commit]

        mock_repo = MagicMock()

        def _get_pull(n):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ConnectionError("transient")
            return mock_pr

        mock_repo.get_pull = _get_pull

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("mira.providers.github.Github", return_value=mock_gh):
            await provider.post_review(pr_info, result)
        assert call_count == 2
        mock_pr.create_review.assert_called_once()

    @pytest.mark.asyncio
    async def test_post_review_no_commits_not_retried(self):
        """ProviderError('PR has no commits') is permanent and should not be retried."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        pr_info = _make_pr_info()
        result = ReviewResult(
            comments=[
                ReviewComment(
                    path="a.py",
                    line=1,
                    end_line=None,
                    severity=Severity.WARNING,
                    category="bug",
                    title="Issue",
                    body="desc",
                    confidence=0.9,
                )
            ],
            summary="Found issues",
        )

        mock_pr = MagicMock()
        mock_pr.get_commits.return_value = []  # no commits — permanent error

        mock_repo = MagicMock()
        mock_repo.get_pull.return_value = mock_pr

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with (
            patch("mira.providers.github.Github", return_value=mock_gh),
            pytest.raises(ProviderError, match="PR has no commits"),
        ):
            await provider.post_review(pr_info, result)

        # Should have been called only once — no retries for ProviderError
        mock_repo.get_pull.assert_called_once()


class TestPostReviewGracefulDegradation:
    """When GitHub returns 422 on the batch post (regardless of the
    specific reason — line-mismatch, vague 'internal error', etc.), the
    provider must fall back to individual posts and, if those all fail
    too, post the summary alone. Anything else means a partial outage
    drops the review entirely — see PR#41 where the bot posted nothing
    despite producing 5 valid findings."""

    @pytest.mark.asyncio
    async def test_individual_failures_still_post_summary(self):
        """All inline comments 422 → summary still gets posted on its own."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        pr_info = _make_pr_info()
        result = ReviewResult(
            comments=[
                ReviewComment(
                    path="a.py",
                    line=1,
                    end_line=None,
                    severity=Severity.WARNING,
                    category="bug",
                    title="Issue",
                    body="desc",
                    confidence=0.9,
                ),
            ],
            summary="Found issues",
        )

        gh_422 = GithubException(
            status=422,
            data={"errors": ["An internal error occurred, please try again."]},
        )
        review_calls: list[dict] = []

        def _create_review(**kwargs):
            review_calls.append(kwargs)
            comments = kwargs.get("comments") or []
            # Batch fails; summary-only (empty comments) succeeds.
            if comments:
                raise gh_422

        mock_commit = MagicMock()
        mock_pr = MagicMock()
        mock_pr.get_commits.return_value = [mock_commit]
        mock_pr.create_review.side_effect = _create_review
        mock_pr.create_review_comment.side_effect = gh_422

        mock_repo = MagicMock()
        mock_repo.get_pull.return_value = mock_pr

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("mira.providers.github.Github", return_value=mock_gh):
            await provider.post_review(pr_info, result)

        # 1 batch /reviews call + 1 individual /comments call + 1 summary-
        # only /reviews call.
        assert len(review_calls) == 2  # batch + summary-only
        assert mock_pr.create_review_comment.call_count == 1
        # Summary-only call is the last /reviews call and has comments=[].
        final = review_calls[-1]
        assert final.get("comments") == []
        assert "Mira Review Summary" in final.get("body", "")

    @pytest.mark.asyncio
    async def test_partial_individual_success(self):
        """One bad line, one good line — the good one still posts."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        pr_info = _make_pr_info()
        result = ReviewResult(
            comments=[
                ReviewComment(
                    path="a.py",
                    line=1,
                    end_line=None,
                    severity=Severity.WARNING,
                    category="bug",
                    title="Bad line",
                    body="desc",
                    confidence=0.9,
                ),
                ReviewComment(
                    path="b.py",
                    line=2,
                    end_line=None,
                    severity=Severity.WARNING,
                    category="bug",
                    title="Good line",
                    body="desc",
                    confidence=0.9,
                ),
            ],
            summary="Found issues",
        )

        gh_422 = GithubException(status=422, data={"message": "bad line"})

        def _create_review(**kwargs):
            # Batch /reviews fails to trigger fallback.
            raise gh_422

        def _create_review_comment(**kwargs):
            # Individual /comments: a.py fails, b.py succeeds.
            if kwargs.get("path") == "a.py":
                raise gh_422

        mock_commit = MagicMock()
        mock_pr = MagicMock()
        mock_pr.get_commits.return_value = [mock_commit]
        mock_pr.create_review.side_effect = _create_review
        mock_pr.create_review_comment.side_effect = _create_review_comment

        mock_repo = MagicMock()
        mock_repo.get_pull.return_value = mock_pr

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("mira.providers.github.Github", return_value=mock_gh):
            await provider.post_review(pr_info, result)

        # 1 batch (failed) + 2 individual /comments calls.
        # No summary-only fallback because b.py posted.
        assert mock_pr.create_review.call_count == 1
        assert mock_pr.create_review_comment.call_count == 2


class TestFormatCommentBody:
    """Tests for the richer comment formatting."""

    def _make_comment(self, **overrides) -> ReviewComment:
        defaults = {
            "path": "src/foo.py",
            "line": 10,
            "end_line": None,
            "severity": Severity.WARNING,
            "category": "bug",
            "title": "Something is wrong",
            "body": "Detailed explanation.",
            "confidence": 0.9,
            "suggestion": None,
        }
        defaults.update(overrides)
        return ReviewComment(**defaults)

    def test_basic_comment(self):
        body = _format_comment_body(self._make_comment())
        assert "**Bug**  \n\u26a0\ufe0f Warning" in body
        assert "**Something is wrong**" in body
        assert "Detailed explanation." in body
        assert "Suggested fix:" not in body

    def test_with_suggestion(self):
        body = _format_comment_body(self._make_comment(suggestion="return json.loads(f.read())"))
        assert "```suggestion" in body
        assert "return json.loads(f.read())" in body
        assert "```\n\n>" in body

    def test_blocker_badge(self):
        body = _format_comment_body(self._make_comment(severity=Severity.BLOCKER))
        assert "**Bug**  \n\U0001f6d1 Blocker \u2014 must fix before merge" in body

    def test_unknown_category_fallback(self):
        body = _format_comment_body(self._make_comment(category="unknown_cat"))
        assert "**Note**" in body

    def test_all_known_categories(self):
        for cat, (_emoji, label) in _CATEGORY_DISPLAY.items():
            body = _format_comment_body(self._make_comment(category=cat))
            assert f"**{label}**" in body


class TestFormatCommentBodyAgentPrompt:
    """Tests for agent_prompt rendering in comment body."""

    def _make_comment(self, **overrides) -> ReviewComment:
        defaults = {
            "path": "src/foo.py",
            "line": 10,
            "end_line": None,
            "severity": Severity.WARNING,
            "category": "bug",
            "title": "Something is wrong",
            "body": "Detailed explanation.",
            "confidence": 0.9,
            "suggestion": None,
            "agent_prompt": None,
        }
        defaults.update(overrides)
        return ReviewComment(**defaults)

    def test_with_agent_prompt(self):
        body = _format_comment_body(
            self._make_comment(agent_prompt="In src/foo.py at line 10, replace foo() with bar().")
        )
        assert "<details>" in body
        assert "Prompt for AI Agents" in body
        assert "</details>" in body
        assert "In src/foo.py at line 10, replace foo() with bar()." in body

    def test_without_agent_prompt(self):
        body = _format_comment_body(self._make_comment(agent_prompt=None))
        assert "<details>" not in body
        assert "Prompt for AI Agents" not in body

    def test_agent_prompt_after_suggestion(self):
        body = _format_comment_body(
            self._make_comment(
                suggestion="return bar()",
                agent_prompt="In src/foo.py at line 10, replace foo() with bar().",
            )
        )
        suggestion_pos = body.index("```suggestion")
        details_pos = body.index("<details>")
        assert details_pos > suggestion_pos

    def test_agent_prompt_includes_suggestion_code(self):
        body = _format_comment_body(
            self._make_comment(
                suggestion="return bar()",
                agent_prompt="In src/foo.py at line 10, replace foo() with bar().",
            )
        )
        # The agent prompt section should contain the suggestion code
        details_start = body.index("<details>")
        details_end = body.index("</details>")
        details_section = body[details_start:details_end]
        assert "Apply this code change:" in details_section
        assert "return bar()" in details_section

    def test_agent_prompt_without_suggestion_has_no_code_block(self):
        body = _format_comment_body(
            self._make_comment(
                suggestion=None,
                agent_prompt="In src/foo.py at line 10, check the return value.",
            )
        )
        details_start = body.index("<details>")
        details_end = body.index("</details>")
        details_section = body[details_start:details_end]
        assert "Apply this code change:" not in details_section


class TestPostComment:
    @pytest.mark.asyncio
    async def test_post_comment_calls_create_comment(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        pr_info = _make_pr_info()

        mock_issue = MagicMock()
        mock_repo = MagicMock()
        mock_repo.get_issue.return_value = mock_issue

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("mira.providers.github.Github", return_value=mock_gh):
            await provider.post_comment(pr_info, "Hello world")

        mock_repo.get_issue.assert_called_once_with(1)
        mock_issue.create_comment.assert_called_once_with("Hello world")

    @pytest.mark.asyncio
    async def test_post_comment_retries_on_transient_error(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        pr_info = _make_pr_info()

        call_count = 0
        mock_issue = MagicMock()
        mock_repo = MagicMock()

        def _get_issue(n):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ConnectionError("transient")
            return mock_issue

        mock_repo.get_issue = _get_issue

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("mira.providers.github.Github", return_value=mock_gh):
            await provider.post_comment(pr_info, "Hello")
        assert call_count == 2
        mock_issue.create_comment.assert_called_once_with("Hello")


class TestCheckRuns:
    @pytest.mark.asyncio
    async def test_start_creates_in_progress_run(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        pr_info = replace(_make_pr_info(), head_sha="deadbeef")

        mock_post = AsyncMock(
            side_effect=lambda url, **_kwargs: httpx.Response(
                201, json={"id": 42}, request=httpx.Request("POST", url)
            )
        )
        with patch.object(httpx.AsyncClient, "post", mock_post):
            run_id = await provider.start_check_run(
                pr_info,
                title="Code Review In Progress",
                summary="Mira is analyzing your code changes…",
                details_url=pr_info.url,
            )

        assert run_id == 42
        args, kwargs = mock_post.call_args
        assert args[0].endswith("/repos/o/r/check-runs")
        body = kwargs["json"]
        assert body["name"] == "Mira"
        assert body["head_sha"] == "deadbeef"
        assert body["status"] == "in_progress"
        assert body["details_url"] == "https://github.com/o/r/pull/1"
        assert body["output"]["title"] == "Code Review In Progress"
        assert body["started_at"]
        headers = kwargs["headers"]
        assert headers["Authorization"] == "token test-token"
        assert headers["Accept"] == "application/vnd.github+json"

    @pytest.mark.asyncio
    async def test_start_403_returns_none(self):
        """A missing checks:write permission skips the run instead of retrying."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        pr_info = replace(_make_pr_info(), head_sha="deadbeef")

        mock_post = AsyncMock(
            side_effect=lambda url, **_kwargs: httpx.Response(
                403,
                text="Resource not accessible by integration",
                request=httpx.Request("POST", url),
            )
        )
        with patch.object(httpx.AsyncClient, "post", mock_post):
            run_id = await provider.start_check_run(pr_info, title="t")
        assert run_id is None

    @pytest.mark.asyncio
    async def test_start_no_head_sha_performs_no_call(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        pr_info = replace(_make_pr_info(), head_sha="")

        with patch.object(httpx.AsyncClient, "post") as mock_post:
            run_id = await provider.start_check_run(pr_info)
        assert run_id is None
        assert mock_post.call_count == 0

    @pytest.mark.asyncio
    async def test_finish_patches_run_to_completed(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        pr_info = replace(_make_pr_info(), head_sha="deadbeef")

        mock_patch = AsyncMock(
            side_effect=lambda url, **_kwargs: httpx.Response(
                200, json={"id": 42}, request=httpx.Request("PATCH", url)
            )
        )
        with patch.object(httpx.AsyncClient, "patch", mock_patch):
            await provider.finish_check_run(
                pr_info,
                42,
                "success",
                title="Code Review Complete",
                summary="Review finished successfully.",
                details="2 files reviewed · 1 comment",
            )

        args, kwargs = mock_patch.call_args
        assert args[0].endswith("/repos/o/r/check-runs/42")
        body = kwargs["json"]
        assert body["status"] == "completed"
        assert body["conclusion"] == "success"
        assert body["completed_at"]
        assert body["output"]["title"] == "Code Review Complete"
        # The DETAILS section on GitHub is output.text.
        assert body["output"]["text"] == "2 files reviewed · 1 comment"

    @pytest.mark.asyncio
    async def test_finish_raises_provider_error_on_404(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        pr_info = replace(_make_pr_info(), head_sha="deadbeef")

        mock_patch = AsyncMock(
            side_effect=lambda url, **_kwargs: httpx.Response(
                404, text="Not Found", request=httpx.Request("PATCH", url)
            )
        )
        with (
            patch.object(httpx.AsyncClient, "patch", mock_patch),
            pytest.raises(ProviderError, match="404"),
        ):
            await provider.finish_check_run(pr_info, 42, "success")

    @pytest.mark.asyncio
    async def test_finish_wraps_transport_errors(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        pr_info = replace(_make_pr_info(), head_sha="deadbeef")

        async def _boom(self, url, **kwargs):
            raise httpx.ConnectError("connection refused")

        with (
            patch.object(httpx.AsyncClient, "patch", _boom),
            pytest.raises(ProviderError, match="failed"),
        ):
            await provider.finish_check_run(pr_info, 42, "success")


class TestFindBotComment:
    @pytest.mark.asyncio
    async def test_find_bot_comment_found(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        pr_info = _make_pr_info()

        comment1 = MagicMock()
        comment1.body = "unrelated comment"
        comment1.id = 10

        comment2 = MagicMock()
        comment2.body = "<!-- mira-walkthrough -->\n## Mira PR Walkthrough"
        comment2.id = 42

        mock_issue = MagicMock()
        mock_issue.get_comments.return_value = [comment1, comment2]
        mock_repo = MagicMock()
        mock_repo.get_issue.return_value = mock_issue

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("mira.providers.github.Github", return_value=mock_gh):
            result = await provider.find_bot_comment(pr_info, "<!-- mira-walkthrough -->")
        assert result == 42

    @pytest.mark.asyncio
    async def test_find_bot_comment_not_found(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        pr_info = _make_pr_info()

        comment1 = MagicMock()
        comment1.body = "unrelated comment"
        comment1.id = 10

        mock_issue = MagicMock()
        mock_issue.get_comments.return_value = [comment1]
        mock_repo = MagicMock()
        mock_repo.get_issue.return_value = mock_issue

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("mira.providers.github.Github", return_value=mock_gh):
            result = await provider.find_bot_comment(pr_info, "<!-- mira-walkthrough -->")
        assert result is None

    @pytest.mark.asyncio
    async def test_find_bot_comment_empty_comments(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        pr_info = _make_pr_info()

        mock_issue = MagicMock()
        mock_issue.get_comments.return_value = []
        mock_repo = MagicMock()
        mock_repo.get_issue.return_value = mock_issue

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("mira.providers.github.Github", return_value=mock_gh):
            result = await provider.find_bot_comment(pr_info, "<!-- mira-walkthrough -->")
        assert result is None


class TestUpdateComment:
    @pytest.mark.asyncio
    async def test_update_comment_calls_edit(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        pr_info = _make_pr_info()

        mock_comment = MagicMock()
        mock_issue = MagicMock()
        mock_issue.get_comment.return_value = mock_comment
        mock_repo = MagicMock()
        mock_repo.get_issue.return_value = mock_issue

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("mira.providers.github.Github", return_value=mock_gh):
            await provider.update_comment(pr_info, 42, "new body")

        mock_issue.get_comment.assert_called_once_with(42)
        mock_comment.edit.assert_called_once_with("new body")


# ── Shared helpers for GraphQL-based tests ──────────────────────────────────


def _make_thread_node(
    thread_id: str,
    is_resolved: bool = False,
    is_outdated: bool = True,
    author_login: str | None = "mira-app[bot]",
    body: str = "Hardcoded secret",
    path: str = "src/app.py",
    line: int = 10,
) -> dict:
    """Build a reviewThread node for GraphQL response mocking."""
    author = {"login": author_login} if author_login is not None else None
    return {
        "id": thread_id,
        "isResolved": is_resolved,
        "isOutdated": is_outdated,
        "comments": {
            "nodes": [
                {
                    "author": author,
                    "body": body,
                    "path": path,
                    "line": line,
                }
            ]
        },
    }


def _make_graphql_response(
    thread_nodes: list[dict],
    viewer_login: str = "mira-app[bot]",
    has_next_page: bool = False,
    end_cursor: str | None = None,
) -> dict:
    """Build a full GraphQL response for review threads query."""
    return {
        "data": {
            "viewer": {"login": viewer_login},
            "repository": {
                "pullRequest": {
                    "reviewThreads": {
                        "pageInfo": {
                            "hasNextPage": has_next_page,
                            "endCursor": end_cursor,
                        },
                        "nodes": thread_nodes,
                    }
                }
            },
        }
    }


class TestResolveOutdatedReviewThreads:
    """Tests for resolve_outdated_review_threads using GraphQL."""

    def _make_provider(self) -> GitHubProvider:
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        return provider

    @pytest.mark.asyncio
    async def test_found_and_resolved(self):
        """Only bot-authored, outdated, unresolved threads are resolved."""
        provider = self._make_provider()
        pr_info = _make_pr_info()

        threads = [
            _make_thread_node("T1", author_login="mira-app[bot]", is_outdated=True),
            _make_thread_node("T2", author_login="human-user"),
            _make_thread_node("T3", author_login="mira-app[bot]", is_outdated=False),
        ]
        query_resp = _make_graphql_response(threads)
        mutation_resp = {
            "data": {"resolveReviewThread": {"thread": {"id": "T1", "isResolved": True}}}
        }

        call_count = 0

        async def _mock_post(self, url, **kwargs):
            nonlocal call_count
            call_count += 1
            body = kwargs.get("json", {})
            data = mutation_resp if "mutation" in body.get("query", "") else query_resp
            return httpx.Response(200, json=data, request=httpx.Request("POST", url))

        with patch.object(httpx.AsyncClient, "post", _mock_post):
            result = await provider.resolve_outdated_review_threads(pr_info)

        # Only T1 (outdated) resolved; T3 (not outdated) skipped
        assert result == 1
        # 1 query + 1 mutation
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_no_unresolved_bot_threads(self):
        """All threads resolved or human-authored → returns 0."""
        provider = self._make_provider()
        pr_info = _make_pr_info()

        threads = [
            _make_thread_node("T1", is_resolved=True, author_login="mira-app[bot]"),
            _make_thread_node("T2", author_login="human-user"),
        ]
        query_resp = _make_graphql_response(threads)

        async def _mock_post(self, url, **kwargs):
            return httpx.Response(200, json=query_resp, request=httpx.Request("POST", url))

        with patch.object(httpx.AsyncClient, "post", _mock_post):
            result = await provider.resolve_outdated_review_threads(pr_info)

        assert result == 0

    @pytest.mark.asyncio
    async def test_no_threads_at_all(self):
        """Empty nodes list → returns 0."""
        provider = self._make_provider()
        pr_info = _make_pr_info()

        query_resp = _make_graphql_response([])

        async def _mock_post(self, url, **kwargs):
            return httpx.Response(200, json=query_resp, request=httpx.Request("POST", url))

        with patch.object(httpx.AsyncClient, "post", _mock_post):
            result = await provider.resolve_outdated_review_threads(pr_info)

        assert result == 0

    @pytest.mark.asyncio
    async def test_pagination(self):
        """Bot threads across two pages are all collected and resolved."""
        provider = self._make_provider()
        pr_info = _make_pr_info()

        page1 = _make_graphql_response(
            [_make_thread_node("T1", author_login="mira-app[bot]")],
            has_next_page=True,
            end_cursor="cursor1",
        )
        page2 = _make_graphql_response(
            [_make_thread_node("T2", author_login="mira-app[bot]")],
        )
        mutation_resp = {
            "data": {"resolveReviewThread": {"thread": {"id": "X", "isResolved": True}}}
        }

        call_count = 0

        async def _mock_post(self, url, **kwargs):
            nonlocal call_count
            call_count += 1
            body = kwargs.get("json", {})
            query = body.get("query", "")
            if "mutation" in query:
                return httpx.Response(200, json=mutation_resp, request=httpx.Request("POST", url))
            variables = body.get("variables", {})
            data = page2 if variables.get("cursor") == "cursor1" else page1
            return httpx.Response(200, json=data, request=httpx.Request("POST", url))

        with patch.object(httpx.AsyncClient, "post", _mock_post):
            result = await provider.resolve_outdated_review_threads(pr_info)

        assert result == 2
        # 2 query pages + 2 mutations
        assert call_count == 4

    @pytest.mark.asyncio
    async def test_null_author_skipped(self):
        """Thread with deleted user (author: null) is safely skipped."""
        provider = self._make_provider()
        pr_info = _make_pr_info()

        threads = [
            _make_thread_node("T1", author_login=None),
            _make_thread_node("T2", author_login="mira-app[bot]"),
        ]
        query_resp = _make_graphql_response(threads)
        mutation_resp = {
            "data": {"resolveReviewThread": {"thread": {"id": "T2", "isResolved": True}}}
        }

        async def _mock_post(self, url, **kwargs):
            body = kwargs.get("json", {})
            if "mutation" in body.get("query", ""):
                return httpx.Response(200, json=mutation_resp, request=httpx.Request("POST", url))
            return httpx.Response(200, json=query_resp, request=httpx.Request("POST", url))

        with patch.object(httpx.AsyncClient, "post", _mock_post):
            result = await provider.resolve_outdated_review_threads(pr_info)

        assert result == 1

    @pytest.mark.asyncio
    async def test_graphql_error_raises_provider_error(self):
        """Response containing 'errors' key raises ProviderError."""
        provider = self._make_provider()
        pr_info = _make_pr_info()

        error_resp = {"errors": [{"message": "Something went wrong"}]}

        async def _mock_post(self, url, **kwargs):
            return httpx.Response(200, json=error_resp, request=httpx.Request("POST", url))

        with (
            patch.object(httpx.AsyncClient, "post", _mock_post),
            pytest.raises(ProviderError, match="GraphQL error"),
        ):
            await provider.resolve_outdated_review_threads(pr_info)

    @pytest.mark.asyncio
    async def test_retries_on_transient_error(self):
        """First call raises ConnectError, second succeeds."""
        provider = self._make_provider()
        pr_info = _make_pr_info()

        query_resp = _make_graphql_response([])

        call_count = 0

        async def _mock_post(self, url, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise httpx.ConnectError("transient")
            return httpx.Response(200, json=query_resp, request=httpx.Request("POST", url))

        with patch.object(httpx.AsyncClient, "post", _mock_post):
            result = await provider.resolve_outdated_review_threads(pr_info)

        assert result == 0
        assert call_count == 2


class TestGetUnresolvedBotThreads:
    @pytest.mark.asyncio
    async def test_returns_all_unresolved_bot_threads(self):
        """Returns all unresolved threads authored by the bot, regardless of isOutdated."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        nodes = [
            _make_thread_node("T1", author_login="mira[bot]"),  # outdated — matches
            _make_thread_node("T2", is_resolved=True, author_login="mira[bot]"),  # resolved — skip
            _make_thread_node(
                "T3", is_outdated=False, author_login="mira[bot]"
            ),  # not outdated — still matches
            _make_thread_node("T4", author_login="human"),  # wrong author — skip
            _make_thread_node(
                "T5", author_login="mira[bot]", body="Another issue", path="b.py", line=5
            ),  # outdated — matches
        ]

        async def _mock_post(self, url, **kwargs):
            return httpx.Response(
                200,
                json=_make_graphql_response(nodes),
                request=httpx.Request("POST", url),
            )

        pr_info = _make_pr_info()
        with patch.object(httpx.AsyncClient, "post", _mock_post):
            result = await provider.get_unresolved_bot_threads(pr_info, "mira[bot]")

        assert len(result) == 3
        assert result[0].thread_id == "T1"
        assert result[0].is_outdated is True
        assert result[1].thread_id == "T3"
        assert result[1].is_outdated is False
        assert result[2].thread_id == "T5"
        assert result[2].path == "b.py"
        assert result[2].line == 5

    @pytest.mark.asyncio
    async def test_handles_pagination(self):
        """Paginates through multiple pages of review threads."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        call_count = 0

        async def _mock_post(self, url, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return httpx.Response(
                    200,
                    json=_make_graphql_response(
                        [_make_thread_node("T1", author_login="mira[bot]")],
                        has_next_page=True,
                        end_cursor="cursor1",
                    ),
                    request=httpx.Request("POST", url),
                )
            return httpx.Response(
                200,
                json=_make_graphql_response(
                    [_make_thread_node("T2", author_login="mira[bot]")],
                ),
                request=httpx.Request("POST", url),
            )

        pr_info = _make_pr_info()
        with patch.object(httpx.AsyncClient, "post", _mock_post):
            result = await provider.get_unresolved_bot_threads(pr_info, "mira[bot]")

        assert len(result) == 2
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_returns_empty_when_no_matches(self):
        """Returns empty list when all threads are resolved or by other authors."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        nodes = [
            _make_thread_node("T1", is_resolved=True),
            _make_thread_node("T2", author_login="human"),
        ]

        async def _mock_post(self, url, **kwargs):
            return httpx.Response(
                200,
                json=_make_graphql_response(nodes),
                request=httpx.Request("POST", url),
            )

        pr_info = _make_pr_info()
        with patch.object(httpx.AsyncClient, "post", _mock_post):
            result = await provider.get_unresolved_bot_threads(pr_info, "mira[bot]")

        assert result == []

    @pytest.mark.asyncio
    async def test_matches_author_without_bot_suffix(self):
        """Matches when viewer is 'app[bot]' but comment author is 'app' (GitHub App quirk)."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        nodes = [
            _make_thread_node("T1", author_login="miracodeai"),
            _make_thread_node("T2", author_login="miracodeai"),
        ]

        async def _mock_post(self, url, **kwargs):
            return httpx.Response(
                200,
                json=_make_graphql_response(nodes, viewer_login="miracodeai[bot]"),
                request=httpx.Request("POST", url),
            )

        pr_info = _make_pr_info()
        with patch.object(httpx.AsyncClient, "post", _mock_post):
            result = await provider.get_unresolved_bot_threads(pr_info)

        assert len(result) == 2


class TestResolveThreads:
    @pytest.mark.asyncio
    async def test_resolves_given_ids(self):
        """Resolves each thread and returns count."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        async def _mock_post(self, url, **kwargs):
            return httpx.Response(
                200,
                json={
                    "data": {"resolveReviewThread": {"thread": {"id": "T1", "isResolved": True}}}
                },  # noqa: E501
                request=httpx.Request("POST", url),
            )

        pr_info = _make_pr_info()
        with patch.object(httpx.AsyncClient, "post", _mock_post):
            count = await provider.resolve_threads(pr_info, ["T1", "T2"])

        assert count == 2

    @pytest.mark.asyncio
    async def test_handles_per_thread_failures(self):
        """Per-thread failures are logged but don't block others."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        async def _mock_post(self, url, **kwargs):
            body = kwargs.get("json", {})
            variables = body.get("variables", {})
            if variables.get("threadId") == "T1":
                raise httpx.ConnectError("network error")
            return httpx.Response(
                200,
                json={
                    "data": {"resolveReviewThread": {"thread": {"id": "T2", "isResolved": True}}}
                },  # noqa: E501
                request=httpx.Request("POST", url),
            )

        pr_info = _make_pr_info()
        with patch.object(httpx.AsyncClient, "post", _mock_post):
            count = await provider.resolve_threads(pr_info, ["T1", "T2"])

        # T1 failed (all retries), T2 succeeded
        assert count == 1


class TestGetFileContent:
    @pytest.mark.asyncio
    async def test_returns_decoded_content(self):
        """Returns base64-decoded file content."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        file_text = "def hello():\n    return 'world'\n"
        encoded = base64.b64encode(file_text.encode()).decode()

        async def _mock_request(self, method, url, **kwargs):
            return httpx.Response(
                200,
                json={"content": encoded},
                request=httpx.Request("GET", url),
            )

        pr_info = _make_pr_info()
        with patch.object(httpx.AsyncClient, "request", _mock_request):
            result = await provider.get_file_content(pr_info, "src/hello.py", "feature")

        assert result == file_text


class TestGetThreadIdForComment:
    def _make_provider(self) -> GitHubProvider:
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        return provider

    def _pr_info(self) -> PRInfo:
        return PRInfo(
            title="",
            description="",
            base_branch="",
            head_branch="",
            url="https://github.com/o/r/pull/1",
            number=1,
            owner="o",
            repo="r",
        )

    def _resp(self, threads: list[dict], has_next: bool = False, cursor: str | None = None) -> dict:
        return {
            "data": {
                "repository": {
                    "pullRequest": {
                        "reviewThreads": {
                            "pageInfo": {"hasNextPage": has_next, "endCursor": cursor},
                            "nodes": threads,
                        }
                    }
                }
            }
        }

    @pytest.mark.asyncio
    async def test_returns_thread_id(self):
        """Returns thread ID when comment is found and thread is unresolved."""
        provider = self._make_provider()
        graphql_resp = self._resp(
            [
                {
                    "id": "PRRT_123",
                    "isResolved": False,
                    "comments": {"nodes": [{"id": "MDI0Ol_abc"}, {"id": "MDI0Ol_reply"}]},
                }
            ]
        )

        async def _mock_post(self, url, **kwargs):
            return httpx.Response(200, json=graphql_resp, request=httpx.Request("POST", url))

        with patch.object(httpx.AsyncClient, "post", _mock_post):
            result = await provider.get_thread_id_for_comment("MDI0Ol_abc", self._pr_info())

        assert result == "PRRT_123"

    @pytest.mark.asyncio
    async def test_returns_none_when_already_resolved(self):
        """Returns None when the thread is already resolved."""
        provider = self._make_provider()
        graphql_resp = self._resp(
            [
                {
                    "id": "PRRT_123",
                    "isResolved": True,
                    "comments": {"nodes": [{"id": "MDI0Ol_abc"}]},
                }
            ]
        )

        async def _mock_post(self, url, **kwargs):
            return httpx.Response(200, json=graphql_resp, request=httpx.Request("POST", url))

        with patch.object(httpx.AsyncClient, "post", _mock_post):
            result = await provider.get_thread_id_for_comment("MDI0Ol_abc", self._pr_info())

        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_on_graphql_error(self):
        """Returns None when GraphQL returns an error."""
        provider = self._make_provider()
        error_resp = {"errors": [{"message": "Something went wrong"}]}

        async def _mock_post(self, url, **kwargs):
            return httpx.Response(200, json=error_resp, request=httpx.Request("POST", url))

        with patch.object(httpx.AsyncClient, "post", _mock_post):
            result = await provider.get_thread_id_for_comment("MDI0Ol_abc", self._pr_info())

        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_when_comment_not_in_any_thread(self):
        """Returns None if no thread on the PR contains the comment."""
        provider = self._make_provider()
        graphql_resp = self._resp(
            [
                {
                    "id": "PRRT_other",
                    "isResolved": False,
                    "comments": {"nodes": [{"id": "MDI0Ol_different"}]},
                }
            ]
        )

        async def _mock_post(self, url, **kwargs):
            return httpx.Response(200, json=graphql_resp, request=httpx.Request("POST", url))

        with patch.object(httpx.AsyncClient, "post", _mock_post):
            result = await provider.get_thread_id_for_comment("MDI0Ol_abc", self._pr_info())

        assert result is None


class TestFormatCommentBodyDismissHint:
    """Tests for the dismiss hint appended to comment bodies."""

    def _make_comment(self, **overrides) -> ReviewComment:
        defaults = {
            "path": "src/foo.py",
            "line": 10,
            "end_line": None,
            "severity": Severity.WARNING,
            "category": "bug",
            "title": "Something is wrong",
            "body": "Detailed explanation.",
            "confidence": 0.9,
            "suggestion": None,
        }
        defaults.update(overrides)
        return ReviewComment(**defaults)

    def test_default_bot_name(self):
        body = _format_comment_body(self._make_comment())
        assert "> Not useful? Reply `@miracodeai reject` to dismiss this suggestion." in body

    def test_custom_bot_name(self):
        body = _format_comment_body(self._make_comment(), bot_name="mybot")
        assert "> Not useful? Reply `@mybot reject` to dismiss this suggestion." in body


class TestAddLabel:
    @pytest.mark.asyncio
    async def test_add_label_calls_issue_add_to_labels(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        pr_info = _make_pr_info()

        mock_issue = MagicMock()
        mock_repo = MagicMock()
        mock_repo.get_issue.return_value = mock_issue

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("mira.providers.github.Github", return_value=mock_gh):
            await provider.add_label(pr_info, "mira-paused")

        mock_repo.get_issue.assert_called_once_with(1)
        mock_issue.add_to_labels.assert_called_once_with("mira-paused")


class TestRemoveLabel:
    @pytest.mark.asyncio
    async def test_remove_label_calls_issue_remove_from_labels(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        pr_info = _make_pr_info()

        mock_issue = MagicMock()
        mock_repo = MagicMock()
        mock_repo.get_issue.return_value = mock_issue

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("mira.providers.github.Github", return_value=mock_gh):
            await provider.remove_label(pr_info, "mira-paused")

        mock_repo.get_issue.assert_called_once_with(1)
        mock_issue.remove_from_labels.assert_called_once_with("mira-paused")

    @pytest.mark.asyncio
    async def test_remove_label_silently_handles_404(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        pr_info = _make_pr_info()

        mock_issue = MagicMock()
        exc = GithubException(404, {"message": "Label does not exist"}, {})
        mock_issue.remove_from_labels.side_effect = exc
        mock_repo = MagicMock()
        mock_repo.get_issue.return_value = mock_issue

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        # Should not raise
        with patch("mira.providers.github.Github", return_value=mock_gh):
            await provider.remove_label(pr_info, "mira-paused")


class TestGetPRDiff406Fallback:
    """Tests for PR diff 406 fallback to per-file patches."""

    @pytest.mark.asyncio
    async def test_406_fallback_with_patch_and_skipped_file(self):
        """406 triggers files-API fallback; files without patch are skipped."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        pr_info = _make_pr_info()

        call_count = 0

        async def _mock_request(self, method, url, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # First call — the .diff endpoint returns 406
                return httpx.Response(
                    406,
                    text="",
                    request=httpx.Request("GET", url),
                )
            # Second call — files API returns JSON
            files = [
                {
                    "filename": "src/a.py",
                    "status": "modified",
                    "patch": "@@ -1,1 +1,2 @@\n context\n+added",
                },
                {
                    "filename": "src/binary.dat",
                    "status": "modified",
                    "patch": None,
                },
            ]
            return httpx.Response(
                200,
                json=files,
                request=httpx.Request("GET", url),
            )

        with patch.object(httpx.AsyncClient, "request", _mock_request):
            result = await provider.get_pr_diff(pr_info)

        # Synthesized diff contains the file with patch
        assert "diff --git a/src/a.py b/src/a.py" in result
        assert "+added" in result
        # Skipped file should NOT appear
        assert "src/binary.dat" not in result

        # Parseability check
        parsed = parse_diff(result)
        assert len(parsed.files) == 1
        assert parsed.files[0].path == "src/a.py"
        assert parsed.files[0].added_lines == 1

    @pytest.mark.asyncio
    async def test_406_fallback_pagination(self):
        """Pagination across multiple pages yields all files."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        pr_info = _make_pr_info()

        call_count = 0

        async def _mock_request(self, method, url, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return httpx.Response(
                    406,
                    text="",
                    request=httpx.Request("GET", url),
                )
            params = kwargs.get("params", {})
            page = params.get("page", 1)
            if page == 1:
                # 100 entries on page 1 — all modified with patch
                files = [
                    {
                        "filename": f"page1/file_{i}.py",
                        "status": "modified",
                        "patch": "@@ -1 +1 @@\n-old\n+new",
                    }
                    for i in range(100)
                ]
            else:
                # 1 entry on page 2 — an added file
                files = [
                    {
                        "filename": "page2/added.py",
                        "status": "added",
                        "patch": "@@ -0,0 +1,1 @@\n+new",
                    }
                ]
            return httpx.Response(
                200,
                json=files,
                request=httpx.Request("GET", url),
            )

        with patch.object(httpx.AsyncClient, "request", _mock_request):
            result = await provider.get_pr_diff(pr_info)

        parsed = parse_diff(result)

        # With "new file mode" header, all 101 files parse correctly as
        # their true change_type (no ghost MODIFIED entry for added files).
        assert len(parsed.files) == 101

        # Verify the added file from page 2 round-trips
        assert "+++ b/page2/added.py" in result
        added = [
            f
            for f in parsed.files
            if f.path == "page2/added.py" and f.change_type == FileChangeType.ADDED
        ]
        assert len(added) == 1
        assert added[0].change_type == FileChangeType.ADDED

    @pytest.mark.asyncio
    async def test_406_fallback_rename_synthesis(self):
        """Renames produce rename from/to headers parseable as RENAMED."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        pr_info = _make_pr_info()

        call_count = 0

        async def _mock_request(self, method, url, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return httpx.Response(
                    406,
                    text="",
                    request=httpx.Request("GET", url),
                )
            files = [
                {
                    "filename": "new.py",
                    "previous_filename": "old.py",
                    "status": "renamed",
                    "patch": "@@ -1 +1 @@\n-old\n+new",
                }
            ]
            return httpx.Response(
                200,
                json=files,
                request=httpx.Request("GET", url),
            )

        with patch.object(httpx.AsyncClient, "request", _mock_request):
            result = await provider.get_pr_diff(pr_info)

        assert "rename from old.py" in result
        assert "rename to new.py" in result

        parsed = parse_diff(result)
        assert len(parsed.files) == 1
        assert parsed.files[0].change_type == FileChangeType.RENAMED
        assert parsed.files[0].old_path == "old.py"

    @pytest.mark.asyncio
    async def test_406_fallback_all_statuses_parse(self):
        """Each file status round-trips through parse_diff with correct change_type."""
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        pr_info = _make_pr_info()

        call_count = 0

        async def _mock_request(self, method, url, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return httpx.Response(
                    406,
                    text="",
                    request=httpx.Request("GET", url),
                )
            files = [
                {
                    "filename": "added.py",
                    "status": "added",
                    "patch": "@@ -0,0 +1,1 @@\n+new",
                },
                {
                    "filename": "removed.py",
                    "status": "removed",
                    "patch": "@@ -1,1 +0,0 @@\n-gone",
                },
                {
                    "filename": "renamed.py",
                    "previous_filename": "old.py",
                    "status": "renamed",
                    "patch": "@@ -1 +1 @@\n-old\n+new",
                },
                {
                    "filename": "modified.py",
                    "status": "modified",
                    "patch": "@@ -1 +1 @@\n-old\n+new",
                },
            ]
            return httpx.Response(
                200,
                json=files,
                request=httpx.Request("GET", url),
            )

        with patch.object(httpx.AsyncClient, "request", _mock_request):
            result = await provider.get_pr_diff(pr_info)

        # All four statuses must parse without error
        parsed = parse_diff(result)
        assert len(parsed.files) == 4

        # Verify each file has the correct change_type
        by_path = {f.path: f for f in parsed.files}

        assert by_path["added.py"].change_type == FileChangeType.ADDED
        assert by_path["removed.py"].change_type == FileChangeType.DELETED
        assert by_path["modified.py"].change_type == FileChangeType.MODIFIED

        # Renamed file: old_path is the source, path is the destination
        renamed = [f for f in parsed.files if f.change_type == FileChangeType.RENAMED]
        assert len(renamed) == 1
        assert renamed[0].old_path == "old.py"
        assert renamed[0].path == "renamed.py"


class TestTokenRefresh:
    """Regression: the provider must resolve a fresh token per API call so a
    long-running review never outlives its installation token (401 incident)."""

    @pytest.fixture
    def rsa_private_key(self) -> str:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import rsa

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        return key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode()

    @pytest.mark.asyncio
    async def test_pygithub_client_uses_fresh_token_per_call(self):
        tokens = iter(["tok-A", "tok-B"])

        async def supplier() -> str:
            return next(tokens)

        provider = GitHubProvider(supplier)
        mock_pr = MagicMock()
        mock_pr.title = "PR"
        mock_pr.body = "desc"
        mock_pr.base.ref = "main"
        mock_pr.head.ref = "feat"
        mock_pr.html_url = "https://github.com/o/r/pull/1"
        mock_pr.number = 1
        mock_pr.head.sha = "abc123"
        mock_pr.user.login = "alice"
        mock_pr.user.avatar_url = ""
        mock_repo = MagicMock()
        mock_repo.get_pull.return_value = mock_pr
        calls = []
        with patch(
            "mira.providers.github.Github",
            side_effect=lambda t, **_kw: (calls.append(t), MagicMock())[1],
        ) as gh_cls:
            gh_cls.return_value.get_repo.return_value = mock_repo
            await provider.get_pr_info("https://github.com/o/r/pull/1")
            await provider.get_pr_info("https://github.com/o/r/pull/1")
        assert calls == ["tok-A", "tok-B"]
        assert gh_cls.call_count == 2  # fresh client per call, no cached client

    @pytest.mark.asyncio
    async def test_httpx_headers_use_fresh_token_per_call(self):
        tokens = iter(["tok-A", "tok-B"])

        async def supplier() -> str:
            return next(tokens)

        provider = GitHubProvider(supplier)
        seen: list[str] = []

        async def _mock_request(self, method, url, **kwargs):
            seen.append(kwargs["headers"]["Authorization"])
            return httpx.Response(200, text="diff", request=httpx.Request("GET", url))

        with patch.object(httpx.AsyncClient, "request", _mock_request):
            await provider.get_pr_diff(_make_pr_info())
            await provider.get_pr_diff(_make_pr_info())
        assert seen == ["token tok-A", "token tok-B"]

    @pytest.mark.asyncio
    async def test_provider_picks_up_reminted_token(self, rsa_private_key, monkeypatch):
        from functools import partial

        from mira.platforms.github import auth as auth_mod
        from mira.platforms.github.auth import GitHubAppAuth

        monkeypatch.setattr(auth_mod, "_TOKEN_TTL", 1)
        monkeypatch.setattr(auth_mod, "_TOKEN_MIN_REMAINING", 0)
        app_auth = GitHubAppAuth(app_id="12345", private_key=rsa_private_key)

        mint_count = 0

        async def _mock_post(self, url, **kwargs):
            nonlocal mint_count
            mint_count += 1

            class Resp:
                status_code = 201

                def json(self):
                    return {"token": f"ghs_{mint_count}"}

            return Resp()

        monkeypatch.setattr(httpx.AsyncClient, "post", _mock_post)

        provider = GitHubProvider(partial(app_auth.get_installation_token, 999))
        seen: list[str] = []

        async def _mock_request(self, method, url, **kwargs):
            seen.append(kwargs["headers"]["Authorization"])
            return httpx.Response(200, text="diff", request=httpx.Request("GET", url))

        monkeypatch.setattr(httpx.AsyncClient, "request", _mock_request)

        await provider.get_pr_diff(_make_pr_info())
        # Simulate wall time passing past the 1-minute TTL.
        _real_now = time.time()
        monkeypatch.setattr(time, "time", lambda: _real_now + 10)
        await provider.get_pr_diff(_make_pr_info())

        assert seen == ["token ghs_1", "token ghs_2"]

    @pytest.mark.asyncio
    async def test_static_str_token(self):
        provider = GitHubProvider("static-tok")
        assert await provider._resolve_token() == "static-tok"
        assert await provider._resolve_token() == "static-tok"


class TestEnterpriseAPIURL:
    _ENTERPRISE = "https://github.example.test/api/v3"

    @staticmethod
    @contextmanager
    def _reloaded(url: str | None):
        previous = os.environ.get("MIRA_GITHUB_API_URL")
        if url is None:
            os.environ.pop("MIRA_GITHUB_API_URL", None)
        else:
            os.environ["MIRA_GITHUB_API_URL"] = url
        try:
            yield importlib.reload(gh_provider)
        finally:
            if previous is None:
                os.environ.pop("MIRA_GITHUB_API_URL", None)
            else:
                os.environ["MIRA_GITHUB_API_URL"] = previous
            importlib.reload(gh_provider)

    def test_client_uses_configured_enterprise_url(self):
        with self._reloaded(self._ENTERPRISE) as mod:
            gh = mod.GitHubProvider("tok")._make_client("tok")
            assert gh.requester.base_url == self._ENTERPRISE

    def test_trailing_slash_is_stripped(self):
        with self._reloaded(f"{self._ENTERPRISE}/") as mod:
            assert mod._GITHUB_API_URL == self._ENTERPRISE
            gh = mod.GitHubProvider("tok")._make_client("tok")
            assert gh.requester.base_url == self._ENTERPRISE

    def test_defaults_to_public_github(self):
        with self._reloaded(None) as mod:
            assert mod._GITHUB_API_URL == "https://api.github.com"
            gh = mod.GitHubProvider("tok")._make_client("tok")
            assert gh.requester.base_url == "https://api.github.com"


class TestPRDescription:
    """get_pr_description/update_pr_description must build the client like every
    other method does (_resolve_token + _make_client). Using a non-existent
    self._github made both fail with "Failed to fetch PR description:
    'GitHubProvider' object has no attribute '_github'", which is what broke
    review.pr_summary on GitHub."""

    @pytest.mark.asyncio
    async def test_get_pr_description_uses_a_client(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        mock_pr = MagicMock()
        mock_pr.body = "the description"
        mock_repo = MagicMock()
        mock_repo.get_pull.return_value = mock_pr
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("mira.providers.github.Github", return_value=mock_gh):
            body = await provider.get_pr_description(_make_pr_info())

        assert body == "the description"
        mock_gh.get_repo.assert_called_once_with("o/r")

    @pytest.mark.asyncio
    async def test_get_pr_description_empty_body_is_empty_string(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        mock_pr = MagicMock()
        mock_pr.body = None
        mock_repo = MagicMock()
        mock_repo.get_pull.return_value = mock_pr
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("mira.providers.github.Github", return_value=mock_gh):
            assert await provider.get_pr_description(_make_pr_info()) == ""

    @pytest.mark.asyncio
    async def test_update_pr_description_uses_a_client(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        mock_pr = MagicMock()
        mock_repo = MagicMock()
        mock_repo.get_pull.return_value = mock_pr
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("mira.providers.github.Github", return_value=mock_gh):
            await provider.update_pr_description(_make_pr_info(), "new body")

        mock_pr.edit.assert_called_once_with(body="new body")

    @pytest.mark.asyncio
    async def test_get_pr_description_failure_is_a_provider_error(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")

        mock_gh = MagicMock()
        mock_gh.get_repo.side_effect = GithubException(404, "not found", None)

        with (
            patch("mira.providers.github.Github", return_value=mock_gh),
            pytest.raises(ProviderError, match="Failed to fetch PR description"),
        ):
            await provider.get_pr_description(_make_pr_info())


class TestGitHubRateLimitRetry:
    """The GET/HEAD-only retry policy applies to direct HTTPX REST reads."""

    @pytest.mark.asyncio
    async def test_diff_429_then_success(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        sends: list[str] = []

        async def _mock_request(self, method, url, **kwargs):
            sends.append(url)
            if len(sends) == 1:
                return httpx.Response(
                    429,
                    text="limited",
                    headers={"Retry-After": "0"},
                    request=httpx.Request(method, url),
                )
            return httpx.Response(200, text="diff body", request=httpx.Request(method, url))

        with patch.object(httpx.AsyncClient, "request", _mock_request):
            result = await provider.get_pr_diff(_make_pr_info())

        assert result == "diff body"
        assert len(sends) == 2

    @pytest.mark.asyncio
    async def test_files_diff_retries_only_current_page(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        attempts: dict[int, int] = {}
        sends: list[tuple[str, int, int]] = []

        page1 = [
            {
                "filename": f"p1/file_{i}.py",
                "status": "modified",
                "patch": "@@ -1 +1 @@\n-old\n+new",
            }
            for i in range(100)
        ]
        page2 = [
            {
                "filename": "p2/added.py",
                "status": "added",
                "patch": "@@ -0,0 +1,1 @@\n+new",
            }
        ]

        async def _mock_request(self, method, url, **kwargs):
            request = httpx.Request(method, url)
            if "/files" not in url:
                sends.append(("diff", 0, 0))
                return httpx.Response(406, text="", request=request)
            page = kwargs.get("params", {}).get("page", 1)
            attempt = attempts.get(page, 0) + 1
            attempts[page] = attempt
            sends.append(("files", page, attempt))
            if attempt == 1:
                return httpx.Response(
                    429,
                    text="limited",
                    headers={"Retry-After": "0"},
                    request=request,
                )
            return httpx.Response(200, json=page1 if page == 1 else page2, request=request)

        with patch.object(httpx.AsyncClient, "request", _mock_request):
            result = await provider.get_pr_diff(_make_pr_info())

        parsed = parse_diff(result)
        paths = [f.path for f in parsed.files]
        assert len(paths) == 101
        assert len(set(paths)) == 101
        assert paths[:100] == [f"p1/file_{i}.py" for i in range(100)]
        assert paths[-1] == "p2/added.py"
        # Page 1 is fetched twice (429 then success), then page 2 twice; the
        # completed first page is never replayed or duplicated.
        assert sends == [
            ("diff", 0, 0),
            ("files", 1, 1),
            ("files", 1, 2),
            ("files", 2, 1),
            ("files", 2, 2),
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", ["compare", "tree", "content", "history"])
    async def test_github_rest_read_paths_retry(self, kind: str):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        pr_info = _make_pr_info()
        sends: list[str] = []

        encoded = base64.b64encode(b"print(1)\n").decode()
        success_body = {
            "compare": {"text": "diff body"},
            "tree": {
                "json": {
                    "tree": [
                        {"type": "blob", "path": "a.py"},
                        {"type": "tree", "path": "pkg"},
                    ]
                }
            },
            "content": {"json": {"content": encoded}},
            "history": {
                "json": [
                    {
                        "sha": "abc12345",
                        "commit": {"message": "fix", "author": {"name": "Alice", "date": "d"}},
                    }
                ]
            },
        }[kind]

        async def _mock_request(self, method, url, **kwargs):
            sends.append(url)
            request = httpx.Request(method, url)
            if len(sends) == 1:
                return httpx.Response(
                    429,
                    text="limited",
                    headers={"Retry-After": "0"},
                    request=request,
                )
            return httpx.Response(200, request=request, **success_body)

        with patch.object(httpx.AsyncClient, "request", _mock_request):
            if kind == "compare":
                out = await provider.get_compare_diff(pr_info, "base", "head")
                assert out == "diff body"
            elif kind == "tree":
                out = await provider.get_repo_tree(pr_info, "main")
                assert out == ["a.py"]
            elif kind == "content":
                out = await provider.get_file_content(pr_info, "a.py", "main")
                assert out == "print(1)\n"
            else:
                out = await provider.get_file_history(pr_info, ["commits"], max_per_file=5)
                assert out["commits"][0].sha == "abc12345"

        assert len(sends) == 2

    @pytest.mark.asyncio
    async def test_github_429_exhaustion_not_multiplied(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        sends: list[str] = []

        async def _mock_request(self, method, url, **kwargs):
            sends.append(url)
            return httpx.Response(
                429,
                text="limited",
                headers={"Retry-After": "0"},
                request=httpx.Request(method, url),
            )

        with (
            patch.object(httpx.AsyncClient, "request", _mock_request),
            pytest.raises(ProviderError, match="Failed to fetch PR diff"),
        ):
            await provider.get_pr_diff(_make_pr_info())

        # Three rate-limit attempts only; the outer transport retry must not
        # replay them.
        assert len(sends) == 3

    @pytest.mark.asyncio
    async def test_github_429_and_transport_share_one_budget(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        sends: list[str] = []

        async def _mock_request(self, method, url, **kwargs):
            sends.append(url)
            request = httpx.Request(method, url)
            # Repeating 429, 429, ConnectError would previously multiply to nine
            # sends across the nested transport and rate-limit decorators.
            if len(sends) % 3 == 0:
                raise httpx.ConnectError("transient")
            return httpx.Response(
                429,
                text="limited",
                headers={"Retry-After": "0"},
                request=request,
            )

        with patch.object(httpx.AsyncClient, "request", _mock_request):
            out = await provider.get_repo_tree(_make_pr_info(), "main")

        assert out == []  # best-effort fallback after the shared three attempts
        assert len(sends) == 3

    @pytest.mark.asyncio
    async def test_github_exhaustion_preserves_fallbacks(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        pr_info = _make_pr_info()
        sends: list[str] = []

        async def _mock_request(self, method, url, **kwargs):
            sends.append(url)
            return httpx.Response(
                429,
                text="limited",
                headers={"Retry-After": "0"},
                request=httpx.Request(method, url),
            )

        with patch.object(httpx.AsyncClient, "request", _mock_request):
            assert await provider.get_repo_tree(pr_info, "main") == []
            assert await provider.get_file_history(pr_info, ["commits"]) == {}
            with pytest.raises(ProviderError, match="Failed to fetch file content"):
                await provider.get_file_content(pr_info, "a.py", "main")

        # Each path exhausts its own three attempts.
        assert len(sends) == 9

    @pytest.mark.asyncio
    async def test_check_run_write_429_sent_once(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        posts: list[str] = []

        async def _mock_post(self, url, **kwargs):
            posts.append(url)
            return httpx.Response(429, text="limited", request=httpx.Request("POST", url))

        pr_info = replace(_make_pr_info(), head_sha="abc")
        with (
            patch.object(httpx.AsyncClient, "post", _mock_post),
            pytest.raises(ProviderError, match="429"),
        ):
            await provider.start_check_run(pr_info)

        assert len(posts) == 1

    @pytest.mark.asyncio
    async def test_graphql_429_not_newly_retried(self):
        provider = GitHubProvider.__new__(GitHubProvider)
        provider._token_supplier = _async_constant("test-token")
        posts: list[str] = []

        async def _mock_post(self, url, **kwargs):
            posts.append(url)
            return httpx.Response(429, text="limited", request=httpx.Request("POST", url))

        with (
            patch.object(httpx.AsyncClient, "post", _mock_post),
            pytest.raises(httpx.HTTPStatusError),
        ):
            await provider._graphql_request("{ viewer { login } }", {})

        assert len(posts) == 1
