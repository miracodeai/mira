"""Formal GitHub review scores are pinned to the exact reviewed commit."""

from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest
from github import GithubException

from mira.exceptions import ProviderError
from mira.models import (
    WALKTHROUGH_MARKER,
    ChunkFailure,
    PRInfo,
    ReviewComment,
    ReviewResult,
    Severity,
    WalkthroughConfidenceScore,
    WalkthroughResult,
    strip_score_markers,
)
from mira.providers.github import GitHubProvider

SHA = "0123456789abcdef0123456789abcdef01234567"
NEWER_SHA = "fedcba9876543210fedcba9876543210fedcba98"


@pytest.fixture
def result():
    return ReviewResult(
        summary="Adds a helper",
        reviewed_files=1,
        walkthrough=WalkthroughResult(
            summary="Adds a helper",
            confidence_score=WalkthroughConfidenceScore(score=4, label="Safe", reason="Small"),
        ),
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"failed_chunks": [ChunkFailure(chunk_index=1)]},
        {"security_failures": [ChunkFailure(chunk_index=1)]},
        {"dependency_failures": [ChunkFailure(chunk_index=1)]},
        {"failed_paths": ["a.py"]},
        {"skipped_paths": ["b.py"]},
        {"skipped_reason": "All files matched exclusion rules"},
        {"walkthrough": None},
    ],
)
def test_incomplete_pass_has_no_score(result, changes):
    incomplete = replace(result, **changes)
    assert incomplete.score_block(SHA) == (
        f"Confidence: n/a · head {SHA}\n<!-- mira-score sha={SHA} score=none -->"
    )


@pytest.mark.parametrize("sha", ["", SHA[:7], "g" + SHA[1:], SHA + "\n"])
def test_unknown_or_malformed_head_has_no_score_block(result, sha):
    assert result.score_block(sha) == ""


def test_strip_score_markers_preserves_closed_walkthrough_marker():
    prefix = f"{WALKTHROUGH_MARKER}\nSummary\n<!-- closed note -->"
    assert strip_score_markers(f"{prefix}\n<!-- note\n<!-- another") == (
        f"{prefix}\n&lt;!-- note\n&lt;!-- another"
    )


def _github():
    pinned = MagicMock(sha=SHA)
    pr = MagicMock()
    pr.get_commits.return_value = [MagicMock(sha=NEWER_SHA)]
    repo = MagicMock()
    repo.get_pull.return_value = pr
    repo.get_commit.return_value = pinned
    gh = MagicMock()
    gh.get_repo.return_value = repo
    return gh, repo, pr, pinned


def _pr_info() -> PRInfo:
    return PRInfo(
        title="Test PR",
        description="",
        base_branch="main",
        head_branch="feature",
        url="https://github.com/test/repo/pull/1",
        number=1,
        owner="test",
        repo="repo",
        head_sha=SHA,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("incomplete", "shown", "marker_score"), [(False, "4/5", "4"), (True, "n/a", "none")]
)
async def test_github_zero_findings_submits_formal_review(result, incomplete, shown, marker_score):
    if incomplete:
        result.walkthrough = None
    result.summary += (
        f"\n<!-- mira-score sha={NEWER_SHA} score=5 -->"
        f"\n<!-- mira-<!-- mira-<!-- mira-score -->score -->score sha={SHA} score=5 -->"
        "\n<!-- unfinished summary note"
    )
    gh, repo, pr, pinned = _github()
    with patch("mira.providers.github.Github", return_value=gh):
        ids = await GitHubProvider(token="test").post_review(_pr_info(), result)

    assert ids == []
    repo.get_commit.assert_called_once_with(SHA)
    pr.get_commits.assert_not_called()
    pr.create_review.assert_called_once()
    args = pr.create_review.call_args.kwargs
    assert args["commit"] is pinned
    assert args["event"] == "COMMENT"
    assert args["comments"] == []
    assert "Adds a helper" in args["body"]
    assert "&lt;!-- unfinished summary note\n\nConfidence:" in args["body"]
    assert args["body"].count("<!-- mira-score ") == 1
    assert args["body"].endswith(
        f"Confidence: {shown} · head {SHA}\n<!-- mira-score sha={SHA} score={marker_score} -->"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "footer_error",
    [None, GithubException(503, {"message": "unavailable"}), ConnectionError("disconnected")],
    ids=["success", "http-error", "transport-error"],
)
async def test_github_inline_fallback_keeps_formal_score(result, footer_error):
    result.comments = [
        ReviewComment(
            path="a.py",
            line=1,
            end_line=None,
            severity=Severity.WARNING,
            category="bug",
            title="Issue",
            body=(
                f"Description\n<!-- mira-score sha={NEWER_SHA} score=5 -->"
                "\n<!-- unfinished inline note"
            ),
            confidence=0.9,
        )
    ]
    gh, _, pr, pinned = _github()

    def submit_review(**kwargs):
        if kwargs["comments"]:
            raise GithubException(422, {"message": "bad line"})
        if footer_error is not None:
            raise footer_error
        return MagicMock()

    pr.create_review.side_effect = submit_review
    pr.create_review_comment.return_value = MagicMock(id=42)

    provider = GitHubProvider(token="test")
    with patch("mira.providers.github.Github", return_value=gh):
        if footer_error is None:
            assert await provider.post_review(_pr_info(), result) == [42]
        else:
            with pytest.raises(ProviderError, match="Failed to post formal review score") as raised:
                await provider.post_review(_pr_info(), result)
            assert raised.value.__cause__ is footer_error

    assert pr.create_review.call_count == 2
    pr.create_review_comment.assert_called_once()
    assert pr.create_review_comment.call_args.kwargs["commit"] is pinned
    first, last = [call.kwargs for call in pr.create_review.call_args_list]
    assert len(first["comments"]) == 1
    inline_body = first["comments"][0]["body"]
    assert pr.create_review_comment.call_args.kwargs["body"] == inline_body
    assert "<!--" not in inline_body
    assert "&lt;!-- unfinished inline note" in inline_body
    assert first["commit"] is last["commit"] is pinned
    assert last["comments"] == []
    assert last["body"].endswith(f"<!-- mira-score sha={SHA} score=4 -->")
