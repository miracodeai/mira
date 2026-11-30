"""Tests for review verdict decisions (approve / request changes).

Adapted from freecorps/mira tests/test_verdict.py (Apache-2.0).
"""

from __future__ import annotations

from mira.config import MiraConfig
from mira.core.verdict import APPROVE, REQUEST_CHANGES, decide_verdict
from mira.models import (
    PRInfo,
    ReviewComment,
    ReviewResult,
    Severity,
    WalkthroughConfidenceScore,
    WalkthroughResult,
)


def _config(**verdict_kwargs) -> MiraConfig:
    cfg = MiraConfig()
    for key, value in verdict_kwargs.items():
        setattr(cfg.review.verdict, key, value)
    return cfg


def _pr(author: str = "alice") -> PRInfo:
    return PRInfo(
        title="t",
        description="d",
        base_branch="main",
        head_branch="feat",
        url="https://github.com/o/r/pull/1",
        number=1,
        owner="o",
        repo="r",
        author=author,
    )


def _comment(severity: Severity) -> ReviewComment:
    return ReviewComment(
        path="a.py",
        line=1,
        end_line=None,
        severity=severity,
        category="bug",
        title="t",
        body="b",
        confidence=0.9,
    )


def _result(*severities: Severity, **kwargs) -> ReviewResult:
    return ReviewResult(
        comments=[_comment(s) for s in severities],
        reviewed_files=kwargs.pop("reviewed_files", 3),
        **kwargs,
    )


def _with_score(result: ReviewResult, score: int) -> ReviewResult:
    result.walkthrough = WalkthroughResult(
        confidence_score=WalkthroughConfidenceScore(score=score, label="test", reason="test"),
    )
    return result


def test_mode_off_stays_silent():
    off = _config(mode="off")
    assert decide_verdict(_result(), off, _pr(), "mira") is None
    assert decide_verdict(_result(Severity.BLOCKER), off, _pr(), "mira") is None


def test_default_config_is_off():
    assert MiraConfig().review.verdict.mode == "off"


def test_clean_pr_is_approved_when_enabled():
    verdict = decide_verdict(_result(), _config(mode="approve"), _pr(), "mira")
    assert verdict is not None and verdict.event == APPROVE


def test_warning_blocks_approve_at_suggestion_ceiling():
    assert (
        decide_verdict(
            _result(Severity.WARNING),
            _config(mode="approve", approve_max_severity="suggestion"),
            _pr(),
            "mira",
        )
        is None
    )


def test_warning_allowed_when_ceiling_is_warning():
    verdict = decide_verdict(
        _result(Severity.WARNING),
        _config(mode="approve", approve_max_severity="warning"),
        _pr(),
        "mira",
    )
    assert verdict is not None and verdict.event == APPROVE


def test_request_changes_mode_blocks_on_blocker():
    verdict = decide_verdict(
        _result(Severity.BLOCKER),
        _config(mode="request_changes"),
        _pr(),
        "mira",
    )
    assert verdict is not None and verdict.event == REQUEST_CHANGES


def test_low_confidence_skips_approve():
    result = _with_score(_result(), score=2)
    assert (
        decide_verdict(result, _config(mode="approve", approve_min_confidence=4), _pr(), "mira")
        is None
    )


def test_high_confidence_allows_approve():
    result = _with_score(_result(), score=5)
    verdict = decide_verdict(
        result, _config(mode="approve", approve_min_confidence=4), _pr(), "mira"
    )
    assert verdict is not None and verdict.event == APPROVE


def test_skips_own_pr():
    assert decide_verdict(_result(), _config(mode="approve"), _pr(author="mira"), "mira") is None
    assert (
        decide_verdict(_result(), _config(mode="approve"), _pr(author="mira[bot]"), "mira") is None
    )


def test_skips_when_human_requested_changes():
    assert (
        decide_verdict(
            _result(),
            _config(mode="approve"),
            _pr(),
            "mira",
            human_states={"bob": "CHANGES_REQUESTED"},
        )
        is None
    )


def test_skips_partial_read_when_required():
    result = _result(skipped_paths=["big.go"])
    assert (
        decide_verdict(
            result,
            _config(mode="approve", require_all_files_reviewed=True),
            _pr(),
            "mira",
        )
        is None
    )
