"""Turn review findings into a platform review verdict.

Adapted from freecorps/mira (Apache-2.0; docs/review-status.md and
core/verdict.py). Maps a finished ``ReviewResult`` onto ``APPROVE`` /
``REQUEST_CHANGES``; the engine submits it via the provider.

``review.verdict.mode``: off | approve | request_changes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from mira.config import MiraConfig
from mira.models import PRInfo, ReviewResult, Severity

logger = logging.getLogger(__name__)

APPROVE = "APPROVE"
REQUEST_CHANGES = "REQUEST_CHANGES"


@dataclass
class Verdict:
    """A review event to submit, plus why we landed on it (for the log)."""

    event: str
    body: str
    reason: str


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'s' if n != 1 else ''}"


def _all_findings(result: ReviewResult):
    """Findings that should gate approval.

    freecorps/mira uses ``result.all_findings`` (inline + overflow). Mira has
    no overflow list yet, so we use posted comments and fall back to an
    ``all_findings`` attribute/property when present.
    """
    getter = getattr(result, "all_findings", None)
    if callable(getter):
        return list(getter())
    if getter is not None and getter is not result.comments:
        return list(getter)
    overflow = getattr(result, "overflow_comments", None) or []
    return [*result.comments, *overflow]


def decide_verdict(
    result: ReviewResult,
    config: MiraConfig,
    pr_info: PRInfo,
    bot_name: str,
    human_states: dict[str, str] | None = None,
) -> Verdict | None:
    """Decide the review event for a finished review, or ``None`` to stay quiet."""
    cfg = config.review.verdict
    if cfg.mode == "off":
        return None

    ceiling = Severity.from_str(cfg.approve_max_severity)
    findings = _all_findings(result)
    blockers = sum(1 for c in findings if c.severity == Severity.BLOCKER)
    warnings = sum(1 for c in findings if c.severity == Severity.WARNING)
    worst = max((c.severity for c in findings), default=None)
    overflow = getattr(result, "overflow_comments", None) or []
    where = (
        'the inline comments and the walkthrough\'s "More findings"'
        if overflow
        else "the inline comments"
    )

    if worst is not None and worst > ceiling:
        if cfg.mode != "request_changes":
            return None
        counts = []
        if blockers:
            counts.append(_plural(blockers, "blocker"))
        if warnings:
            counts.append(_plural(warnings, "warning"))
        summary = " and ".join(counts) if counts else "findings"
        return Verdict(
            event=REQUEST_CHANGES,
            body=(
                f"🛑 **Mira requested changes** — found {summary} that should be "
                f"resolved before merge. Details are in {where}.\n\n"
                f"Push a fix and Mira will re-check on the next pass; once the "
                f"findings are verified as addressed this review is superseded "
                f"automatically."
            ),
            reason=f"worst severity {worst.name} exceeds ceiling {ceiling.name}",
        )

    if result.skipped_reason:
        return None

    open_prior_raw = getattr(result, "open_prior_severities", None) or []
    open_prior = [
        severity
        for severity in (Severity.from_str(raw) for raw in open_prior_raw if raw)
        if severity > ceiling
    ]
    if open_prior:
        logger.info(
            "Skipping approval — %s from earlier rounds still open",
            _plural(len(open_prior), "finding"),
        )
        return None

    if cfg.require_all_files_reviewed and result.skipped_paths:
        return None

    if bot_name:
        authored_by_self = pr_info.author.lower() in {
            bot_name.lower(),
            f"{bot_name}[bot]".lower(),
        }
        if authored_by_self:
            return None

    score = getattr(getattr(result.walkthrough, "confidence_score", None), "score", None)
    if cfg.approve_min_confidence and score is not None and score < cfg.approve_min_confidence:
        logger.info(
            "Skipping approval — confidence %s is below the floor of %s",
            score,
            cfg.approve_min_confidence,
        )
        return None

    blocking_humans = sorted(
        login
        for login, state in (human_states or {}).items()
        if state == "CHANGES_REQUESTED" and not login.endswith("[bot]")
    )
    if blocking_humans:
        logger.info("Skipping approval — changes requested by %s", ", ".join(blocking_humans))
        return None

    remaining = len(result.comments)
    listed = len(overflow)
    if remaining or listed:
        detail = f" {_plural(remaining + listed, 'non-blocking note')} left"
        detail += f" ({remaining} inline, {listed} in the walkthrough)." if listed else " inline."
    else:
        detail = " No issues found."
    confidence = f" Merge-readiness confidence: {score}/5." if score is not None else ""
    return Verdict(
        event=APPROVE,
        body=(
            f"✅ **Mira approved** — reviewed "
            f"{_plural(result.reviewed_files, 'file')} and found nothing above "
            f"`{ceiling.name.lower()}` severity.{detail}{confidence}"
        ),
        reason=(
            f"worst severity {worst.name if worst else 'none'} within ceiling {ceiling.name}"
            + (f", confidence {score}" if score is not None else "")
        ),
    )
