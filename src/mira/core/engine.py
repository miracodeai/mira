"""Main review orchestration engine."""

from __future__ import annotations

import contextlib
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mira.core.git_snapshot import GitSnapshot
    from mira.llm.base import LLMProviderProtocol

from mira.analysis.severity import classify_severity
from mira.config import MiraConfig
from mira.core.chunker import chunk_files
from mira.core.context import expand_context
from mira.core.diff_parser import parse_diff
from mira.core.ensemble import merge_ensemble_runs
from mira.core.file_filter import filter_files, is_docs_path
from mira.core.noise_filter import drop_already_posted, filter_noise
from mira.core.passes import (
    agentic_review_loop,
    cap_review_summary,
    dependency_review_pass,
    generate_pr_summary,
    regenerate_summary,
    security_review_pass,
    self_critique,
)
from mira.core.priority import rank_files
from mira.core.threads import (
    resolve_verified_threads,
    short_thread_description,
    thread_severity,
    thread_title,
)
from mira.exceptions import (
    MiraError,
    QuotaExhaustedError,
    RateLimitedError,
    ResponseParseError,
    StructuredOutputError,
)
from mira.index.context import SourceFetcher, build_code_context
from mira.index.manifests import _is_lockfile_path, is_manifest
from mira.index.store import IndexStore
from mira.llm.prompts.review import (
    build_review_prompt,
    build_walkthrough_prompt,
)
from mira.llm.response_parser import (
    convert_to_review_comments,
    convert_to_walkthrough_result,
    parse_llm_response,
    parse_walkthrough_response,
)
from mira.models import (
    PR_SUMMARY_END,
    PR_SUMMARY_START,
    WALKTHROUGH_MARKER,
    BotThreadRecord,
    ChunkFailure,
    FileChangeType,
    FileDiff,
    KeyIssue,
    OverlapFinding,
    PRFingerprint,
    PRInfo,
    ReviewChunk,
    ReviewComment,
    ReviewResult,
    Severity,
    ThreadDecision,
    UnresolvedThread,
    WalkthroughResult,
    _format_stats_breakdown,
    build_review_stats,
    strip_score_markers,
)
from mira.providers.base import BaseProvider, CheckConclusion
from mira.security.secrets_scan import scan_secrets

logger = logging.getLogger(__name__)


def _audit_drop(c: ReviewComment, stage: str, reason: str = "") -> dict:
    """Audit entry for a comment removed by a pipeline stage."""
    return {
        "stage": stage,
        "path": c.path,
        "line": c.line,
        "title": c.title,
        "severity": c.severity.name,
        "category": c.category,
        "confidence": c.confidence,
        "reason": reason,
    }


def _audit_stage(audit: list[dict], stage: str, before: list, after: list) -> None:
    """Record comments present before a stage but gone after it (identity-based)."""
    kept = {id(c) for c in after}
    audit.extend(_audit_drop(c, stage) for c in before if id(c) not in kept)


def _response_excerpt(text: object, limit: int = 300) -> str:
    """Short single-line excerpt for diagnostics; never logs full reasoning."""
    value = text if isinstance(text, str) else str(text or "")
    excerpt = " ".join(value.split())
    return excerpt[:limit] + ("…" if len(excerpt) > limit else "")


RATE_LIMITED_REASON = "rate limited by the LLM provider"
QUOTA_EXHAUSTED_REASON = "LLM provider usage quota exhausted"
_QUOTA_TEXT_RE = re.compile(
    r'quota exhausted|(?<!rate )limit exhausted|"code"\s*:\s*"?1310\b', re.IGNORECASE
)
# Not a bare "rate limit": PR text echoed in an error could contain that.
_RATE_TEXT_RE = re.compile(
    r"error 429\b|\(429\)|rate limit(?:ed| reached| exceeded| exhausted)", re.IGNORECASE
)


def _llm_limit_reason(errors: list[BaseException | str]) -> str | None:
    """A chunk-failure reason when an LLM error was a rate limit or used-up
    quota (quota wins), else None. Walks exception causes; matches text for
    errors that only survive as strings (the agentic loop's)."""
    rate = False
    for err in errors:
        texts: list[str] = []
        if isinstance(err, BaseException):
            seen: set[int] = set()
            cur: BaseException | None = err
            while cur is not None and id(cur) not in seen:
                seen.add(id(cur))
                if isinstance(cur, QuotaExhaustedError):
                    return QUOTA_EXHAUSTED_REASON
                if isinstance(cur, RateLimitedError):
                    rate = True
                texts.append(str(cur))
                cur = cur.__cause__ or cur.__context__
        else:
            texts.append(str(err))
        for text in texts:
            if _QUOTA_TEXT_RE.search(text):
                return QUOTA_EXHAUSTED_REASON
            if _RATE_TEXT_RE.search(text):
                rate = True
    return RATE_LIMITED_REASON if rate else None


def _infer_comment_path(item: dict, files: list[FileDiff]) -> str | None:
    """Best guess at the file a review comment that omitted `path` is about.

    The chunk's only file; else the one file whose diff contains the comment's
    quoted ``existing_code``. None when it can't be pinned to one file.
    """
    if len(files) == 1:
        return files[0].path
    quoted = str(item.get("existing_code") or "").strip()
    if not quoted:
        return None
    lines = [ln.strip() for ln in quoted.splitlines() if ln.strip()]
    if not lines:
        return None
    needle = lines[0]
    matches = [f.path for f in files if any(needle in hunk.content for hunk in f.hunks)]
    return matches[0] if len(matches) == 1 else None


@dataclass
class _ChunkOutcome:
    comments: list[ReviewComment] = field(default_factory=list)
    key_issues: list[KeyIssue] = field(default_factory=list)
    summary: str = ""
    failure: ChunkFailure | None = None


def _incomplete_summary(
    failures: list[ChunkFailure],
    total_chunks: int,
    original_summary: str,
    mention: str = "@miracodeai",
) -> str:
    """Prefix the review summary with an explicit incomplete notice.

    ``mention`` is how the bot is addressed on this platform; commands are
    only picked up when the comment mentions it, so a bare ``review-rest``
    would do nothing.
    """
    if failures and len(failures) >= total_chunks:
        lead = (
            f"Review incomplete: all {total_chunks} chunks failed. "
            "No findings were returned for this PR."
        )
    else:
        lead = (
            f"Review incomplete: {len(failures)} of {total_chunks} chunks failed. "
            "No findings were returned for those files."
        )
    lead += f" Comment `{mention} review-rest` to retry the failed files."
    original = (original_summary or "").strip()
    if original and "no issues found" not in original.lower():
        return f"{lead}\n\n{original}"
    return lead


def compose_pr_description(current_body: str, summary_block: str, mode: str) -> str:
    """Build the new PR/MR description body from the summary block and mode.

    append: preserve existing body; insert/replace the marked summary block
            (idempotent across re-reviews — only the block between the markers
            is swapped, author content before/after is kept).
    replace: the summary block becomes the entire body.
    """
    if mode == "replace":
        return summary_block
    # append
    # Only treat the markers as a block boundary when START exists and a
    # following END terminates it. A lone START or a lone/orphan END (e.g.
    # END authored before START) falls back to append-at-end, keeping
    # re-reviews idempotent.
    start_pos = current_body.find(PR_SUMMARY_START)
    end_pos = current_body.find(PR_SUMMARY_END, start_pos) if start_pos != -1 else -1
    if end_pos != -1:
        before = current_body[:start_pos]
        after = current_body[end_pos + len(PR_SUMMARY_END) :]
        rebuilt = before.rstrip() + "\n\n" + summary_block
        if after.strip():
            rebuilt += "\n\n" + after.strip()
        return rebuilt.strip()
    if current_body.strip():
        return current_body.rstrip() + "\n\n" + summary_block
    return summary_block


# Walkthrough submissions per review before giving up: the first call plus
# two corrective retries.
_WALKTHROUGH_ATTEMPTS = 3


def _source_ref(pr_info: PRInfo) -> str:
    """The ref to fetch PR source at: the head commit, falling back to the branch.

    The head branch of a pull request from a fork does not exist in the base
    repository, and the branch of a merged PR is often deleted, so fetching
    files or the tree by branch name 404s for both and every `read_file` and
    `grep_repo` the reviewer makes fails. The head commit is reachable in the
    base repository for any PR, open or merged.
    """
    return pr_info.head_sha or pr_info.head_branch


def _incomplete_reason(
    failed_chunks: int,
    total_chunks: int,
    security_failed: bool,
    mention: str = "@miracodeai",
) -> str:
    """Verdict reason for a review that did not finish every pass."""
    all_failed = failed_chunks > 0 and total_chunks > 0 and failed_chunks >= total_chunks
    if all_failed:
        return (
            "The review could not complete for any part of the diff, so no findings "
            f"were produced. Comment `{mention} review-rest` to retry."
        )
    if failed_chunks and security_failed:
        what = f"{failed_chunks} of {total_chunks} review chunks and the security pass failed"
    elif failed_chunks:
        what = f"{failed_chunks} of {total_chunks} review chunks failed"
    else:
        what = "The security pass did not complete"
    return (
        f"{what}, so findings may be missing. "
        f"Comment `{mention} review-rest` to retry the failed files."
    )


def _clamp_confidence_to_findings(
    walkthrough: WalkthroughResult,
    comments: list[ReviewComment],
    unverified: int = 0,
    *,
    failed_chunks: int = 0,
    total_chunks: int = 0,
    security_failed: bool = False,
    mention: str = "@miracodeai",
    open_threads: list[BotThreadRecord] | None = None,
) -> None:
    """Tighten the walkthrough confidence score based on actual review findings.

    The LLM rates confidence before chunked review runs, so it hasn't yet seen
    blockers or warnings discovered later. It lowers the score when the
    findings contradict an optimistic initial read, and settles it when
    nothing posted (see the last rule).

    Rubric (1=major concerns, 5=safe to merge):
      - ≥1 blocker → score ≤ 2
      - a failed review chunk or security pass (and no blocker) → score ≤ 3,
        "Review incomplete": findings may be missing, so the verdict must not
        read as a clean bill of health however little was posted
      - ≥3 warnings (and no blocker) → score ≤ 3
      - no comments posted and score ≥ 3 → recomputed from what posted:
        5/5 "No issues to flag", or 4/5 "No confirmed issues" when
        ``unverified`` plausible drops are listed, with a neutral reason. The
        LLM's own label (e.g. "Safe with minor fixes") may promise fixes that
        filtering or self-critique removed, so this rule may *raise* a score.
        A score ≤ 2 is left alone: its concerns live in the reason (design or
        risk), not in line comments, and must not be rewritten away.

    ``open_threads`` are the bot's still-unresolved threads from earlier
    rounds. The score is the verdict on the whole PR, and a round-2 review
    posts comments only on the latest push, so an open blocker from round 1
    counts like a blocker found now, open warnings add to the warning count,
    and a push with nothing new to say still scores at most 4 while a warning
    from an earlier review is open. Open suggestions and nitpicks do not move
    the score; a thread whose severity badge cannot be read is ignored, as is
    an outdated one, whose code has changed since it was filed.
    """
    cs = walkthrough.confidence_score
    if cs is None:
        return

    open_severities = [thread_severity(t.body) for t in open_threads or [] if not t.is_outdated]
    open_blockers = sum(1 for s in open_severities if s == Severity.BLOCKER)
    open_warnings = sum(1 for s in open_severities if s == Severity.WARNING)
    blockers = sum(1 for c in comments if c.severity == Severity.BLOCKER) + open_blockers
    warnings = sum(1 for c in comments if c.severity == Severity.WARNING) + open_warnings
    original = cs.score

    def _still_open(count: int) -> str:
        return f" ({count} still open from an earlier review)" if count else ""

    if blockers > 0 and cs.score > 2:
        cs.score = 2
        cs.label = "Do not merge"
        cs.reason = (
            f"Found {blockers} blocker{'s' if blockers != 1 else ''} "
            f"that must be fixed before merge{_still_open(open_blockers)}."
        )
    elif (failed_chunks > 0 or security_failed) and cs.score > 2:
        cs.score = 3
        cs.label = "Review incomplete"
        cs.reason = _incomplete_reason(failed_chunks, total_chunks, security_failed, mention)
    elif warnings >= 3 and cs.score > 3:
        cs.score = 3
        cs.label = "Needs review"
        cs.reason = (
            f"Found {warnings} warnings that need attention before merge"
            f"{_still_open(open_warnings)}."
        )
    elif not comments and cs.score >= 3:
        if open_warnings:
            cs.score = min(cs.score, 4)
            cs.label = "Earlier findings still open"
            cs.reason = (
                f"No new issues in this push; {open_warnings} "
                f"warning{'s' if open_warnings != 1 else ''} from an earlier review "
                f"{'are' if open_warnings != 1 else 'is'} still open."
            )
        elif unverified:
            cs.score = 4
            cs.label = "No confirmed issues"
            cs.reason = "No confirmed issues; possible issues are listed below for a manual check."
        else:
            cs.score = 5
            cs.label = "No issues to flag"
            cs.reason = "No issues found in the reviewed changes."

    if cs.score != original:
        logger.info(
            "Clamped walkthrough confidence from %d to %d "
            "(%d blocker(s), %d warning(s), %d open thread(s))",
            original,
            cs.score,
            blockers,
            warnings,
            len(open_severities),
        )


def _with_open_thread_issues(
    key_issues: list[KeyIssue],
    open_threads: list[BotThreadRecord],
) -> list[KeyIssue]:
    """Append still-open threads from earlier reviews to this round's key issues.

    Round 2+ reviews only the latest push, so its key issues cover that push
    alone; the walkthrough should still show everything outstanding on the
    PR. A thread already named by a key issue at the same place is not
    repeated, and an outdated thread (its code has changed since) is skipped.
    Returns a new list; the review's own key issues are untouched (the review
    summary posted alongside lists only this round's).
    """
    merged = list(key_issues)
    covered = {(ki.path, ki.line) for ki in key_issues}
    for t in open_threads:
        if t.is_outdated or (t.path, t.line) in covered:
            continue
        title = thread_title(t.body) or "see the open thread"
        merged.append(
            KeyIssue(issue=f"Still open from an earlier review: {title}", path=t.path, line=t.line)
        )
        covered.add((t.path, t.line))
    return merged


# Paths excluded from the dedicated security pass — see core/passes.py.
# Keep conservative: anything that might house auth/crypto/origin/injection logic stays in.
_SECURITY_PASS_SKIP_PATTERNS = (
    # Tests: assertions about behavior, not the behavior itself.
    "spec/",
    "/__tests__/",
    "/__fixtures__/",
    "/fixtures/",
    # Docs and changelogs.
    ".md",
    ".rst",
    ".txt",
    "CHANGELOG",
    "LICENSE",
    # Pure styles: extremely rare attack surface; XSS through CSS would
    # show up in the embedded JS or template, not the .scss.
    ".css",
    ".scss",
    ".less",
    ".sass",
    # Lockfiles: package manager output, not application code.
    ".lock",
    "package-lock.json",
    "yarn.lock",
    "Pipfile.lock",
    # Common build / vendor output, in case file_filter let it through.
    "/dist/",
    "/build/",
    "/vendor/",
    "/node_modules/",
)

_SECURITY_TEST_SUFFIXES = (
    "_test.go",
    "_test.py",
    "_spec.rb",
    "_spec.js",
    "_spec.ts",
    ".test.js",
    ".test.jsx",
    ".test.ts",
    ".test.tsx",
    ".spec.js",
    ".spec.jsx",
    ".spec.ts",
    ".spec.tsx",
)


def _security_relevant_files(files: list) -> list:
    """Return the subset of files plausibly containing security findings.

    The dedicated security pass runs as one LLM call across the entire
    diff. When the diff is dominated by specs / lockfiles,
    those non-code files dilute attention away from the actual vulnerable
    code. This filter trims the obvious-no-finding cases so the model can
    focus.
    """
    keep = []
    for f in files:
        path = f.path
        lower = path.lower()
        if any(p in lower for p in _SECURITY_PASS_SKIP_PATTERNS):
            continue
        if any(lower.endswith(s) for s in _SECURITY_TEST_SUFFIXES):
            continue
        keep.append(f)
    return keep


def _manifest_files(files: list) -> list:
    """Return changed dependency-manifest files for the dependency pass.

    Keeps package.json / pyproject.toml / requirements.txt / go.mod / Dockerfile
    that were added or modified. Lockfiles are excluded — they record resolved
    transitive deps that churn constantly and would only add noise; we only care
    about human-declared dependencies. Deleted manifests add nothing to check.
    """
    keep = []
    for f in files:
        if (
            f.change_type in (FileChangeType.ADDED, FileChangeType.MODIFIED)
            and is_manifest(f.path)
            and not _is_lockfile_path(f.path)
        ):
            keep.append(f)
    return keep


def _select_files_by_priority(
    files: list,
    max_total_size: int,
    max_per_file_size: int,
    only_paths: set[str] | None = None,
) -> tuple[list, list[tuple[str, str]]]:
    """Rank-and-select files for a single review pass.

    Returns ``(selected, skipped)``. ``selected`` is the list of FileDiff
    objects to actually review. ``skipped`` is a list of ``(path, reason)``
    pairs explaining what was dropped — surfaced to the user in the walkthrough.

    Selection rule:
      1. Drop files whose individual diff text exceeds ``max_per_file_size``
         (typically lockfiles, generated SDKs).
      2. If ``only_paths`` is set, drop everything not in it (used by the
         ``review-rest`` command to target previously-skipped files only).
      3. Rank remaining files by priority, then take from the top until the
         total size exceeds ``max_total_size``.
    """
    selected: list = []
    skipped: list[tuple[str, str]] = []

    candidates: list = []
    for f in files:
        if only_paths is not None and f.path not in only_paths:
            continue
        file_diff_text_len = sum(len(h.content) for h in f.hunks)
        if file_diff_text_len > max_per_file_size:
            skipped.append((f.path, f"file diff too large ({file_diff_text_len} chars)"))
            continue
        candidates.append((f, file_diff_text_len))

    ranked = rank_files([f for f, _ in candidates])
    sizes = {f.path: size for f, size in candidates}

    running_size = 0
    for f, _priority in ranked:
        size = sizes.get(f.path, 0)
        if running_size + size > max_total_size:
            skipped.append((f.path, "diff size limit reached"))
            continue
        selected.append(f)
        running_size += size

    return selected, skipped


_ORPHAN_LINE_TOLERANCE = 3


def _drop_orphan_key_issues(
    key_issues: list[KeyIssue],
    final_comments: list[ReviewComment],
) -> list[KeyIssue]:
    """Drop key_issues whose inline comment didn't survive filtering.

    The LLM emits ``key_issues`` and ``comments`` as independent arrays in
    ``submit_review``, so a key_issue can outlive the comment it points to
    after noise filtering or self-critique drops the inline. Keep only
    key_issues that point near a surviving comment so the Walkthrough's
    "Key Issues" table stays in sync with what actually got posted.

    A small ±_ORPHAN_LINE_TOLERANCE line tolerance is applied because the
    LLM sometimes picks the function/header line for a key_issue while
    filing the inline at the actual problem line a few lines below.
    """
    by_path: dict[str, list[tuple[int, int]]] = {}
    for c in final_comments:
        start = c.line - _ORPHAN_LINE_TOLERANCE
        end = (c.end_line or c.line) + _ORPHAN_LINE_TOLERANCE
        by_path.setdefault(c.path, []).append((start, end))

    def _matches(ki: KeyIssue) -> bool:
        return any(start <= ki.line <= end for start, end in by_path.get(ki.path, ()))

    return [ki for ki in key_issues if _matches(ki)]


def _diff_line_map(diff_text: str) -> dict[str, set[int]]:
    """New-side line numbers covered by each file's hunks.

    These are the only lines GitHub will anchor an inline review comment to;
    anything outside gets a 422 at posting time.
    """
    lines: dict[str, set[int]] = {}
    try:
        patch = parse_diff(diff_text)
    except Exception:
        return lines
    for f in patch.files:
        covered = lines.setdefault(f.path, set())
        for h in f.hunks:
            covered.update(range(h.target_start, h.target_start + h.target_length))
    return lines


def _drop_unanchorable_comments(
    comments: list[ReviewComment],
    line_map: dict[str, set[int]],
) -> tuple[list[ReviewComment], list[ReviewComment]]:
    """Split comments into (anchorable, dropped) against the PR's base diff.

    A round-2 review of a merge commit can produce findings on mainline code
    that isn't part of the PR's own diff — GitHub rejects those inlines.
    """
    kept: list[ReviewComment] = []
    dropped: list[ReviewComment] = []
    for c in comments:
        covered = line_map.get(c.path, set())
        anchor = c.end_line if (c.end_line and c.end_line > c.line) else c.line
        if c.line in covered and anchor in covered:
            kept.append(c)
        else:
            dropped.append(c)
    return kept, dropped


_DIFF_HEADER_RE = re.compile(r"^diff --git \"?a/.*?\"? \"?b/(.*?)\"?$")


def _restrict_diff_to_paths(diff_text: str, paths: set[str]) -> str:
    """Keep only the per-file sections of a unified diff whose new path is in ``paths``.

    Used to trim a round-2 incremental (compare) diff down to the PR's own
    files: a merge commit's compare diff includes everything the base branch
    brought in, which isn't this PR's code to review.
    """
    sections = re.split(r"(?m)^(?=diff --git )", diff_text)
    kept: list[str] = []
    for section in sections:
        header = section.split("\n", 1)[0]
        m = _DIFF_HEADER_RE.match(header)
        if m is None or m.group(1) in paths:
            kept.append(section)
    return "".join(kept)


def filter_blast_radius_for_visibility(
    dependents: list[dict],
    reviewed_private: bool | None,
    dependent_private: Callable[[str], bool | None],
) -> list[dict]:
    """Keep blast-radius dependents safe to name in the reviewed repo's review.

    A public review is world-readable, so it must only name repos already
    known to be public. If the reviewed repo is *known* private, keep all
    dependents; otherwise (public or unknown) keep only dependents that are
    *known* public. ``dependent_private`` maps "owner/repo" → True/False/None,
    where None (unknown) is treated as private.
    """
    if reviewed_private is True:
        return dependents
    return [d for d in dependents if dependent_private(d["repo"]) is False]


class _ReviewPublicationError(Exception):
    """A completed review could not be published by the provider."""

    def __init__(self, result: ReviewResult, error: Exception) -> None:
        super().__init__(str(error))
        self.result = result
        self.error = error


class ReviewEngine:
    """Orchestrates the full PR review pipeline."""

    def __init__(
        self,
        config: MiraConfig,
        llm: LLMProviderProtocol,
        provider: BaseProvider | None = None,
        bot_name: str = "miracodeai",
        dry_run: bool = False,
        indexing_llm: LLMProviderProtocol | None = None,
        security_llm: LLMProviderProtocol | None = None,
    ) -> None:
        self.config = config
        self.llm = llm
        self.indexing_llm = indexing_llm or llm
        self.security_llm = security_llm or llm
        self.provider = provider
        self.bot_name = bot_name
        self.dry_run = dry_run
        # `_jit_needed` (per-PR: index has no summaries for *this PR's* files)
        # is not the same as `_index_was_empty` (whole-repo: no data at all).
        # Only the latter drives the user-visible "your repo isn't indexed" nudge.
        self._jit_needed = False
        self._index_was_empty = False
        self._agentic_source_fetcher: SourceFetcher | None = None
        self._agentic_repo_tree: list[str] = []
        self._review_only_paths: set[str] | None = None
        self._review_only_paths_head: str | None = None

    async def _post_placeholder_comment(self, pr_info: PRInfo) -> int | None:
        """Post an immediate 'Reviewing this PR...' comment and return its ID.

        Uses the walkthrough marker so subsequent updates can swap in the
        real walkthrough + review stats in place.
        """
        if not self.provider:
            return None
        placeholder = f"{WALKTHROUGH_MARKER}\n## Mira PR Walkthrough\n\n*🔍 Reviewing this PR…*\n"
        existing_id = await self.provider.find_bot_comment(pr_info, WALKTHROUGH_MARKER)
        if existing_id is not None:
            await self.provider.update_comment(pr_info, existing_id, placeholder)
            return existing_id
        await self.provider.post_comment(pr_info, placeholder)
        return await self.provider.find_bot_comment(pr_info, WALKTHROUGH_MARKER)

    async def _finalize_placeholder(self, pr_info: PRInfo, comment_id: int, reason: str) -> None:
        """Replace the in-progress placeholder with a short final note.

        Keeps the PR from sitting on "Reviewing this PR…" when no walkthrough
        can be shown. Best effort: a failure here is only logged.
        """
        if not self.provider:
            return
        markdown = f"{WALKTHROUGH_MARKER}\n## Mira PR Walkthrough\n\n*{reason}*\n"
        try:
            await self.provider.update_comment(pr_info, comment_id, markdown)
        except Exception as exc:
            logger.warning("Failed to finalize walkthrough placeholder: %s", exc)

    _CHECK_CONCLUSIONS: dict[str, tuple[CheckConclusion, str, str]] = {
        "success": (
            "success",
            "Code Review Complete",
            "Review finished successfully. Findings (if any) were posted as PR/file comments.",
        ),
        "failure": (
            "failure",
            "Code Review Failed",
            "The review stopped due to an unexpected error and did not produce findings.",
        ),
        "publication_failed": (
            "failure",
            "Code Review Publication Failed",
            "Mira completed the review. Publication of the formal review failed.",
        ),
        "neutral": (
            "neutral",
            "Code Review Completed with Warnings",
            "Review finished, but the walkthrough summary could not be "
            "generated. Findings (if any) were posted as PR/file comments.",
        ),
        "review_failed": (
            "failure",
            "Code Review Failed",
            "The review could not complete for any part of the diff, so no findings "
            "were posted. Comment `{mention} review-rest` to retry.",
        ),
        "incomplete": (
            "neutral",
            "Code Review Incomplete",
            "Part of the diff could not be reviewed, so findings may be missing. "
            "Comment `{mention} review-rest` to retry the failed files.",
        ),
    }

    def _mention(self) -> str:
        """How a comment has to address the bot for a command to be picked up."""
        return f"@{(self.bot_name or 'miracodeai').removesuffix('[bot]')}"

    def _check_status_key(self, result: ReviewResult) -> str:
        """Pick the check-run conclusion from what the review actually did.

        Failed chunks outrank a missing walkthrough: a review that posted
        nothing because every chunk failed must not conclude as success,
        which is what a reader takes "Code Review Complete" to mean.
        """
        failed = len(result.failed_chunks)
        if failed and result.total_chunks and failed >= result.total_chunks:
            return "review_failed"
        if failed or result.security_failures:
            return "incomplete"
        # Neutral only when a walkthrough was enabled AND generation was
        # genuinely attempted but produced nothing (e.g. the LLM call failed).
        # A disabled walkthrough, or a review skipped before any generation
        # (no files, all files filtered, docs-only, no-new-commit re-reviews),
        # finishes as success.
        walkthrough_missing = (
            self.config.review.walkthrough
            and result.skipped_reason is None
            and result.walkthrough is None
        )
        return "neutral" if walkthrough_missing else "success"

    async def _start_check(self, pr_info: PRInfo) -> int | None:
        """Best-effort: start a check run for the head commit; never fails a review."""
        if self.dry_run or self.provider is None or not pr_info.head_sha:
            return None
        try:
            return await self.provider.start_check_run(
                pr_info,
                title="Code Review In Progress",
                summary="Mira is analyzing your code changes…",
                details_url=pr_info.url,
            )
        except Exception as exc:
            logger.warning("Failed to start check run for %s: %s", pr_info.url, exc)
            return None

    @staticmethod
    def _check_details(result: ReviewResult | None) -> str:
        """Expandable DETAILS text for the finished check run (review stats)."""
        if result is None:
            return ""
        parts: list[str] = []
        if result.incremental_since and result.pr_file_count:
            parts.append(
                f"{result.pr_file_count} file{'s' if result.pr_file_count != 1 else ''} in PR"
            )
        if result.reviewed_files and result.incremental_since:
            parts.append(f"{result.reviewed_files} reviewed in this push")
        elif result.reviewed_files:
            parts.append(
                f"{result.reviewed_files} file{'s' if result.reviewed_files != 1 else ''} reviewed"
            )
        if result.comments:
            stats = _format_stats_breakdown(build_review_stats(result.comments))
            new = "new " if result.incremental_since else ""
            parts.append(
                f"{len(result.comments)} {new}comment{'s' if len(result.comments) != 1 else ''}"
                f"{stats}"
            )
        if result.failed_chunks:
            parts.append(
                f"{len(result.failed_chunks)} of {result.total_chunks} "
                f"chunk{'s' if result.total_chunks != 1 else ''} failed"
            )
        if result.security_failures:
            parts.append("security pass failed")
        return " · ".join(parts)

    async def _finish_check(
        self, pr_info: PRInfo, run_id: int | None, status_key: str, result: ReviewResult | None
    ) -> None:
        """Best-effort: complete the check run (success/failure/neutral)."""
        if run_id is None:
            return
        conclusion, title, summary = self._CHECK_CONCLUSIONS[status_key]
        try:
            await self.provider.finish_check_run(  # type: ignore[union-attr]
                pr_info,
                run_id,
                conclusion,
                title=title,
                summary=summary.format(mention=self._mention()),
                details=self._check_details(result),
            )
        except Exception as exc:
            logger.warning("Failed to finish check run for %s: %s", pr_info.url, exc)

    @staticmethod
    def _format_failure_notice(exc: BaseException) -> str:
        """Format a user-safe failure notice without model names or internal errors."""
        message = exc.safe_message if isinstance(exc, MiraError) else type(exc).__name__
        return (
            f"The code review failed to complete due to an unexpected error.\n\n"
            f"**Stage:** Code review\n"
            f"**Error type:** `{type(exc).__name__}`\n"
            f"**Message:** {message}"
        )

    def _format_chunk_failure_notice(self, failures: list[ChunkFailure]) -> str:
        """User-safe notice for a review where every chunk failed."""
        paths = sorted({path for failure in failures for path in failure.paths if path})
        shown = paths[:8]
        path_note = ", ".join(f"`{p}`" for p in shown)
        if len(paths) > len(shown):
            path_note += f" and {len(paths) - len(shown)} more"
        reasons = sorted({failure.reason for failure in failures if failure.reason})
        return (
            f"The code review could not complete for any reviewed chunk. "
            f"No findings were returned.\n\n"
            f"**Stage:** Code review\n"
            f"**Failed chunks:** {len(failures)}\n"
            f"**Files:** {path_note or 'all selected files'}\n"
            f"**Reason:** {', '.join(reasons) or 'structured output failed'}\n\n"
            f"Comment `{self._mention()} review-rest` to retry the failed files."
        )

    async def _detect_overlaps_safe(
        self,
        pr_info: PRInfo,
        diff_text: str,
    ) -> list[OverlapFinding]:
        """Detect other open PRs stepping on this one. Best-effort; never raises.

        Also caches this PR's change fingerprint so later reviews of *other*
        PRs can compare against it without re-fetching its files. Runs in
        parallel with the main review (see review_pr).
        """
        if not self.config.review.overlap.enabled or self.dry_run:
            return []
        provider = self.provider
        if provider is None or not hasattr(provider, "list_open_prs"):
            return []
        try:
            from mira.core.overlap import detect_overlaps

            patch = parse_diff(diff_text)
            filtered = filter_files(patch.files, self.config.filter)
            current_paths = sorted({f.path for f in filtered})
            if not current_paths:
                return []

            store = IndexStore.open(pr_info.owner, pr_info.repo, platform=pr_info.platform)
            try:
                symbols: set[str] = set()
                for path in current_paths:
                    summary = store.get_summary(path)
                    if summary:
                        symbols.update(s.name for s in summary.symbols)
                current_fp = PRFingerprint(
                    pr_number=pr_info.number,
                    head_sha=pr_info.head_sha,
                    title=pr_info.title,
                    body=pr_info.description,
                    paths=current_paths,
                    symbols=sorted(symbols),
                )
                store.upsert_pr_fingerprint(current_fp)
                cached = {
                    fp.pr_number: fp
                    for fp in store.list_pr_fingerprints()
                    if fp.pr_number != pr_info.number
                }

                cfg = self.config.review.overlap
                candidates = await provider.list_open_prs(
                    pr_info.owner, pr_info.repo, limit=cfg.max_candidates
                )
                bot = (self.bot_name or "").removesuffix("[bot]").lower()
                candidates = [
                    c
                    for c in candidates
                    if c.number != pr_info.number
                    and not c.draft
                    and c.author.removesuffix("[bot]").lower() != bot
                ]
                if not candidates:
                    return []

                return await detect_overlaps(
                    provider=provider,
                    llm=self.llm,
                    config=self.config,
                    pr_info=pr_info,
                    current=current_fp,
                    cached=cached,
                    candidates=candidates,
                    save_fp=store.upsert_pr_fingerprint,
                )
            finally:
                store.close()
        except Exception as exc:
            logger.warning("Overlap detection failed, continuing: %s", exc)
            return []

    async def review_pr(self, pr_url: str) -> ReviewResult:
        """Fetch PR metadata, publish a check run, and run the review pipeline."""
        if not self.provider:
            raise RuntimeError("A provider is required for PR review")

        pr_info = await self.provider.get_pr_info(pr_url)
        self._pr_info = pr_info
        selection_head = getattr(self, "_review_only_paths_head", None)
        if self._review_only_paths is not None and (
            not selection_head or selection_head != pr_info.head_sha
        ):
            # The saved skipped-path set belongs to a different snapshot.
            self._review_only_paths = None

        run_id = await self._start_check(pr_info)
        try:
            result = await self._review_pr(pr_info)
        except _ReviewPublicationError as exc:
            await self._finish_check(pr_info, run_id, "publication_failed", exc.result)
            raise exc.error from exc.error.__cause__
        except BaseException as exc:
            if isinstance(exc, Exception) and not self.dry_run and pr_info.platform == "github":
                failed_result = ReviewResult(skipped_reason="Review failed")
                if failed_result.score_block(pr_info.head_sha):
                    try:
                        await self.provider.post_review(
                            pr_info, failed_result, bot_name=self.bot_name
                        )
                    except Exception as score_exc:
                        logger.warning("Failed to publish failed-review score: %s", score_exc)
            await self._finish_check(pr_info, run_id, "failure", None)
            raise
        await self._finish_check(pr_info, run_id, self._check_status_key(result), result)
        return result

    async def _review_pr(self, pr_info: PRInfo) -> ReviewResult:
        """Core review pipeline: review the fetched PR and post results.

        Runs thread resolution and diff fetching in parallel to reduce latency.
        """
        import asyncio as _asyncio
        import time as _time

        _review_start = _time.monotonic()

        assert self.provider is not None

        async def _resolve_threads() -> tuple[
            int, int, list[UnresolvedThread], list[ThreadDecision]
        ]:
            # When auto-resolve is off we skip the thread-resolution path
            # entirely — no fetch, no verify, no resolve. Round detection is
            # unaffected; it runs off the separate get_all_bot_threads call below.
            if not self.bot_name or not self.config.review.auto_resolve_conversations:
                return 0, 0, [], []
            try:
                assert self.provider is not None
                return await resolve_verified_threads(
                    self.provider, self.llm, pr_info, self.bot_name, self.dry_run
                )
            except Exception as exc:
                logger.warning("Thread resolution failed, continuing: %s", exc)
                return 0, 0, [], []

        thread_result, diff_text = await _asyncio.gather(
            _resolve_threads(),
            self.provider.get_pr_diff(pr_info),
        )

        threads_checked, llm_resolved, unresolved_threads, thread_decisions = thread_result

        _lines_changed = sum(
            1 for line in diff_text.splitlines() if line.startswith("+") or line.startswith("-")
        )

        # Docs-only PR: nothing to review, so post nothing (no placeholder,
        # no walkthrough, no score). The check run still finishes green, and
        # the runner merge gate merges docs-only PRs without a Mira score.
        if self.config.filter.skip_docs:
            all_files = parse_diff(diff_text).files
            if all_files and all(is_docs_path(f.path) for f in all_files):
                logger.info("Skipping docs-only PR %s", pr_info.url)
                return ReviewResult(
                    summary="Docs-only change; not reviewed.",
                    skipped_reason="Docs-only change",
                )

        placeholder_id: int | None = None
        if not self.dry_run:
            try:
                placeholder_id = await self._post_placeholder_comment(pr_info)
            except Exception as exc:
                logger.warning("Failed to post walkthrough placeholder: %s", exc)

        _walkthrough_result: list[WalkthroughResult | None] = [None]
        # Set below when round 2+ reviews an incremental diff; read by the
        # streaming callback and the final walkthrough so both say so.
        incremental_since = ""
        pr_file_count = 0

        async def _on_walkthrough_ready(wt: WalkthroughResult | None) -> None:
            if self.dry_run or wt is None or placeholder_id is None:
                return
            try:
                markdown = replace(wt, confidence_score=None).to_markdown(
                    bot_name=self.bot_name or "miracodeai",
                    in_progress=True,
                    incremental_since=incremental_since,
                    pr_file_count=pr_file_count,
                )
                markdown = strip_score_markers(markdown)
                await self.provider.update_comment(pr_info, placeholder_id, markdown)
                _walkthrough_result[0] = wt
            except Exception as exc:
                logger.warning("Failed to post in-progress walkthrough: %s", exc)

        # Round 2+ raises the comment threshold so we converge instead of
        # dripping new findings on every push. review-rest is a continuation of
        # round 1 onto never-reviewed files, so it stays round 1 (full
        # thresholds, full diff) even though the first pass left threads behind.
        review_round = 1
        is_review_rest = getattr(self, "_review_only_paths", None) is not None
        resolved_thread_dicts: list[dict] = []
        # The score covers the whole PR, including unresolved findings from
        # prior files when review-rest only reviews the remaining files.
        open_threads: list[BotThreadRecord] = []
        try:
            if self.bot_name and self.provider is not None:
                # GitHub already knows the authenticated reviewer. Its login
                # can differ from the configured command name.
                bot_login = None if pr_info.platform == "github" else self.bot_name
                all_bot_threads = await self.provider.get_all_bot_threads(
                    pr_info,
                    bot_login,
                )
                if all_bot_threads and not is_review_rest:
                    review_round = 2
                open_threads = [
                    t for t in all_bot_threads if not t.is_resolved and not t.is_outdated
                ]
                resolved_thread_dicts = [
                    {
                        "path": t.path,
                        "line": t.line,
                        "description": short_thread_description(t.body),
                    }
                    for t in all_bot_threads
                    if t.is_resolved
                ]
        except Exception as exc:
            logger.warning("Failed to compute review round: %s", exc)

        # Round 2+ uses incremental diff to avoid re-flagging untouched files.
        # Overlap detection keeps the full diff — its fingerprint must cover the
        # whole PR, not just the latest commits.
        full_diff_text = diff_text
        if review_round >= 2 and pr_info.head_sha:
            try:
                from mira.dashboard.api import _app_db

                last_sha = _app_db.get_last_reviewed_sha(
                    pr_info.owner,
                    pr_info.repo,
                    pr_info.number,
                    platform=pr_info.platform,
                )
                if last_sha and last_sha != pr_info.head_sha:
                    incremental = await self.provider.get_compare_diff(
                        pr_info,
                        last_sha,
                        pr_info.head_sha,
                    )
                    if incremental.strip():
                        # A merge commit's compare diff includes everything the
                        # base branch brought in — not this PR's code. Review
                        # only the files the PR itself changes.
                        pr_paths = {f.path for f in parse_diff(full_diff_text).files}
                        pr_file_count = len(pr_paths)
                        restricted = _restrict_diff_to_paths(incremental, pr_paths)
                        if len(restricted) != len(incremental):
                            logger.info(
                                "Round %d: restricted incremental to PR files (%d -> %d chars)",
                                review_round,
                                len(incremental),
                                len(restricted),
                            )
                        incremental = restricted
                    if incremental.strip():
                        logger.info(
                            "Round %d incremental diff %s..%s on PR %s (was %d chars, now %d)",
                            review_round,
                            last_sha[:8],
                            pr_info.head_sha[:8],
                            pr_info.url,
                            len(diff_text),
                            len(incremental),
                        )
                        diff_text = incremental
                        incremental_since = last_sha
                    else:
                        logger.info(
                            "Round %d: no new commits since %s on PR %s, skipping review",
                            review_round,
                            last_sha[:8],
                            pr_info.url,
                        )
                        diff_text = ""
            except Exception as exc:
                logger.warning(
                    "Incremental diff fetch failed, falling back to full diff: %s",
                    exc,
                )

        team_conventions = ""
        try:
            from mira.dashboard.api import _app_db

            repo_record = _app_db.get_repo(pr_info.owner, pr_info.repo)
            if repo_record and repo_record.conventions:
                team_conventions = repo_record.conventions
        except Exception:
            pass

        # Cross-PR overlap detection runs alongside the main review — it only
        # needs the diff + GitHub, not the review output. Skipped when the
        # review itself is skipped (empty incremental diff): findings only
        # surface in the walkthrough, which won't be posted.
        overlap_task = None
        if diff_text.strip():
            overlap_task = _asyncio.create_task(self._detect_overlaps_safe(pr_info, full_diff_text))

        try:
            result = await self._review_diff_internal(
                diff_text,
                pr_title=pr_info.title,
                pr_description=pr_info.description,
                existing_comments=unresolved_threads or None,
                on_walkthrough_ready=_on_walkthrough_ready,
                review_round=review_round,
                resolved_threads=resolved_thread_dicts or None,
                team_conventions=team_conventions,
                walkthrough_diff_text=full_diff_text if incremental_since else None,
            )
            result.incremental_since = incremental_since
            result.pr_file_count = pr_file_count
        except BaseException as exc:
            if overlap_task is not None:
                overlap_task.cancel()

            # Await the in-progress walkthrough notification BEFORE updating the
            # comment. If the walkthrough LLM call resolved but the callback
            # hasn't run yet, this lets it post the in-progress content and
            # store the result so we can re-render it below. If it fails or
            # times out, we suppress and fall back to the bare failure notice.
            notify_task = getattr(self, "_walkthrough_notify_task", None)
            if notify_task is not None:
                with contextlib.suppress(Exception):
                    await notify_task
                self._walkthrough_notify_task = None

            # Update placeholder so the user knows the review failed.
            # If the walkthrough already landed, re-render it without the
            # in-progress banner and append the failure notice — preserves
            # walkthrough content while removing the stuck "in progress" state.
            if placeholder_id is not None:
                try:
                    wt = _walkthrough_result[0]
                    if wt is not None:
                        failure_body = replace(wt, confidence_score=None).to_markdown(
                            bot_name=self.bot_name or "miracodeai",
                            in_progress=False,
                            failure_notice=self._format_failure_notice(exc),
                            incremental_since=incremental_since,
                            pr_file_count=pr_file_count,
                        )
                    else:
                        failure_body = (
                            f"{WALKTHROUGH_MARKER}\n"
                            "## Mira PR Walkthrough\n\n"
                            "---\n\n"
                            "<details>\n"
                            "<summary><b>❌ Review failed</b> — click for details</summary>\n\n"
                            f"{self._format_failure_notice(exc)}\n\n"
                            "</details>\n"
                        )
                    failure_body = strip_score_markers(failure_body)
                    if isinstance(exc, Exception):
                        failure_block = ReviewResult(skipped_reason="Review failed").score_block(
                            pr_info.head_sha
                        )
                        if failure_block:
                            failure_body += "\n\n" + failure_block
                    await self.provider.update_comment(pr_info, placeholder_id, failure_body)
                except Exception as comment_exc:
                    logger.warning(
                        "Failed to update placeholder on review failure: %s", comment_exc
                    )

            raise

        # The final walkthrough must land after the in-progress one, or it gets
        # overwritten on fast PRs and stays stuck on "in progress".
        notify_task = getattr(self, "_walkthrough_notify_task", None)
        if notify_task is not None:
            with contextlib.suppress(Exception):
                await notify_task

        overlaps: list[OverlapFinding] = []
        if overlap_task is not None:
            with contextlib.suppress(Exception):
                overlaps = await overlap_task

        # Inline comments must anchor to lines in the PR's diff vs base, or
        # GitHub 422s them at posting time and the key-issues table ends up
        # naming findings with no inline attached. Drop them here and re-sync.
        if result.comments:
            kept, unanchorable = _drop_unanchorable_comments(
                result.comments, _diff_line_map(full_diff_text)
            )
            if unanchorable:
                logger.info(
                    "Dropped %d comment(s) outside the PR diff: %s",
                    len(unanchorable),
                    ", ".join(f"{c.path}:{c.line}" for c in unanchorable),
                )
                result.comments = kept
                if result.key_issues:
                    result.key_issues = _drop_orphan_key_issues(result.key_issues, kept)

        if result.summary == "No issues found." and not result.comments and open_threads:
            count = len(open_threads)
            result.summary = (
                f"No new findings in this review. {count} earlier review "
                f"{'thread remains' if count == 1 else 'threads remain'} unresolved."
            )

        if result.walkthrough:
            unverified = (
                result.unverified_findings if self.config.review.show_unverified_findings else []
            )
            _clamp_confidence_to_findings(
                result.walkthrough,
                result.comments,
                len(unverified),
                failed_chunks=len(result.failed_chunks),
                total_chunks=result.total_chunks,
                security_failed=bool(result.security_failures),
                mention=self._mention(),
                open_threads=open_threads,
            )
            if self.dry_run:
                logger.info("Dry run: skipping walkthrough comment posting")
            else:
                try:
                    stats = build_review_stats(result.comments)

                    cross_repo_blast: list[dict] | None = None
                    if self.config.review.blast_radius:
                        try:
                            from mira.index.relationships import RelationshipStore

                            rs = RelationshipStore()
                            full_name = f"{pr_info.owner}/{pr_info.repo}"
                            edges = rs.resolve_edges()
                            dependents = [
                                {
                                    "repo": e.source_repo,
                                    "files": [{"kind": r.kind, "target": r.target} for r in e.refs],
                                }
                                for e in edges
                                if e.target_repo == full_name
                            ]
                            rs.close()

                            # Privacy: a public repo's review is world-readable,
                            # so it must not name dependents that aren't known
                            # public. Filter unless the reviewed repo is *known*
                            # private; keep only dependents known public. Unknown
                            # visibility (NULL) is treated as private — safe until
                            # a sync records the real value.
                            from mira.dashboard.api import _app_db

                            def _dep_private(name: str) -> bool | None:
                                parts = name.split("/", 1)
                                rec = _app_db.get_repo(*parts) if len(parts) == 2 else None
                                return rec.private if rec else None

                            reviewed = _app_db.get_repo(pr_info.owner, pr_info.repo)
                            kept = filter_blast_radius_for_visibility(
                                dependents,
                                reviewed.private if reviewed else None,
                                _dep_private,
                            )
                            if len(kept) != len(dependents):
                                logger.info(
                                    "Blast radius: hid %d dependent(s) not known-public from %s",
                                    len(dependents) - len(kept),
                                    full_name,
                                )
                            dependents = kept

                            if dependents:
                                cross_repo_blast = dependents
                        except Exception:
                            pass

                    import os as _os

                    all_chunks_failed = bool(
                        result.failed_chunks
                        and result.total_chunks
                        and len(result.failed_chunks) >= result.total_chunks
                    )
                    score_block = result.score_block(pr_info.head_sha)
                    walkthrough = result.walkthrough
                    displayed_threads = [] if is_review_rest else open_threads
                    if score_block and result.formal_review_score is None:
                        walkthrough = replace(walkthrough, confidence_score=None)
                    markdown = walkthrough.to_markdown(
                        bot_name=self.bot_name,
                        review_stats=stats,
                        existing_issues=len(displayed_threads),
                        blast_radius=cross_repo_blast,
                        reviewed_files=result.reviewed_files,
                        total_comments=len(result.comments),
                        key_issues=_with_open_thread_issues(result.key_issues, displayed_threads)
                        or None,
                        skipped_paths=result.skipped_paths or None,
                        total_paths=result.total_paths or None,
                        index_was_empty=getattr(self, "_index_was_empty", False),
                        dashboard_url=_os.environ.get("MIRA_DASHBOARD_URL", ""),
                        overlaps=overlaps or None,
                        unverified_findings=unverified or None,
                        failed_paths=result.failed_paths or None,
                        failed_chunks=result.failed_chunks or None,
                        total_chunks=result.total_chunks,
                        security_failures=result.security_failures or None,
                        failure_notice=(
                            self._format_chunk_failure_notice(result.failed_chunks)
                            if all_chunks_failed
                            else None
                        ),
                        incremental_since=result.incremental_since,
                        pr_file_count=result.pr_file_count,
                    )
                    # Reviews without new inline findings still publish their code impact.
                    if (
                        pr_info.platform == "github"
                        and not result.comments
                        and not result.failed_chunks
                        and not result.security_failures
                    ):
                        from mira import graphify_impact

                        try:
                            if graphify_impact.has_repo(pr_info.repo):
                                changed_paths = [f.path for f in parse_diff(full_diff_text).files]
                                markdown += graphify_impact.impact_section(
                                    pr_info.owner, pr_info.repo, changed_paths
                                )
                        except Exception:  # noqa: BLE001
                            logger.debug("Graphify walkthrough annotation skipped", exc_info=True)
                    markdown = strip_score_markers(markdown)
                    if score_block:
                        markdown += "\n\n" + score_block
                    comment_id = placeholder_id
                    if comment_id is None:
                        comment_id = await self.provider.find_bot_comment(
                            pr_info, WALKTHROUGH_MARKER
                        )
                    if comment_id is not None:
                        await self.provider.update_comment(pr_info, comment_id, markdown)
                    else:
                        await self.provider.post_comment(pr_info, markdown)
                except Exception as exc:
                    logger.warning("Failed to post walkthrough comment: %s", exc)
                    # The review itself finished; don't leave the placeholder
                    # on "Reviewing this PR…" when the walkthrough can't land.
                    if placeholder_id is not None:
                        await self._finalize_placeholder(
                            pr_info,
                            placeholder_id,
                            "Review finished, but the walkthrough could not be posted. "
                            "Any findings are posted as review comments.",
                        )
        elif placeholder_id is not None:
            # No walkthrough (all files excluded, empty diff, or generation
            # failed) — finalize the placeholder so it doesn't sit on
            # "Reviewing this PR…" forever.
            all_chunks_failed = bool(
                result.failed_chunks
                and result.total_chunks
                and len(result.failed_chunks) >= result.total_chunks
            )
            if all_chunks_failed:
                markdown = (
                    f"{WALKTHROUGH_MARKER}\n## Mira PR Walkthrough\n\n---\n\n"
                    "<details>\n"
                    "<summary><b>❌ Review failed</b> — click for details</summary>\n\n"
                    f"{self._format_chunk_failure_notice(result.failed_chunks)}\n\n"
                    "</details>\n"
                )
                try:
                    await self.provider.update_comment(pr_info, placeholder_id, markdown)
                except Exception as exc:
                    logger.warning("Failed to finalize walkthrough placeholder: %s", exc)
            else:
                reason = result.skipped_reason or "Walkthrough was not generated."
                await self._finalize_placeholder(pr_info, placeholder_id, reason)

        if (
            self.config.review.pr_summary != "disable"
            and not self.dry_run
            and result.pr_summary_block
        ):
            try:
                block = (
                    f"{PR_SUMMARY_START}\n## Summary by Mira\n\n"
                    f"{result.pr_summary_block}\n{PR_SUMMARY_END}"
                )
                current_body = await self.provider.get_pr_description(pr_info)
                new_body = compose_pr_description(
                    current_body, block, self.config.review.pr_summary
                )
                await self.provider.update_pr_description(pr_info, new_body)
            except Exception as exc:
                logger.warning("Failed to update PR description summary: %s", exc)

        logger.info(
            "Thread resolution for PR %s: checked %d, resolved %d",
            pr_info.url,
            threads_checked,
            llm_resolved,
        )

        posted_comment_ids: list[int] = []
        score_publication_error: Exception | None = None
        has_score = pr_info.platform == "github" and bool(result.score_block(pr_info.head_sha))
        if result.comments or has_score:
            if self.dry_run:
                logger.info(
                    "Dry run: would post %d comment(s) on PR %s",
                    len(result.comments),
                    pr_info.url,
                )
            else:
                try:
                    posted_comment_ids = (
                        await self.provider.post_review(pr_info, result, bot_name=self.bot_name)
                        or []
                    )
                except Exception as exc:
                    if result.comments:
                        raise _ReviewPublicationError(result, exc) from exc
                    score_publication_error = exc
        if result.failed_chunks and not result.comments:
            logger.warning(
                "Review incomplete for PR %s: %d of %d chunk(s) failed; "
                "no code suggestions were produced",
                pr_info.url,
                len(result.failed_chunks),
                result.total_chunks,
            )
        elif not result.comments:
            logger.info("No code suggestions for PR %s", pr_info.url)

        result.thread_decisions = thread_decisions

        try:
            import json as _json

            from mira.models import Severity

            store = IndexStore.open(pr_info.owner, pr_info.repo, platform=pr_info.platform)
            blocker_count = sum(1 for c in result.comments if c.severity == Severity.BLOCKER)
            warning_count = sum(1 for c in result.comments if c.severity == Severity.WARNING)
            suggestion_count = sum(
                1 for c in result.comments if c.severity in (Severity.SUGGESTION, Severity.NITPICK)
            )
            categories = ",".join(sorted({c.category for c in result.comments if c.category}))
            duration = int((_time.monotonic() - _review_start) * 1000)
            reviewed_paths_json = _json.dumps(result.reviewed_paths or [])
            review_event = store.record_review(
                pr_number=pr_info.number,
                pr_title=pr_info.title,
                pr_url=pr_info.url,
                comments_posted=len(result.comments),
                blockers=blocker_count,
                warnings=warning_count,
                suggestions=suggestion_count,
                files_reviewed=result.reviewed_files,
                lines_changed=_lines_changed,
                tokens_used=result.token_usage.get("total_tokens", 0),
                duration_ms=duration,
                categories=categories,
                author=pr_info.author,
                author_avatar_url=pr_info.author_avatar_url,
                reviewed_paths=reviewed_paths_json,
            )
            # Persist each comment Mira posted so the dashboard can show the
            # actual review conversation, not just aggregate counts.
            store.add_review_comments(
                review_event.id,
                pr_info.number,
                pr_info.url,
                [
                    {
                        "path": c.path,
                        "line": c.line,
                        "severity": c.severity.value
                        if hasattr(c.severity, "value")
                        else str(c.severity),
                        "category": c.category,
                        "title": c.title,
                        "body": c.body,
                        "github_comment_id": posted_comment_ids[i]
                        if i < len(posted_comment_ids)
                        else 0,
                    }
                    for i, c in enumerate(result.comments)
                ],
            )
            try:
                from mira.analysis.feedback import synthesize_rules

                synthesize_rules(store)
            except Exception as synth_err:
                logger.debug("Feedback synthesis failed: %s", synth_err)
            store.close()

            # Merge with any prior progress for this PR so @miracodeai review-rest
            # can target only the still-unreviewed paths.
            try:
                from mira.dashboard.api import _app_db
                from mira.dashboard.db import PRReviewProgress

                prior = _app_db.get_pr_review_progress(
                    pr_info.owner,
                    pr_info.repo,
                    pr_info.number,
                    platform=pr_info.platform,
                )
                prior_reviewed = set(prior.reviewed_paths) if prior else set()
                prior_skipped = set(prior.skipped_paths) if prior else set()
                failed_paths = set(result.failed_paths)
                new_reviewed = (prior_reviewed | set(result.reviewed_paths)) - failed_paths
                # Failed paths are retryable exactly like size-skipped paths.
                new_skipped = (
                    prior_skipped | set(result.skipped_paths) | failed_paths
                ) - new_reviewed
                _app_db.upsert_pr_review_progress(
                    PRReviewProgress(
                        owner=pr_info.owner,
                        repo=pr_info.repo,
                        pr_number=pr_info.number,
                        total_paths=result.total_paths or list(new_reviewed | new_skipped),
                        reviewed_paths=sorted(new_reviewed),
                        skipped_paths=sorted(new_skipped),
                        chunk_index=(prior.chunk_index + 1) if prior else 1,
                    ),
                    platform=pr_info.platform,
                )
            except Exception as progress_err:
                logger.debug("Failed to persist review progress: %s", progress_err)
        except Exception as exc:
            logger.debug("Failed to record review event: %s", exc)

        # Anchor the SHA even on zero-finding rounds; without it round 2 has
        # nothing to compare against and falls back to a full review.
        if pr_info.head_sha:
            try:
                from mira.dashboard.api import _app_db

                _app_db.set_last_reviewed_sha(
                    pr_info.owner,
                    pr_info.repo,
                    pr_info.number,
                    pr_info.head_sha,
                    platform=pr_info.platform,
                )
            except Exception as exc:
                logger.debug("Failed to record last reviewed SHA: %s", exc)

        if score_publication_error is not None:
            # Keep the completed review available if only its formal score failed to publish.
            raise _ReviewPublicationError(
                result, score_publication_error
            ) from score_publication_error

        return result

    async def generate_walkthrough(
        self,
        files: list[FileDiff],
        *,
        pr_title: str = "",
        pr_description: str = "",
    ) -> WalkthroughResult | None:
        """Generate walkthrough metadata without running code review passes."""
        if not self.config.review.walkthrough:
            return None
        try:
            wt_messages = build_walkthrough_prompt(
                files=files,
                config=self.config,
                pr_title=pr_title,
                pr_description=pr_description,
            )
            # Models occasionally submit the tool call without the summary
            # (Sonnet 5 did so on about one call in six on real PRs), so a
            # bad submission gets corrective retries that name what was
            # wrong. The bounded excerpt is what makes a "not generated"
            # walkthrough diagnosable from the server log alone.
            attempt = 0
            while True:
                wt_raw = await self.llm.walkthrough(wt_messages)
                try:
                    wt_parsed = parse_walkthrough_response(wt_raw)
                    break
                except ResponseParseError as exc:
                    attempt += 1
                    logger.warning(
                        "Invalid walkthrough response (attempt %d of %d): %s (response=%s)",
                        attempt,
                        _WALKTHROUGH_ATTEMPTS,
                        exc,
                        _response_excerpt(wt_raw),
                    )
                    if attempt >= _WALKTHROUGH_ATTEMPTS:
                        raise
                    wt_messages = [
                        *wt_messages,
                        {
                            "role": "user",
                            "content": (
                                f"The previous walkthrough response was invalid: {exc}. "
                                "Call `submit_walkthrough` again with every field filled: "
                                "a non-empty `summary` (2-4 sentences), `change_groups`, "
                                "`confidence_score` and `effort`, using the declared JSON "
                                "schema. Do not include tool-call XML in any field."
                            ),
                        },
                    ]
            if not self.config.review.walkthrough_sequence_diagram:
                wt_parsed.sequence_diagram = None
            return convert_to_walkthrough_result(wt_parsed)
        except Exception as exc:
            logger.warning("Walkthrough generation failed, skipping: %s", exc)
            return None

    async def review_diff(
        self, diff_text: str, *, local_snapshot: GitSnapshot | None = None
    ) -> ReviewResult:
        """Review a diff without a Git hosting provider."""
        return await self._review_diff_internal(diff_text, local_snapshot=local_snapshot)

    async def _review_diff_internal(
        self,
        diff_text: str,
        pr_title: str = "",
        pr_description: str = "",
        existing_comments: list[UnresolvedThread] | None = None,
        on_walkthrough_ready: Callable[[WalkthroughResult | None], Awaitable[None]] | None = None,
        review_round: int = 1,
        resolved_threads: list[dict] | None = None,
        team_conventions: str = "",
        walkthrough_diff_text: str | None = None,
        local_snapshot: GitSnapshot | None = None,
    ) -> ReviewResult:
        """Core review pipeline.

        Runs walkthrough and review in parallel where possible.

        ``diff_text`` is what gets reviewed. ``walkthrough_diff_text``, when
        given, is what the walkthrough describes instead: a round-2+ review
        passes the incremental diff as the first and the whole PR diff as the
        second, so inline findings stay on the latest push while the
        walkthrough comment, which is rewritten in place, keeps describing the
        PR as it stands.

        If ``on_walkthrough_ready`` is provided, it is invoked as a fire-and-
        forget task the moment the walkthrough LLM call resolves — allowing
        callers to post the walkthrough to GitHub well before chunked review
        completes. Exceptions in the callback are logged and swallowed.
        """
        import asyncio as _asyncio

        # Parse the full diff (not just the priority-selected subset) so the
        # walkthrough can surface skipped files to the user.
        patch = parse_diff(diff_text)
        if not patch.files:
            return ReviewResult(
                summary="No files to review.",
                skipped_reason="No files to review",
            )

        filtered = filter_files(patch.files, self.config.filter)
        if not filtered:
            return ReviewResult(
                summary="All files were filtered out.",
                skipped_reason="All files matched exclusion rules",
            )

        only_paths = getattr(self, "_review_only_paths", None)
        selected, skipped = _select_files_by_priority(
            filtered,
            max_total_size=self.config.review.max_diff_size,
            max_per_file_size=self.config.review.max_file_size,
            only_paths=only_paths,
        )
        if not selected:
            return ReviewResult(
                summary="No files were selected for review.",
                skipped_reason="All files exceeded size limits or were deprioritized.",
            )
        if not any(f.hunks for f in selected):
            return ReviewResult(
                summary="No line changes to review.",
                skipped_reason=(
                    "No line changes to review: the diff has no hunks (renames, "
                    "empty files, mode changes, or patches the host did not return)."
                ),
            )

        all_paths = [f.path for f in filtered]
        selected_paths = [f.path for f in selected]
        skipped_paths_only = [p for p, _reason in skipped]

        if skipped:
            logger.info(
                "Reviewing %d of %d files (skipped %d due to size/priority caps)",
                len(selected),
                len(filtered),
                len(skipped),
            )

        # Dependency-overlap candidates are picked *before* the size/priority
        # cull below. The pass is cheap and narrowly scoped, so a manifest that
        # loses the diff-budget race — or a big dependency bump that trips
        # max_file_size — shouldn't silently disable it. `only_paths` still
        # applies: review-rest targets a specific subset and shouldn't re-warn
        # about manifests the first pass already covered.
        manifest_candidates = (
            _manifest_files([f for f in filtered if only_paths is None or f.path in only_paths])
            if self.config.review.dependency_overlap
            else []
        )

        filtered = selected

        if local_snapshot is not None:
            team_conventions = await local_snapshot.conventions()

        # The walkthrough prompt carries only paths, change types and hunk
        # headers, so describing the whole PR stays cheap on a large one. The
        # same size caps as the reviewed diff apply so a first and a later
        # round describe the same set of files.
        walkthrough_files = filtered
        if walkthrough_diff_text is not None:
            try:
                wt_filtered = filter_files(
                    parse_diff(walkthrough_diff_text).files, self.config.filter
                )
                wt_selected, _wt_skipped = _select_files_by_priority(
                    wt_filtered,
                    max_total_size=self.config.review.max_diff_size,
                    max_per_file_size=self.config.review.max_file_size,
                )
                if wt_selected:
                    walkthrough_files = wt_selected
            except Exception as exc:
                logger.warning(
                    "Could not parse the whole PR diff for the walkthrough; "
                    "describing the reviewed diff instead: %s",
                    exc,
                )

        async def _build_context() -> str:
            if local_snapshot is not None or not self.config.review.code_context:
                return ""
            try:
                pr_info = getattr(self, "_pr_info", None)
                if pr_info is not None:
                    store = IndexStore.open(pr_info.owner, pr_info.repo, platform=pr_info.platform)
                    source_fetcher = None
                    if self.provider and pr_info:
                        from mira.index.context import ProviderSourceFetcher

                        source_fetcher = ProviderSourceFetcher(
                            self.provider, pr_info, _source_ref(pr_info)
                        )
                    changed_paths = [f.path for f in filtered]
                    ctx = await build_code_context(
                        changed_paths=changed_paths,
                        store=store,
                        token_budget=self.config.review.context_token_budget,
                        source_fetcher=source_fetcher,
                    )
                    doc_context = store.get_all_review_context_text()
                    if doc_context:
                        ctx = ctx + "\n\n" + doc_context

                    # `_jit_needed` and `_index_was_empty` aren't the same signal —
                    # see the field comments in __init__ before changing this.
                    index_has_data_for_changed = bool(store.get_summaries(changed_paths))
                    self._jit_needed = not index_has_data_for_changed
                    self._index_was_empty = not bool(store.all_paths())

                    # Hoisted: agentic fetcher/tree setup runs whenever a source fetcher exists
                    # (indexed or not), so the reviewer tools are available on indexed repos too.
                    tree_paths: set[str] | None = None
                    if source_fetcher is not None and (
                        self.config.review.agentic_tools or not index_has_data_for_changed
                    ):
                        self._agentic_source_fetcher = source_fetcher
                        if hasattr(self.provider, "get_repo_tree"):
                            try:
                                tree_paths = set(
                                    await self.provider.get_repo_tree(pr_info, _source_ref(pr_info))
                                )
                            except Exception as exc:
                                logger.debug("Repo tree fetch failed: %s", exc)
                        self._agentic_repo_tree = sorted(tree_paths) if tree_paths else []

                    if not index_has_data_for_changed and source_fetcher is not None:
                        try:
                            from mira.index.jit_context import (
                                build_jit_cross_file_context,
                            )

                            jit = await build_jit_cross_file_context(
                                changed_files=filtered,
                                source_fetcher=source_fetcher,
                                repo_tree=tree_paths,
                                char_budget=(self.config.review.context_token_budget * 4),
                                enable_java_go=self.config.review.jit_java_go,
                            )
                            if jit:
                                ctx = ctx + "\n\n" + jit
                        except Exception as exc:
                            logger.debug("JIT context build failed: %s", exc)

                    try:
                        from mira.index.relationships import RelationshipStore

                        rs = RelationshipStore()
                        full_name = f"{pr_info.owner}/{pr_info.repo}"
                        edges = rs.resolve_edges()
                        cross_parts: list[str] = []
                        for e in edges:
                            if e.target_repo == full_name and e.refs:
                                ref_details = []
                                for r in e.refs[:5]:
                                    ref_details.append(f"`{r.file_path}` ({r.kind})")
                                cross_parts.append(
                                    f"- **{e.source_repo}** — {len(e.refs)} reference(s): "
                                    + ", ".join(ref_details)
                                )
                        if cross_parts:
                            ctx += "\n\n### Cross-Repo Impact\n"
                            ctx += "Other repositories depend on code in this repo. "
                            ctx += "Breaking changes here may affect:\n"
                            ctx += "\n".join(cross_parts)
                            ctx += "\n"
                        rs.close()
                    except Exception as exc:
                        logger.debug("Cross-repo context lookup failed: %s", exc)

                    store.close()
                    return ctx
            except Exception as exc:
                logger.warning("Code context lookup failed, continuing without: %s", exc)
            return ""

        # Fire walkthrough early so review_pr can post it before chunk review finishes.
        walkthrough_task = _asyncio.create_task(
            self.generate_walkthrough(
                walkthrough_files, pr_title=pr_title, pr_description=pr_description
            )
        )

        # `_walkthrough_notify_task` exposed on self so review_pr can await it
        # before its own final write — otherwise the in-progress update can land
        # after the final one on fast PRs (see review_pr).
        self._walkthrough_notify_task = None
        if on_walkthrough_ready is not None:

            async def _notify_caller() -> None:
                try:
                    wt = await walkthrough_task
                    await on_walkthrough_ready(wt)
                except Exception as exc:
                    logger.warning("on_walkthrough_ready callback failed: %s", exc)

            self._walkthrough_notify_task = _asyncio.create_task(_notify_caller())

        async def _fetch_file_history() -> dict:
            pr_info = getattr(self, "_pr_info", None)
            if pr_info is None or self.provider is None:
                return {}
            if not getattr(self.provider, "get_file_history", None):
                return {}
            try:
                paths = [f.path for f in filtered]
                history = await self.provider.get_file_history(pr_info, paths, max_per_file=5)
                return history
            except Exception as exc:
                logger.debug("File history fetch failed: %s", exc)
                return {}

        code_context_block, file_history = await _asyncio.gather(
            _build_context(),
            _fetch_file_history(),
        )
        source_fetcher = self._agentic_source_fetcher
        repo_tree = self._agentic_repo_tree
        if local_snapshot is not None:
            source_fetcher = local_snapshot if self.config.review.code_context else None
            repo_tree = local_snapshot.paths()

        expanded = expand_context(filtered, self.config.review.context_lines)

        chunks = chunk_files(
            expanded,
            max_tokens=self.config.llm.max_context_tokens,
            provider=self.llm,
        )

        learned_rules: list[str] = []
        custom_rules: list[dict[str, str]] = []
        try:
            pr_info = getattr(self, "_pr_info", None)
            if pr_info is not None:
                _rules_store = IndexStore.open(
                    pr_info.owner, pr_info.repo, platform=pr_info.platform
                )

                learned_rules = _rules_store.get_learned_rules_text()

                for ctx in _rules_store.list_review_context():
                    custom_rules.append({"title": ctx.title, "content": ctx.content})

                _rules_store.close()

                try:
                    from mira.dashboard.api import _app_db

                    if _app_db is not None:
                        for rule_text in _app_db.get_global_rules_text():
                            parts = rule_text.split(": ", 1)
                            title = parts[0] if len(parts) > 1 else "Global Rule"
                            content = parts[1] if len(parts) > 1 else rule_text
                            custom_rules.insert(0, {"title": title, "content": content})
                except Exception:
                    pass
        except Exception:
            pass

        valid_paths = {f.path for f in filtered}
        base_existing = list(existing_comments) if existing_comments else []
        semaphore = _asyncio.Semaphore(self.config.review.max_concurrent_chunks)
        audit: list[dict] = []
        held_back: list[ReviewComment] = []

        def _chunk_failure(
            idx: int,
            chunk: ReviewChunk,
            reason: str,
            *,
            hops: int | None = None,
            excerpt: str = "",
        ) -> ChunkFailure:
            failure = ChunkFailure(
                chunk_index=idx,
                paths=[f.path for f in chunk.files],
                reason=reason,
                hops=hops,
                excerpt=_response_excerpt(excerpt),
            )
            audit.append(
                {
                    "stage": "chunk_failed",
                    "chunk": idx,
                    "paths": failure.paths,
                    "reason": failure.reason,
                    "hops": failure.hops,
                    "excerpt": failure.excerpt,
                }
            )
            return failure

        async def _review_chunk(
            idx: int,
            chunk: ReviewChunk,
        ) -> _ChunkOutcome:
            raw_response = ""
            hops: int | None = None
            async with semaphore:
                logger.info(
                    "Reviewing chunk %d/%d (%d files)",
                    idx + 1,
                    len(chunks),
                    len(chunk.files),
                )
                try:
                    chunk_history = {
                        f.path: file_history[f.path] for f in chunk.files if f.path in file_history
                    }
                    messages = build_review_prompt(
                        files=chunk.files,
                        config=self.config,
                        pr_title=pr_title,
                        pr_description=pr_description,
                        existing_comments=base_existing or None,
                        code_context=code_context_block,
                        learned_rules=learned_rules or None,
                        custom_rules=custom_rules or None,
                        file_history=chunk_history or None,
                        review_round=review_round,
                        resolved_threads=resolved_threads,
                        team_conventions=team_conventions,
                    )

                    # LLM errors seen on this chunk, so a failure caused by a
                    # rate limit or used-up quota says so instead of blaming
                    # the response format.
                    llm_errors: list[BaseException | str] = []

                    def _parse(
                        raw: str, salvage: bool = False, all_or_nothing: bool = False
                    ) -> tuple[list[ReviewComment], list[KeyIssue], str]:
                        parsed = parse_llm_response(
                            raw,
                            salvage=salvage,
                            infer_path=lambda item: _infer_comment_path(item, chunk.files),
                            all_or_nothing=all_or_nothing,
                        )
                        return (
                            convert_to_review_comments(
                                parsed,
                                valid_paths,
                                diff_files=chunk.files,
                            ),
                            [
                                KeyIssue(issue=ki.issue, path=ki.path, line=ki.line)
                                for ki in parsed.key_issues
                            ],
                            parsed.summary or "",
                        )

                    if self.config.review.agentic_tools and source_fetcher is not None:
                        from mira.llm.agentic_tools import AgenticToolExecutor

                        executor = AgenticToolExecutor(
                            source_fetcher=source_fetcher,
                            repo_tree=list(repo_tree),
                            changed_paths=[f.path for f in filtered],
                        )
                        loop_result = await agentic_review_loop(
                            self.llm,
                            messages,
                            executor,
                            max_hops=self.config.review.agentic_max_hops,
                            second_look=self.config.review.second_look,
                        )
                        if isinstance(loop_result, str):
                            raw_response = loop_result
                        else:
                            raw_response = loop_result.raw_arguments
                            hops = loop_result.hops or None
                            audit.append(
                                {
                                    "stage": "agentic",
                                    "chunk": idx,
                                    "calls": executor.call_log,
                                    "hops": loop_result.hops,
                                    "hit_hop_cap": loop_result.hit_hop_cap,
                                    "failed": bool(loop_result.error),
                                }
                            )
                            if not raw_response and loop_result.error:
                                llm_errors.append(loop_result.error)
                                logger.warning(
                                    "Chunk %d/%d agentic review failed: %s",
                                    idx + 1,
                                    len(chunks),
                                    loop_result.error,
                                )
                    else:
                        raw_response = await self.llm.review(messages)

                    async def _single_review_fallback(why: str) -> str:
                        # The agentic pass can only run on the z.ai tier; when it
                        # returns nothing usable (quota out, or a weak model
                        # dropping required fields) retry the chunk once as a
                        # plain forced review, which the primary tier serves.
                        logger.warning(
                            "Chunk %d/%d %s; retrying once as a single review call",
                            idx + 1,
                            len(chunks),
                            why,
                        )
                        try:
                            return await self.llm.review(messages) or ""
                        except Exception as fb_exc:  # noqa: BLE001
                            llm_errors.append(fb_exc)
                            logger.warning(
                                "Chunk %d/%d fallback review failed: %s",
                                idx + 1,
                                len(chunks),
                                fb_exc,
                            )
                            return ""

                    fallback_tried = False
                    if not raw_response:
                        raw_response = await _single_review_fallback(
                            "produced no structured review"
                        )
                        fallback_tried = True

                    if not raw_response:
                        logger.warning(
                            "Chunk %d/%d produced no structured review",
                            idx + 1,
                            len(chunks),
                        )
                        return _ChunkOutcome(
                            failure=_chunk_failure(
                                idx,
                                chunk,
                                _llm_limit_reason(llm_errors) or "structured output failed",
                                hops=hops,
                            )
                        )

                    try:
                        comments, key_issues, summary_text = _parse(raw_response)
                    except ResponseParseError as exc:
                        excerpt = _response_excerpt(raw_response)
                        logger.warning(
                            "Chunk %d/%d failed to parse: %s (response=%s)",
                            idx + 1,
                            len(chunks),
                            exc,
                            excerpt,
                        )
                        parsed_ok = False
                        # Repair locally first (e.g. a comment that only lacks
                        # `path` on a one-file chunk): another LLM call costs
                        # quota and, on a rate-limited endpoint, often fails.
                        try:
                            comments, key_issues, summary_text = _parse(
                                raw_response, salvage=True, all_or_nothing=True
                            )
                            parsed_ok = True
                        except ResponseParseError:
                            pass
                        if not parsed_ok and not fallback_tried:
                            fallback_tried = True
                            fb_raw = await _single_review_fallback("failed to parse")
                            if fb_raw:
                                try:
                                    comments, key_issues, summary_text = _parse(fb_raw)
                                    raw_response = fb_raw
                                    parsed_ok = True
                                except ResponseParseError as fb_exc:
                                    logger.warning(
                                        "Chunk %d/%d fallback also failed to parse: %s",
                                        idx + 1,
                                        len(chunks),
                                        fb_exc,
                                    )
                        if not parsed_ok:
                            try:
                                comments, key_issues, summary_text = _parse(
                                    raw_response, salvage=True
                                )
                                parsed_ok = True
                            except ResponseParseError:
                                pass
                        if not parsed_ok:
                            return _ChunkOutcome(
                                failure=_chunk_failure(
                                    idx,
                                    chunk,
                                    _llm_limit_reason(llm_errors) or "response parse error",
                                    hops=hops,
                                    excerpt=raw_response,
                                )
                            )

                    # Ensemble: fire the extra runs in parallel and keep
                    # majority-vote findings. The agentic loop (if any) only
                    # runs once; extras sample the plain review path.
                    n_runs = self.config.review.ensemble_runs
                    if n_runs > 1 and not getattr(self.llm, "supports_temperature", True):
                        logger.warning(
                            "Provider does not support temperature controls; "
                            "disabling ensemble runs"
                        )
                        n_runs = 1
                    if n_runs > 1:
                        extra_raws = await _asyncio.gather(
                            *[
                                self.llm.review(
                                    messages,
                                    temperature=self.config.review.ensemble_temperature,
                                )
                                for _ in range(n_runs - 1)
                            ],
                            return_exceptions=True,
                        )
                        runs = [comments]
                        for raw in extra_raws:
                            if isinstance(raw, BaseException):
                                logger.warning("Ensemble run failed: %s", raw)
                                continue
                            try:
                                extra_comments, _, _ = _parse(raw)
                                runs.append(extra_comments)
                            except ResponseParseError as exc:
                                logger.warning("Ensemble run failed to parse: %s", exc)
                        if len(runs) > 1:
                            before = sum(len(r) for r in runs)
                            comments = merge_ensemble_runs(runs)
                            audit.append(
                                {
                                    "stage": "ensemble_vote",
                                    "chunk": idx,
                                    "runs": len(runs),
                                    "drafted": before,
                                    "kept": len(comments),
                                }
                            )
                            logger.info(
                                "Ensemble chunk %d: %d comments across %d runs -> %d consensus",
                                idx + 1,
                                before,
                                len(runs),
                                len(comments),
                            )

                    return _ChunkOutcome(
                        comments=comments,
                        key_issues=key_issues,
                        summary=summary_text,
                    )
                except StructuredOutputError as exc:
                    logger.warning(
                        "Chunk %d/%d structured-output failure: %s",
                        idx + 1,
                        len(chunks),
                        exc,
                    )
                    return _ChunkOutcome(
                        failure=_chunk_failure(
                            idx,
                            chunk,
                            "structured output failed",
                            hops=hops,
                            excerpt=str(exc),
                        )
                    )
                except Exception as exc:
                    logger.warning(
                        "Chunk %d/%d failed: %s",
                        idx + 1,
                        len(chunks),
                        exc,
                    )
                    return _ChunkOutcome(
                        failure=_chunk_failure(
                            idx,
                            chunk,
                            _llm_limit_reason([exc]) or f"review failed ({type(exc).__name__})",
                            hops=hops,
                            excerpt=raw_response or str(exc),
                        )
                    )

        review_task = _asyncio.gather(*[_review_chunk(i, c) for i, c in enumerate(chunks)])
        # Per-chunk executors (fresh per call) so each chunk gets its own
        # 50KB tool-output budget; one shared executor would let an early
        # chunk exhaust the budget and wedge later chunks.
        _security_executor_factory = None
        if (
            self.config.review.security_agentic
            and self.config.review.agentic_tools
            and source_fetcher is not None
        ):
            from mira.llm.agentic_tools import AgenticToolExecutor

            def _security_executor_factory() -> AgenticToolExecutor:
                return AgenticToolExecutor(
                    source_fetcher=source_fetcher,
                    repo_tree=list(repo_tree),
                    changed_paths=[f.path for f in filtered],
                )

        security_task = _asyncio.create_task(
            security_review_pass(
                self.llm,
                filtered,
                _security_relevant_files(filtered),
                pr_title,
                security_llm=self.security_llm,
                agentic_executor_factory=_security_executor_factory,
                max_hops=self.config.review.agentic_max_hops,
            )
            if self.config.review.security_pass
            else _asyncio.sleep(0, result=[])
        )

        # Dependency-overlap pass: only when the PR touches a manifest file, so
        # most PRs pay nothing. When it does, fetch the repo's existing package
        # names from the index so the pass can spot a duplicate of one already
        # present (empty list on an unindexed repo — pass falls back to the diff).
        manifest_files = manifest_candidates
        existing_packages: list[str] = []
        pr_source_fetcher = None
        if manifest_files:
            pr_info = getattr(self, "_pr_info", None)
            if pr_info is not None:
                try:
                    _pkg_store = IndexStore.open(
                        pr_info.owner, pr_info.repo, platform=pr_info.platform
                    )
                    try:
                        existing_packages = sorted(
                            {p.name for p in _pkg_store.list_manifest_packages()}
                        )
                    finally:
                        _pkg_store.close()
                except Exception as exc:
                    logger.debug("Manifest package lookup failed: %s", exc)
                if self.provider is not None:
                    from mira.index.context import ProviderSourceFetcher

                    pr_source_fetcher = ProviderSourceFetcher(
                        self.provider, pr_info, _source_ref(pr_info)
                    )
        dependency_task = _asyncio.create_task(
            dependency_review_pass(
                self.llm,
                manifest_files,
                existing_packages,
                pr_title,
                indexing_llm=self.indexing_llm,
            )
            if manifest_files
            else _asyncio.sleep(0, result=[])
        )

        from mira.security.pr_scan import scan_manifest_changes

        osv_task = _asyncio.create_task(
            scan_manifest_changes(manifest_files, pr_source_fetcher)
            if manifest_files and self.config.review.osv_scan and pr_source_fetcher is not None
            else _asyncio.sleep(0, result=[])
        )

        secrets_task = _asyncio.create_task(
            scan_secrets(filtered)
            if filtered and self.config.review.secrets_scan
            else _asyncio.sleep(0, result=[])
        )

        (
            chunk_results,
            security_comments,
            dependency_comments,
            osv_comments,
            secrets_comments,
        ) = await _asyncio.gather(
            review_task, security_task, dependency_task, osv_task, secrets_task
        )

        all_comments: list[ReviewComment] = []
        all_key_issues: list[KeyIssue] = []
        summaries: list[str] = []
        chunk_failures: list[ChunkFailure] = []
        for i, outcome in enumerate(chunk_results):
            if outcome.failure:
                chunk_failures.append(outcome.failure)
                logger.warning(
                    "Chunk %d/%d failed (%s): %s",
                    i + 1,
                    len(chunks),
                    outcome.failure.reason,
                    ", ".join(outcome.failure.paths[:8]),
                )
            audit.append(
                {
                    "stage": "drafted",
                    "chunk": i,
                    "count": len(outcome.comments),
                    "failed": outcome.failure is not None,
                }
            )
            all_comments.extend(outcome.comments)
            all_key_issues.extend(outcome.key_issues)
            if outcome.summary:
                summaries.append(outcome.summary)

        security_failures = list(getattr(security_comments, "failures", []) or [])
        dependency_failures = list(getattr(dependency_comments, "failures", []) or [])
        for failure in security_failures:
            audit.append(
                {
                    "stage": "security_failed",
                    "chunk": failure.chunk_index,
                    "paths": failure.paths,
                    "reason": failure.reason,
                    "hops": failure.hops,
                    "excerpt": failure.excerpt,
                }
            )
        for failure in dependency_failures:
            audit.append(
                {
                    "stage": "dependency_failed",
                    "chunk": failure.chunk_index,
                    "paths": failure.paths,
                    "reason": failure.reason,
                    "hops": failure.hops,
                    "excerpt": failure.excerpt,
                }
            )

        audit.append({"stage": "drafted", "chunk": "security", "count": len(security_comments)})
        all_comments.extend(security_comments)
        audit.append({"stage": "drafted", "chunk": "dependency", "count": len(dependency_comments)})
        all_comments.extend(dependency_comments)
        audit.append({"stage": "drafted", "chunk": "osv", "count": len(osv_comments)})
        all_comments.extend(osv_comments)
        audit.append({"stage": "drafted", "chunk": "secrets", "count": len(secrets_comments)})
        all_comments.extend(secrets_comments)

        failed_paths = sorted(
            {path for failure in chunk_failures for path in failure.paths if path}
        )
        failed_path_set = set(failed_paths)
        reviewed_paths = [p for p in selected_paths if p not in failed_path_set]

        all_comments = [classify_severity(c) for c in all_comments]

        final_comments = filter_noise(
            all_comments,
            self.config.filter,
            review_round=review_round,
        )
        _audit_stage(audit, "noise_filter", all_comments, final_comments)

        # Dedupe against still-open threads before self-critique, so we don't
        # spend critique calls on comments we'd discard anyway.
        if existing_comments:
            before_drop = final_comments
            final_comments = drop_already_posted(final_comments, existing_comments)
            _audit_stage(audit, "already_posted", before_drop, final_comments)
            if len(before_drop) != len(final_comments):
                logger.info(
                    "Dropped %d comment(s) duplicating existing open threads",
                    len(before_drop) - len(final_comments),
                )

        # Self-critique catches confident-but-wrong claims that the noise
        # filter can't, since confidence scores are LLM-generated too. Pass
        # the team's documented preferences so the critic doesn't strip
        # findings that enforce them as "style nits".
        if final_comments and self.config.review.self_critique:
            # A dependency finding can land on a manifest that lost the size
            # cull and so isn't in `filtered`. The critic grades on the hunk
            # covering a comment; with no hunk it reads as "unsupported" and
            # drops the finding. Add those manifests back as evidence only.
            _selected = {f.path for f in filtered}
            critique_files = filtered + [f for f in manifest_candidates if f.path not in _selected]
            try:
                final_comments = await self_critique(
                    self.llm,
                    final_comments,
                    learned_rules=learned_rules or None,
                    custom_rules=custom_rules or None,
                    indexing_llm=self.indexing_llm,
                    diff_files=critique_files,
                    audit=audit,
                    held_back=held_back,
                )
            except Exception as exc:
                logger.warning("Self-critique pass failed, keeping original comments: %s", exc)

        all_key_issues = _drop_orphan_key_issues(all_key_issues, final_comments)

        if self.config.review.include_summary:
            original_summary = " ".join(summaries) if summaries else ""
            if chunk_failures:
                # Never regenerate a clean "No issues found" summary when part
                # of the diff was never reviewed.
                summary = _incomplete_summary(
                    chunk_failures,
                    len(chunks),
                    original_summary,
                    self._mention(),
                )
            else:
                # Regenerate from the FINAL filed outputs so summary prose can't
                # claim issues that were dropped by the filter/critique passes.
                try:
                    summary = await regenerate_summary(
                        self.llm,
                        final_comments,
                        all_key_issues,
                        pr_title,
                        pr_description,
                        fallback=original_summary,
                        indexing_llm=self.indexing_llm,
                    )
                except Exception as exc:
                    logger.warning("Summary regeneration failed, using original: %s", exc)
                    summary = original_summary or "No issues found."
            summary = cap_review_summary(summary)
        else:
            summary = ""

        walkthrough = await walkthrough_task

        pr_summary_block = ""
        # Only generate when the result can actually be posted: the dry-run
        # and stdin (no-provider) paths never write the description, so the
        # indexing-tier LLM call would be discarded.
        if (
            self.config.review.pr_summary != "disable"
            and walkthrough is not None
            and not self.dry_run
            and self.provider is not None
        ):
            try:
                pr_summary_block = await generate_pr_summary(
                    self.llm,
                    walkthrough,
                    pr_title,
                    pr_description,
                    indexing_llm=self.indexing_llm,
                )
            except Exception as exc:
                logger.warning("PR summary generation failed: %s", exc)
                pr_summary_block = ""

        return ReviewResult(
            comments=final_comments,
            key_issues=all_key_issues,
            summary=summary,
            pr_summary_block=pr_summary_block,
            reviewed_files=len(reviewed_paths),
            token_usage=self.llm.usage,
            walkthrough=walkthrough,
            reviewed_paths=reviewed_paths,
            skipped_paths=skipped_paths_only,
            total_paths=all_paths,
            failed_chunks=chunk_failures,
            failed_paths=failed_paths,
            total_chunks=len(chunks),
            security_failures=security_failures,
            dependency_failures=dependency_failures,
            audit=audit,
            unverified_findings=held_back,
        )
