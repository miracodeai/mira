"""Private diagnostics stored alongside the public review outcome in review_events."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from mira.review_outcome import ReviewOutcome

if TYPE_CHECKING:
    from mira.config import LLMConfig
    from mira.models import ChunkFailure, ReviewResult


Stage = Literal["review", "security", "dependency"]


class FailureLog(BaseModel):
    stage: Stage
    chunk: int
    paths: list[str]
    reason: str
    hops: int | None
    diagnostics: list[str]


class ReviewDiagnostics(BaseModel):
    review_model: str
    fallback_model: str | None
    api_style: str
    total_chunks: int
    failure_count: int
    failures: list[FailureLog]


def stored_outcome(outcome: ReviewOutcome, result: ReviewResult, config: LLMConfig) -> str:
    """Keep diagnostics out of webhooks, public outcomes and PR messages.

    Never serialize the raw audit, exception messages or response excerpts.
    """
    failures: list[FailureLog] = []
    groups: tuple[tuple[Stage, list[ChunkFailure]], ...] = (
        ("review", result.failed_chunks),
        ("security", result.security_failures),
        ("dependency", result.dependency_failures),
    )
    for stage, chunks in groups:
        for failure in chunks:
            if len(failures) >= 20:
                break
            failures.append(
                FailureLog(
                    stage=stage,
                    chunk=failure.chunk_index + 1,
                    paths=[path[:256] for path in failure.paths[:8]],
                    reason=failure.reason,
                    hops=failure.hops,
                    diagnostics=failure.diagnostics,
                )
            )
    diagnostics = ReviewDiagnostics(
        review_model=config.model,
        fallback_model=config.fallback_model,
        api_style=config.api_style,
        total_chunks=result.total_chunks,
        failure_count=sum(len(chunks) for _, chunks in groups),
        failures=failures,
    )
    data = json.loads(outcome.to_json())
    data["diagnostics"] = diagnostics.model_dump()
    return json.dumps(data)


class ReviewLog(BaseModel):
    review_id: int
    pr_number: int
    created_at: float
    duration_ms: int
    tokens_used: int
    outcome: ReviewOutcome | None
    diagnostics: ReviewDiagnostics | None

    @property
    def has_failure(self) -> bool:
        return bool(
            (self.diagnostics and self.diagnostics.failure_count)
            or (
                self.outcome
                and (
                    self.outcome.coverage in ("incomplete", "failed")
                    or self.outcome.delivery_error
                    or self.outcome.failed
                    or self.outcome.unknown
                )
            )
        )


def read_diagnostics(raw: str) -> ReviewDiagnostics | None:
    """Old events have no diagnostics. Corrupt diagnostics must not hide delivery evidence."""
    try:
        data = json.loads(raw)
        if isinstance(data, dict) and "diagnostics" in data:
            return ReviewDiagnostics.model_validate(data["diagnostics"])
    except (ValueError, RecursionError):
        pass
    return None
