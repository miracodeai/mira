"""Shared review policy for deterministic call checks."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from mira.config import ReviewConfig
    from mira.core.git_snapshot import GitSnapshot
    from mira.models import ReviewComment

logger = logging.getLogger(__name__)
PYTHON_CALL_PASS = "python-call"
TYPESCRIPT_CALL_PASS = "ts-call"
GO_CALL_PASS = "go-call"
CALL_VERIFICATION_PASSES = frozenset({PYTHON_CALL_PASS, TYPESCRIPT_CALL_PASS, GO_CALL_PASS})
_Finding = TypeVar("_Finding")


async def run_call_check(
    source_pass: str, check: Awaitable[list[_Finding]], *, timeout: float
) -> list[_Finding]:
    """Bound an optional check and leave ordinary review available on failure."""
    try:
        return await asyncio.wait_for(check, timeout)
    except Exception as exc:
        logger.debug("%s verification unavailable: %s", source_pass, exc)
        return []


async def run_local_compiler_checks(
    config: ReviewConfig, snapshot: GitSnapshot, diff_text: str, paths: set[str]
) -> dict[str, list[ReviewComment]]:
    """Run enabled compiler checks against the same committed review snapshot."""
    results: dict[str, list[ReviewComment]] = {}
    if config.typescript_call_verification:
        from mira.core.ts_calls import check_calls as check_typescript

        results[TYPESCRIPT_CALL_PASS] = await run_call_check(
            TYPESCRIPT_CALL_PASS, check_typescript(snapshot, diff_text, paths), timeout=15
        )
    if config.go_call_verification:
        from mira.core.go_calls import check_calls as check_go

        results[GO_CALL_PASS] = await run_call_check(
            GO_CALL_PASS, check_go(snapshot, diff_text, paths), timeout=45
        )
    return results
