"""Shared review policy for deterministic call checks."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Awaitable

logger = logging.getLogger(__name__)
PYTHON_CALL_PASS = "python-call"
TYPESCRIPT_CALL_PASS = "ts-call"
CALL_VERIFICATION_PASSES = frozenset({PYTHON_CALL_PASS, TYPESCRIPT_CALL_PASS})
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
