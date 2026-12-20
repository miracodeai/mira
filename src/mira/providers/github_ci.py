"""Bounded GitHub check runs and legacy commit statuses for one commit."""

from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import Any

import httpx

from mira.models import CIResult, CIStatus
from mira.providers.base import CHECK_RUN_NAME

logger = logging.getLogger(__name__)

_PAGE_SIZE = 100
_MAX_PAGES = 3
_PENDING = {"queued", "requested", "waiting", "pending", "in_progress"}
_CONCLUSIONS = {
    "success",
    "failure",
    "cancelled",
    "skipped",
    "neutral",
    "timed_out",
    "action_required",
    "stale",
    "startup_failure",
}


def _text(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    # Only the first line of check summaries. They can contain entire reports.
    line, newline, _ = value[: limit + 1].partition("\n")
    line = " ".join(line.split())
    if not line:
        return ""
    if re.search(
        r"(?i)://|-----BEGIN |\b(?:bearer |basic [a-z0-9+/]{12}|gh[pousr]_|github_pat_|glpat-|sk-[a-z0-9]{10}|AKIA|ASIA|xox[baprs]-)"
        r"|\b[\w-]*(?:password|passwd|secret|token|key)\s*[:=]|\b\w+=",
        line,
    ):
        return "[redacted]"
    return line[: limit - 1] + "…" if newline or len(value) > limit else line


def _parse(
    row: dict[str, Any], checks: bool, sha: str, app_id: str | None
) -> tuple[tuple, int, CIResult] | None:
    if row.get("head_sha", sha) != sha or row.get("sha", sha) != sha:
        raise ValueError
    run_id = row.get("id", 0)
    if not isinstance(run_id, int):
        raise ValueError
    key: tuple
    name = row["name" if checks else "context"]
    display_name = _text(name, 80)
    if not display_name:
        raise ValueError
    if checks:
        app = (row.get("app") or {}).get("id")
        if name == CHECK_RUN_NAME and (not app_id or not app or str(app) == app_id):
            return None
        suite = (row.get("check_suite") or {}).get("id")
        key = (app, suite, name) if app or suite else (run_id, name)
        state = row["status"]
        if state == "completed":
            state = row.get("conclusion")
            if state not in _CONCLUSIONS:
                state = "unknown"
        elif state not in _PENDING:
            state = "unknown"
        output = row.get("output")
        detail = (output.get("summary") or output.get("title")) if isinstance(output, dict) else ""
    else:
        key = (name.casefold(),)
        state = row["state"]
        if state not in {"success", "pending", "failure", "error"}:
            state = "unknown"
        detail = row.get("description")
    if state not in {"failure", "error", "timed_out", "startup_failure", "action_required"}:
        detail = ""
    return key, run_id, CIResult(display_name, state, _text(detail, 200))


async def _collect(
    client: httpx.AsyncClient, repo: str, sha: str, *, checks: bool
) -> tuple[list[CIResult], bool]:
    endpoint, field = ("check-runs", "check_runs") if checks else ("status", "statuses")
    url = f"{repo}/commits/{sha}/{endpoint}"
    latest: dict[tuple, tuple[int, CIResult]] = {}
    partial = False
    seen = 0
    app_id = os.getenv("MIRA_GITHUB_APP_ID")
    try:
        async with asyncio.timeout(5):
            for page in range(1, _MAX_PAGES + 1):
                params: dict[str, str | int] = {"page": page, "per_page": _PAGE_SIZE}
                if checks:
                    params["filter"] = "latest"
                response = await client.get(url, params=params)
                response.raise_for_status()
                data = response.json()
                rows = data[field]
                if not isinstance(rows, list) or data.get("sha", sha) != sha:
                    raise ValueError
                seen += len(rows)
                for row in rows[:_PAGE_SIZE]:
                    try:
                        parsed = _parse(row, checks, sha, app_id)
                        if parsed is None:
                            continue
                        # Overlapping pages can show two attempts of the same job.
                        key, run_id, result = parsed
                        if key not in latest or run_id > latest[key][0]:
                            latest[key] = run_id, result
                    except (AttributeError, KeyError, TypeError, ValueError):
                        partial = True
                total = data.get("total_count", seen)
                if not isinstance(total, int):
                    raise ValueError
                if len(rows) > _PAGE_SIZE or total < seen:
                    partial = True
                if "next" not in response.links and seen >= total:
                    break
                if not rows:
                    partial = True
                    break
            else:
                partial = True
    except Exception as exc:
        logger.debug("GitHub %s unavailable: %s", endpoint, type(exc).__name__)
        partial = True
    return [result for _, result in latest.values()], partial


async def get_ci_status(
    client: httpx.AsyncClient, repo: str, number: int, sha: str
) -> CIStatus | None:
    (runs, incomplete_runs), (statuses, incomplete_statuses) = await asyncio.gather(
        _collect(client, repo, sha, checks=True),
        _collect(client, repo, sha, checks=False),
    )
    if not runs and not statuses:
        return None

    # Full PR diffs are fetched by number. A push between reading metadata
    # and fetching the diff could otherwise attach stale evidence.
    async with asyncio.timeout(5):
        response = await client.get(f"{repo}/pulls/{number}")
        response.raise_for_status()
        if response.json()["head"]["sha"] != sha:
            return None
    return CIStatus(tuple(runs + statuses), incomplete_runs or incomplete_statuses)
