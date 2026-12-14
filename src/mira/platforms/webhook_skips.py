"""Best-effort diagnostics for verified webhooks, separate from review history."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable
from enum import Enum
from typing import Any

from mira.dashboard.db import WebhookSkip

logger = logging.getLogger(__name__)


class SkipReason(Enum):
    BLOCKED = "filter.blocked_authors", "The account matched the blocklist."
    NOT_ALLOWED = (
        "filter.allowed_authors",
        "The account did not match the case-sensitive allowlist.",
    )
    BASE_BRANCH = "base_branch_policy", "The destination branch is outside the auto-review policy."
    SYNC = "review.review_on_synchronize", "Automatic reviews of new commits are disabled."
    IGNORE = "ignore", "The description contains an ignore command."
    PAUSED = "mira-paused", "Reviews are paused on this request."
    DENIED = "commands", "The command policy did not authorize this review request."
    NO_REMAINING = "review_rest", "There are no remaining files to review."
    BUSY = "review_tracker", "A review is already running for this request."
    BOT = "bot", "Bot activity is ignored to prevent loops."
    NO_MENTION = "mention", "The comment does not mention Mira."
    NOT_PR = "comment", "The comment is not on a pull or merge request."
    DEFAULT_BRANCH = "default_branch", "Only pushes to the default branch trigger indexing."
    INDEX_STATUS = "index_status", "Incremental indexing requires a ready or indexing repository."
    NO_CHANGES = "file_changes", "The push provided no file changes for incremental indexing."
    CLOSED = "state", "The pull request is not open."
    NO_COMMITS = "head", "No new commits were detected."
    EVENT = "event", "This event or action does not trigger a review."


SkipCallback = Callable[[SkipReason], None]


def noop_skip(reason: SkipReason) -> None:
    pass


async def _record(
    skip: WebhookSkip, delivery_id: str, installation_id: int | None, received_at: float
) -> None:
    try:
        from mira.dashboard.api import _app_db

        await asyncio.to_thread(
            _app_db.record_webhook_skip,
            skip,
            delivery_id,
            installation_id=installation_id,
            received_at=received_at,
        )
    except Exception:
        logger.warning("Could not save webhook skip decision")


def _coordinates(platform: str, event: str, payload: dict[str, Any]) -> tuple[str, int | None]:
    if platform == "gitlab":
        repository = payload.get("project", {}).get("path_with_namespace", "")
        key = "object_attributes" if event == "Merge Request Hook" else "merge_request"
        number = (payload.get(key) or {}).get("iid")
    else:
        repo = payload.get("repository") or {}
        repository = repo.get("full_name", "")
        if not repository and repo.get("name") and repo.get("owner", {}).get("login"):
            repository = f"{repo['owner']['login']}/{repo['name']}"
        number = (payload.get("pull_request") or {}).get("number")
        if platform == "bitbucket":
            number = (payload.get("pullrequest") or {}).get("id")
        elif event == "issue_comment":
            issue = payload.get("issue") or {}
            if "pull_request" in issue or payload.get("is_pull") is True:
                number = issue.get("number")
    if type(number) is not int or not 0 < number <= 2**31 - 1:
        number = None
    return repository, number


def skip_recorder(
    tasks: Any, platform: str, event: str, payload: dict[str, Any], delivery_id: str
) -> SkipCallback:
    """Extract only repository coordinates. Never queue a payload for diagnostics."""
    try:
        received_at = time.time()
        repository, number = _coordinates(platform, event, payload)
        installation = payload.get("installation")
        installation_id = None
        if platform == "github" and isinstance(installation, dict):
            value = installation.get("id")
            if type(value) is int and 0 < value < 2**63:
                installation_id = value
        if len(repository) > 512 or not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)+", repository):
            return noop_skip
        if not re.fullmatch(r"[a-zA-Z0-9_: -]{1,64}", event):
            event = "unknown"
    except Exception:
        logger.warning("Could not read webhook skip metadata")
        return noop_skip

    def record(reason: SkipReason) -> None:
        try:
            skip = WebhookSkip(time.time(), platform, repository, number, event, *reason.value)
            tasks.add_task(_record, skip, delivery_id, installation_id, received_at)
        except Exception:
            logger.warning("Could not schedule webhook skip recording")

    return record
