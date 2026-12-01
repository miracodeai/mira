"""Save grok CLI OAuth refreshes made inside Mira's throwaway grok homes.

A grok.com login in ``$GROK_HOME/auth.json`` maps ``"<issuer>::<user>"`` to an
entry holding a short-lived access token (``key``), its ``expires_at``, and a
``refresh_token``. Each Mira run copies that file into a private temporary
``GROK_HOME``; when grok refreshes the login there, the refreshed copy is
written back so the operator's file is not left holding a spent refresh token.
The locking and write-back are shared with Codex (see ``codex_auth``).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from mira.llm.codex_auth import CodexAuthSync

# grok treats a token as expired this long before ``expires_at``
# (GROK_AUTH_EARLY_INVALIDATION_SECS, default 300).
GROK_REFRESH_WINDOW = timedelta(seconds=300)


def _entries(auth: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not auth:
        return {}
    return {key: value for key, value in auth.items() if isinstance(value, dict)}


def _expiry(entry: dict[str, Any]) -> datetime | None:
    value = entry.get("expires_at")
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def may_refresh_within(
    auth: dict[str, Any] | None, horizon: timedelta, now: datetime | None = None
) -> bool:
    """Whether grok could refresh any login in ``auth`` before ``horizon`` has passed."""
    now = now or datetime.now(UTC)
    for entry in _entries(auth).values():
        if not entry.get("refresh_token"):
            continue
        expires_at = _expiry(entry)
        # An unreadable expiry is treated as due, so runs take turns refreshing it.
        if expires_at is None or expires_at <= now + GROK_REFRESH_WINDOW + horizon:
            return True
    return False


def is_newer_login(candidate: dict[str, Any], current: dict[str, Any] | None) -> bool:
    """Whether ``candidate`` is a later refresh of the same logins as ``current``."""
    new, old = _entries(candidate), _entries(current)
    if not new or new.keys() != old.keys():
        return False
    later = False
    for key, entry in new.items():
        previous = old[key]
        if not (entry.get("key") and entry.get("refresh_token")):
            return False
        if entry.get("user_id") != previous.get("user_id"):
            return False
        new_expiry, old_expiry = _expiry(entry), _expiry(previous)
        if new_expiry is None:
            return False
        if old_expiry is not None and new_expiry < old_expiry:
            return False
        if old_expiry is None or new_expiry > old_expiry:
            later = True
    return later


class GrokAuthSync(CodexAuthSync):
    """Keeps one grok run's private ``auth.json`` copy and the operator's file in step."""

    label = "grok"
    login_command = "grok login --device-code"
    refresh_window = GROK_REFRESH_WINDOW

    @staticmethod
    def may_refresh_within(auth: dict[str, Any] | None, horizon: timedelta) -> bool:
        return may_refresh_within(auth, horizon)

    @staticmethod
    def is_newer_login(candidate: dict[str, Any], current: dict[str, Any] | None) -> bool:
        return is_newer_login(candidate, current)
