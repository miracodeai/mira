"""Custom exception hierarchy for Mira."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from mira.models import ReviewResult

# Import directly from the module, not the mira.llm package, to avoid a
# circular import: mira.llm.__init__ imports mira.config which imports
# mira.exceptions.
from mira.error_messages import get_error_message


class MiraError(Exception):
    """Base exception for all Mira errors."""

    @property
    def safe_message(self) -> str:
        """User-safe error message without sensitive details."""
        return str(self)


class ConfigError(MiraError):
    """Error loading or validating configuration."""


class DiffParseError(MiraError):
    """Error parsing a diff/patch."""


class LLMError(MiraError):
    """Error communicating with an LLM provider.

    Constructed from the centralized error catalog in
    ``mira.error_messages`` — never from an ad-hoc f-string. The catalog
    holds both the full template (with model names, internal errors) and a
    safe template (user-facing). ``safe_message`` returns the safe variant.

    Use the ``code`` parameter to select the error type, and pass template
    variables as keyword args::

        raise LLMError("tool_call_failed", model="glm-5.2", error=primary_err)
    """

    def __init__(self, code: str, **kwargs: object) -> None:
        self._code = code
        status = kwargs.get("status")
        self.diagnostic = f"http_{status}" if code == "api_error" and type(status) is int else code
        self._full, self._safe = get_error_message(code, **kwargs)
        super().__init__(self._full)

    @property
    def safe_message(self) -> str:
        """User-safe error message without model names or underlying errors."""
        return self._safe

    @property
    def code(self) -> str:
        """The error code from the catalog."""
        return self._code


class NonRetriableLLMError(LLMError):
    """LLM client error (4xx) that should not be retried."""


class StructuredOutputError(LLMError):
    """A successful LLM response that lacked the required structured tool call.

    This is a semantic failure, not a transport/API failure: retrying the same
    request unchanged will just reproduce the prose response. Callers that want
    another attempt must change the conversation (a corrective instruction) or
    try the configured fallback model.
    """

    def __init__(
        self,
        code: str,
        *,
        stop_reason: object = None,
        auto_choice: bool = False,
        wrong_tool: bool = False,
        **kwargs: object,
    ) -> None:
        super().__init__(code, **kwargs)
        # Only fixed labels may leave the provider. Never use provider text as a log field.
        if stop_reason in ("length", "max_tokens", "max_output_tokens"):
            reason = "output_token_limit"
        elif stop_reason in ("content_filter", "content_filtered", "guardrail_intervened"):
            reason = "content_filtered"
        elif wrong_tool:
            reason = "wrong_tool"
        elif kwargs.get("excerpt") == "(empty response)":
            reason = "empty_response"
        else:
            reason = "missing_tool_call"
        self.diagnostic = f"auto_choice:{reason}" if auto_choice else reason


def failure_code(exc: Exception) -> str:
    """Summarize provider failures without storing exception messages or response text."""
    if isinstance(exc, LLMError):
        cause = exc.__cause__
        if isinstance(exc, StructuredOutputError) and isinstance(cause, LLMError):
            return "fallback:" + cause.diagnostic
        if isinstance(cause, LLMError):
            return exc.code + ":" + cause.diagnostic
        if isinstance(cause, (httpx.TimeoutException, TimeoutError)):
            return exc.code + ":timeout"
        return exc.diagnostic
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return "timeout"
    return "unexpected_error"


class ResponseParseError(MiraError):
    """Error parsing or validating LLM response."""


class ProviderError(MiraError):
    """Error communicating with a code hosting provider (GitHub, etc.)."""

    status_code: int | None = None


class ReviewDeliveryError(ProviderError):
    """Posting failed after computation; retain the result for final status."""

    def __init__(self, result: ReviewResult) -> None:
        super().__init__("Review finding delivery did not complete.")
        self.result = result


class WebhookError(MiraError):
    """Error processing a webhook event."""
