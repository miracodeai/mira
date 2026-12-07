"""Centralized LLM error message catalog.

Each error has two templates:
- ``full``: the detailed message used at raise time (includes model names, underlying errors)
- ``safe``: the sanitized message shown to users (no model names, no internal errors)

New LLM error types MUST add both templates here. The ``safe`` template is what
appears in PR comments; the full traceback stays in server logs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ErrorMessage:
    """A pair of full and safe error message templates."""

    full: str
    safe: str


# Maps error code → (full_template, safe_template)
# Templates use {placeholder} syntax for .format() — not f-strings — so they
# can be reused at both raise and display sites without evaluation.
LLM_ERROR_MESSAGES: dict[str, ErrorMessage] = {
    "no_api_key": ErrorMessage(
        full=(
            "No API key found. Set {api_key_env} (or OPENROUTER_API_KEY / "
            'OPENAI_API_KEY) in the environment, or set llm.api_key_env: "" in '
            "your config for a local endpoint that needs no auth."
        ),
        safe="No API key found",
    ),
    "api_error": ErrorMessage(
        full="LLM API error {status}: {body}",
        safe="LLM API error {status}",
    ),
    "rate_limited": ErrorMessage(
        full="LLM API rate limited (429): {body}",
        safe="LLM provider rate limit reached",
    ),
    "quota_exhausted": ErrorMessage(
        full="LLM API usage quota exhausted (429): {body}",
        safe="LLM provider usage quota exhausted",
    ),
    "no_tool_call": ErrorMessage(
        full="Model returned neither tool call nor content ({detail})",
        safe="Model returned neither tool call nor content",
    ),
    "malformed_tool_arguments": ErrorMessage(
        full=(
            "Model returned tool-call arguments that are not a valid JSON "
            "object (even after lenient repair): {excerpt}"
        ),
        safe="Model returned malformed tool-call arguments",
    ),
    "empty_response": ErrorMessage(
        full="Model returned no usable completion text ({detail})",
        safe="Model returned no usable completion text",
    ),
    "completion_blocked": ErrorMessage(
        full="Model output was refused or filtered ({protocol})",
        safe="Model output was refused or filtered",
    ),
    "structured_output": ErrorMessage(
        full=(
            "Model {model} returned prose instead of a `{tool}` call (response excerpt: {excerpt})"
        ),
        safe="Model returned prose instead of the required structured tool call",
    ),
    "no_tools": ErrorMessage(
        full="tools list must not be empty",
        safe="tools list must not be empty",
    ),
    "completion_failed": ErrorMessage(
        full="LLM completion failed with {model}: {error}",
        safe="LLM completion failed",
    ),
    "agentic_failed": ErrorMessage(
        full="LLM agentic call failed with {model}: {error}",
        safe="LLM agentic call failed",
    ),
    "tool_call_failed": ErrorMessage(
        full="LLM tool-call failed with {model}: {error}",
        safe="LLM tool-call failed",
    ),
    "both_models_failed": ErrorMessage(
        full="Both primary ({primary_model}) and fallback ({fallback_model}) models failed: {error}",
        safe="Both primary and fallback models failed",
    ),
    # Bedrock-specific errors
    "bedrock_no_boto3": ErrorMessage(
        full="boto3 is required for the Bedrock provider. Install with: pip install mira-reviewer[bedrock]",
        safe="boto3 is required for the Bedrock provider",
    ),
    "bedrock_access_denied": ErrorMessage(
        full="Bedrock access denied for model {model}. Ensure your IAM role/user has bedrock:InvokeModel permission and the model is enabled in your account.",
        safe="Bedrock access denied",
    ),
    "bedrock_model_not_found": ErrorMessage(
        full="Bedrock model not found: {model}. Check the model ID and ensure it's available in your region.",
        safe="Bedrock model not found",
    ),
    "bedrock_validation_error": ErrorMessage(
        full="Bedrock validation error for {model}: {error}",
        safe="Bedrock validation error",
    ),
    "bedrock_api_error": ErrorMessage(
        full="Bedrock API error for {model}: {error}",
        safe="Bedrock API error",
    ),
    "bedrock_call_failed": ErrorMessage(
        full="Bedrock call failed with {model}: {error}",
        safe="Bedrock call failed",
    ),
    "bedrock_no_tool_call": ErrorMessage(
        full="Bedrock model returned neither tool call nor content",
        safe="Bedrock model returned neither tool call nor content",
    ),
    # Codex CLI provider errors
    "codex_auth_file_missing": ErrorMessage(
        full="Codex auth file not found: {path}",
        safe="Codex auth file not found",
    ),
    "codex_command_not_found": ErrorMessage(
        full="Codex CLI command not found: {command!r}. Install @openai/codex or set llm.codex_command.",
        safe="Codex CLI command not found — install @openai/codex or set llm.codex_command",
    ),
    "codex_timeout": ErrorMessage(
        full="Codex CLI timed out after {seconds}s",
        safe="Codex CLI timed out",
    ),
    "codex_exit_failed": ErrorMessage(
        full="Codex CLI failed with exit {exit_code}: {detail}",
        safe="Codex CLI failed",
    ),
    "codex_empty_response": ErrorMessage(
        full="Codex CLI returned an empty response",
        safe="Codex CLI returned an empty response",
    ),
    "codex_non_object_json": ErrorMessage(
        full="Codex CLI response must be a JSON object, got {type}",
        safe="Codex CLI response must be a JSON object",
    ),
    "codex_malformed_json": ErrorMessage(
        full="Codex CLI returned malformed JSON: {error}: {excerpt}",
        safe="Codex CLI returned malformed JSON",
    ),
    "codex_no_json_object": ErrorMessage(
        full="Codex CLI response did not contain a JSON object: {excerpt}",
        safe="Codex CLI response did not contain a JSON object",
    ),
    # Claude Code CLI provider errors
    "claude_token_missing": ErrorMessage(
        full="Claude subscription token not found: set {token_env} to the token from `claude setup-token`.",
        safe="Claude subscription token not configured",
    ),
    "claude_command_not_found": ErrorMessage(
        full="Claude Code CLI command not found: {command!r}. Install @anthropic-ai/claude-code or set llm.claude_command.",
        safe="Claude Code CLI command not found",
    ),
    "claude_timeout": ErrorMessage(
        full="Claude Code CLI timed out after {seconds}s",
        safe="Claude Code CLI timed out",
    ),
    "claude_exit_failed": ErrorMessage(
        full="Claude Code CLI failed with exit {exit_code}: {detail}",
        safe="Claude Code CLI failed",
    ),
    "claude_malformed_output": ErrorMessage(
        full="Claude Code CLI output was not a JSON result: {excerpt}",
        safe="Claude Code CLI returned unreadable output",
    ),
    "claude_auth_failed": ErrorMessage(
        full="Claude Code CLI authentication failed (status {status}): {detail}",
        safe="Claude Code CLI authentication failed",
    ),
    "claude_usage_limit": ErrorMessage(
        full="Claude subscription rate or usage limit reached (status {status}): {detail}",
        safe="Claude subscription usage limit reached",
    ),
    "claude_api_error": ErrorMessage(
        full="Claude Code CLI API error (status {status}, exit {exit_code}): {detail}",
        safe="Claude Code CLI API error",
    ),
    "claude_empty_response": ErrorMessage(
        full="Claude Code CLI returned an empty response",
        safe="Claude Code CLI returned an empty response",
    ),
    "claude_non_object_json": ErrorMessage(
        full="Claude Code CLI response must be a JSON object, got {type}",
        safe="Claude Code CLI response must be a JSON object",
    ),
    "claude_malformed_json": ErrorMessage(
        full="Claude Code CLI returned malformed JSON: {error}: {excerpt}",
        safe="Claude Code CLI returned malformed JSON",
    ),
    "claude_no_json_object": ErrorMessage(
        full="Claude Code CLI response did not contain a JSON object: {excerpt}",
        safe="Claude Code CLI response did not contain a JSON object",
    ),
    # grok CLI provider errors
    "grok_auth_file_missing": ErrorMessage(
        full="grok auth file not found: {path}. Run `grok login` or set llm.grok_home.",
        safe="grok auth file not found",
    ),
    "grok_command_not_found": ErrorMessage(
        full="grok CLI command not found: {command!r}. Install the grok CLI or set llm.grok_command.",
        safe="grok CLI command not found",
    ),
    "grok_timeout": ErrorMessage(
        full="grok CLI timed out after {seconds}s",
        safe="grok CLI timed out",
    ),
    "grok_exit_failed": ErrorMessage(
        full="grok CLI failed with exit {exit_code}: {detail}",
        safe="grok CLI failed",
    ),
    "grok_malformed_output": ErrorMessage(
        full="grok CLI output was not a JSON result: {excerpt}",
        safe="grok CLI returned unreadable output",
    ),
    "grok_auth_failed": ErrorMessage(
        full="grok CLI authentication failed (status {status}): {detail}",
        safe="grok CLI authentication failed",
    ),
    "grok_usage_limit": ErrorMessage(
        full="grok rate or usage limit reached (status {status}): {detail}",
        safe="grok usage limit reached",
    ),
    "grok_api_error": ErrorMessage(
        full="grok CLI API error (status {status}, exit {exit_code}): {detail}",
        safe="grok CLI API error",
    ),
    "grok_empty_response": ErrorMessage(
        full="grok CLI returned an empty response",
        safe="grok CLI returned an empty response",
    ),
    "grok_non_object_json": ErrorMessage(
        full="grok CLI response must be a JSON object, got {type}",
        safe="grok CLI response must be a JSON object",
    ),
    "grok_malformed_json": ErrorMessage(
        full="grok CLI returned malformed JSON: {error}: {excerpt}",
        safe="grok CLI returned malformed JSON",
    ),
    "grok_no_json_object": ErrorMessage(
        full="grok CLI response did not contain a JSON object: {excerpt}",
        safe="grok CLI response did not contain a JSON object",
    ),
    # Cross-provider failover
    "all_providers_failed": ErrorMessage(
        full="All LLM provider tiers failed: {errors}",
        safe="All configured LLM providers failed",
    ),
}


def get_error_message(code: str, **kwargs: object) -> tuple[str, str]:
    """Return (full_message, safe_message) for the given error code.

    Raises:
        KeyError: If the error code is not in the catalog.
    """
    entry = LLM_ERROR_MESSAGES[code]
    return entry.full.format(**kwargs), entry.safe.format(**kwargs)
