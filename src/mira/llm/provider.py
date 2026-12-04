"""OpenAI-compatible API provider with retry/fallback and tool calling support.

Per-provider quirks (attribution headers, model-prefix policy, reasoning
remapping) come from the profile registry in ``mira.llm.provider_profiles``, matched
to the configured ``base_url``. OpenRouter is the one profile with quirks; any
other OpenAI-compatible endpoint works off the portable default, no entry needed.
"""

from __future__ import annotations

import logging
import time
from typing import ClassVar

import httpx

from mira.exceptions import LLMError, NonRetriableLLMError, StructuredOutputError
from mira.llm.base import (
    OpenAICompatibleProvider,
    _strip_model_prefix,
)
from mira.llm.prompt_cache import apply_cache_control, caching_enabled
from mira.llm.utils import _ensure_json_hint

logger = logging.getLogger(__name__)


class LLMProvider(OpenAICompatibleProvider):
    """OpenAI-compatible API client for LLM completions (/chat/completions).

    Inherits protocol-agnostic infrastructure (retry setup, headers, reasoning,
    fallback model logic, public API) from :class:`OpenAICompatibleProvider`.
    """

    supports_json_mode: ClassVar[bool] = True
    supports_tool_calling: ClassVar[bool] = True

    def _chat_url(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/chat/completions"

    def _apply_prompt_caching(self, body: dict, *, conversation: bool = False) -> None:
        """Add Anthropic cache breakpoints when this endpoint and model support them."""
        if caching_enabled(self.config, self.profile, body["model"]):
            apply_cache_control(body, conversation=conversation)

    async def _call_llm(
        self,
        model: str,
        messages: list[dict[str, str]],
        json_mode: bool,
        temperature: float | None = None,
        max_tokens: int | None = None,
        *,
        omit_temperature: bool = False,
    ) -> str:
        """Make a single LLM call with retries against the /chat/completions endpoint.

        ``json_mode`` adds ``response_format`` AND guarantees the JSON-only
        instruction lives in a user-role message: AxonHub moves system content
        into Responses ``instructions`` and may route a Chat request to a
        Responses-only upstream, which rejects ``json_object`` without an
        explicit user-turn instruction.
        """
        body: dict = {
            "model": _strip_model_prefix(model, self.config.base_url),
            "messages": messages,
            "temperature": temperature if temperature is not None else self.config.temperature,
            self._max_tokens_field(): (
                max_tokens if max_tokens is not None else self.config.max_tokens
            ),
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
            # Copied container — caller-owned ``messages`` stay untouched.
            body["messages"] = _ensure_json_hint(messages)
        self._cap_output_budget(body)
        self._apply_reasoning(body)
        self._apply_prompt_caching(body)
        if omit_temperature:
            body.pop("temperature", None)
        self._omit_remembered_temperature(body)

        async with httpx.AsyncClient(timeout=self.config.request_timeout) as client:
            resp = await client.post(
                self._chat_url(),
                headers=self._build_headers(),
                json=body,
            )
            if (
                resp.status_code == 400
                and self._has_reasoning(body)
                and "reasoning" in resp.text.lower()
            ):
                self._drop_rejected_reasoning(body, body["model"])
                if omit_temperature:
                    body.pop("temperature", None)
                else:
                    body["temperature"] = (
                        temperature if temperature is not None else self.config.temperature
                    )
                self._omit_remembered_temperature(body)
                resp = await client.post(self._chat_url(), headers=self._build_headers(), json=body)
            if self._temperature_rejected(resp):
                self._drop_rejected_temperature(body, body["model"])
                resp = await client.post(self._chat_url(), headers=self._build_headers(), json=body)
            # Twice: the limit the error names, then the floor if that is refused too.
            for _ in range(2):
                if resp.status_code != 400 or not self._lower_rejected_budget(body, resp.text):
                    break
                resp = await client.post(self._chat_url(), headers=self._build_headers(), json=body)
            # A budget 400 can hide a temperature rejection until the smaller body is sent.
            if self._temperature_rejected(resp):
                self._drop_rejected_temperature(body, body["model"])
                resp = await client.post(self._chat_url(), headers=self._build_headers(), json=body)
            self._handle_error(resp)
            data = resp.json()
            # A caller that set its own budget asked for a short answer; only
            # the config default is raised when the model ran out of room.
            retry_body = self._budget_exhausted_retry(body, data) if max_tokens is None else None
            if retry_body is not None:
                if omit_temperature:
                    retry_body.pop("temperature", None)
                self._account_usage(data)
                resp = await client.post(
                    self._chat_url(), headers=self._build_headers(), json=retry_body
                )
                self._handle_error(resp)
                data = resp.json()

        self._account_usage(data)
        choice = data["choices"][0]
        message = choice["message"]
        content = message.get("content") or ""
        if not content.strip():
            refusal = message.get("refusal")
            if (isinstance(refusal, str) and refusal) or choice.get(
                "finish_reason"
            ) == "content_filter":
                raise NonRetriableLLMError("completion_blocked", protocol="chat")
            finish_reason = choice.get("finish_reason")
            if finish_reason not in (
                "stop",
                "length",
                "tool_calls",
                "function_call",
                "content_filter",
            ):
                finish_reason = "other"
            raise LLMError(
                "empty_response",
                detail=f"protocol=chat status={resp.status_code} finish_reason={finish_reason} content_len={len(content)}",
            )
        return content

    async def _call_llm_with_tools(
        self,
        model: str,
        messages: list[dict[str, str]],
        tools: list[dict],
        temperature: float | None = None,
        force_tool: str | None = None,
    ) -> str:
        """Make an LLM call with tool/function calling and retries.

        The LLM returns structured data by 'calling' a tool. We extract the
        tool arguments as the JSON response. ``force_tool`` forces a named
        tool and rejects prose with ``StructuredOutputError``.
        """
        api_model = _strip_model_prefix(model, self.config.base_url)
        if not tools:
            raise LLMError("no_tools")
        forced_tool_name = force_tool or tools[0]["function"]["name"]
        forced_choice: dict | str = {
            "type": "function",
            "function": {"name": forced_tool_name},
        }
        body: dict = {
            "model": api_model,
            "messages": messages,
            "tools": tools,
            # Force the one tool for structured args; models that reject a
            # forced choice fall back to "auto" (handled on the 400 below).
            "tool_choice": "auto" if api_model in self._no_forced_tool_choice else forced_choice,
            "temperature": temperature if temperature is not None else self.config.temperature,
            self._max_tokens_field(): self.config.max_tokens,
        }
        self._cap_output_budget(body)
        self._apply_reasoning(body)
        self._apply_prompt_caching(body)
        self._omit_remembered_temperature(body)

        async with httpx.AsyncClient(timeout=self.config.request_timeout) as client:
            started = time.monotonic()
            try:
                resp = await client.post(
                    self._chat_url(),
                    headers=self._build_headers(),
                    json=body,
                )
            except Exception as exc:
                # Transport-level failures (drops, resets) carry no HTTP status
                # or body, so record the context that is otherwise discarded.
                logger.warning(
                    "LLM transport error for %s at %s after %.0fms "
                    "(timeout=%ss, reasoning=%s): %s: %s",
                    api_model,
                    self._chat_url(),
                    (time.monotonic() - started) * 1000,
                    self.config.request_timeout,
                    self._has_reasoning(body),
                    type(exc).__name__,
                    exc,
                )
                raise
            if (
                resp.status_code == 400
                and body["tool_choice"] != "auto"
                and "tool_choice" in resp.text.lower()
            ):
                # Forced choice unsupported — remember it and let the model pick.
                logger.info("Model %s rejected forced tool_choice; retrying with auto", api_model)
                self._no_forced_tool_choice.add(api_model)
                body["tool_choice"] = "auto"
                resp = await client.post(self._chat_url(), headers=self._build_headers(), json=body)
            if (
                resp.status_code == 400
                and self._has_reasoning(body)
                and "reasoning" in resp.text.lower()
            ):
                # Reasoning unsupported on this model/endpoint — strip what was
                # refused and review without thinking instead of failing.
                self._drop_rejected_reasoning(body, api_model)
                body["temperature"] = (
                    temperature if temperature is not None else self.config.temperature
                )
                self._omit_remembered_temperature(body)
                resp = await client.post(self._chat_url(), headers=self._build_headers(), json=body)
            if self._temperature_rejected(resp):
                self._drop_rejected_temperature(body, api_model)
                resp = await client.post(self._chat_url(), headers=self._build_headers(), json=body)
            # Twice: the limit the error names, then the floor if that is refused too.
            for _ in range(2):
                if resp.status_code != 400 or not self._lower_rejected_budget(body, resp.text):
                    break
                resp = await client.post(self._chat_url(), headers=self._build_headers(), json=body)
            # A budget 400 can hide a temperature rejection until the smaller body is sent.
            if self._temperature_rejected(resp):
                self._drop_rejected_temperature(body, body["model"])
                resp = await client.post(self._chat_url(), headers=self._build_headers(), json=body)
            self._handle_error(resp)
            data = resp.json()
            retry_body = self._budget_exhausted_retry(body, data)
            if retry_body is not None:
                self._account_usage(data)
                resp = await client.post(
                    self._chat_url(), headers=self._build_headers(), json=retry_body
                )
                self._handle_error(resp)
                data = resp.json()

        self._account_usage(data)

        choice = data["choices"][0]
        message = choice["message"]
        tool_calls = message.get("tool_calls") or []

        if force_tool:
            matching = [
                call
                for call in tool_calls
                if (call.get("function") or {}).get("name") == force_tool
            ]
            if matching:
                return (matching[0].get("function") or {}).get("arguments") or ""
            content = message.get("content") or ""
            excerpt = " ".join(content.split())[:300]
            raise StructuredOutputError(
                "structured_output",
                model=api_model,
                tool=force_tool,
                excerpt=excerpt or "(empty response)",
            )

        if tool_calls:
            return tool_calls[0]["function"]["arguments"]

        # Fallback: if the model returned content instead of a tool call,
        # return the content as-is (some models may not support tool calling)
        content = message.get("content") or ""
        if content:
            logger.warning("Model returned content instead of tool call, using content as fallback")
            return content

        # Neither a tool call nor content. Carry the response shape on the
        # error's full message — counts only, never reasoning text.
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        detail = (
            f"status={resp.status_code} "
            f"finish_reason={choice.get('finish_reason')} "
            f"content_len={len(content)} "
            f"reasoning_len={len(message.get('reasoning_content') or '')} "
            f"tool_calls={len(tool_calls or [])} "
            f"prompt_tokens={usage.get('prompt_tokens')} "
            f"completion_tokens={usage.get('completion_tokens')} "
            f"reasoning_tokens={details.get('reasoning_tokens')}"
        )
        raise LLMError("no_tool_call", detail=detail)

    async def _call_llm_agentic(
        self,
        model: str,
        messages: list,
        tools: list[dict],
        temperature: float | None = None,
    ) -> dict:
        """Make a tool-using LLM call without forcing a specific tool.

        Returns the full assistant message (with ``tool_calls`` and ``content``)
        so the caller can dispatch the calls and continue the conversation.
        """
        if not tools:
            raise LLMError("no_tools")
        body: dict = {
            "model": _strip_model_prefix(model, self.config.base_url),
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": temperature if temperature is not None else self.config.temperature,
            self._max_tokens_field(): self.config.max_tokens,
        }
        self._cap_output_budget(body)
        self._apply_reasoning(body)
        self._apply_prompt_caching(body, conversation=True)
        self._omit_remembered_temperature(body)

        async with httpx.AsyncClient(timeout=self.config.request_timeout) as client:
            resp = await client.post(
                self._chat_url(),
                headers=self._build_headers(),
                json=body,
            )
            if (
                resp.status_code == 400
                and self._has_reasoning(body)
                and "reasoning" in resp.text.lower()
            ):
                self._drop_rejected_reasoning(body, body["model"])
                body["temperature"] = (
                    temperature if temperature is not None else self.config.temperature
                )
                self._omit_remembered_temperature(body)
                resp = await client.post(self._chat_url(), headers=self._build_headers(), json=body)
            if self._temperature_rejected(resp):
                self._drop_rejected_temperature(body, body["model"])
                resp = await client.post(self._chat_url(), headers=self._build_headers(), json=body)
            # Twice: the limit the error names, then the floor if that is refused too.
            for _ in range(2):
                if resp.status_code != 400 or not self._lower_rejected_budget(body, resp.text):
                    break
                resp = await client.post(self._chat_url(), headers=self._build_headers(), json=body)
            # A budget 400 can hide a temperature rejection until the smaller body is sent.
            if self._temperature_rejected(resp):
                self._drop_rejected_temperature(body, body["model"])
                resp = await client.post(self._chat_url(), headers=self._build_headers(), json=body)
            self._handle_error(resp)
            data = resp.json()
            retry_body = self._budget_exhausted_retry(body, data)
            if retry_body is not None:
                self._account_usage(data)
                resp = await client.post(
                    self._chat_url(), headers=self._build_headers(), json=retry_body
                )
                self._handle_error(resp)
                data = resp.json()

        self._account_usage(data)
        choice = data["choices"][0]
        message = dict(choice["message"])
        if choice.get("finish_reason"):
            message["finish_reason"] = choice["finish_reason"]
        return message
