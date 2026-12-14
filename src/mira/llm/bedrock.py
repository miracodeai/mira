"""AWS Bedrock provider using the Converse API."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import suppress
from typing import ClassVar

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from mira.config import LLMConfig
from mira.exceptions import LLMError, StructuredOutputError
from mira.llm.concurrency import request_slot
from mira.llm.tool_schemas import SUBMIT_REVIEW_TOOL, SUBMIT_WALKTHROUGH_TOOL

logger = logging.getLogger(__name__)

# Generic tool used to force structured JSON output from models that lack
# native json_mode. The model "calls" this tool with arbitrary JSON as input.
_JSON_RESPONSE_TOOL = {
    "toolSpec": {
        "name": "submit_json_response",
        "description": "Return your response as structured JSON.",
        "inputSchema": {"json": {"type": "object", "additionalProperties": True}},
    }
}


class _BedrockTransientError(Exception):
    """Retryable failure of a single Converse attempt."""


def _retryable_sdk_error(error: Exception) -> bool:
    from botocore.exceptions import ClientError
    from botocore.retries.standard import (
        RetryContext,
        ThrottledRetryableChecker,
        TransientRetryableChecker,
    )

    # Let Botocore classify service codes and transport failures while
    # Tenacity owns the attempt budget and sleeps outside the request slot.
    response = error.response if isinstance(error, ClientError) else None
    context = RetryContext(attempt_number=1, parsed_response=response, caught_exception=error)
    checkers = (ThrottledRetryableChecker(), TransientRetryableChecker())
    if any(checker.is_retryable(context) for checker in checkers):
        return True
    if response is None:
        return False

    # ClientError exposes the status in metadata, without the HTTP response.
    status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return status in {429, 500, 502, 503, 504} or context.get_error_code() in {
        "InternalServerException",
        "ModelNotReadyException",
    }


def _openai_tool_to_bedrock(tool: dict) -> dict:
    """Convert OpenAI function-calling tool schema to Bedrock toolSpec format."""
    func = tool["function"]
    spec: dict = {
        "name": func["name"],
        "inputSchema": {"json": func["parameters"]},
    }
    # Converse rejects an empty description when the field is present.
    if func.get("description"):
        spec["description"] = func["description"]
    return {"toolSpec": spec}


def _messages_to_bedrock(messages: list[dict]) -> tuple[list[dict] | None, list[dict]]:
    """Convert OpenAI-style messages to Bedrock Converse format.

    Returns (system_prompts, conversation_messages). Consecutive messages
    with the same role are merged into one.
    """
    system: list[dict] = []
    conversation: list[dict] = []

    for msg in messages:
        role = msg["role"]
        content = msg.get("content", "")

        if role == "system":
            system.append({"text": content})
        elif role == "user":
            conversation.append({"role": "user", "content": [{"text": content}]})
        elif role == "assistant":
            # Reconstruct assistant messages — may have tool_calls from agentic loop
            blocks: list[dict] = []
            # Claude extended thinking requires the reasoning block and its
            # signature to be replayed unchanged on tool turns.
            for block in msg.get("reasoning_blocks") or []:
                if "reasoningContent" in block:
                    blocks.append(dict(block))
            if content:
                blocks.append({"text": content})
            for tc in msg.get("tool_calls", []):
                blocks.append(
                    {
                        "toolUse": {
                            "toolUseId": tc["id"],
                            "name": tc["function"]["name"],
                            "input": json.loads(tc["function"]["arguments"]),
                        }
                    }
                )
            if blocks:
                conversation.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            # Tool results go back as user messages in Bedrock
            tool_use_id = msg.get("tool_call_id", "call_0")
            try:
                result_content = json.loads(content)
            except (json.JSONDecodeError, TypeError):
                result_content = {"result": content}
            conversation.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "toolResult": {
                                "toolUseId": tool_use_id,
                                "content": [{"json": result_content}],
                            }
                        }
                    ],
                }
            )

    # Converse rejects two messages in a row from one role, and wants every
    # toolResult for an assistant turn in the single user message after it.
    merged: list[dict] = []
    for entry in conversation:
        if merged and merged[-1]["role"] == entry["role"]:
            merged[-1]["content"].extend(entry["content"])
        else:
            merged.append(entry)

    return system or None, merged


class BedrockProvider:
    """AWS Bedrock LLM provider using the Converse API.

    Auth uses the standard AWS credential chain (env vars, instance profile,
    ECS task role, SSO). Optionally accepts an explicit profile name.
    """

    supports_json_mode: ClassVar[bool] = False
    supports_tool_calling: ClassVar[bool] = True

    def __init__(self, config: LLMConfig) -> None:
        try:
            import boto3
        except ImportError as e:
            raise LLMError("bedrock_no_boto3") from e

        self.config = config
        session = boto3.Session(
            profile_name=config.aws_profile,
            region_name=config.region,
        )
        if config.max_concurrent_requests is None:
            self._client = session.client("bedrock-runtime")
        else:
            from botocore.config import Config

            # Leave retry backoff to Tenacity, outside the permit.
            self._client = session.client(
                "bedrock-runtime", config=Config(retries={"total_max_attempts": 1})
            )
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        logger.info(
            "Bedrock provider initialized: region=%s, model=%s",
            config.region,
            config.model,
        )
        # Apply retry decorator imperatively so it reads config values
        # (max_retries, retry_min_wait, retry_max_wait) at instance time.
        self._retry = retry(
            stop=stop_after_attempt(self.config.max_retries),
            wait=wait_exponential_jitter(
                initial=self.config.retry_min_wait,
                max=self.config.retry_max_wait,
                jitter=2,
            ),
            retry=retry_if_exception_type(_BedrockTransientError),
            reraise=True,
        )
        self._call_converse = self._retry(self._call_converse)

    def _thinking_enabled(self) -> bool:
        effort = self.config.reasoning_effort
        return bool(effort and effort != "off")

    def _tool_choice(self, name: str) -> dict:
        """Thinking only supports automatic tool choice on Claude."""
        if self._thinking_enabled():
            return {"auto": {}}
        return {"tool": {"name": name}}

    async def _call_converse(
        self,
        model: str,
        messages: list[dict],
        *,
        tool_config: dict | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict:
        """Call Bedrock Converse API via thread executor."""
        system, conversation = _messages_to_bedrock(messages)

        max_out = max_tokens if max_tokens is not None else self.config.max_tokens
        kwargs: dict = {
            "modelId": model,
            "messages": conversation,
            "inferenceConfig": {
                "temperature": temperature if temperature is not None else self.config.temperature,
                "maxTokens": max_out,
            },
        }
        # Extended thinking: map effort → a token budget (Bedrock Claude expects
        # an explicit budget, not an effort level). Thinking requires temperature
        # unset, so drop it when enabled. Budget must stay below maxTokens.
        effort = self.config.reasoning_effort
        if effort and effort != "off":
            budget = {
                "low": 2048,
                "medium": 8192,
                "high": 16384,
                "xhigh": 32768,
                "max": 32768,
            }.get(effort, 8192)
            budget = min(budget, max(1024, max_out - 1024))
            kwargs["additionalModelRequestFields"] = {
                "thinking": {"type": "enabled", "budget_tokens": budget}
            }
            kwargs["inferenceConfig"].pop("temperature", None)
        if system:
            kwargs["system"] = system
        if tool_config:
            kwargs["toolConfig"] = tool_config

        logger.debug("Bedrock request: model=%s, messages=%d", model, len(conversation))

        try:
            response = await self._send_converse(kwargs)
        except Exception as e:
            self._handle_api_error(e, model)
            raise  # unreachable, but satisfies type checkers

        # Track usage
        usage = response.get("usage", {})
        input_tokens = usage.get("inputTokens", 0)
        output_tokens = usage.get("outputTokens", 0)
        self.total_prompt_tokens += input_tokens
        self.total_completion_tokens += output_tokens
        logger.info(
            "Bedrock response: model=%s, input_tokens=%d, output_tokens=%d, stop=%s",
            model,
            input_tokens,
            output_tokens,
            response.get("stopReason"),
        )

        return response

    async def _send_converse(self, kwargs: dict) -> dict:
        limit = self.config.max_concurrent_requests
        async with request_slot(limit):
            loop = asyncio.get_running_loop()
            call = loop.run_in_executor(None, lambda: self._client.converse(**kwargs))
            if limit is None:
                return await call
            # Cancellation cannot stop a running SDK thread. Keep its slot
            # until it finishes, then propagate the original cancellation.
            try:
                return await asyncio.shield(call)
            except asyncio.CancelledError:
                drain = asyncio.gather(call, return_exceptions=True)
                while not drain.done():
                    with suppress(asyncio.CancelledError):
                        await asyncio.shield(drain)
                raise

    def _handle_api_error(self, error: Exception, model: str) -> None:
        """Classify Bedrock errors and raise appropriate exceptions."""
        error_name = type(error).__name__
        error_msg = str(error)

        # Only take over SDK retries when the client has been limited to one attempt.
        if (
            error_name in ("ThrottlingException", "ServiceUnavailableException")
            or "ThrottlingException" in error_msg
            or "Too many requests" in error_msg
            or (self.config.max_concurrent_requests is not None and _retryable_sdk_error(error))
        ):
            logger.warning("Transient Bedrock error: model=%s, error=%s", model, error_msg)
            raise _BedrockTransientError(error_msg) from error

        # Access denied — not retryable, clear message
        if "AccessDeniedException" in error_msg:
            raise LLMError("bedrock_access_denied", model=model) from error

        # Model not found
        if "ResourceNotFoundException" in error_msg:
            raise LLMError("bedrock_model_not_found", model=model) from error

        # Validation error (bad request shape)
        if "ValidationException" in error_msg:
            raise LLMError("bedrock_validation_error", model=model, error=error_msg) from error

        # Catch-all
        raise LLMError("bedrock_api_error", model=model, error=error_msg) from error

    def _extract_text(self, response: dict) -> str:
        """Extract text content from a Bedrock Converse response."""
        output = response.get("output", {})
        message = output.get("message", {})
        for block in message.get("content", []):
            if "text" in block:
                return block["text"]
        return ""

    def _extract_tool_use(self, response: dict) -> str | None:
        """Extract tool use input JSON from a Bedrock Converse response."""
        output = response.get("output", {})
        message = output.get("message", {})
        for block in message.get("content", []):
            if "toolUse" in block:
                return json.dumps(block["toolUse"]["input"])
        return None

    async def _call_with_fallback(
        self,
        messages: list[dict],
        *,
        tool_config: dict | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict:
        """Call primary model with fallback on failure."""
        try:
            return await self._call_converse(
                self.config.model,
                messages,
                tool_config=tool_config,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as primary_err:
            if self.config.fallback_model:
                logger.warning(
                    "Primary model %s failed (%s), trying fallback %s",
                    self.config.model,
                    primary_err,
                    self.config.fallback_model,
                )
                try:
                    return await self._call_converse(
                        self.config.fallback_model,
                        messages,
                        tool_config=tool_config,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                except Exception as fallback_err:
                    raise LLMError(
                        "both_models_failed",
                        primary_model=self.config.model,
                        fallback_model=self.config.fallback_model,
                        error=fallback_err,
                    ) from fallback_err
            raise LLMError(
                "bedrock_call_failed", model=self.config.model, error=primary_err
            ) from primary_err

    async def complete(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = None,
        *,
        omit_temperature: bool = False,
    ) -> str:
        """Complete a prompt. Uses tool calling to enforce JSON when json_mode=True."""
        if omit_temperature:
            raise ValueError("Temperature omission requires an OpenAI-compatible HTTP provider")
        if json_mode:
            # Force structured JSON output via tool use
            tool_config = {
                "tools": [_JSON_RESPONSE_TOOL],
                "toolChoice": self._tool_choice("submit_json_response"),
            }
            response = await self._call_with_fallback(
                messages,
                tool_config=tool_config,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            result = self._extract_tool_use(response)
            if result:
                return result
            # Fallback to text if model didn't use the tool
            return self._extract_text(response)

        response = await self._call_with_fallback(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return self._extract_text(response)

    async def _call_named_tool_with_fallback(
        self,
        messages: list[dict],
        *,
        tool_config: dict,
        force_tool: str,
        temperature: float | None = None,
    ) -> str:
        """Strict structured call: prose is a failure, and fallback gets a turn."""
        models = [self.config.model]
        if self.config.fallback_model and self.config.fallback_model != self.config.model:
            models.append(self.config.fallback_model)

        last_error: Exception | None = None
        for index, model in enumerate(models):
            try:
                response = await self._call_converse(
                    model,
                    messages,
                    tool_config=tool_config,
                    temperature=temperature,
                )
            except Exception as exc:
                last_error = exc
            else:
                tool_json = self._extract_tool_use(response)
                if tool_json:
                    return tool_json
                text = self._extract_text(response)
                excerpt = " ".join(text.split())[:300]
                last_error = StructuredOutputError(
                    "structured_output",
                    model=model,
                    tool=force_tool,
                    excerpt=excerpt or "(empty response)",
                )
            if index + 1 < len(models):
                logger.warning(
                    "Primary model %s failed (%s), trying fallback %s",
                    model,
                    last_error,
                    models[index + 1],
                )

        assert last_error is not None
        if len(models) > 1:
            if isinstance(last_error, StructuredOutputError):
                raise last_error
            raise LLMError(
                "both_models_failed",
                primary_model=self.config.model,
                fallback_model=self.config.fallback_model,
                error=last_error,
            ) from last_error
        if isinstance(last_error, StructuredOutputError):
            raise last_error
        raise LLMError(
            "bedrock_call_failed", model=self.config.model, error=last_error
        ) from last_error

    async def complete_with_tools(
        self,
        messages: list[dict[str, str]],
        tools: list[dict],
        temperature: float | None = None,
        force_tool: str | None = None,
    ) -> str:
        """Complete using tool calling for structured output."""
        bedrock_tools = [_openai_tool_to_bedrock(t) for t in tools]
        forced_tool_name = force_tool or tools[0]["function"]["name"]
        tool_config = {
            "tools": bedrock_tools,
            "toolChoice": self._tool_choice(forced_tool_name),
        }

        if force_tool:
            return await self._call_named_tool_with_fallback(
                messages,
                tool_config=tool_config,
                force_tool=force_tool,
                temperature=temperature,
            )

        response = await self._call_with_fallback(
            messages,
            tool_config=tool_config,
            temperature=temperature,
        )

        tool_json = self._extract_tool_use(response)
        if tool_json:
            return tool_json

        # Fallback: some models may return text instead of tool call
        text = self._extract_text(response)
        if text:
            logger.warning("Bedrock model returned text instead of tool call, using as fallback")
            return text

        raise LLMError("bedrock_no_tool_call")

    async def complete_agentic(
        self,
        messages: list,
        tools: list[dict],
        temperature: float | None = None,
    ) -> dict:
        """Single hop of an agentic loop. Returns OpenAI-shaped assistant message."""
        bedrock_tools = [_openai_tool_to_bedrock(t) for t in tools]
        tool_config = {"tools": bedrock_tools}

        response = await self._call_with_fallback(
            messages,
            tool_config=tool_config,
            temperature=temperature,
        )

        # Convert Bedrock response to OpenAI-compatible message format
        output = response.get("output", {})
        message = output.get("message", {})
        content_blocks = message.get("content", [])

        openai_msg: dict = {"role": "assistant", "content": None, "tool_calls": []}
        reasoning_blocks: list[dict] = []

        for block in content_blocks:
            if "text" in block:
                openai_msg["content"] = block["text"]
            elif "reasoningContent" in block:
                reasoning_blocks.append(block)
            elif "toolUse" in block:
                tool_use = block["toolUse"]
                openai_msg["tool_calls"].append(
                    {
                        "id": tool_use["toolUseId"],
                        "type": "function",
                        "function": {
                            "name": tool_use["name"],
                            "arguments": json.dumps(tool_use["input"]),
                        },
                    }
                )

        if not openai_msg["tool_calls"]:
            del openai_msg["tool_calls"]
        if reasoning_blocks:
            openai_msg["reasoning_blocks"] = reasoning_blocks
        if response.get("stopReason"):
            openai_msg["finish_reason"] = response["stopReason"]

        return openai_msg

    async def review(self, messages: list[dict[str, str]]) -> str:
        """Submit a review using tool calling."""
        return await self.complete_with_tools(messages, tools=[SUBMIT_REVIEW_TOOL])

    async def walkthrough(self, messages: list[dict[str, str]]) -> str:
        """Submit a walkthrough using tool calling."""
        return await self.complete_with_tools(messages, tools=[SUBMIT_WALKTHROUGH_TOOL])

    def count_tokens(self, text: str) -> int:
        """Estimate token count. Uses ~4 chars per token heuristic."""
        return len(text) // 4

    @property
    def usage(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
        }
