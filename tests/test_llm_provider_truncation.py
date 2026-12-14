"""Later calls start from what the budget-exhausted retry needed.

A reply cut off at the output budget is retried once with a larger budget, or
with thinking off when thinking ate the budget (see test_llm_budget_retry.py
and test_budget_retry_reasoning_off.py). A review makes many calls to the same
model, and each one would otherwise pay for the same cut-off reply first.
After a retry, the provider remembers per model what it had to change and
sends later requests that way from the start.
"""

from __future__ import annotations

import json

import httpx
import pytest

from mira.config import LLMConfig
from mira.exceptions import LLMError
from mira.llm.base import BUDGET_RETRY_TOKENS
from mira.llm.provider import LLMProvider
from mira.llm.tool_schemas import SUBMIT_REVIEW_TOOL

_SUBMISSION = json.dumps({"comments": [], "summary": "", "metadata": {"reviewed_files": 1}})


def _tool_reply() -> dict:
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "submit_review", "arguments": _SUBMISSION},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 6000, "completion_tokens": 400},
    }


def _thought_it_all_away(budget: int) -> dict:
    return {
        "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": None}}],
        "usage": {
            "prompt_tokens": 6000,
            "completion_tokens": budget,
            "completion_tokens_details": {"reasoning_tokens": budget},
        },
    }


@pytest.fixture
def provider(monkeypatch):
    """An LLMProvider whose HTTP layer serves scripted replies and records requests."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    def make(replies: list[dict], **config):
        requests: list[dict] = []
        params = {
            "model": "thinker",
            "base_url": "https://llm.example.invalid/v1",
            "api_key_env": "",
            "max_tokens": 4096,
            "max_retries": 1,
            "retry_min_wait": 0,
            "retry_max_wait": 0,
        }
        params.update(config)

        def serve(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=replies[min(len(requests) - 1, len(replies) - 1)])

        client_type = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kwargs: client_type(transport=httpx.MockTransport(serve), **kwargs),
        )
        return LLMProvider(LLMConfig(**params)), requests

    return make


async def _review(llm: LLMProvider) -> str:
    return await llm.complete_with_tools(
        [{"role": "user", "content": "review"}], [SUBMIT_REVIEW_TOOL]
    )


@pytest.mark.asyncio
async def test_raised_budget_is_kept_for_later_calls(provider):
    llm, requests = provider([_thought_it_all_away(4096), _tool_reply(), _tool_reply()])

    await _review(llm)
    await _review(llm)

    # The second review goes straight to the raised budget: no wasted request.
    assert [r["max_tokens"] for r in requests] == [4096, BUDGET_RETRY_TOKENS, BUDGET_RETRY_TOKENS]


@pytest.mark.asyncio
async def test_thinking_turned_off_stays_off_for_later_calls(provider):
    llm, requests = provider(
        [_thought_it_all_away(BUDGET_RETRY_TOKENS), _tool_reply(), _tool_reply()],
        model="deepseek/deepseek-v4.1-flash-1017",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        reasoning_effort="medium",
        max_tokens=BUDGET_RETRY_TOKENS,
    )

    await _review(llm)
    await _review(llm)

    assert len(requests) == 3
    assert requests[0]["reasoning_effort"] == "medium"
    for later in requests[1:]:
        assert "reasoning_effort" not in later
        assert later["reasoning"] == {"enabled": False}


@pytest.mark.asyncio
async def test_failed_retry_is_not_repeated_on_later_calls(provider):
    """A model that exhausts the raised budget too fails each call once, not twice."""
    llm, requests = provider([_thought_it_all_away(4096)])

    for _ in range(2):
        with pytest.raises(LLMError):
            await _review(llm)

    assert [r["max_tokens"] for r in requests] == [4096, BUDGET_RETRY_TOKENS, BUDGET_RETRY_TOKENS]


@pytest.mark.asyncio
async def test_budget_an_endpoint_rejected_since_still_wins(provider):
    llm, requests = provider([_thought_it_all_away(4096), _tool_reply(), _tool_reply()])

    await _review(llm)
    llm._budget_caps["thinker"] = 8000
    await _review(llm)

    assert requests[-1]["max_tokens"] == 8000


@pytest.mark.asyncio
async def test_caller_chosen_budget_is_left_alone(provider):
    llm, requests = provider(
        [_thought_it_all_away(4096), _tool_reply(), {"choices": [{"message": {"content": "{}"}}]}]
    )

    await _review(llm)
    await llm.complete([{"role": "user", "content": "short"}], json_mode=True, max_tokens=500)

    assert requests[-1]["max_tokens"] == 500
