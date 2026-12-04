"""Structured Grok retry deadlines must cool down the tier before the next call.

These tests fake every model transport; they never spawn a CLI or read auth.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from mira.config import LLMConfig
from mira.exceptions import LLMError
from mira.llm import tiered
from mira.llm.codex_cli import CodexCLIProvider
from mira.llm.grok_cli import GrokCLIProvider
from mira.llm.tiered import TieredProvider, is_health_failure


def error_envelope(kind: str | None, *, nested: bool, message: str) -> str:
    structured = {"message": message}
    if kind is not None:
        structured["error_kind"] = kind
    if nested:
        return json.dumps({"type": "error", "message": "Internal error: " + json.dumps(structured)})
    return json.dumps({"type": "error", **structured})


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("duration", ["300", None])
def test_structured_retry_deadline_is_a_provider_timeout(nested, duration):
    message = (
        f"Exceeded {duration}s headless retry deadline."
        if duration
        else "Exceeded headless retry deadline."
    )
    grok = GrokCLIProvider(LLMConfig(provider="grok-cli", model="grok-4.7"))
    payload = error_envelope("retry_deadline", nested=nested, message=message)
    with pytest.raises(LLMError) as error:
        grok._parse_output("fake prompt", payload, "", 1)
    assert error.value.code == "grok_timeout"
    assert is_health_failure(error.value)
    assert str(error.value.details["seconds"]) == (duration or "unknown")


@pytest.mark.parametrize(
    "payload",
    [
        error_envelope(
            "request_failed", nested=False, message="Exceeded 300s headless retry deadline."
        ),
        error_envelope(
            "request_failed", nested=True, message="Exceeded 300s headless retry deadline."
        ),
        error_envelope(None, nested=False, message="Exceeded 300s headless retry deadline."),
        json.dumps({"type": "error", "message": 'Internal error: {"error_kind":"retry_deadline"'}),
        json.dumps({"type": "result", "error_kind": "retry_deadline", "stopReason": "error"}),
    ],
)
def test_other_or_unstructured_errors_do_not_acquire_timeout_cooldown(payload):
    grok = GrokCLIProvider(LLMConfig(provider="grok-cli", model="grok-4.7"))
    with pytest.raises(LLMError) as error:
        grok._parse_output("fake prompt", payload, "", 1)
    assert error.value.code in {"grok_api_error", "grok_exit_failed"}
    assert not is_health_failure(error.value)


@pytest.mark.parametrize("nested", [False, True])
async def test_next_call_skips_deadline_grok_and_uses_healthy_codex(nested, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(tiered, "_cooldowns", {})
    monkeypatch.setattr(tiered, "_now", lambda: now[0])
    grok = GrokCLIProvider(LLMConfig(provider="grok-cli", model="grok-4.7"))
    codex = CodexCLIProvider(LLMConfig(provider="codex-cli", model="gpt-6.1-sol"))
    payload = error_envelope(
        "retry_deadline", nested=nested, message="Exceeded 300s headless retry deadline."
    )

    async def deadline(*_args, **_kwargs):
        return grok._parse_output("fake prompt", payload, "", 1)

    grok._run = AsyncMock(side_effect=deadline)
    codex._run = AsyncMock(return_value='{"comments": [], "summary": "ok"}')
    provider = TieredProvider([(grok.config, grok), (codex.config, codex)], cooldown_seconds=600)
    messages = [{"role": "user", "content": "fake review"}]
    for _ in range(2):
        assert json.loads(await provider.review(messages))["summary"] == "ok"
    assert grok._run.await_count == 1
    assert codex._run.await_count == 2
    assert provider.last_tier == "tier 2 (codex-cli:gpt-6.1-sol)"
    assert tiered.cooldown_remaining(grok.config) == 600
    now[0] += 601
    await provider.review(messages)
    assert grok._run.await_count == 2
    assert codex._run.await_count == 3
