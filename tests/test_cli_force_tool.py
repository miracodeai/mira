"""CLI tool calls must accept the force_tool kwarg TieredProvider always passes."""

from unittest.mock import AsyncMock

import pytest

from mira.config import LLMConfig
from mira.llm.cli_base import CLIProviderBase
from mira.llm.tiered import TieredProvider


class _StubCLI(CLIProviderBase):
    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        self.prompts: list[str] = []

    async def _run(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return '{"ok": true}'


def _tools() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {"name": "submit_review", "parameters": {"type": "object"}},
        },
        {
            "type": "function",
            "function": {"name": "submit_walkthrough", "parameters": {"type": "object"}},
        },
    ]


@pytest.mark.asyncio
async def test_cli_complete_with_tools_accepts_force_tool():
    provider = _StubCLI(LLMConfig(provider="claude-cli", model="claude-sonnet-5-5"))
    result = await provider.complete_with_tools(
        [{"role": "user", "content": "review this"}],
        tools=_tools(),
        force_tool="submit_walkthrough",
    )
    assert result == '{"ok": true}'
    assert "arguments for `submit_walkthrough`" in provider.prompts[0]
    assert "arguments for `submit_review`" not in provider.prompts[0]


@pytest.mark.asyncio
async def test_tiered_provider_passes_force_tool_to_cli():
    """The production crash: TieredProvider always forwards force_tool."""
    stub = _StubCLI(LLMConfig(provider="claude-cli", model="claude-sonnet-5-5"))
    tiered = TieredProvider([(stub.config, stub)], cooldown_seconds=600)
    result = await tiered.complete_with_tools(
        [{"role": "user", "content": "review this"}],
        tools=_tools(),
        force_tool="submit_review",
    )
    assert result == '{"ok": true}'
    assert "arguments for `submit_review`" in stub.prompts[0]
    assert tiered.last_tier == "tier 1 (claude-cli:claude-sonnet-5-5)"


@pytest.mark.asyncio
async def test_force_tool_none_still_uses_the_first_tool():
    provider = _StubCLI(LLMConfig(provider="claude-cli", model="claude-sonnet-5-5"))
    await provider.complete_with_tools(
        [{"role": "user", "content": "review this"}],
        tools=_tools(),
        force_tool=None,
    )
    assert "arguments for `submit_review`" in provider.prompts[0]
