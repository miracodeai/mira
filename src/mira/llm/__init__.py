"""LLM provider package — factory entry point."""

from __future__ import annotations

from mira.config import LLMConfig
from mira.llm import provider_profiles as profiles
from mira.llm.base import LLMProviderProtocol


def create_llm(config: LLMConfig) -> LLMProviderProtocol:
    """Create the appropriate LLM provider based on config.provider.

    Returns an instance satisfying LLMProviderProtocol. When ``config.failover``
    is non-empty, returns a ``TieredProvider`` that fails over from this provider
    through each failover entry in order.
    """
    if config.failover:
        from mira.llm.tiered import TieredProvider

        cap = config.failover_primary_max_retries
        primary = config.model_copy(
            update={"failover": [], "max_retries": min(config.max_retries, cap)}
        )
        chain = [primary]
        for index, tier in enumerate(config.failover):
            # Only the last tier keeps its full retry budget: every earlier one
            # has somewhere to fail over to.
            if index + 1 < len(config.failover):
                tier = tier.model_copy(update={"max_retries": min(tier.max_retries, cap)})
            chain.append(tier)
        return TieredProvider(
            [(tier, create_llm(tier)) for tier in chain],
            cooldown_seconds=config.failover_cooldown_seconds,
        )

    if config.provider == "bedrock":
        from mira.llm.bedrock import BedrockProvider

        return BedrockProvider(config)

    if config.provider in {"codex-cli", "codex_cli", "codex"}:
        from mira.llm.codex_cli import CodexCLIProvider

        return CodexCLIProvider(config)

    if config.provider in {"claude-cli", "claude_cli", "claude"}:
        from mira.llm.claude_cli import ClaudeCLIProvider

        return ClaudeCLIProvider(config)

    from mira.llm.grok_cli import PROVIDER_NAMES as GROK_PROVIDER_NAMES

    if config.provider in GROK_PROVIDER_NAMES:
        from mira.llm.grok_cli import GrokCLIProvider

        return GrokCLIProvider(config)

    profile = profiles.resolve(config.base_url)
    if config.api_style == "responses" and "responses" in profile.get("api_styles", []):
        from mira.llm.responses import ResponsesProvider

        return ResponsesProvider(config)

    # Default: OpenAI-compatible endpoint (OpenRouter, vLLM, Ollama, etc.)
    from mira.llm.provider import LLMProvider

    return LLMProvider(config)
