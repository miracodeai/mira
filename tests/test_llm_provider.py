"""Tests for LLM provider wrapper (OpenRouter via httpx)."""

from __future__ import annotations

import copy
import json
import logging
import os
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from mira.config import LLMConfig
from mira.exceptions import LLMError, NonRetriableLLMError
from mira.llm import create_llm
from mira.llm.provider import LLMProvider
from mira.llm.utils import _JSON_HINT

# Set a dummy API key for tests so _get_api_key() doesn't fail
os.environ.setdefault("OPENROUTER_API_KEY", "test-key-for-unit-tests")


def _make_response_json(content: str = "response", usage: dict | None = None) -> dict:
    """Create a mock OpenRouter API response dict."""
    resp = {
        "choices": [
            {
                "message": {
                    "content": content,
                },
            }
        ],
    }
    if usage is not None:
        resp["usage"] = usage
    return resp


def _make_tool_response_json(arguments: str, usage: dict | None = None) -> dict:
    """Create a mock OpenRouter API response with a tool call."""
    resp = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "function": {
                                "name": "submit_review",
                                "arguments": arguments,
                            }
                        }
                    ],
                },
            }
        ],
    }
    if usage is not None:
        resp["usage"] = usage
    return resp


def _mock_httpx_response(data: dict, status_code: int = 200):
    """Create a mock httpx.Response."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = data
    resp.text = json.dumps(data)
    return resp


class TestLLMProviderInit:
    def test_default_config(self):
        config = LLMConfig()
        provider = LLMProvider(config)
        assert provider.config.model == "anthropic/claude-sonnet-4-6"
        assert provider.total_prompt_tokens == 0
        assert provider.total_completion_tokens == 0


class TestPerCallTemperatureOmission:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("retry_kind", ["reasoning_rejected", "budget_exhausted"])
    @pytest.mark.parametrize("omit_temperature", [False, True])
    async def test_chat_retry_preserves_temperature_policy(
        self, monkeypatch, retry_kind, omit_temperature
    ):
        provider = LLMProvider(
            LLMConfig(model="test-model", api_key_env="", reasoning_effort="low", max_tokens=4096)
        )
        provider.profile = {
            **provider.profile,
            "reasoning_on_payload": {"thinking": {"type": "enabled"}},
            "reasoning_off_payload": {"thinking": {"type": "disabled"}, "temperature": 0.7},
        }
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                if retry_kind == "reasoning_rejected":
                    return httpx.Response(400, json={"error": "reasoning unsupported"})
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"finish_reason": "length", "message": {"content": ""}}],
                        "usage": {
                            "completion_tokens": 4096,
                            "completion_tokens_details": {"reasoning_tokens": 4000},
                        },
                    },
                )
            return httpx.Response(200, json=_make_response_json("ok"))

        client_class = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kwargs: client_class(transport=httpx.MockTransport(respond), **kwargs),
        )
        assert (
            await provider.complete(
                [{"role": "user", "content": "Hello"}],
                temperature=0.3,
                omit_temperature=omit_temperature,
            )
            == "ok"
        )
        initial, retried = requests
        assert initial["reasoning_effort"] == "low"
        assert "temperature" not in initial
        assert "reasoning_effort" not in retried
        assert retried["thinking"] == {"type": "disabled"}
        if omit_temperature:
            assert "temperature" not in retried
        else:
            assert retried["temperature"] == (0.3 if retry_kind == "reasoning_rejected" else 0.7)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("api_style", ["chat", "responses"])
    @pytest.mark.parametrize("effort", [None, "off", "low"])
    async def test_profile_cannot_reinsert_explicitly_omitted_temperature(
        self, tmp_path, monkeypatch, api_style, effort
    ):
        from mira.llm import provider_profiles

        off_payload = (
            {"thinking": {"type": "disabled"}}
            if api_style == "chat"
            else {"reasoning": {"effort": "none"}}
        )
        off_key = (
            "reasoning_off_payload" if api_style == "chat" else "reasoning_off_payload_responses"
        )
        profile_path = tmp_path / "providers.json"
        profile_path.write_text(
            json.dumps(
                {
                    "fixture": {
                        "base_url": "https://fixture.invalid/v1",
                        off_key: {**off_payload, "temperature": 0.7},
                    }
                }
            )
        )
        monkeypatch.setenv("MIRA_PROVIDERS_JSON_PATH", str(profile_path))
        seen = []

        def respond(request):
            seen.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "ok"}}],
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "ok"}],
                        }
                    ],
                },
            )

        client_class = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: client_class(transport=httpx.MockTransport(respond), **kw),
        )
        provider_profiles._load.cache_clear()
        try:
            config = LLMConfig(
                model="test-model",
                base_url="https://fixture.invalid/v1",
                api_key_env="",
                api_style=api_style,
                reasoning_effort=effort,
            )
            provider = create_llm(config)
            await provider.complete([{"role": "user", "content": "Hello"}], omit_temperature=True)
            await provider.complete([{"role": "user", "content": "Hello"}], temperature=0.3)
            assert "temperature" not in seen[0]
            if effort == "low":
                assert all("temperature" not in body for body in seen)
                for body in seen:
                    assert (
                        body.get("reasoning_effort") == "low"
                        if api_style == "chat"
                        else body.get("reasoning") == {"effort": "low"}
                    )
            else:
                assert all(all(body.get(k) == v for k, v in off_payload.items()) for body in seen)
                assert seen[1]["temperature"] == 0.7
            assert config.reasoning_effort == effort
        finally:
            provider_profiles._load.cache_clear()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("api_style", ["chat", "responses"])
    @pytest.mark.parametrize("effort", [None, "low"])
    async def test_omission_does_not_leak_into_other_calls_or_change_effort(
        self, monkeypatch, api_style, effort
    ):
        seen = []

        def respond(request):
            seen.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "ok"}}],
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "ok"}],
                        }
                    ],
                },
            )

        client_class = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: client_class(transport=httpx.MockTransport(respond), **kw),
        )
        config = LLMConfig(
            model="test-model",
            api_style=api_style,
            api_key_env="",
            reasoning_effort=effort,
            indexing_temperature="omit",
        )
        provider = create_llm(config)
        messages = [{"role": "user", "content": "Hello"}]
        await provider.complete(messages, omit_temperature=True)
        await provider.complete(messages)
        await provider.complete(messages, temperature=0.3)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "submit_review",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        await provider.complete_with_tools(messages, tools)
        await provider.complete_agentic(messages, tools)
        assert "temperature" not in seen[0]
        if effort:
            for body in seen:
                assert "temperature" not in body
                assert (
                    body.get("reasoning_effort") == "low"
                    if api_style == "chat"
                    else body.get("reasoning") == {"effort": "low"}
                )
        else:
            assert [body["temperature"] for body in seen[1:]] == [0.2, 0.3, 0.2, 0.2]
        assert config.temperature == 0.2
        assert config.reasoning_effort == effort

    @pytest.mark.asyncio
    @pytest.mark.parametrize("api_style", ["chat", "responses"])
    @pytest.mark.parametrize("status", [400, 503])
    async def test_omission_survives_existing_retry_and_fallback_rules(
        self, monkeypatch, api_style, status
    ):
        seen = []

        def respond(request):
            body = json.loads(request.content)
            seen.append(body)
            if body["model"] == "primary":
                return httpx.Response(status, json={"error": {"message": "synthetic failure"}})
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "ok"}}],
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "ok"}],
                        }
                    ],
                },
            )

        client_class = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: client_class(transport=httpx.MockTransport(respond), **kw),
        )
        provider = create_llm(
            LLMConfig(
                model="primary",
                fallback_model="backup",
                api_style=api_style,
                api_key_env="",
                max_retries=2,
                retry_min_wait=0,
                retry_max_wait=0,
            )
        )
        if status == 400:
            with pytest.raises(NonRetriableLLMError):
                await provider.complete(
                    [{"role": "user", "content": "Hello"}], omit_temperature=True
                )
            assert [body["model"] for body in seen] == ["primary"]
        else:
            assert (
                await provider.complete(
                    [{"role": "user", "content": "Hello"}], omit_temperature=True
                )
                == "ok"
            )
            assert [body["model"] for body in seen] == ["primary", "primary", "backup"]
        assert all("temperature" not in body for body in seen)


class TestComplete:
    @pytest.mark.asyncio
    async def test_successful_completion(self):
        config = LLMConfig(model="test-model")
        provider = LLMProvider(config)

        mock_resp = _mock_httpx_response(
            _make_response_json("hello", {"prompt_tokens": 10, "completion_tokens": 5})
        )

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await provider.complete([{"role": "user", "content": "hi"}])

        assert result == "hello"
        assert provider.total_prompt_tokens == 10
        assert provider.total_completion_tokens == 5

    @pytest.mark.asyncio
    async def test_json_mode_passes_response_format(self):
        config = LLMConfig(model="test-model")
        provider = LLMProvider(config)

        mock_resp = _mock_httpx_response(_make_response_json("{}"))

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            await provider.complete([{"role": "user", "content": "hi"}], json_mode=True)

            call_kwargs = mock_client.post.call_args
            body = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
            assert body["response_format"] == {"type": "json_object"}

    @pytest.mark.asyncio
    async def test_json_mode_injects_hint_into_user_content(self):
        config = LLMConfig(model="test-model")
        provider = LLMProvider(config)

        mock_resp = _mock_httpx_response(_make_response_json("{}"))

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            await provider.complete([{"role": "user", "content": "hi"}], json_mode=True)

            call_kwargs = mock_client.post.call_args
            body = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
            user = body["messages"][-1]
            assert user["role"] == "user"
            assert user["content"].startswith("hi")
            assert _JSON_HINT in user["content"]

    @pytest.mark.asyncio
    async def test_json_mode_does_not_mutate_caller_messages(self):
        config = LLMConfig(model="test-model")
        provider = LLMProvider(config)

        mock_resp = _mock_httpx_response(_make_response_json("{}"))
        messages = [
            {"role": "system", "content": "Respond in JSON."},
            {"role": "user", "content": "hi"},
        ]

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            await provider.complete(messages, json_mode=True)

        assert messages == [
            {"role": "system", "content": "Respond in JSON."},
            {"role": "user", "content": "hi"},
        ]

    @pytest.mark.asyncio
    async def test_json_mode_system_only_json_gets_separate_user_hint(self):
        config = LLMConfig(model="test-model")
        provider = LLMProvider(config)

        mock_resp = _mock_httpx_response(_make_response_json("{}"))

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            await provider.complete(
                [{"role": "system", "content": "Respond in JSON."}], json_mode=True
            )

            call_kwargs = mock_client.post.call_args
            body = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
            assert body["messages"][0] == {"role": "system", "content": "Respond in JSON."}
            assert body["messages"][-1] == {"role": "user", "content": _JSON_HINT}

    @pytest.mark.asyncio
    async def test_non_json_mode_no_response_format(self):
        config = LLMConfig(model="test-model")
        provider = LLMProvider(config)

        mock_resp = _mock_httpx_response(_make_response_json("text"))

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            await provider.complete([{"role": "user", "content": "hi"}], json_mode=False)

            call_kwargs = mock_client.post.call_args
            body = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
            assert "response_format" not in body
            assert body["messages"] == [{"role": "user", "content": "hi"}]

    @pytest.mark.asyncio
    async def test_reasoning_effort_sets_reasoning_and_drops_temperature(self):
        config = LLMConfig(model="test-model", reasoning_effort="high")
        provider = LLMProvider(config)

        mock_resp = _mock_httpx_response(_make_response_json("ok"))

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            await provider.complete([{"role": "user", "content": "hi"}])

            call_kwargs = mock_client.post.call_args
            body = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
            assert body["reasoning_effort"] == "high"
            assert "reasoning" not in body
            # Anthropic rejects a custom temperature while thinking — we drop it.
            assert "temperature" not in body

    @pytest.mark.asyncio
    async def test_max_effort_maps_to_xhigh_on_openrouter(self):
        # OpenRouter rejects "max"; "xhigh" is its equivalent top level.
        config = LLMConfig(model="test-model", reasoning_effort="max")
        provider = LLMProvider(config)
        mock_resp = _mock_httpx_response(_make_response_json("ok"))

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            await provider.complete([{"role": "user", "content": "hi"}])
            body = mock_client.post.call_args.kwargs["json"]
            assert body["reasoning_effort"] == "xhigh"

    @pytest.mark.asyncio
    async def test_max_effort_passes_through_on_non_openrouter(self):
        # DeepSeek's native API accepts "max" verbatim.
        config = LLMConfig(
            model="deepseek-reasoner",
            reasoning_effort="max",
            base_url="https://api.deepseek.com/v1",
        )
        provider = LLMProvider(config)
        mock_resp = _mock_httpx_response(_make_response_json("ok"))

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            await provider.complete([{"role": "user", "content": "hi"}])
            body = mock_client.post.call_args.kwargs["json"]
            assert body["reasoning_effort"] == "max"
            assert body["thinking"] == {"type": "enabled"}

    @pytest.mark.parametrize(
        ("effort", "expected"),
        [
            ("low", "low"),
            ("medium", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", "xhigh"),
        ],
    )
    @pytest.mark.asyncio
    async def test_all_effort_levels_map_on_openrouter(self, effort, expected):
        config = LLMConfig(model="test-model", reasoning_effort=effort)
        provider = LLMProvider(config)
        mock_resp = _mock_httpx_response(_make_response_json("ok"))
        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            client = AsyncMock()
            client.post = AsyncMock(return_value=mock_resp)
            client.__aenter__ = AsyncMock(return_value=client)
            client.__aexit__ = AsyncMock(return_value=False)
            cls.return_value = client
            await provider.complete([{"role": "user", "content": "hi"}])
            body = client.post.call_args.kwargs["json"]
            assert body["reasoning_effort"] == expected
            assert "temperature" not in body

    @pytest.mark.asyncio
    async def test_reasoning_off_sends_no_effort_and_keeps_temperature(self):
        # The default endpoint is OpenRouter, where "off" is an explicit
        # ``reasoning: {"enabled": false}`` because thinking models think by
        # default there; the effort field itself is never sent.
        for effort in (None, "off"):
            config = LLMConfig(model="test-model", reasoning_effort=effort)
            provider = LLMProvider(config)

            mock_resp = _mock_httpx_response(_make_response_json("ok"))

            with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
                mock_client = AsyncMock()
                mock_client.post = AsyncMock(return_value=mock_resp)
                mock_client.__aenter__ = AsyncMock(return_value=mock_client)
                mock_client.__aexit__ = AsyncMock(return_value=False)
                mock_client_cls.return_value = mock_client

                await provider.complete([{"role": "user", "content": "hi"}])

                call_kwargs = mock_client.post.call_args
                body = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
                assert "reasoning_effort" not in body
                assert body["reasoning"] == {"enabled": False}
                assert "temperature" in body

    @pytest.mark.asyncio
    async def test_no_usage_tracked_when_missing(self):
        config = LLMConfig(model="test-model")
        provider = LLMProvider(config)

        mock_resp = _mock_httpx_response(_make_response_json("ok"))

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            await provider.complete([{"role": "user", "content": "hi"}])

        assert provider.total_prompt_tokens == 0
        assert provider.total_completion_tokens == 0

    @pytest.mark.asyncio
    async def test_primary_failure_with_fallback(self):
        config = LLMConfig(model="primary", fallback_model="fallback")
        provider = LLMProvider(config)

        call_count = 0

        async def _side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            body = kwargs.get("json", {})
            if body.get("model") == "primary":
                return _mock_httpx_response({}, status_code=500)
            return _mock_httpx_response(_make_response_json("fallback ok"))

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(side_effect=_side_effect)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await provider.complete([{"role": "user", "content": "hi"}])

        assert result == "fallback ok"

    @pytest.mark.asyncio
    async def test_primary_failure_no_fallback_raises(self):
        config = LLMConfig(model="primary", fallback_model=None)
        provider = LLMProvider(config)

        mock_resp = _mock_httpx_response({}, status_code=500)

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with pytest.raises(LLMError, match="LLM completion failed"):
                await provider.complete([{"role": "user", "content": "hi"}])

    @pytest.mark.asyncio
    async def test_both_models_fail_raises(self):
        config = LLMConfig(model="primary", fallback_model="fallback")
        provider = LLMProvider(config)

        mock_resp = _mock_httpx_response({}, status_code=500)

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with pytest.raises(LLMError, match="Both primary.*and fallback.*failed"):
                await provider.complete([{"role": "user", "content": "hi"}])

    @pytest.mark.asyncio
    async def test_empty_content_raises_after_retries(self):
        config = LLMConfig(model="test-model", max_retries=2, retry_min_wait=0, retry_max_wait=0)
        provider = LLMProvider(config)

        resp_data = {"choices": [{"message": {"content": None}}]}
        mock_resp = _mock_httpx_response(resp_data)

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with pytest.raises(LLMError) as error:
                await provider.complete([{"role": "user", "content": "hi"}])

        assert error.value.code == "completion_failed"
        assert isinstance(error.value.__cause__, LLMError)
        assert error.value.__cause__.code == "empty_response"
        assert mock_client.post.await_count == 2

    @pytest.mark.asyncio
    async def test_config_timeout_passed_to_httpx(self):
        config = LLMConfig(model="test-model", request_timeout=300)
        provider = LLMProvider(config)

        mock_resp = _mock_httpx_response(_make_response_json("ok"))

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            await provider.complete([{"role": "user", "content": "hi"}])

            assert mock_client_cls.call_args.kwargs["timeout"] == 300

    @pytest.mark.asyncio
    async def test_config_retries_count(self):
        config = LLMConfig(
            model="test-model",
            max_retries=5,
            retry_min_wait=0,
            retry_max_wait=0,
        )
        provider = LLMProvider(config)

        mock_resp = _mock_httpx_response({}, status_code=500)

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with pytest.raises(LLMError):
                await provider.complete([{"role": "user", "content": "hi"}])

            assert mock_client.post.call_count == 5

    @pytest.mark.asyncio
    async def test_4xx_raises_non_retriable_error(self):
        """4xx errors (except 429) raise NonRetriableLLMError and skip retry."""
        config = LLMConfig(
            model="test-model",
            max_retries=5,
            retry_min_wait=0,
            retry_max_wait=0,
        )
        provider = LLMProvider(config)

        mock_resp = _mock_httpx_response({}, status_code=400)

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with pytest.raises(NonRetriableLLMError):
                await provider.complete([{"role": "user", "content": "hi"}])

            # Non-retriable: only 1 attempt, no retries
            assert mock_client.post.call_count == 1

    @pytest.mark.asyncio
    async def test_429_raises_retriable_error(self):
        """429 (rate limit) raises LLMError and retries."""
        config = LLMConfig(
            model="test-model",
            max_retries=3,
            retry_min_wait=0,
            retry_max_wait=0,
        )
        provider = LLMProvider(config)

        mock_resp = _mock_httpx_response({}, status_code=429)

        with patch("mira.llm.provider.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with pytest.raises(LLMError):
                await provider.complete([{"role": "user", "content": "hi"}])

            # Retriable: 3 attempts
            assert mock_client.post.call_count == 3


class TestCountTokens:
    def test_heuristic_count(self):
        config = LLMConfig(model="test-model")
        provider = LLMProvider(config)
        count = provider.count_tokens("hello world test")
        # ~4 chars per token heuristic
        assert count == len("hello world test") // 4


class TestUsageProperty:
    def test_usage_aggregation(self):
        config = LLMConfig(model="test-model")
        provider = LLMProvider(config)
        provider.total_prompt_tokens = 100
        provider.total_completion_tokens = 50

        usage = provider.usage
        assert usage["prompt_tokens"] == 100
        assert usage["completion_tokens"] == 50
        assert usage["total_tokens"] == 150


class TestStripModelPrefix:
    """Tests for _strip_model_prefix — provider prefix stripping for non-OpenRouter endpoints."""

    def test_openrouter_url_strips_openrouter_prefix(self):
        from mira.llm.provider import _strip_model_prefix

        result = _strip_model_prefix("openrouter/deepseek-r1", "https://openrouter.ai/api/v1")
        assert result == "deepseek-r1"

    def test_openrouter_url_preserves_non_openrouter_prefix(self):
        from mira.llm.provider import _strip_model_prefix

        result = _strip_model_prefix("anthropic/claude-sonnet-4-6", "https://openrouter.ai/api/v1")
        assert result == "anthropic/claude-sonnet-4-6"

    def test_openrouter_url_preserves_model_without_prefix(self):
        from mira.llm.provider import _strip_model_prefix

        result = _strip_model_prefix("gpt-4o", "https://openrouter.ai/api/v1")
        assert result == "gpt-4o"

    def test_non_openrouter_url_strips_provider_prefix(self):
        from mira.llm.provider import _strip_model_prefix

        result = _strip_model_prefix("minimax/MiniMax-M2.7", "https://api.minimax.io/v1")
        assert result == "MiniMax-M2.7"

    def test_non_openrouter_url_strips_anthropic_prefix(self):
        from mira.llm.provider import _strip_model_prefix

        result = _strip_model_prefix("anthropic/claude-sonnet-4-6", "https://api.anthropic.com/v1")
        assert result == "claude-sonnet-4-6"

    def test_non_openrouter_url_preserves_model_without_prefix(self):
        from mira.llm.provider import _strip_model_prefix

        result = _strip_model_prefix("gpt-4o", "https://api.openai.com/v1")
        assert result == "gpt-4o"

    def test_non_openrouter_url_local_ollama(self):
        from mira.llm.provider import _strip_model_prefix

        result = _strip_model_prefix("llama3.1:latest", "http://localhost:11434/v1")
        assert result == "llama3.1:latest"


class TestProfileHeaders:
    """Provider-specific headers come from the matched profile, not hardcoding."""

    def test_openrouter_adds_ranking_headers(self):
        provider = LLMProvider(LLMConfig(model="m"))  # default base_url = openrouter
        headers = provider._build_headers()
        assert headers["HTTP-Referer"] == "https://github.com/miracodeai/mira"
        assert headers["X-Title"] == "Mira Code Reviewer"

    def test_other_endpoint_has_no_ranking_headers(self):
        provider = LLMProvider(LLMConfig(model="m", base_url="https://api.groq.com/openai/v1"))
        headers = provider._build_headers()
        assert "HTTP-Referer" not in headers
        assert "X-Title" not in headers
        assert headers["Authorization"].startswith("Bearer ")


class TestToolChoiceFallback:
    """#82: thinking models (deepseek) 400 on a forced tool_choice; retry
    with "auto" rather than failing the review."""

    _TOOL = {"type": "function", "function": {"name": "submit_review", "parameters": {}}}

    def _client(self, responses):
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=responses)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        return mock_client

    @pytest.mark.asyncio
    async def test_retries_with_auto_on_tool_choice_400(self):
        provider = LLMProvider(LLMConfig(model="deepseek/deepseek-v4-pro"))
        rejected = _mock_httpx_response(
            {"error": {"message": "thinking mode does not support this tool_choice"}},
            status_code=400,
        )
        ok = _mock_httpx_response(_make_tool_response_json('{"comments": []}'))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            cls.return_value = self._client([rejected, ok])
            result = await provider.complete_with_tools(
                [{"role": "user", "content": "hi"}], tools=[self._TOOL]
            )
            n_posts = len(cls.return_value.post.call_args_list)

        assert result == '{"comments": []}'
        assert n_posts == 2  # forced 400'd, then the auto retry
        assert "deepseek/deepseek-v4-pro" in provider._no_forced_tool_choice

    @pytest.mark.asyncio
    async def test_remembered_model_skips_forced_attempt(self):
        provider = LLMProvider(LLMConfig(model="deepseek/deepseek-v4-pro"))
        provider._no_forced_tool_choice.add("deepseek/deepseek-v4-pro")
        ok = _mock_httpx_response(_make_tool_response_json('{"comments": []}'))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            cls.return_value = self._client([ok])
            await provider.complete_with_tools(
                [{"role": "user", "content": "hi"}], tools=[self._TOOL]
            )
            posts = cls.return_value.post.call_args_list

        assert len(posts) == 1  # straight to auto, no wasted forced attempt
        assert posts[0].kwargs["json"]["tool_choice"] == "auto"

    @pytest.mark.asyncio
    async def test_unrelated_400_does_not_trigger_auto_fallback(self):
        # A non-tool_choice 400 should error out, not flip the model to auto.
        provider = LLMProvider(LLMConfig(model="anthropic/claude-sonnet-4-6"))
        err = _mock_httpx_response(
            {"error": {"message": "context length exceeded"}}, status_code=400
        )
        client = AsyncMock()
        client.post = AsyncMock(return_value=err)
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch("mira.llm.provider.httpx.AsyncClient", return_value=client),
            pytest.raises(LLMError),
        ):
            await provider.complete_with_tools(
                [{"role": "user", "content": "hi"}], tools=[self._TOOL]
            )
        assert "anthropic/claude-sonnet-4-6" not in provider._no_forced_tool_choice


class TestReasoningFallback:
    """Thinking mode is opt-in and applied to whatever model is selected; a
    model/endpoint that rejects a reasoning effort must degrade to a normal
    review, not fail it."""

    _TOOL = {"type": "function", "function": {"name": "submit_review", "parameters": {}}}

    def _client(self, responses):
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=responses)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        return mock_client

    @pytest.mark.asyncio
    async def test_retries_without_reasoning_on_400(self):
        provider = LLMProvider(LLMConfig(model="some/model", reasoning_effort="high"))
        rejected = _mock_httpx_response(
            {"error": {"message": "reasoning_effort: Invalid option"}}, status_code=400
        )
        ok = _mock_httpx_response(_make_tool_response_json('{"comments": []}'))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            cls.return_value = self._client([rejected, ok])
            result = await provider.complete_with_tools(
                [{"role": "user", "content": "hi"}], tools=[self._TOOL]
            )
            posts = cls.return_value.post.call_args_list

        assert result == '{"comments": []}'
        assert len(posts) == 2  # reasoning 400'd, then retried without it
        assert "reasoning" not in posts[1].kwargs["json"]
        assert "reasoning_effort" not in posts[1].kwargs["json"]
        assert "some/model" in provider._no_reasoning

    @pytest.mark.asyncio
    async def test_remembered_model_skips_reasoning(self):
        provider = LLMProvider(LLMConfig(model="some/model", reasoning_effort="high"))
        provider._no_reasoning.add("some/model")
        ok = _mock_httpx_response(_make_tool_response_json('{"comments": []}'))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            cls.return_value = self._client([ok])
            await provider.complete_with_tools(
                [{"role": "user", "content": "hi"}], tools=[self._TOOL]
            )
            posts = cls.return_value.post.call_args_list

        assert len(posts) == 1  # no wasted reasoning attempt
        assert "reasoning" not in posts[0].kwargs["json"]
        assert "reasoning_effort" not in posts[0].kwargs["json"]


class TestReasoningOffPayload:
    """``off`` must actively disable thinking on endpoints that think by
    default (DeepSeek), not merely omit the field."""

    _TOOL = {"type": "function", "function": {"name": "submit_review", "parameters": {}}}

    def _client(self, responses):
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=responses)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        return mock_client

    @pytest.mark.asyncio
    async def test_deepseek_off_sends_explicit_disable(self):
        provider = LLMProvider(
            LLMConfig(model="deepseek-v4-pro", base_url="https://api.deepseek.com/v1")
        )
        ok = _mock_httpx_response(_make_tool_response_json('{"comments": []}'))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            cls.return_value = self._client([ok])
            await provider.complete_with_tools(
                [{"role": "user", "content": "hi"}], tools=[self._TOOL]
            )
            sent = cls.return_value.post.call_args_list[0].kwargs["json"]

        assert sent["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in sent
        assert "reasoning" not in sent

    @pytest.mark.asyncio
    async def test_other_endpoint_off_omits_thinking(self):
        provider = LLMProvider(LLMConfig(model="some/model"))  # default base_url
        ok = _mock_httpx_response(_make_tool_response_json('{"comments": []}'))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            cls.return_value = self._client([ok])
            await provider.complete_with_tools(
                [{"role": "user", "content": "hi"}], tools=[self._TOOL]
            )
            sent = cls.return_value.post.call_args_list[0].kwargs["json"]

        assert "thinking" not in sent

    @pytest.mark.asyncio
    async def test_reasoning_level_still_sends_effort(self):
        provider = LLMProvider(
            LLMConfig(
                model="deepseek-v4-pro",
                base_url="https://api.deepseek.com/v1",
                reasoning_effort="high",
            )
        )
        ok = _mock_httpx_response(_make_tool_response_json('{"comments": []}'))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            cls.return_value = self._client([ok])
            await provider.complete_with_tools(
                [{"role": "user", "content": "hi"}], tools=[self._TOOL]
            )
            sent = cls.return_value.post.call_args_list[0].kwargs["json"]

        assert sent["reasoning_effort"] == "high"
        assert sent["thinking"] == {"type": "enabled"}
        assert "reasoning" not in sent

    @pytest.mark.parametrize(
        ("effort", "expected"),
        [
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
            ("xhigh", "high"),
            ("max", "max"),
        ],
    )
    @pytest.mark.asyncio
    async def test_deepseek_chat_maps_effort_levels(self, effort, expected):
        provider = LLMProvider(
            LLMConfig(
                model="deepseek-v4-pro",
                base_url="https://api.deepseek.com/v1",
                reasoning_effort=effort,
            )
        )
        ok = _mock_httpx_response(_make_tool_response_json('{"comments": []}'))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            cls.return_value = self._client([ok])
            await provider.complete_with_tools(
                [{"role": "user", "content": "hi"}], tools=[self._TOOL]
            )
            sent = cls.return_value.post.call_args_list[0].kwargs["json"]

        assert sent["thinking"] == {"type": "enabled"}
        assert sent["reasoning_effort"] == expected

    @pytest.mark.asyncio
    async def test_deepseek_reasoning_rejection_reapplies_off_payload(self):
        provider = LLMProvider(
            LLMConfig(
                model="deepseek-v4-pro",
                base_url="https://api.deepseek.com/v1",
                reasoning_effort="high",
            )
        )
        rejected = _mock_httpx_response(
            {"error": {"message": "reasoning_effort: Invalid option"}}, status_code=400
        )
        ok = _mock_httpx_response(_make_tool_response_json('{"comments": []}'))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            cls.return_value = self._client([rejected, ok])
            await provider.complete_with_tools(
                [{"role": "user", "content": "hi"}], tools=[self._TOOL]
            )
            posts = cls.return_value.post.call_args_list

        retried = posts[1].kwargs["json"]
        assert "reasoning_effort" not in retried
        assert retried["thinking"] == {"type": "disabled"}


class TestOutputTokenField:
    """OpenAI proper needs max_completion_tokens; compatible endpoints keep
    the max_tokens field they document."""

    @pytest.mark.asyncio
    async def test_openai_chat_uses_max_completion_tokens(self):
        provider = LLMProvider(LLMConfig(model="gpt-5.2", base_url="https://api.openai.com/v1"))
        ok = _mock_httpx_response(_make_response_json("ok"))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            client = AsyncMock()
            client.post = AsyncMock(return_value=ok)
            client.__aenter__ = AsyncMock(return_value=client)
            client.__aexit__ = AsyncMock(return_value=False)
            cls.return_value = client
            await provider.complete([{"role": "user", "content": "hi"}], json_mode=False)

        sent = client.post.call_args.kwargs["json"]
        assert sent["max_completion_tokens"] == provider.config.max_tokens
        assert "max_tokens" not in sent

    @pytest.mark.asyncio
    async def test_compatible_endpoint_keeps_max_tokens(self):
        provider = LLMProvider(LLMConfig(model="some-model", base_url="https://llm.example/v1"))
        ok = _mock_httpx_response(_make_response_json("ok"))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            client = AsyncMock()
            client.post = AsyncMock(return_value=ok)
            client.__aenter__ = AsyncMock(return_value=client)
            client.__aexit__ = AsyncMock(return_value=False)
            cls.return_value = client
            await provider.complete([{"role": "user", "content": "hi"}], json_mode=False)

        sent = client.post.call_args.kwargs["json"]
        assert sent["max_tokens"] == provider.config.max_tokens
        assert "max_completion_tokens" not in sent


class TestResponseDiagnostics:
    """``no_tool_call`` must carry the response shape on the error, not discard
    it — counts only, never reasoning text."""

    _TOOL = {"type": "function", "function": {"name": "submit_review", "parameters": {}}}

    def _client(self, responses):
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=responses)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        return mock_client

    @pytest.mark.asyncio
    async def test_empty_response_reports_finish_reason_and_usage(self):
        # max_retries=1: no_tool_call is retriable, so keep the test to one call.
        # max_tokens=4096: below the retry budget, so the cut-off reply is
        # retried once with the larger one and the diagnostic is still carried.
        provider = LLMProvider(LLMConfig(model="m", max_retries=1, max_tokens=4096))
        empty = _mock_httpx_response(
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "content": None,
                            "reasoning_content": "x" * 50,
                            "tool_calls": None,
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 65536,
                    "completion_tokens_details": {"reasoning_tokens": 65530},
                },
            }
        )

        with (
            patch("mira.llm.provider.httpx.AsyncClient") as cls,
            pytest.raises(LLMError) as excinfo,
        ):
            # A reply cut off at the budget is retried once with a larger one;
            # the model exhausts that too, and the diagnostic is still carried.
            client = self._client([empty, empty])
            cls.return_value = client
            await provider.complete_with_tools(
                [{"role": "user", "content": "hi"}], tools=[self._TOOL]
            )

        assert client.post.await_count == 2
        message = str(excinfo.value)
        assert "finish_reason=length" in message
        assert "reasoning_len=50" in message
        assert "reasoning_tokens=65530" in message
        assert "x" * 50 not in message  # reasoning text never appears

    @pytest.mark.asyncio
    async def test_transport_error_is_logged_and_propagated(self, caplog):
        provider = LLMProvider(LLMConfig(model="m", max_retries=1))
        client = AsyncMock()
        client.post = AsyncMock(side_effect=httpx.ReadError("connection dropped"))
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with (
            caplog.at_level(logging.WARNING, logger="mira.llm.provider"),
            patch("mira.llm.provider.httpx.AsyncClient", return_value=client),
            pytest.raises(LLMError),
        ):
            await provider.complete_with_tools(
                [{"role": "user", "content": "hi"}], tools=[self._TOOL]
            )

        log = "\n".join(r.getMessage() for r in caplog.records)
        assert "transport error" in log
        assert "ReadError" in log


class TestDeprecatedTemperature:
    """Claude models that deprecate ``temperature`` must be retried without it.

    Self-critique and summary regeneration send ``temperature=0`` with thinking
    off, so the reasoning path does not drop the field for them.
    """

    _TOOL = {"type": "function", "function": {"name": "submit_review", "parameters": {}}}

    def _client(self, responses):
        # The provider mutates one body dict across retries, so the recorded
        # json has to be a copy taken at post time.
        sent: list[dict] = []

        async def post(*_args, **kwargs):
            sent.append(copy.deepcopy(kwargs["json"]))
            return responses.pop(0)

        mock_client = AsyncMock()
        mock_client.post = post
        mock_client.sent = sent
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        return mock_client

    def _provider(self) -> LLMProvider:
        return LLMProvider(LLMConfig(model="claude-sonnet-5-5", reasoning_effort="off"))

    @pytest.mark.asyncio
    async def test_retries_without_temperature_when_deprecated(self):
        provider = self._provider()
        rejected = _mock_httpx_response(
            {"error": {"message": "`temperature` is deprecated for this model."}},
            status_code=400,
        )
        ok = _mock_httpx_response(_make_response_json("summary"))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            client = self._client([rejected, ok])
            cls.return_value = client
            result = await provider.complete(
                [{"role": "user", "content": "hi"}],
                json_mode=False,
                temperature=0.0,
            )

        assert result == "summary"
        assert client.sent[0]["temperature"] == 0.0
        assert "temperature" not in client.sent[1]
        assert "claude-sonnet-5-5" in provider._no_temperature

    @pytest.mark.asyncio
    async def test_remembered_model_omits_temperature(self):
        provider = self._provider()
        provider._no_temperature.add("claude-sonnet-5-5")
        ok = _mock_httpx_response(_make_response_json("summary"))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            client = self._client([ok])
            cls.return_value = client
            await provider.complete(
                [{"role": "user", "content": "hi"}],
                json_mode=False,
                temperature=0.0,
            )

        assert len(client.sent) == 1
        assert "temperature" not in client.sent[0]

    @pytest.mark.asyncio
    async def test_tool_call_retries_without_temperature(self):
        provider = self._provider()
        rejected = _mock_httpx_response(
            {"error": {"message": "`temperature` is deprecated for this model."}},
            status_code=400,
        )
        ok = _mock_httpx_response(_make_tool_response_json('{"verdicts": []}'))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            client = self._client([rejected, ok])
            cls.return_value = client
            result = await provider.complete_with_tools(
                [{"role": "user", "content": "hi"}],
                tools=[self._TOOL],
                temperature=0.0,
            )

        assert result == '{"verdicts": []}'
        assert client.sent[0]["temperature"] == 0.0
        assert "temperature" not in client.sent[1]

    @pytest.mark.asyncio
    async def test_out_of_range_temperature_is_not_dropped(self):
        provider = self._provider()
        err = _mock_httpx_response(
            {"error": {"message": "temperature must be between 0 and 1"}},
            status_code=400,
        )

        client = self._client([err, err, err])
        with (
            patch("mira.llm.provider.httpx.AsyncClient") as cls,
            pytest.raises(LLMError),
        ):
            cls.return_value = client
            await provider.complete(
                [{"role": "user", "content": "hi"}],
                json_mode=False,
                temperature=0.0,
            )

        assert client.sent
        assert all(body["temperature"] == 0.0 for body in client.sent)
        assert "claude-sonnet-5-5" not in provider._no_temperature

    @pytest.mark.asyncio
    async def test_agentic_retries_without_temperature(self):
        provider = self._provider()
        rejected = _mock_httpx_response(
            {"error": {"message": "`temperature` is deprecated for this model."}},
            status_code=400,
        )
        ok = _mock_httpx_response(_make_response_json("kept"))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            client = self._client([rejected, ok])
            cls.return_value = client
            result = await provider.complete_agentic(
                [{"role": "user", "content": "hi"}],
                tools=[self._TOOL],
                temperature=0.0,
            )

        assert result["content"] == "kept"
        assert client.sent[0]["temperature"] == 0.0
        assert "temperature" not in client.sent[1]

    @pytest.mark.asyncio
    async def test_reasoning_rejection_then_temperature_rejection(self):
        provider = LLMProvider(LLMConfig(model="claude-sonnet-5-5", reasoning_effort="high"))
        reasoning = _mock_httpx_response(
            {"error": {"message": "reasoning_effort: Invalid option"}},
            status_code=400,
        )
        temperature = _mock_httpx_response(
            {"error": {"message": "`temperature` is deprecated for this model."}},
            status_code=400,
        )
        ok = _mock_httpx_response(_make_response_json("summary"))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            client = self._client([reasoning, temperature, ok])
            cls.return_value = client
            result = await provider.complete(
                [{"role": "user", "content": "hi"}],
                json_mode=False,
                temperature=0.0,
            )

        assert result == "summary"
        assert "reasoning_effort" in client.sent[0]
        assert "temperature" not in client.sent[0]
        assert client.sent[1]["temperature"] == 0.0
        assert "reasoning_effort" not in client.sent[1]
        assert "temperature" not in client.sent[2]
        assert "reasoning_effort" not in client.sent[2]

    @pytest.mark.asyncio
    async def test_remembered_model_stays_omitted_after_reasoning_rejection(self):
        provider = LLMProvider(LLMConfig(model="claude-sonnet-5-5", reasoning_effort="high"))
        provider._no_temperature.add("claude-sonnet-5-5")
        reasoning = _mock_httpx_response(
            {"error": {"message": "reasoning_effort: Invalid option"}},
            status_code=400,
        )
        ok = _mock_httpx_response(_make_response_json("summary"))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            client = self._client([reasoning, ok])
            cls.return_value = client
            await provider.complete(
                [{"role": "user", "content": "hi"}],
                json_mode=False,
                temperature=0.0,
            )

        assert "temperature" not in client.sent[0]
        assert "temperature" not in client.sent[1]
        assert "reasoning_effort" not in client.sent[1]

    @pytest.mark.asyncio
    async def test_budget_rejection_then_temperature_rejection(self):
        provider = self._provider()
        budget = _mock_httpx_response(
            {
                "error": {
                    "message": "max_tokens is too large, supports at most 8192 completion tokens"
                }
            },
            status_code=400,
        )
        temperature = _mock_httpx_response(
            {"error": {"message": "`temperature` is deprecated for this model."}},
            status_code=400,
        )
        ok = _mock_httpx_response(_make_response_json("summary"))

        with patch("mira.llm.provider.httpx.AsyncClient") as cls:
            client = self._client([budget, temperature, ok])
            cls.return_value = client
            result = await provider.complete(
                [{"role": "user", "content": "hi"}],
                json_mode=False,
                temperature=0.0,
            )

        assert result == "summary"
        assert client.sent[0]["temperature"] == 0.0
        assert client.sent[1]["temperature"] == 0.0
        assert client.sent[1]["max_tokens"] == 8192
        assert "temperature" not in client.sent[2]
        assert client.sent[2]["max_tokens"] == 8192
