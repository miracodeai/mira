"""Indexing-tier PR helper requests carry the indexer's sampling policy."""

import json
from unittest.mock import AsyncMock

import httpx
import pytest

from mira.config import LLMConfig
from mira.core.diff_parser import parse_diff
from mira.core.passes import (
    dependency_review_pass,
    generate_pr_summary,
    regenerate_summary,
    self_critique,
)
from mira.llm import create_llm
from mira.models import ReviewComment, Severity, WalkthroughResult


@pytest.mark.asyncio
@pytest.mark.parametrize("api_style", ["chat", "responses"])
@pytest.mark.parametrize("policy", ["omit", 0.35])
async def test_pr_helper_requests_use_resolved_indexing_temperature(monkeypatch, api_style, policy):
    indexing = create_llm(
        LLMConfig(
            model="test-model",
            api_style=api_style,
            api_key_env="",
            base_url="https://mock.invalid/v1",
            indexing_temperature=policy,
        )
    )
    review = AsyncMock()
    real_client = httpx.AsyncClient
    requests = []
    fail_indexing = False
    reject_forced_choice = False

    def reply(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if fail_indexing:
            return httpx.Response(401, json={"error": "test endpoint rejected request"})
        if policy == "omit" and "temperature" in payload:
            return httpx.Response(400, json={"error": "unsupported temperature"})
        if "tools" in payload:
            if reject_forced_choice and payload["tool_choice"] != "auto":
                return httpx.Response(400, json={"error": "unsupported tool_choice"})
            tool = payload["tools"][0]
            name = tool.get("function", tool)["name"]
            arguments = (
                '{"verdicts":[{"index":0,"keep":false,"reason":"unsupported"}]}'
                if name == "submit_critique"
                else '{"comments":[],"summary":""}'
            )
            if api_style == "chat":
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "tool_calls": [
                                        {"function": {"name": name, "arguments": arguments}}
                                    ],
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "output": [
                        {"type": "function_call", "name": name, "arguments": arguments},
                    ]
                },
            )
        if api_style == "chat":
            return httpx.Response(200, json={"choices": [{"message": {"content": "summary"}}]})
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "summary"}],
                    },
                ]
            },
        )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(reply), **kw),
    )
    comment = ReviewComment(
        path="sample.py",
        line=1,
        end_line=None,
        severity=Severity.WARNING,
        category="bug",
        title="Example",
        body="Example finding",
        confidence=0.8,
    )
    assert (
        await generate_pr_summary(
            review,
            WalkthroughResult(summary="Walkthrough"),
            "Title",
            "",
            indexing_llm=indexing,
        )
        == "summary"
    )
    assert (
        await regenerate_summary(
            review,
            [comment],
            [],
            "Title",
            "",
            "fallback",
            indexing_llm=indexing,
        )
        == "summary"
    )
    assert await self_critique(review, [comment], indexing_llm=indexing) == []
    manifest = parse_diff(
        "diff --git a/package.json b/package.json\n"
        "--- a/package.json\n"
        "+++ b/package.json\n"
        "@@ -1 +1 @@\n"
        '-{"dependencies": {}}\n'
        '+{"dependencies": {"example": "1.0.0"}}\n'
    )
    assert len(manifest.files) == 1
    dependency_result = await dependency_review_pass(
        review,
        manifest.files,
        indexing_llm=indexing,
    )
    assert not dependency_result.failures
    review.complete_with_tools.assert_not_called()
    assert len(requests) == 4
    if policy == "omit":
        assert all("temperature" not in request for request in requests)
    else:
        assert [request["temperature"] for request in requests] == [policy] * 4

    reject_forced_choice = True
    dependency_result = await dependency_review_pass(review, manifest.files, indexing_llm=indexing)
    assert not dependency_result.failures
    assert len(requests) == 6
    assert requests[-2]["tool_choice"] != "auto"
    assert requests[-1]["tool_choice"] == "auto"
    if policy == "omit":
        assert all("temperature" not in request for request in requests[-2:])
    else:
        assert [request["temperature"] for request in requests[-2:]] == [policy] * 2

    fail_indexing = True
    review.complete_with_tools.return_value = '{"comments":[],"summary":""}'
    dependency_result = await dependency_review_pass(
        review,
        manifest.files,
        indexing_llm=indexing,
    )
    assert not dependency_result.failures
    assert review.complete_with_tools.call_count == 1
    assert review.complete_with_tools.call_args.kwargs["temperature"] == 0.0
    assert "omit_temperature" not in review.complete_with_tools.call_args.kwargs
